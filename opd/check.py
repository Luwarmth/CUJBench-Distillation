"""Read-only host/material validation. Does not initialize CUDA or open an endpoint."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from .assets import digest, files, META
from .hardware import groups

BINS = {"node":"94efd062ed066c1a0b332e18249859c905e920eeada5df55d24c99b919629a90",
        "codex":"12b824507ca65d8141e1d054af56217a1e329137274e8cd81c17e7f9fa756156",
        "bailian":"f5b58832743b32ba23516e6c9a13620dd58ac8d44cd9cda0b0c0eae0d83cd7ce"}
ORIGIN = json.loads((META/"origin.json").read_text())


def token_ids(model):
    # These two JSON files need not be byte-identical. OPD does require that
    # the teacher reads exactly the same token at every sampled student ID.
    raw = json.loads((model/"tokenizer.json").read_bytes())
    tokens = {idx: token for token, idx in raw["model"]["vocab"].items()}
    if len(tokens) != len(raw["model"]["vocab"]):
        raise ValueError("Ambiguous vocabulary")
    for entry in raw["added_tokens"]:
        idx, token = entry["id"], entry["content"]
        if tokens.setdefault(idx,token) != token:
            raise ValueError("Conflicting special token ID")
    return tokens


def weights(model, kind):
    import struct
    for name in ["tokenizer.json","config.json","tokenizer_config.json",
                 "chat_template.jinja","model.safetensors.index.json"]:
        if not (model/name).is_file():
            raise ValueError(f"missing {model/name}")
    expected = ORIGIN["reference_9b_tokenizer" if kind=="student" else "reference_27b_tokenizer"]
    if digest(model/"tokenizer.json") != expected:
        raise ValueError(f"{kind} tokenizer differs from the project revision")
    if kind=="student" and digest(model/"chat_template.jinja")!=ORIGIN["template9"]:
        raise ValueError("9B template mismatch")
    cfg = json.loads((model/"config.json").read_bytes())
    if cfg.get("quantization_config") or cfg["model_type"] != "qwen3_5":
        raise ValueError("Expected unquantized Qwen3.5-family weights")
    text = cfg["text_config"]
    shape = text["num_hidden_layers"],text["hidden_size"],text["vocab_size"]
    if shape != {"student":(32,4096,248320),"teacher":(64,5120,248320)}[kind]:
        raise ValueError("Unexpected model architecture")
    if text["max_position_embeddings"] < 262144:
        raise ValueError("Model context shorter than the P0 protocol")
    index = json.loads((model/"model.safetensors.index.json").read_bytes())
    wm = index["weight_map"]
    found, size, types = {}, 0, Counter()
    for name in sorted(set(wm.values())):
        if Path(name).name != name:
            raise ValueError("Unexpected weight filename")
        p = model/name
        with p.open("rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            if not 0<length<32*1024**2:
                raise ValueError("Bad safetensors header")
            header = json.loads(f.read(length))
        header.pop("__metadata__",None)
        end = 0
        for k,v in sorted(header.items(),key=lambda kv:kv[1]["data_offsets"][0]):
            lo,hi = v["data_offsets"]
            if k in found or lo != end or hi<lo:
                raise ValueError(f"Invalid offsets: {p}")
            end = hi
            found[k] = name
            types[v["dtype"]] += 1
        if p.stat().st_size != 8+length+end:
            raise ValueError(f"Truncated shard {p}")
        size += end
    expected = {"student":(775,19306216416), "teacher":(1199,55562855904)}
    if found!=wm or (len(found),size)!=expected[kind] or (kind=="teacher" and set(types)!={"BF16"}):
        raise ValueError(f"Unexpected {kind} weight map/size/dtype")
    return {"tensors":len(found), "bytes":size,"types":types}


def check(cfg, data_only=False):
    root = Path(cfg["benchmark"])
    errors, report = [], {}
    manifest = json.loads((META/"benchmark.sha256.json").read_text())
    if set(files()) != set(manifest) or digest(META/"split.json") != ORIGIN["split_file"]:
        errors.append("Split or material roster changed")
    for name, checksum in manifest.items():
        p = root/name
        if not p.is_file() or digest(p) != checksum:
            errors.append("missing/changed: " + str(p))
    ref = root/"code/upstream/scenarios"
    for k in ("registry.json","taxonomy/components_otel-demo.json","taxonomy/components_tractor-store.json",
              "taxonomy/root_cause_types.json"):
        if not (ref/k).is_file() or digest(ref/k)!=manifest["data/scenarios/"+k]:
            errors.append("Missing or incorrect taxonomy link: "+str(ref/k))
    report["materials"] = len(manifest)
    if not data_only:
        try:
            report["allocation"] = groups(cfg["profile"],cfg["gpu_count"])
        except (ValueError,KeyError) as exc:
            errors.append("GPU profile: "+str(exc))
        for field in ("student","teacher","node","bailian","codex","mcp_python","output","benchmark"):
            if not Path(cfg[field]).is_absolute() or str(cfg[field]).startswith("/absolute/"):
                errors.append(f"Set absolute path for {field}")
        for tag in ("student","teacher"):
            try:
                report[tag] = weights(Path(cfg[tag]),tag)
            except Exception as exc:
                errors.append(tag+": "+str(exc))
        if "student" in report and "teacher" in report:
            try:
                vocab = token_ids(Path(cfg["student"]))
                teacher = token_ids(Path(cfg["teacher"]))
                if not vocab or any(teacher.get(i)!=t for i,t in vocab.items()):
                    raise ValueError("Incompatible student/teacher token IDs")
                report["raw_shared_ids"] = len(vocab)
                # Transformers adds seven audio tokens when opening this
                # particular 9B snapshot. Verify the effective ID map too.
                from transformers import AutoTokenizer
                effective=[]
                for tag in ("student","teacher"):
                    tok=AutoTokenizer.from_pretrained(cfg[tag],local_files_only=True)
                    table=tok.get_vocab()
                    if len(table)!=len(tok) or set(table.values())!=set(range(len(tok))):
                        raise ValueError("Non-contiguous runtime token IDs")
                    effective.append(table)
                if effective[0]!=effective[1]:
                    raise ValueError("Runtime tokenizer IDs differ")
                report["aligned_ids"] = len(effective[0])
            except Exception as exc:
                errors.append("vocabulary: "+str(exc))
        for key,checksum in BINS.items():
            p=Path(cfg[key])
            if not p.is_file() or digest(p)!=checksum or (key!="bailian" and not os.access(p,os.X_OK)):
                errors.append(f"Missing or different {key} binary: {p}")
        for pkg in ("torch","peft","transformers","accelerate","httpx","tokenizers","pydantic","safetensors"):
            if importlib.util.find_spec(pkg) is None:
                errors.append("missing train module "+pkg)
        if sys.platform!="linux":
            errors.append("Real Codex runner requires Linux x86_64")
        if Path(cfg["mcp_python"]).is_file():
            result = subprocess.run([cfg["mcp_python"],"-B","-c",
                "from importlib.util import find_spec;print(' '.join(k for k in "
                "('smolagents','jsonschema','httpx','fastapi','tokenizers','PIL','pydantic') if find_spec(k) is None))"],
                capture_output=True,text=True)
            if result.returncode or result.stdout.strip():
                errors.append("MCP dependency check failed: "+result.stdout.strip())
        else:
            errors.append("Missing MCP Python")
    report.update(ok=not errors,errors=errors)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--data-only",action="store_true")
    args = parser.parse_args()
    report = check(json.loads(Path(args.config).read_text()),args.data_only)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    sys.exit(0 if report["ok"] else 2)
