"""Layer placement for a single Python process. All indices are CUDA-local."""
import argparse
import json
import os
from pathlib import Path


def groups(profile, count):
    if type(count) is not int or not 1 <= count <= 8:
        raise ValueError("Expected 1 to 8 assigned GPUs per machine")
    if profile == "5090x8":
        if count != 8:
            raise ValueError("5090x8 needs exactly eight assigned devices")
        return {"student": list(range(4)), "teacher": list(range(4, 8))}
    if profile != "serial":
        raise ValueError("Use profile 5090x8 or serial")
    return {"student": list(range(count)), "teacher": list(range(count))}


def placement(layers, devices):
    """Whole decoder blocks only. Qwen3.5 uses distinct input and output weights."""
    if not devices or not 1 <= len(devices) <= layers or len(set(devices)) != len(devices):
        raise ValueError("Invalid layer split")
    if len(devices) == 1:
        return {"": devices[0]}
    m = {"model.visual": devices[0], "model.language_model.embed_tokens": devices[0],
         "model.language_model.rotary_emb": devices[0],
         "model.language_model.norm": devices[-1], "lm_head": devices[-1]}
    for i in range(layers):
        m[f"model.language_model.layers.{i}"] = devices[i * len(devices) // layers]
    return m


def device_map(cfg, role):
    ids = groups(cfg["profile"], cfg["gpu_count"])[role]
    config = json.loads((Path(cfg[role])/"config.json").read_bytes())
    return placement(config["text_config"]["num_hidden_layers"], ids)


def inspect_gpus(cfg, exercise=False):
    """Check the scheduler allocation before weights are loaded, never choose idle cards."""
    import torch
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() or not torch.cuda.is_available():
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the allocated devices inside your job")
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Single process required. Do not launch with torchrun")
    count = torch.cuda.device_count()
    if count != cfg["gpu_count"]:
        raise RuntimeError(f"Configured {cfg['gpu_count']} GPUs, actually visible {count}")
    allocation = groups(cfg["profile"], count)
    cards = []
    for i in range(count):
        with torch.cuda.device(i):
            name = torch.cuda.get_device_name(i)
            free, total = torch.cuda.mem_get_info(i)
            major, minor = torch.cuda.get_device_capability(i)
            if cfg["profile"] == "5090x8" and ("5090" not in name or total < 29 * 2**30):
                raise RuntimeError(f"Device {i} is not a 32 GB class RTX 5090. Check assignment")
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"Native BF16 unavailable on logical device {i}")
            if exercise:
                x = torch.ones((64, 64), device=f"cuda:{i}", dtype=torch.bfloat16)
                if not (x @ x).eq(64).all().item():
                    raise RuntimeError(f"BF16 smoke failed on device {i}")
                if i and not torch.equal(x.to(i-1).to(i), x):
                    raise RuntimeError(f"Tensor transfer failed for devices {i-1} and {i}")
                del x
            cards.append(dict(index=i, name=name, capability=[major,minor],
                              free_mib=free//2**20, total_mib=total//2**20))
    return dict(allocation=allocation, cards=cards, torch=str(torch.__version__),
                cuda_build=torch.version.cuda, bf16_and_copy_test=exercise)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--exercise", action="store_true", help="Run a small BF16 matmul and copy on allocated GPUs")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_bytes())
    if args.exercise:
        info = inspect_gpus(cfg, True)
    else:
        info = dict(allocation=groups(cfg["profile"], cfg["gpu_count"]), gpu_access=False)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
