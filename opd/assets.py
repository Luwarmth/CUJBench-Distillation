"""Allowlist for offline, text-only P0 material. Never archive an entire home or repo."""
import argparse
import hashlib
import gzip
import json
from pathlib import Path
import tarfile
from .runner import ROOT, SPLIT

META = ROOT / "materials"
TOOLS = """get_browser_console get_browser_storage get_cuj_report get_dom_snapshot
get_error_rate get_frontend_spans get_network_requests get_recent_changes
get_service_topology get_traces search_logs view_screenshot""".split()
HARNESS = "__init__ tools score schemas root_cause_taxonomy server prompts".split()


def files():
    for module in HARNESS:
        yield f"code/upstream/harness/{module}.py"
    yield "data/scenarios/registry.json"
    for name in ("root_cause_types","components_otel-demo","components_tractor-store"):
        yield f"data/scenarios/taxonomy/{name}.json"
    for case in sum(SPLIT.values(), []):
        assert "/" not in case and ".." not in case
        for tail in ["context/alert", "ground_truth/root_cause", "ground_truth/reference_trajectory",
                     *["tool_cache/" + t for t in TOOLS]]:
            yield f"data/scenarios/{case}/{tail}.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(root):
    result = {}
    for name in files():
        p = root/name
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Unexpected external path: {name}")
        result[name] = digest(p)
    return result


def pack(root, dest):
    expected = json.loads((META/"benchmark.sha256.json").read_text())
    if manifest(root) != expected:
        raise ValueError("Source does not match the reviewed benchmark")
    # Exclude local ownership, filesystem paths and timestamps in the handoff.
    with dest.open("xb") as file, gzip.GzipFile(filename="",mode="wb",fileobj=file,
                                               mtime=0,compresslevel=5) as gz:
        with tarfile.open(fileobj=gz, mode="w|") as tar:
            for name in sorted(expected):
                member = tarfile.TarInfo(name)
                member.mode = 0o600
                member.size = (root/name).stat().st_size
                with (root/name).open("rb") as stream:
                    tar.addfile(member,stream)
    with tarfile.open(dest, "r:gz") as tar:
        for m in tar:
            if not m.isfile() or hashlib.file_digest(tar.extractfile(m),"sha256").hexdigest()!=expected.pop(m.name):
                raise ValueError("Archive verification failed")
    if expected:
        raise ValueError("Incomplete archive")
    print("Verified", dest, digest(dest))


def unpack(target, bundle):
    expected = json.loads((META/"benchmark.sha256.json").read_text())
    if set(expected) != set(files()):
        raise ValueError("Allowlist mismatch")
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tarfile.open(bundle, "r:gz") as tar:
        for m in tar:
            if not m.isfile() or m.name not in expected or m.size>256*1024**2:
                raise ValueError(f"Unexpected member: {m.name}")
            data = tar.extractfile(m).read()
            if hashlib.sha256(data).hexdigest() != expected.pop(m.name):
                raise ValueError(f"Wrong content: {m.name}")
            p = target/m.name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
    if expected:
        raise ValueError("Missing members")
    (target/"code/upstream/scenarios").symlink_to("../../data/scenarios",target_is_directory=True)
    print("Verified",target)


if __name__ == "__main__":
    import os
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("pack","unpack"))
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    (pack if args.action=="pack" else unpack)(args.root,args.archive)
