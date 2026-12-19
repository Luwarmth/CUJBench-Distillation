"""Prepare an independently reproducible work directory without loading model weights."""
import argparse
import json
import os
from pathlib import Path
from .assets import unpack, digest, META
from .check import check, BINS
from .hardware import groups
from .runner import ROOT
from .runtime import ENTRY, prepare


def ensure_config(path, value):
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f"{path} differs. Use a fresh work directory or inspect your changes.")
        return
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2)
        f.write("\n")


def setup(args):
    work = args.work.expanduser().resolve()
    if work.is_relative_to(ROOT):
        raise ValueError("Keep the private work directory outside the source tree")
    work.mkdir(parents=True,exist_ok=True,mode=0o700)
    profile = groups(args.profile,args.gpu_count)
    cfg = json.loads((ROOT/"configs/example.json").read_bytes())
    # Absolute preserves the symlink to the venv Python executable.
    cfg.update(profile=args.profile,gpu_count=args.gpu_count,
               student=str(args.student.expanduser().resolve()),
               teacher=str(args.teacher.expanduser().resolve()),
               mcp_python=str(args.mcp_python.expanduser().absolute()))
    dataset = (args.benchmark or work/"benchmark").resolve()
    if not dataset.exists() and not args.benchmark:
        asset = json.loads((META/"release.json").read_bytes())["benchmark"]
        bundle = args.archive or work/asset["file"]
        if not bundle.is_file():
            raise FileNotFoundError(f"Download the private Release asset {asset['file']} to {work} or pass --benchmark")
        if digest(bundle)!=asset["sha256"]:
            raise ValueError("Incorrect release archive. Check SHA256SUMS before trying again.")
        unpack(dataset,bundle)
    cfg["benchmark"]=str(dataset)
    report=check(cfg,data_only=True)
    if not report["ok"]:
        raise ValueError(f"Benchmark incompatible: {report['errors'][:4]}")
    tools=(args.tools or work/"tools").resolve()
    if not args.tools and not tools.exists():
        bundle=args.bundle or work/"CUJBench-tools-linux-x64.tar"
        prepare(args.cache or work/"tool-cache",tools,args.offline,
                bundle if args.bundle or bundle.exists() else None)
    for k,rel in ENTRY.items():
        p=tools/rel
        if not p.is_file() or digest(p)!=BINS[k]:
            raise ValueError(f"Missing or incorrect tool: {p}")
        cfg[k]=str(p)
    for phase in ("pilot","formal"):
        cfg["output"]=str(work/phase)
        ensure_config(work/(phase+".json"),cfg)
    print("Verified",report["materials"],"benchmark files and three tool entries.")
    print("GPU plan (not a capacity check)",profile)
    print("Local configs:",work/"pilot.json",work/"formal.json")


def cli():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("work","student","teacher","mcp-python"):
        p.add_argument("--"+key,type=Path,required=True)
    data=p.add_mutually_exclusive_group()
    data.add_argument("--benchmark",type=Path,help="Existing compatible CUJBench root")
    data.add_argument("--archive",type=Path,help="Path to the private release tarball")
    p.add_argument("--tools",type=Path,help="Directory previously created by opd.runtime")
    p.add_argument("--cache",type=Path,help="Override tool archive cache directory")
    p.add_argument("--bundle",type=Path,help="Use an offline package tar from opd.runtime")
    p.add_argument("--offline",action="store_true",help="Do not download any missing tool archives")
    p.add_argument("--profile",choices=["5090x8","serial"],default="5090x8")
    p.add_argument("--gpu-count",type=int,default=8)
    setup(p.parse_args())


if __name__=="__main__":
    cli()
