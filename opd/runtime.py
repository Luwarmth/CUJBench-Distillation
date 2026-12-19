"""Install the pinned, unmodified Linux P0 toolchain without npm lifecycle hooks."""
import argparse
import base64
import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import time
import urllib.request

from .check import META, BINS, digest

LOCK = json.loads((META/"tools.lock.json").read_bytes())
ENTRY = {"node": "node/bin/node",
         "codex": "codex/vendor/x86_64-unknown-linux-musl/codex/codex",
         "bailian": "node_modules/bailian-cli/dist/bailian.mjs"}


def verify(path, item):
    kind, body = item["sri"].split("-",1)
    if kind != "sha512":
        raise ValueError("Unsupported tool archive checksum")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream,"sha512").digest()
    if actual != base64.b64decode(body,validate=True):
        raise ValueError("Archive checksum mismatch: "+path.name)


def cache_name(item):
    return hashlib.sha256(item["url"].encode()).hexdigest()+".tgz"


def fetch(item, cache, offline):
    url = item["url"]
    if not url.startswith("https://registry.npmjs.org/"):
        raise ValueError("Unexpected package source")
    path = cache/cache_name(item)
    if path.exists():
        verify(path,item)
        return path
    if offline:
        raise FileNotFoundError(f"Missing cached package {url}")
    for attempt in range(3):
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=cache,delete=False) as out:
                tmp = Path(out.name)
                with urllib.request.urlopen(url, timeout=45) as response:
                    shutil.copyfileobj(response,out,length=1024*1024)
            verify(tmp,item)
            os.replace(tmp,path)
            return path
        except (OSError,http.client.IncompleteRead) as exc:
            if attempt == 2:
                raise RuntimeError(f"Failed to download {url}. Retry with the same cache or use --bundle.") from exc
            time.sleep(2**attempt)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)


def extract(archive, root):
    with tarfile.open(archive,"r:gz") as members:
        for m in members:
            if m.isdir():
                continue
            parts = PurePosixPath(m.name).parts
            if (not m.isfile() or len(parts)<2 or parts[0]!="package" or ".." in parts
                    or "\\" in m.name or ":" in m.name):
                raise ValueError("Unsafe runtime entry: "+m.name)
            out = root.joinpath(*parts[1:])
            out.parent.mkdir(parents=True,exist_ok=True)
            with members.extractfile(m) as src, out.open("xb") as dst:
                shutil.copyfileobj(src,dst,length=1024*1024)
            out.chmod(0o700 if m.mode&0o111 else 0o600)


def export_cache(cache, dest):
    """Bundle only the original registry tarballs. Never include npm configuration."""
    entries = {cache_name(item):item for item in LOCK.values()}
    for name,item in entries.items():
        verify(cache/name,item)
    with tarfile.open(dest,"x") as tar:
        for name in sorted(entries):
            path=cache/name
            member=tarfile.TarInfo(name)
            member.size=path.stat().st_size
            member.mode=0o600
            with path.open("rb") as f:
                tar.addfile(member,f)
    print("Exported",len(entries),"archives",dest,digest(dest))


def import_cache(cache, bundle):
    entries = {cache_name(item):item for item in LOCK.values()}
    with tarfile.open(bundle,"r:") as tar:
        for member in tar:
            if not member.isfile() or member.name not in entries or member.size>200*1024**2:
                raise ValueError("Unexpected tool archive member")
            item=entries.pop(member.name)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                path=Path(tmp)/member.name
                with tar.extractfile(member) as src, path.open("xb") as out:
                    shutil.copyfileobj(src,out,length=1024*1024)
                verify(path,item)
                os.replace(path,cache/member.name)
    if entries:
        raise ValueError("Incomplete tool archive")


def prepare(cache, target, offline=False, bundle=None):
    cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    if target and target.exists():
        raise FileExistsError(f"Use a new tools directory: {target}")
    if bundle:
        import_cache(cache,bundle)
        offline=True
    unique = {v["url"]: v for v in LOCK.values()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        archives = dict(zip(unique,pool.map(lambda it: fetch(it,cache,offline),unique.values())))
    print("Verified package archives:", len(archives), flush=True)
    if not target:
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp)/"staged"
        stage.mkdir(mode=0o700)
        for rel, item in LOCK.items():
            if (not (rel in ("node","codex") or rel.startswith("node_modules/"))
                    or ".." in rel or "\\" in rel or ":" in rel):
                raise ValueError("Unexpected installation target")
            extract(archives[item["url"]],stage/rel)
        for k,rel in ENTRY.items():
            p = stage/rel
            if digest(p)!=BINS[k]:
                raise ValueError(f"{k} does not match project executable")
            if k in ("node","codex"):
                p.chmod(0o700)
        stage.rename(target)
    print("Verified local toolchain:",target)


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",required=True,type=Path)
    parser.add_argument("--target",type=Path,help="New directory. Omit to populate just the archive cache")
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--bundle",type=Path,help="Load an existing offline tool archive")
    parser.add_argument("--export",type=Path,help="Make an offline tool archive after verification")
    args = parser.parse_args()
    prepare(args.cache,args.target,args.offline,args.bundle)
    if args.export:
        export_cache(args.cache,args.export)
