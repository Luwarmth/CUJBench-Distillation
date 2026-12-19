"""Tests of the files delivered to a new machine. No remote API calls."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

from opd.assets import META,unpack
from opd.runner import ROOT,SPLIT
from opd.runtime import LOCK, extract, fetch
from opd.report import compare


class Handoff(unittest.TestCase):
    def test_deny_unexpected_tar_member(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            bad=root/"bad.tar.gz"
            with tarfile.open(bad,"w:gz") as f:
                info=tarfile.TarInfo("package/../../escape")
                info.size=3
                f.addfile(info,io.BytesIO(b"bad"))
            for func,args in [(extract,(bad,root/"tools")),(unpack,(root/"bench",bad))]:
                with self.assertRaises(ValueError):
                    func(*args)
            self.assertFalse((root/"escape").exists())

    def test_offline_missing_or_corrupted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            item=LOCK["node"]
            with self.assertRaises(FileNotFoundError):
                fetch(item,root,True)
            (root/(hashlib.sha256(item["url"].encode()).hexdigest()+".tgz")).write_bytes(b"broken")
            with self.assertRaises(ValueError):
                fetch(item,root,True)

    def test_loader_materials(self):
        meta=json.loads((META/"release.json").read_bytes())
        self.assertEqual(len(meta["benchmark"]["sha256"]),64)
        self.assertTrue((ROOT/"configs/example.json").is_file())
        for key in ("node","codex","node_modules/bailian-cli"):
            self.assertTrue(LOCK[key]["sri"].startswith("sha512-"))

    def test_paired_report_cli(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            conf=root/"test.json"
            conf.write_text(json.dumps({"output":str(root)}))
            a,b=[root/"evaluation/healthy"/key for key in ("base-0","trained-2")]
            for p in (a,b):
                p.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                compare(a,b,"healthy")
            for seq,case in enumerate(SPLIT["healthy"]):
                for rep in [1,2]:
                    for i,p in enumerate((a,b)):
                        valid=bool(i or rep==2)
                        record=dict(case=case,repeat=rep,step=2*i,identity="id",
                                    weights="adapter" if i else "base",submitted=valid,
                                    correct=valid and seq==1,component=valid,kind=valid and seq==1,
                                    requests=4,tools=3,raw="fixture",recall=None)
                        (p/f"{case[:8]}-{rep}.json").write_text(json.dumps(record))
            out=root/"reports"
            cmd=[sys.executable,"-B","-m","opd.report",str(conf),"--step","2",
                 "--split","healthy","--out",str(out)]
            subprocess.run(cmd,cwd=ROOT,capture_output=True,check=True)
            report=json.loads((out/"healthy.json").read_bytes())
            self.assertEqual(report["valid_but_not_healthy"],[1,2])
            self.assertEqual(report["no_valid_submission"],[2,0])
            self.assertEqual(report["disagreement"],[1,0])
            self.assertEqual(len((out/"healthy.csv").read_text(encoding="utf-8-sig").splitlines()),5)
