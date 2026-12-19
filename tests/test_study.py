"""CPU integration: actual tiny-model updates, simulated evaluation rows. No 9B or benchmark calls."""
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as xml

import torch
from opd import pipeline
from opd.progress import frozen_model, history, verified_stats, write_json
from opd.results import publish
from opd.runner import ROOT, SPLIT


class Study(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.setup_workspace(self.root)

    def setup_workspace(self, root):
        self.work = root/"formal"
        self.work.mkdir(parents=True)
        self.out = root/"reports"
        self.cfg = dict(output=str(self.work), tiny=True, seed=18, batch=2, chunk=2, profile="5090x8",
                        learning_rate=.003, replay_tolerance=1e-5, context_limit=128)
        self.fid = pipeline.identity(self.cfg)
        write_json(self.work/"run.json", dict(identity=self.fid, configuration=self.cfg))
        write_json(root/"formal.json", self.cfg)
        self.runs = []
        self.interrupt = None
        # Exercise the real evaluation loop, caching, metadata and checkpoint loader.
        def callback(model, tok, case, step, limit, training, turns):
            self.assertFalse(training)
            self.assertFalse(model.training)
            self.assertEqual(turns, [])
            return step
        for name, replacement in [("tokenizer", lambda _: None), ("make_callback", callback),
                                   ("run_case", self.episode)]:
            ctx = patch.object(pipeline, name, replacement)
            ctx.start()
            self.addCleanup(ctx.stop)
        silence = redirect_stdout(io.StringIO())
        silence.__enter__()
        self.addCleanup(silence.__exit__, None, None, None)

    def episode(self, cfg, case, folder, callback):
        group = next(k for k in SPLIT if case in SPLIT[k])
        rep = int(folder.parent.name.split("-")[2])
        step = callback
        if self.interrupt == (group, step, case, rep):
            raise RuntimeError("simulated interruption")
        if group == "test":
            self.assertTrue((self.work/"FROZEN.json").is_file())
            self.assertIn(step, [0, 26])
        self.runs.append((group, step, case, rep))
        i = SPLIT[group].index(case)
        valid = not (i == 0 and rep == 2)
        component = valid and (i+step//8) % 3 != 0
        kind = valid and i % 5 != 1
        return dict(case=case, submitted=valid, requests=4, tools=3, phase="p0_eval",
                    correct=component and kind, component=component, kind=kind,
                    recall=.5 if valid else None, directory="fixture", termination="test")

    def test_complete_study_with_restarts(self):
        # Stop mid-DEV. A partial point must not appear on the curve.
        self.interrupt = ("dev", 8, SPLIT["dev"][3], 1)
        with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
            pipeline.study(self.cfg)
        partial = publish(self.work, self.fid)
        self.assertEqual([p["step"] for p in partial["validation"]], [0])
        self.assertEqual(partial["pending_steps"], [8])
        self.assertEqual(len(self.runs), 41)
        self.interrupt = None
        pipeline.study(self.cfg, 16)
        self.assertEqual(len(self.runs), 76)
        with self.assertRaises(ValueError):
            pipeline.finalize(self.cfg)
        self.assertFalse((self.work/"FROZEN.json").exists())
        with self.assertRaises(ValueError):
            pipeline.evaluate(self.cfg, "test", "base", frozen=True)
        pipeline.study(self.cfg, 51)
        self.assertEqual(len(self.runs), 152)
        self.assertFalse(any(k in ("train", "test") for k, *_ in self.runs))
        # The evaluation schedule must not affect subsequent on-policy samples or updates.
        with patch.object(pipeline, "free"):
            direct = pipeline.train(dict(self.cfg, output=str(self.root/"direct")), 51)
        monitored = pipeline.checkpoint(self.work, self.fid)
        for key, value in monitored["adapter"].items():
            torch.testing.assert_close(value, direct["adapter"][key], atol=0, rtol=0)
        self.assertEqual(monitored["stats"]["target_tokens"], 7)
        # Backfill one missing step-8 measurement after training has reached step 26.
        entry = self.work/"evaluation/dev/trained-8"/(SPLIT["dev"][0][:8]+"-1.json")
        entry.unlink()
        self.runs.remove(("dev", 8, SPLIT["dev"][0], 1))
        with self.assertRaises(ValueError):
            pipeline.finalize(self.cfg)
        pipeline.study(self.cfg)
        self.assertEqual(self.runs[-1], ("dev", 8, SPLIT["dev"][0], 1))
        # A failed TRAIN evaluation must not erase the paired TEST or create a full score.
        self.interrupt = ("train", 0, SPLIT["train"][1], 1)
        with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
            pipeline.finalize(self.cfg)
        partial = publish(self.work, self.fid)
        self.assertTrue(partial["frozen"])
        self.assertFalse(partial["complete"])
        self.assertIn("test", partial["paired"])
        self.assertNotIn("all_faults", partial["paired"])
        with self.assertRaises(ValueError):
            pipeline.train(self.cfg, 51)
        with self.assertRaises(ValueError):
            pipeline.evaluate(self.cfg, "test", "trained", frozen=True, step=8)
        self.interrupt = None
        pipeline.finalize(self.cfg)
        pipeline.finalize(self.cfg)
        self.assertEqual(len(self.runs), 424)
        self.assertEqual(len(set(self.runs)), 424)
        result = json.loads((self.out/"summary.json").read_bytes())
        self.assertTrue(result["complete"])
        self.assertEqual([r["step"] for r in result["validation"]], [0, 8, 16, 26])
        self.assertEqual([r["processed"] for r in result["validation"]], [0, 16, 32, 51])
        for group, total in dict(train=102, dev=34, test=34, healthy=4, all_faults=170).items():
            stats = result["paired"][group]
            self.assertEqual(stats["runs"], total)
            self.assertEqual(stats["cases"], total//2)
            self.assertEqual(stats["step"], 26)
            a, b = stats["before_after"]["correct"]
            self.assertEqual(b-a, stats["fixed"]-stats["lost"])
            self.assertEqual([a,b], [sum(pair[i] for pair in stats["by_repeat"]) for i in (0,1)])
        whole = result["paired"]["all_faults"]
        self.assertEqual(whole["recall_n"], [167, 167])
        self.assertEqual(whole["recall_mean"], [.5, .5])
        self.assertAlmostEqual(whole["recall_all"][0], .5*167/170)
        with (self.out/"training.csv").open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual([int(r["step"]) for r in rows], list(range(1, 27)))
        self.assertTrue(all(float(r["update_l2"]) > 0 for r in rows))
        self.assertEqual(len(list((self.out/"figures").glob("*.svg"))), 14)
        for path in (self.out/"figures").glob("*.svg"):
            xml.parse(path)
        report = (self.out/"overview.html").read_text(encoding="utf8")
        self.assertIn("TEST", report)
        self.assertNotIn("fixture", report)
        self.assertNotIn(str(self.work), report)
        self.assertNotIn("SCEN-", report)
        if sys.platform == "linux":
            # Exercise the documented offline recovery path, not just its Python functions.
            env = dict(os.environ, WORK=str(self.root), CUDA_VISIBLE_DEVICES="",
                       PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"])
            (self.out/"overview.html").unlink()
            subprocess.run(["bash", "scripts/run.sh", "report"], cwd=ROOT, env=env,
                           capture_output=True, check=True, timeout=45)
            self.assertEqual((self.out/"overview.html").read_text(encoding="utf8"), report)
        freeze = json.loads((self.work/"FROZEN.json").read_bytes())
        write_json(self.work/"FROZEN.json", dict(freeze, weights="wrong"))
        with self.assertRaises(ValueError):
            frozen_model(self.work, self.fid)

    def test_uncommitted_attempts_and_wrong_source(self):
        pipeline.study(self.cfg, 0, baseline_train=True)
        self.assertEqual(len(self.runs), 140)
        self.assertFalse((self.work/"CURRENT.json").exists())
        with self.assertRaises(ValueError):
            pipeline.evaluate(self.cfg, "test", "base")
        pipeline.study(self.cfg, 16)
        pipeline.train(self.cfg, 18)
        interim = publish(self.work, self.fid)
        self.assertEqual((interim["step"], interim["comparison_step"]), (9, 8))
        self.assertEqual(interim["paired"]["dev"]["step"], 8)
        mark = self.work/"evaluation/dev/trained-8"/(SPLIT["dev"][0][:8]+"-1.json")
        record = json.loads(mark.read_bytes())
        for field, value in (("weights", "other"), ("phase", "opd_train"), ("split", "test"),
                             ("identity", "other"), ("recall", None), ("repeat", 2)):
            write_json(mark, dict(record, **{field:value}))
            with self.assertRaises(ValueError):
                publish(self.work, self.fid)
        write_json(mark, record)
        fake = self.work/"train_002_ignored"
        fake.mkdir()
        write_json(fake/"stats.json", dict(step=99))
        self.assertEqual(publish(self.work, self.fid)["step"], 9)
        entries = history(self.work, self.fid)
        path = (self.work/entries[0]["file"]).with_suffix("")/"stats.json"
        path.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            verified_stats(self.work, entries)
