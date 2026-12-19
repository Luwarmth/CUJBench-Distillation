import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from opd.hardware import groups, inspect_gpus, device_map, placement
from opd import pipeline


class TestHardware(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(groups("5090x8", 8), {"student":[0,1,2,3], "teacher":[4,5,6,7]})
        for count in (1,2,3,4,8):
            self.assertEqual(groups("serial", count)["student"], list(range(count)))
            self.assertEqual(groups("serial", count)["teacher"], list(range(count)))
        for name, count in [("5090x8",7), ("other",1), ("serial",0), ("serial",True)]:
            with self.assertRaises(ValueError):
                groups(name,count)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES":""}):
            with self.assertRaises(RuntimeError):
                inspect_gpus({"gpu_count":8, "profile":"5090x8"})

    def test_whole_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(profile="5090x8",gpu_count=8,teacher=tmp,student=tmp)
            for which,n,start in [("teacher",64,4),("student",32,0)]:
                (Path(tmp)/"config.json").write_text(json.dumps({"text_config":{"num_hidden_layers":n}}))
                m = device_map(cfg,which)
                self.assertEqual(m["model.language_model.embed_tokens"], start)
                self.assertEqual(m["lm_head"], start+3)
                self.assertEqual([m[f"model.language_model.layers.{i}"] for i in range(n)],
                                 [start+i//(n//4) for i in range(n)])
            self.assertEqual(placement(32,[0]), {"":0})
            for invalid in [[],[1,1],[0,1,2]]:
                with self.assertRaises(ValueError):
                    placement(2,invalid)

    def test_resident_matches_reload_and_restart(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            def config(folder,mode):
                return dict(output=str(Path(tmp)/folder),profile=mode,tiny=True,
                            seed=819,batch=2,learning_rate=.003,chunk=2,
                            replay_tolerance=1e-5,context_limit=128)
            with patch.object(pipeline, "load", wraps=pipeline.load) as loads:
                together=pipeline.train(config("all","5090x8"),5)
                self.assertEqual(loads.call_count,2)
            split=config("restart","5090x8")
            pipeline.train(split,2)
            resumed=pipeline.train(split,5)
            serial=pipeline.train(config("serial","serial"),5)
            for other in (serial,resumed):
                self.assertEqual(other["cases"],together["cases"])
                self.assertEqual(other["step"],3)
                for name,weight in together["adapter"].items():
                    torch.testing.assert_close(other["adapter"][name],weight,atol=0,rtol=0)
            self.assertEqual(together["stats"]["source_step"],2)
            self.assertEqual(together["stats"]["processed"],5)
