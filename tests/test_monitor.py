import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from opd import pipeline
from opd.core import Turn
from opd.monitor import signals, movement
from opd.runner import SPLIT, is_correct
from opd.sample import segments, make_callback
from p0.submission_policy import SUBMIT


class Monitoring(unittest.TestCase):
    def test_segments(self):
        call = {"tool_calls": [{"function": {"name": SUBMIT}}]}
        parts = segments([8, 7, 1, 2, 3], call, 1, [9])
        self.assertEqual(parts, [("text", 2), ("submit", 3)])
        call["tool_calls"][0]["function"]["name"] = "get_cuj_report"
        self.assertEqual(segments([1, 2, 3], call, 1, [9]), [("tool", 3)])
        self.assertEqual(segments([8, 9], {}, 1, [9]), [("text", 1), ("stop", 1)])
        self.assertEqual(segments([9], {}, 1, [9]), [("stop", 1)])
        self.assertEqual(segments([7], {}, 1, [9]), [("text", 1)])
        turn = Turn([7], [8, 7, 1, 2, 3], [-2.]*5, 0, "x", [-2., -2.02, -1., -2.5, -2.], parts)
        result = signals([turn])
        self.assertEqual((result["active_positive"], result["active_negative"]), (1, 1))
        self.assertAlmostEqual(result["active_fraction"], 2/5)
        self.assertAlmostEqual(result["fraction_ge_0_01"], 3/5)
        self.assertAlmostEqual(result["fraction_ge_1"], 1/5)
        self.assertAlmostEqual(result["sections"]["text"]["mean_abs_gap"], .01)
        self.assertAlmostEqual(result["sections"]["submit"]["active_fraction"], 2/3)
        self.assertIsNone(result["sections"]["tool"]["mean_abs_gap"])
        turn.segments = [("submit", 2)]
        with self.assertRaises(ValueError):
            signals([turn])

    def test_callback_mixed_prose_and_tool(self):
        class Tokenizer:
            vocab = {"<tool_call>":1, "</tool_call>":2, "<|im_end|>":3, "<|endoftext|>":4}
            def __len__(self):
                return 50
            def convert_tokens_to_ids(self, key):
                return self.vocab[key]
            def encode(self, key, **kwargs):
                return [self.vocab[key]]
            def apply_chat_template(self, *args, **kwargs):
                return [5, 6]
            def decode(self, *args, **kwargs):
                return f"prose<tool_call><function={SUBMIT}></function></tool_call>"

        turns = []
        request = dict(model="Qwen3.5-9B", parallel_tool_calls=False, messages=[], tools=[],
                       max_tokens=7, chat_template_kwargs=dict(enable_thinking=False),
                       stop=["</tool_call>"], no_stop_trim=True)
        def generate(*_):
            return [8, 1, 7, 2], [-.5]*4
        callback = make_callback(None, Tokenizer(), "x", 0, 16, True, turns, generator=generate)
        callback(request, 2)
        self.assertEqual(turns[0].segments, [("text", 1), ("submit", 3)])
        self.assertEqual(turns[0].response, [8, 1, 7, 2])

    def test_distance_and_no_learning(self):
        m = movement({"x":torch.tensor([3., 4.])}, {"x":torch.tensor([6., 8.])})
        self.assertEqual(m["update_l2"], 5.)
        self.assertEqual(m["update_relative"], 1.)
        self.assertAlmostEqual(m["update_rms"], (25/2)**.5)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(output=tmp, tiny=True, seed=22, batch=2, learning_rate=.001,
                       context_limit=128, chunk=2, replay_tolerance=.001)
            def same(teacher, turns, *args):
                for t in turns:
                    t.teacher = t.behavior[:]
            with patch.object(pipeline, "annotate", same), self.assertRaisesRegex(ValueError, "No learning"):
                pipeline.train(cfg, 2)
            self.assertFalse((Path(tmp)/"CURRENT.json").exists())
            failure = json.loads(next(Path(tmp).glob("*/failure.json")).read_bytes())
            self.assertFalse(failure["committed"])
            self.assertEqual(failure["active_fraction"], 0)
            self.assertEqual(failure["grad_norm"], 0)

    def test_controls_and_faults(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            for case in SPLIT["healthy"]:
                for c, t, expected in (("none", "none", True), ("none", "timeout", False),
                                       ("cart", "none", False), ("cart", "timeout", False)):
                    (run/"submission_normalized.json").write_text(json.dumps(dict(component=c, type=t)))
                    self.assertIs(is_correct(case, run, True, dict(rc_correct=None)), expected)
                    self.assertFalse(is_correct(case, run, False, dict(rc_correct=True)))
            self.assertTrue(is_correct(SPLIT["dev"][0], run, True, dict(rc_correct=True)))
            self.assertFalse(is_correct(SPLIT["dev"][0], run, False, dict(rc_correct=True)))
