"""No downloaded checkpoint. Exercise the same HF/PEFT functions on a tiny random Qwen."""
import unittest
import tempfile
import torch
from opd.core import Turn, score, annotate, update
from opd.models import adapt, snapshot, restore, read_checkpoint
from opd.sample import decode


class TestHF(unittest.TestCase):
    def test_real_class(self):
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
        import inspect
        from unittest.mock import patch
        from transformers.models.qwen3_5 import modeling_qwen3_5 as module
        # CPU-only test. Use Transformers' bundled reference body, not Triton.
        for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
            if hasattr(module, name):
                ctx = patch.object(module, name, inspect.unwrap(getattr(module, name)))
                ctx.start()
                self.addCleanup(ctx.stop)
        text = dict(vocab_size=128, hidden_size=32, intermediate_size=64,
                    num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                    head_dim=16, layer_types=["linear_attention", "full_attention"],
                    linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
                    linear_value_head_dim=16, max_position_embeddings=512,
                    rope_parameters={"rope_type":"default", "rope_theta":10000.,
                                     "partial_rotary_factor":1., "mrope_section":[2,2,4]},
                    bos_token_id=1, eos_token_id=2, pad_token_id=0)
        vision = dict(depth=1, hidden_size=32, intermediate_size=64, out_hidden_size=32,
                      num_heads=2, num_position_embeddings=16, deepstack_visual_indexes=[])
        def build(seed):
            torch.manual_seed(seed)
            cfg = Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=124,
                                video_token_id=125, vision_start_token_id=126, vision_end_token_id=127)
            return Qwen3_5ForConditionalGeneration(cfg)
        student = adapt(build(43), 2)
        teacher = build(4)
        with tempfile.TemporaryDirectory() as temp:
            teacher.save_pretrained(temp, max_shard_size="70KB")
            reloaded=read_checkpoint(temp,{"":"cpu"},"sdpa")
            for key,value in reloaded.state_dict().items():
                expected=teacher.state_dict()[key].to(value.dtype)
                torch.testing.assert_close(value,expected,atol=0,rtol=0)
        from opd.probe import probe
        self.assertEqual(probe(teacher,[1,4,5,6,8],[9,10,11,12],2,.005)["target"],4)
        before = snapshot(student)
        prefix = [1,4,5,6,12]
        student.get_base_model().generation_config.repetition_penalty = 2.0
        y, old = decode(student,prefix,6,[2,3],True)
        self.assertEqual(student.get_base_model().generation_config.repetition_penalty, 2.0)
        self.assertEqual(len(y),len(old))
        turn = Turn(prefix,y,old,0,"fixture")
        annotate(teacher,[turn],0,128,2)
        with torch.no_grad():
            full = teacher(input_ids=torch.tensor([prefix+y]),use_cache=False).logits
            ref = full[0,len(prefix)-1:-1].float().log_softmax(-1)
            torch.testing.assert_close(torch.tensor(turn.teacher),ref[range(len(y)),y])
        stats = update(student,torch.optim.AdamW(student.parameters(),lr=0.001),
                       [turn],0,128,2,0.005)
        after = snapshot(student)
        self.assertTrue(any(not torch.equal(before[k],v) for k,v in after.items()))
        new = adapt(build(43),2)
        restore(new,after)
        with torch.no_grad():
            torch.testing.assert_close(score(new.eval(),turn,2),score(student.eval(),turn,2))
        next_y, _ = decode(new,prefix,3,[2,3],False)
        self.assertTrue(next_y)
        print("random Qwen CPU", stats)
