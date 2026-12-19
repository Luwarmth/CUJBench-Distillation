import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch
from torch import nn

from opd.assets import files, META, digest
from opd.check import ORIGIN
from opd.models import Tiny, snapshot
from opd.core import selected_logp, score, update, annotate
from opd.pipeline import tiny_rollout, train
from opd.runner import SPLIT, run_case
from opd.sample import parse, LogCapture
from opd.report import compare
from p0.response_transport import verify_single_response, single_call_request


class Numerical(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        self.student=Tiny(2)
        self.teacher=Tiny(3)
        self.turns=tiny_rollout(self.student,"synthetic",0)
        self.opt=torch.optim.AdamW(self.student.parameters(),lr=.001,weight_decay=0)

    def test_chunk_value_and_gradient(self):
        x=torch.randn(13,7,requires_grad=True)
        head=nn.Linear(7,31)
        ids=torch.randint(0,31,(13,))
        small=selected_logp(x,ids,head,3)
        full=head(x).log_softmax(-1)[range(13),ids]
        torch.testing.assert_close(small,full)
        for u,v in zip(*[torch.autograd.grad(y.sum(),(x,head.weight,head.bias)) for y in (small,full)]):
            torch.testing.assert_close(u,v,rtol=1e-5,atol=2e-6)

    def test_prefix_alignment_and_no_future(self):
        t=self.turns[0]
        lp=score(self.student,t,2)
        torch.testing.assert_close(lp,torch.tensor(t.behavior))
        y=copy.deepcopy(t)
        y.response[-1]=(t.response[-1]+1)%41
        torch.testing.assert_close(score(self.student,y,1)[:-1],lp[:-1])
        self.assertEqual(len(lp),len(t.response))

    def test_teacher_frozen_and_gradient_direction(self):
        before=copy.deepcopy(self.teacher.state_dict())
        annotate(self.teacher,self.turns,0,80,2)
        step=update(self.student,self.opt,self.turns,0,80,2,.0001)
        self.assertEqual(step["target_tokens"],7)
        self.assertTrue(all(torch.equal(v,before[k]) for k,v in self.teacher.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        # A teacher that favors this one sampled token should increase its probability.
        for sign in [1,-1]:
            student=Tiny(44)
            t=tiny_rollout(student,"fixture",0)[0]
            t.behavior=t.behavior[:1]
            t.response=t.response[:1]
            t.teacher=[t.behavior[0]+sign*.3]
            update(student,torch.optim.SGD(student.parameters(),lr=.02),[t],0,80,2,1e-5)
            self.assertGreater(sign*(score(student,t,2).item()-t.behavior[0]),0)

    def test_invalid_or_stale_has_no_step(self):
        annotate(self.teacher,self.turns,0,80,2)
        before=snapshot(self.student)
        for field,value in [("version",1),("behavior",[]),("teacher",None),
                            ("teacher",[float("nan")]*3),("prefix",[]),
                            ("behavior",[-20.]*3),("prefix",[1]*80)]:
            turns=copy.deepcopy(self.turns)
            setattr(turns[-1],field,value)
            with self.assertRaises(ValueError):
                update(self.student,self.opt,turns,0,80,1,.001)
            self.assertTrue(all(torch.equal(before[k],p) for k,p in snapshot(self.student).items()))

    def test_capture_actual_id(self):
        c=LogCapture()
        x=torch.tensor([[4,7]])
        values=torch.tensor([[1.,3.,6.]])
        c(x,values)
        c.flush(torch.tensor([[4,7,0]]))
        self.assertAlmostEqual(c.logps[0],values.log_softmax(-1)[0,0].item())

    def test_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=dict(output=tmp,tiny=True,batch=2,seed=17,chunk=2,context_limit=150,
                     learning_rate=.004,replay_tolerance=1e-5)
            train(cfg,2)
            with self.assertRaises(ValueError):
                train(dict(cfg,seed=16),4)
            saved=next(Path(tmp).glob("*.pt"))
            saved.write_bytes(saved.read_bytes()[:-8])
            with self.assertRaises(ValueError):
                train(cfg,4)


class Contracts(unittest.TestCase):
    def test_split_and_manifest(self):
        self.assertEqual([len(SPLIT[k]) for k in ("train","dev","test","healthy")],[51,17,17,2])
        self.assertEqual(len(set(sum(SPLIT.values(),[]))),87)
        self.assertEqual(set(files()),set(json.loads((META/"benchmark.sha256.json").read_bytes())))
        self.assertEqual(digest(META/"split.json"),ORIGIN["split_file"])
        for k in ("dev","test","healthy"):
            with self.assertRaises(ValueError):
                run_case({},SPLIT[k][0],None,None,training=True)

    def test_wire(self):
        xml="<tool_call><function=x><parameter=offset>2</parameter></function></tool_call>"
        msg=parse(xml,[])
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]),{"offset":2})
        with self.assertRaises(ValueError):
            parse(xml+xml,[])
        r=single_call_request({"parallel_tool_calls":False},{"model":"Qwen3.5-9B","tools":[{}]})
        self.assertEqual(r["stop"],["</tool_call>"])
        self.assertTrue(r["no_stop_trim"])
        with self.assertRaises(ValueError):
            verify_single_response({"model":"Qwen3.5-9B","choices":[{"message":{"tool_calls":[{},{}]}}]})

    def test_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=[Path(tmp)/x for x in ["a","b"]]
            a.mkdir();b.mkdir()
            for i,case in enumerate(SPLIT["dev"]):
                for rep in (1,2):
                    for o,p in enumerate([a,b]):
                        row=dict(case=case,step=o,repeat=rep,identity="fixture",submitted=True,
                                 weights="adapter" if o else "base",tools=2,requests=3,recall=None,
                                 component=True,kind=False,raw="example",correct=(i==o))
                        f=p/f"{case[:8]}-{rep}.json"
                        f.write_text(json.dumps(row))
            s,rows=compare(a,b,"dev")
            self.assertEqual((s["fixed"],s["lost"],len(rows)),(2,2,34))
            self.assertEqual(s["total_tools"],[68,68])
            self.assertEqual(s["disagreement"],[0,0])
            f.write_text(json.dumps(dict(row,weights="different-adapter")))
            with self.assertRaises(ValueError):
                compare(a,b,"dev")
            f.write_text(json.dumps(dict(row,identity="invalid")))
            with self.assertRaises(ValueError):
                compare(a,b,"dev")
