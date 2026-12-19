"""Model factories. No remote endpoints, downloads or device allocation at import."""
import torch
from torch import nn
from types import SimpleNamespace
from .hardware import device_map


class Tiny(nn.Module):
    """Offline causal test model; the only trainable weights are a low-rank residual."""
    def __init__(self, seed, width=24, vocab=41, rank=4):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.emb = nn.Embedding(vocab, width)
            self.decoder = nn.GRU(width, width, batch_first=True)
            self.head = nn.Linear(width, vocab, bias=False)
            self.requires_grad_(False)
            self.down = nn.Linear(width, rank, bias=False)
            self.up = nn.Linear(rank, width, bias=False)
            nn.init.zeros_(self.up.weight)

    def model(self, input_ids, **_):
        h = self.decoder(self.emb(input_ids))[0]
        return SimpleNamespace(last_hidden_state=h + self.up(self.down(h)))

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.head


def adapt(model, rank):
    from peft import LoraConfig, get_peft_model
    model.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=2*rank, lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        bias="none"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def read_checkpoint(path, mapping, attention):
    from transformers import Qwen3_5ForConditionalGeneration
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16,
        device_map=mapping, attn_implementation=attention, output_loading_info=True)
    # The snapshot contains an optional multi-token prediction (MTP) head.
    # Only next-token prediction is used. Any other mismatch is an error.
    unexpected = [k for k in info.get("unexpected_keys", []) if not k.startswith("mtp.")]
    if unexpected or any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Unexpected checkpoint structure: {info}")
    return model


def load(cfg, teacher=False):
    if cfg.get("tiny"):
        return Tiny(cfg["seed"] + int(teacher))
    name = "teacher" if teacher else "student"
    mapping = device_map(cfg, name)
    model = read_checkpoint(cfg[name], mapping, cfg["attention"])
    devices = {p.device for p in model.parameters()}
    if devices != {torch.device("cuda", i) for i in mapping.values()}:
        raise RuntimeError(f"Unexpected device/offload: {devices}; check device map and capacity")
    model.requires_grad_(False)
    if teacher:
        return model.eval()
    student = adapt(model, cfg["rank"])
    if not trainable(student) or any(p.device not in devices for p in trainable(student).values()):
        raise RuntimeError("Wrong LoRA placement")
    return student


def trainable(model):
    return {k: p for k,p in model.named_parameters() if p.requires_grad}


def snapshot(model):
    return {k: p.detach().cpu().clone() for k,p in trainable(model).items()}


@torch.no_grad()
def restore(model, state):
    params = trainable(model)
    if not params or set(params) != set(state):
        raise ValueError("Adapter parameter set changed")
    for key, p in params.items():
        src = state[key]
        if src.shape != p.shape or src.dtype != p.dtype or not torch.isfinite(src).all():
            raise ValueError("Invalid adapter checkpoint")
        p.copy_(src)
