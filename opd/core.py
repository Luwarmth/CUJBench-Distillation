"""Sampled reverse KL. Only score the actual response, never prior turns."""
from dataclasses import dataclass
import math
import torch
from torch.utils.checkpoint import checkpoint


@dataclass
class Turn:
    prefix: list[int]
    response: list[int]
    behavior: list[float]
    version: int
    case: str
    teacher: list[float] | None = None
    # Ordered (category, number of response tokens). Logging only, never a loss mask.
    segments: list[tuple[str, int]] | None = None

    def check(self, version, limit):
        if self.version != version:
            raise ValueError("Stale rollout")
        if not self.prefix or not self.response or len(self.prefix) + len(self.response) > limit:
            raise ValueError("Empty or over-budget turn; no truncation")
        if any(type(i) is not int or i < 0 for i in self.prefix + self.response):
            raise ValueError("Invalid token ID")
        for v in [self.behavior] + ([] if self.teacher is None else [self.teacher]):
            if len(v) != len(self.response) or not all(math.isfinite(x) and x <= 0 for x in v):
                raise ValueError("Bad or missing sampled-token log probability")


def selected_logp(hidden, targets, head, chunk):
    """Project at most chunk response positions at once, including in backward."""
    if chunk < 1 or hidden.ndim != 2 or targets.shape != (len(hidden),):
        raise ValueError("Invalid projection shape or chunk")
    def project(h, ids):
        logits = head(h).float()
        return -torch.nn.functional.cross_entropy(logits, ids.to(logits.device), reduction="none")
    parts = []
    for h, ids in zip(hidden.split(chunk), targets.split(chunk)):
        if torch.is_grad_enabled():
            # Retain only inputs, not every chunk's [positions, vocabulary] matrix.
            parts.append(checkpoint(project, h, ids, use_reentrant=False))
        else:
            parts.append(project(h, ids))
    return torch.cat(parts)


def score(model, turn, chunk):
    # The state at position len(prefix)-1 predicts response[0].
    raw = model.get_base_model() if hasattr(model, "get_base_model") else model
    dev = raw.get_input_embeddings().weight.device
    ids = torch.tensor([turn.prefix + turn.response], dtype=torch.long, device=dev)
    states = raw.model(input_ids=ids[:, :-1], use_cache=False, return_dict=True).last_hidden_state
    h = states[0, len(turn.prefix)-1:]
    return selected_logp(h, ids[0, len(turn.prefix):], raw.get_output_embeddings(), chunk)


@torch.no_grad()
def annotate(teacher, turns, version, limit, chunk):
    teacher.eval()
    teacher.requires_grad_(False)
    for t in turns:
        t.check(version, limit)
        if t.teacher is not None:
            raise ValueError("Cannot overwrite existing teacher scores")
        t.teacher = score(teacher, t, chunk).cpu().tolist()
        t.check(version, limit)


def update(student, optimizer, turns, version, limit, chunk, tolerance, clip=1.0):
    """One fresh minibatch, exactly one optimizer step. No reward labels or replay."""
    if not turns or not (0 <= tolerance < float("inf")):
        raise ValueError("Missing rollout or invalid tolerance")
    for t in turns:
        t.check(version, limit)
        if t.teacher is None:
            raise ValueError("Unscored action")
    count = sum(len(t.response) for t in turns)
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    student.train()
    surrogate = delta = drift = 0.0
    for t in turns:
        lp = score(student, t, chunk)
        old = lp.new_tensor(t.behavior)
        advantage = (lp.new_tensor(t.teacher) - old).detach()
        error = (lp.detach()-old).abs().max().item()
        if not math.isfinite(error) or error > tolerance:
            raise ValueError(f"Rollout replay drift {error:.5g} exceeds {tolerance}. No update")
        drift = max(drift, error)
        # Negative sampled reverse-KL as a fixed, per-token advantage. The
        # gradient of exp(log p_current - log p_behavior) carries the update.
        loss = -(torch.exp(lp - old) * advantage).sum() / count
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite policy objective")
        loss.backward()
        surrogate += loss.item()
        delta += advantage.abs().sum().item()
        del lp, loss
    norm = torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True).item()
    if norm == 0:
        raise ValueError("No learning signal")
    optimizer.step()
    if not all(torch.isfinite(p.detach()).all().item() for p in params):
        raise FloatingPointError("Invalid adapter, will not publish")
    return dict(step=version+1, turns=len(turns), target_tokens=count,
                grad_norm=norm, max_replay_error=drift, mean_abs_gap=delta/count,
                sampled_objective=surrogate)
