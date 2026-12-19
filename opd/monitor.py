"""Read-only diagnostics on sampled tokens and CPU LoRA snapshots."""
import math
import torch

SECTIONS = ("text", "tool", "submit", "stop")
# Display thresholds in natural log units. No token filtering or training decision uses them.
GAP = 0.1


def signals(turns):
    by = {name: [] for name in SECTIONS}
    for turn in turns:
        if turn.teacher is None or len(turn.behavior) != len(turn.teacher):
            raise ValueError("Missing teacher or behavior values")
        start = 0
        for name, length in turn.segments or [("text", len(turn.response))]:
            end = start + length
            if name not in by or length <= 0 or end > len(turn.response):
                raise ValueError("Invalid response segment")
            by[name].extend(turn.teacher[i] - turn.behavior[i] for i in range(start, end))
            start = end
        if start != len(turn.response) or start != len(turn.behavior):
            raise ValueError("Gaps must cover each sampled response token exactly once")

    def describe(values):
        n = len(values)
        positive = sum(v >= GAP for v in values)
        negative = sum(v <= -GAP for v in values)
        return dict(tokens=n, positive=positive, negative=negative,
                    active_fraction=(positive + negative)/n if n else None,
                    mean_abs_gap=math.fsum(map(abs, values))/n if n else None)

    gaps = [v for values in by.values() for v in values]
    if not gaps or not all(map(math.isfinite, gaps)):
        raise ValueError("Invalid sampled log probabilities")
    overall = describe(gaps)
    return dict(gap_threshold=GAP, active_fraction=overall["active_fraction"],
                active_positive=overall["positive"], active_negative=overall["negative"],
                fraction_ge_0_01=sum(abs(v) >= .01 for v in gaps)/len(gaps),
                fraction_ge_1=sum(abs(v) >= 1 for v in gaps)/len(gaps),
                sections={name: describe(values) for name, values in by.items()})


@torch.no_grad()
def movement(before, after):
    """Distance in trainable factor space, not a norm of the merged 9B model."""
    if before.keys() != after.keys() or not before:
        raise ValueError("Adapter roster changed")
    squared, ref, count = 0., 0., 0
    for key, value in before.items():
        if value.shape != after[key].shape:
            raise ValueError("Adapter shape changed")
        x = value.double()
        squared += (after[key].double() - x).square().sum().item()
        ref += x.square().sum().item()
        count += x.numel()
    return dict(update_l2=math.sqrt(squared), update_rms=math.sqrt(squared/count),
                update_relative=math.sqrt(squared/ref) if ref else None)
