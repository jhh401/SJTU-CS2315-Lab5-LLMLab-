"""Check CS336 §3 parameter and dense matmul counts against the local TransformerLM."""

from collections import Counter
import csv
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from cs336_basics.transformer import TransformerLM


class Products(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.shapes = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            a, b = args[:2]
            assert a.shape[-1] == b.shape[-2]
            self.shapes[tuple(a.shape), tuple(b.shape)] += 1
        return func(*args, **(kwargs or {}))


def account(name, layers, width, heads, length):
    V, L, d, H, T = 50257, layers, width, heads, length
    f = round((8 * d) / (3 * 64)) * 64
    assert d // H == 64
    params = dict(
        embedding=V * d, projections=4 * L * d * d, swiglu=3 * L * d * f, norms=(2 * L + 1) * d, lm_head=V * d
    )
    flops = dict(
        qkv=6 * L * T * d * d,
        scores=2 * L * T * T * d,
        mix=2 * L * T * T * d,
        output=2 * L * T * d * d,
        gate_up=4 * L * T * d * f,
        down=2 * L * T * f * d,
        logits=2 * T * d * V,
    )
    model = TransformerLM(V, T, d, L, H, f, device="meta", dtype=torch.float32)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n == sum(params.values())
    assert model.lm_head.weight is not model.token_embeddings.weight
    with torch.no_grad(), Products() as trace:
        y = model(torch.zeros((1, T), dtype=torch.long, device="meta"))
    assert tuple(y.shape) == (1, T, V)
    assert sum(trace.shapes.values()) == 9 * L + 1
    total = sum(2 * count * torch.Size(a).numel() * b[-1] for (a, b), count in trace.shapes.items())
    assert total == sum(flops.values()), (trace.shapes, flops)
    assert total == 2 * T * (n - V * d - (2 * L + 1) * d) + 4 * L * T * T * d
    # Count axes that are distinct in the full shape trace.
    assert trace.shapes[((H, T, 64), (H, 64, T))] == L
    assert trace.shapes[((H, T, T), (H, T, 64))] == L
    assert trace.shapes[((T, d), (d, V))] == 1
    print(
        name,
        T,
        "P",
        n,
        "bytes",
        4 * n,
        "GiB",
        round(4 * n / 2**30, 6),
        "F",
        total,
        "fractions",
        [
            round(100 * x / total, 4)
            for x in [
                flops["qkv"] + flops["output"],
                flops["scores"] * 2,
                flops["gate_up"] + flops["down"],
                flops["logits"],
            ]
        ],
    )
    if name == "XL" and T == 1024:
        print(params, flops, trace.shapes)
    return dict(
        model=name,
        context=T,
        layers=L,
        d_model=d,
        heads=H,
        d_ff=f,
        vocab=V,
        parameters=n,
        weight_bytes=4 * n,
        **{k + "_params": v for k, v in params.items()},
        **{k + "_flops": v for k, v in flops.items()},
        total_flops=sum(flops.values()),
        traced_flops=total,
        matmul_calls=sum(trace.shapes.values()),
    )


if __name__ == "__main__":
    rows = [
        account(*x)
        for x in [
            ("Small", 12, 768, 12, 1024),
            ("Medium", 24, 1024, 16, 1024),
            ("Large", 36, 1280, 20, 1024),
            ("XL", 48, 1600, 25, 1024),
            ("XL", 48, 1600, 25, 16384),
        ]
    ]
    print("growth", rows[-1]["total_flops"] / rows[-2]["total_flops"])
    Path("runs").mkdir(exist_ok=True)
    with Path("runs/ch3-accounting.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
