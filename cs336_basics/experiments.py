"""Reproducible GPU experiments. Run from a directory containing data/{ts,owt}."""

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch

from .decoding import load_model
from .optimization import cross_entropy
from .train import parse_args, train
from .training import load_tokens


def run(name, *, lr, steps, batch=64, dataset="ts", flags=(), large=False, warmup=None):
    folder = Path("data") / dataset
    tokens = folder / ("large.bin" if large else "train.bin")
    if large and tokens.stat().st_size < 2 * 327_680_000:
        raise ValueError(f"Need a completed large corpus: {tokens}")
    path = Path("runs") / (name + ".pt")
    log = Path(str(path) + ".jsonl")
    if log.exists():
        last = json.loads(log.read_text().splitlines()[-1])
        if last.get("step") == steps and path.exists() and "val_loss" in last:
            raise FileExistsError(f"Completed run already exists: {name}")
        if not path.exists():
            raise FileExistsError(f"Inspect partial run before retry: {name}")
    if warmup is None:
        warmup = min(250, steps // 20)
    interval = max(1, min(250, steps // 10))
    options = [
        "--train-data",
        str(tokens),
        "--val-data",
        str(folder / "val.bin"),
        "--checkpoint",
        str(path),
        "--device",
        "cuda",
        "--seed",
        "336",
        "--bf16",
        "--steps",
        str(steps),
        "--cosine-iters",
        str(steps),
        "--warmup-iters",
        str(warmup),
        "--max-lr",
        str(lr),
        "--min-lr",
        str(lr / 10),
        "--batch-size",
        str(batch),
        "--eval-batch-size",
        "16",
        "--eval-batches",
        "8",
        "--eval-every",
        str(interval),
        "--save-every",
        str(min(steps, 2500)),
        "--log-every",
        str(min(interval, 50)),
        *flags,
    ]
    if path.exists():
        options.append("--resume")
    gc.collect()
    torch.cuda.empty_cache()
    start = time.monotonic()
    status = "complete"
    try:
        train(parse_args(options))
    except FloatingPointError as exc:
        status = "diverged"
        print(name, exc, flush=True)
    except torch.cuda.OutOfMemoryError as exc:
        status = "oom"
        print(name, exc, flush=True)
    summary = dict(
        name=name,
        status=status,
        wall_seconds=time.monotonic() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        options=options,
    )
    with Path("runs/summary.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(summary), file=f)
    print("FINISHED", json.dumps(summary), flush=True)
    return status


def batch_limit():
    # Test real forward + backward + optimizer updates, not only buffer allocations.
    low, high = 0, 128
    while run(f"probe_{high}", lr=0.001, batch=high, steps=3) == "complete":
        low, high = high, high * 2
    while high - low > 1:
        mid = (low + high) // 2
        if run(f"probe_{mid}", lr=0.001, batch=mid, steps=3) == "complete":
            low = mid
        else:
            high = mid
    return low


def batch_trials(limit, lr):
    for b in sorted({1, 8, 32, 64, 128, limit}):
        if 0 < b <= limit:
            status = run(f"batch_{b}", batch=b, lr=lr, steps=max(1, round(8192 / b)))
            if status == "oom":
                # A short probe can miss peak memory after validation.
                retry_batch(b - 1, lr)
                return


def retry_batch(start, lr):
    for b in range(start, 0, -1):
        if Path(f"runs/batch_{b}.pt.jsonl").exists():
            break
        status = run(f"batch_{b}", batch=b, lr=lr, steps=max(1, round(8192 / b)))
        if status != "oom":
            return


@torch.inference_mode()
def score(checkpoint: Path, validation: Path, device: str = "cuda", batch: int = 32):
    """Count each next-token target once, including a possible short tail."""
    model = load_model(checkpoint, device)
    ids = load_tokens(validation)
    if len(ids) < 2 or batch < 1:
        raise ValueError("Validation needs at least two tokens and a positive batch size")
    context = model.context_length
    total = torch.zeros((), device=device, dtype=torch.float64)
    start = 0
    while start < len(ids) - 1:
        left = len(ids) - 1 - start
        size = min(batch, left // context) * context or left
        width = min(context, size)
        seq = torch.tensor(ids[start : start + size + 1], device=device, dtype=torch.long)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(seq[:-1].reshape(-1, width))
            loss = cross_entropy(logits, seq[1:].reshape(-1, width))
        total += loss.double() * size
        start += size
    mean = total.item() / start
    return dict(model=checkpoint.stem, targets=start, context=context, loss=mean, perplexity=math.exp(mean))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["sweep", "batch", "ablate", "ts", "owt", "tied", "score"])
    parser.add_argument("--lr", type=float, help="Best peak LR from the short sweep")
    parser.add_argument("--steps", type=int, help="Override the number of updates per run")
    parser.add_argument("--batch-limit", type=int, help="Reuse a previously measured maximum")
    args = parser.parse_args()
    if args.phase == "score":
        for name, dataset in [("ts", "ts"), ("owt", "owt"), ("tied", "owt")]:
            result = score(Path(f"runs/{name}.pt"), Path(f"data/{dataset}/valid_all.bin"))
            print(json.dumps(result), flush=True)
        return
    if args.phase != "sweep" and not args.lr:
        parser.error("Specify --lr after the sweep")
    if args.phase == "sweep":
        for rate in (0.001, 0.003, 0.006, 0.012, 0.03, 0.1, 0.5, 1, 10, 30):
            run(f"lr_{rate:g}", lr=rate, steps=args.steps or 500, flags=("--log-every", "5") if rate >= 1 else ())
    elif args.phase == "batch":
        limit = args.batch_limit or batch_limit()
        print("BATCH_LIMIT", limit, flush=True)
        batch_trials(limit, args.lr)
    elif args.phase == "ablate":
        trials = [
            ("pre", 1, ()),
            ("none", 1, ("--norm", "none")),
            ("none_low", 0.1, ("--norm", "none")),
            ("none_lower", 0.01, ("--norm", "none")),
            ("post", 1, ("--norm", "post")),
            ("nope", 1, ("--no-rope",)),
            ("silu", 1, ("--ffn", "silu")),
        ]
        for name, factor, flags in trials:
            run(
                f"abl_{name}",
                lr=args.lr * factor,
                steps=args.steps or 2500,
                flags=flags,
                large=True,
            )
    else:
        run(
            args.phase,
            lr=args.lr,
            steps=args.steps or 20000,
            dataset="ts" if args.phase == "ts" else "owt",
            flags=("--tie-embeddings",) if args.phase == "tied" else (),
            large=True,
        )


if __name__ == "__main__":
    main()
