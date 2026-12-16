"""Run with python -m cs336_basics.train --help."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .optimization import AdamW, cross_entropy, get_lr_cosine_schedule, gradient_clipping
from .training import get_batch, load_checkpoint, load_tokens, save_checkpoint
from .transformer import TransformerLM


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a causal Transformer on pre-tokenized .npy or uint16 .bin files."
    )
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--val-data", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Latest checkpoint, updated atomically")
    parser.add_argument("--resume", action="store_true", help="Continue from --checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=336)
    parser.add_argument("--steps", type=int, required=True, help="Total number of updates, including resumed steps")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--eval-batch-size", type=int, help="Use the same validation windows across batch-size runs")
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 autocast while retaining FP32 weights")
    parser.add_argument("--save-every", type=int, default=500)

    model = parser.add_argument_group("Transformer")
    model.add_argument("--vocab-size", type=int, default=10000)
    model.add_argument("--context-length", type=int, default=256)
    model.add_argument("--d-model", type=int, default=512)
    model.add_argument("--num-layers", type=int, default=4)
    model.add_argument("--num-heads", type=int, default=16)
    model.add_argument("--d-ff", type=int, default=1344)
    model.add_argument("--rope-theta", type=float, default=10000.0)
    model.add_argument("--norm", choices=["pre", "post", "none"], default="pre")
    model.add_argument("--no-rope", dest="use_rope", action="store_false")
    model.add_argument("--ffn", choices=["swiglu", "silu"], default="swiglu")
    model.add_argument("--tie-embeddings", action="store_true")

    opt = parser.add_argument_group("AdamW and cosine schedule")
    opt.add_argument("--max-lr", type=float, default=1e-3)
    opt.add_argument("--min-lr", type=float, default=1e-4)
    opt.add_argument("--warmup-iters", type=int, default=0)
    opt.add_argument("--cosine-iters", type=int, help="Absolute decay end step, defaults to --steps on a new run")
    opt.add_argument("--beta1", type=float, default=0.9)
    opt.add_argument("--beta2", type=float, default=0.95)
    opt.add_argument("--eps", type=float, default=1e-8)
    opt.add_argument("--weight-decay", type=float, default=0.1)
    opt.add_argument("--clip-norm", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.ffn == "silu":
        args.d_ff = 4 * args.d_model
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size
    if args.eval_batch_size < 1:
        parser.error("Evaluation batch size must be positive")
    if min(args.steps, args.batch_size, args.log_every, args.eval_every, args.eval_batches, args.save_every) < 1:
        parser.error("Steps, batch counts and logging, evaluation and save intervals must be positive")
    if min(args.vocab_size, args.context_length, args.d_model, args.num_heads, args.num_layers, args.d_ff) < 1:
        parser.error("All model dimensions must be positive")
    if args.seed < 0 or args.warmup_iters < 0 or not 0 <= args.min_lr <= args.max_lr or args.clip_norm <= 0:
        parser.error("Check seed, warmup, learning rates and clipping threshold")
    return args


def sample(data: np.ndarray, args: argparse.Namespace, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    return get_batch(data, args.batch_size, args.context_length, args.device, rng=rng, vocab_size=args.vocab_size)


@torch.no_grad()
def evaluate(model: TransformerLM, data: np.ndarray, args: argparse.Namespace) -> float:
    # The same validation windows make loss estimates comparable across steps.
    rng = np.random.default_rng([args.seed, 1])
    model.eval()
    losses = []
    for _ in range(args.eval_batches):
        x, y = get_batch(
            data, args.eval_batch_size, args.context_length, args.device, rng=rng, vocab_size=args.vocab_size
        )
        with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=args.bf16):
            losses.append(cross_entropy(model(x), y))
    model.train()
    return torch.stack(losses).mean().item()


def train(args: argparse.Namespace) -> None:
    path = args.checkpoint
    log_path = path.with_name(path.name + ".jsonl")
    if not args.resume and (path.exists() or log_path.exists()):
        raise FileExistsError("Choose a new checkpoint path or use --resume to continue the existing run")
    train_data, val_data = load_tokens(args.train_data), load_tokens(args.val_data)
    if min(len(train_data), len(val_data)) <= args.context_length:
        raise ValueError("Both datasets need at least context_length + 1 tokens")

    torch.manual_seed(args.seed)
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=args.device,
        norm=args.norm,
        use_rope=args.use_rope,
        ffn=args.ffn,
        tie_embeddings=args.tie_embeddings,
    )
    optimizer = AdamW(
        model.parameters(), lr=args.max_lr, betas=(args.beta1, args.beta2), eps=args.eps, weight_decay=args.weight_decay
    )
    metadata = {}
    start = load_checkpoint(path, model, optimizer, metadata=metadata) if args.resume else 0
    if start >= args.steps:
        raise ValueError(f"Already completed {start} updates. Set --steps to a larger total")
    saved = metadata.get("config", {})
    if args.cosine_iters is None:
        args.cosine_iters = saved.get("cosine_iters", args.steps)
    if args.warmup_iters >= args.cosine_iters:
        raise ValueError("Warmup must end before cosine decay finishes")

    # Changing the device or reporting frequency does not change which data we sample.
    runtime = {"checkpoint", "resume", "steps", "device", "log_every", "save_every", "eval_every", "eval_batches"}
    runtime.add("eval_batch_size")
    config = {k: v for k, v in vars(args).items() if k not in runtime}
    if args.resume:
        # Earlier checkpoints predate the architecture switches.
        saved = {"norm": "pre", "use_rope": True, "ffn": "swiglu", "tie_embeddings": False, "bf16": False, **saved}
        changed = [k for k, v in config.items() if saved.get(k) != v]
        if changed:
            raise ValueError(f"Resume with the original settings for: {', '.join(changed)}")

    path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    elapsed = metadata.get("elapsed_s", 0.0)
    with log_path.open("a" if args.resume else "x", encoding="utf-8") as log:

        def record(**values):
            line = json.dumps(values, allow_nan=False, default=str)
            print(line, flush=True)
            print(line, file=log, flush=True)

        record(
            start_step=start,
            config=vars(args),
            parameters=sum(p.numel() for p in model.parameters()),
            hardware=torch.cuda.get_device_name(device) if is_cuda else str(device),
            torch_version=torch.__version__,
        )
        started = time.perf_counter()
        model.train()
        for it in range(start, args.steps):
            lr = get_lr_cosine_schedule(it, args.max_lr, args.min_lr, args.warmup_iters, args.cosine_iters)
            for group in optimizer.param_groups:
                group["lr"] = lr

            # Index the random stream by update so resuming never replays earlier batches.
            x, y = sample(train_data, args, np.random.default_rng([args.seed, 0, it]))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                loss = cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                record(step=it + 1, elapsed_s=elapsed + time.perf_counter() - started, status="nonfinite_train", lr=lr)
                raise FloatingPointError(f"Non-finite training loss at update {it + 1}")
            loss.backward()
            gradient_clipping(model.parameters(), args.clip_norm)
            optimizer.step()

            step = it + 1
            final = step == args.steps
            validate = final or step % args.eval_every == 0
            save = final or step % args.save_every == 0
            if step == 1 or step % args.log_every == 0 or validate or save:
                if is_cuda:
                    torch.cuda.synchronize(device)
                metrics = {"train_loss": loss.item(), "lr": lr}
                if validate:
                    val_loss = evaluate(model, val_data, args)
                    if not math.isfinite(val_loss):
                        record(
                            step=step,
                            elapsed_s=elapsed + time.perf_counter() - started,
                            status="nonfinite_val",
                            **metrics,
                        )
                        raise FloatingPointError(f"Non-finite validation loss at update {step}")
                    metrics.update(val_loss=val_loss, val_perplexity=math.exp(val_loss) if val_loss < 709 else None)
                if is_cuda:
                    metrics["peak_mib"] = torch.cuda.max_memory_allocated(device) / (1 << 20)
                seconds = elapsed + time.perf_counter() - started
                record(step=step, tokens=step * args.batch_size * args.context_length, elapsed_s=seconds, **metrics)
                if save:
                    save_checkpoint(model, optimizer, step, path, metadata={"config": config, "elapsed_s": seconds})


if __name__ == "__main__":
    train(parse_args())
