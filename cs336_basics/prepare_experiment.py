"""Prepare Chapter 7 data from TinyStories text or the course OWT gzip files.

Only complete documents are retained. Reuse one training-only BPE for each
dataset's short sweeps, long runs and held-out validation windows.
"""

import argparse
import gzip
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from .bpe import train_bpe
from .tokenizer import Tokenizer

EOT = "<|endoftext|>"
MIB = 1024**2


def documents(path: Path, size_mib: int | None):
    marker = EOT.encode()
    with gzip.open(path) if ".gz" in path.suffixes else path.open("rb") as stream:
        pending = b""
        blocks = 0
        while size_mib is None or blocks < size_mib:
            block = stream.read(MIB)
            if size_mib is not None and len(block) < MIB:
                raise ValueError(f"Need {size_mib} MiB of uncompressed text from {path}")
            if not block:
                if pending:
                    yield pending.decode("utf-8").replace("\r\n", "\n")
                break
            blocks += 1
            pending += block
            pos = pending.rfind(marker)
            if pos >= 0:
                end = pos + len(marker)
                yield pending[:end].decode("utf-8").replace("\r\n", "\n")
                pending = pending[end:]


def encode(item):
    root, text = item
    tokenizer = Tokenizer.from_files(root / "vocab.json", root / "merges.json", [EOT])
    ids = np.fromiter(tokenizer.encode_iterable([text]), dtype="<u2")
    if tokenizer.decode(ids.tolist()) != text:
        raise ValueError("Token round trip failed")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ts", "owt"])
    parser.add_argument("--train-text", type=Path)
    parser.add_argument(
        "--validation-only", action="store_true", help="Encode the entire validation file using an existing vocabulary"
    )
    parser.add_argument("--val-text", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    root = args.data_dir / args.dataset
    if args.validation_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool, (root / "valid_all.bin").open("xb") as out:
            for texts in batched(documents(args.val_text, None), args.workers):
                for ids in pool.map(encode, [(root, t) for t in texts]):
                    ids.tofile(out)
            print("valid_all", out.tell() // 2, flush=True)
        return
    if not args.train_text:
        parser.error("Training requires --train-text")
    root.mkdir(exist_ok=False, parents=True)
    corpus = root / "vocab_train.txt"
    with corpus.open("w", encoding="utf8", newline="\n") as out:
        out.writelines(documents(args.train_text, 32))
    vocab, merges = train_bpe(corpus, 10000, [EOT])
    if len(vocab) != 10000:
        raise ValueError("The sample did not yield 10000 tokens")
    Tokenizer(vocab, merges, [EOT]).save(root / "vocab.json", root / "merges.json")
    # MiB of uncompressed text actually consumed in the reported runs.
    short, large = (256, 1324) if args.dataset == "ts" else (128, 1237)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split, path, limit in [("val", args.val_text, 4), ("large", args.train_text, large)]:
            count = 0
            with (root / (split + ".bin")).open("xb") as out:
                for texts in batched(documents(path, limit), args.workers):
                    for ids in pool.map(encode, [(root, t) for t in texts]):
                        ids.tofile(out)
                        count += len(ids)
            print(split, count, flush=True)
        # Re-read just the pilot prefix to preserve its exact document boundary.
        with (root / "train.bin").open("xb") as out:
            for texts in batched(documents(args.train_text, short), args.workers):
                for ids in pool.map(encode, [(root, t) for t in texts]):
                    ids.tofile(out)


if __name__ == "__main__":
    main()
