"""Chapter 2. Parallelize only at document boundaries and preserve byte order."""

import argparse
import gzip
import hashlib
import json
import random
import statistics
import struct
import subprocess
import threading
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import psutil

from .bpe import BYTE_TOKENS, _PATTERN, _learn_merges
from .tokenizer import Tokenizer

EOT = "<|endoftext|>"
MARK = EOT.encode()
MIB = 1 << 20


def blocks(source, size=2 * MIB):
    with gzip.open(source) if source.suffix == ".gz" else source.open("rb") as f:
        tail = b""
        while chunk := f.read(size):
            text = tail + chunk
            last = text.rfind(MARK)
            if last < 0:
                tail = text
                continue
            pos = last + len(MARK)
            yield text[:pos]
            tail = text[pos:]
        if tail:
            yield tail


def count_block(raw):
    counts = Counter()
    for doc in raw.decode("utf8").split(EOT):
        counts.update(_PATTERN.findall(doc))
    return counts


def ordered(source, func, n, **kwargs):
    pending = deque()
    with ProcessPoolExecutor(max_workers=n, **kwargs) as pool:
        for chunk in blocks(source):
            pending.append((len(chunk), pool.submit(func, chunk)))
            if len(pending) >= n + 1:
                length, f = pending.popleft()
                yield length, f.result()
        while pending:
            length, f = pending.popleft()
            yield length, f.result()


class Memory:
    def __init__(self):
        self.stop = threading.Event()
        self.peak = 0
        self.parent = psutil.Process()
        self.worker = threading.Thread(target=self.measure, daemon=True)

    def measure(self):
        while not self.stop.is_set():
            total = 0
            for p in [self.parent, *self.parent.children(recursive=True)]:
                try:
                    total += p.memory_info().rss
                except psutil.Error:
                    pass
            self.peak = max(total, self.peak)
            self.stop.wait(0.1)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()


def record(path, info):
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(info, ensure_ascii=True)[:900], flush=True)


def train(source, dest, n, native=None):
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "vocab.json").exists():
        raise FileExistsError(dest)
    cap = 32000 if native else 10000
    counts = Counter()
    seen = 0
    with Memory() as mem:
        start = time.perf_counter()
        if native:
            engine = subprocess.Popen(
                [str(native.resolve()), str(dest / "pairs.bin"), str(cap), "256"], stdin=subprocess.PIPE
            )
        try:
            for i, (length, batch) in enumerate(ordered(source, packed_counts if native else count_block, n)):
                seen += length
                if native:
                    engine.stdin.write(batch)
                else:
                    counts.update(batch)
                if i % 64 == 0:
                    print("count", seen, round(time.perf_counter() - start, 2), round(mem.peak / MIB), flush=True)
        except BaseException:
            if native:
                engine.terminate()
                engine.wait()
            raise
        vocab = dict(enumerate([*BYTE_TOKENS, MARK]))
        if native:
            engine.stdin.close()
        mid = time.perf_counter()
        if native:
            if engine.wait():
                raise RuntimeError("Native merge failed")
            merges = read_pairs(dest / "pairs.bin", vocab)
        else:
            vocab, merges = _learn_merges(counts, vocab, cap)
        merged = time.perf_counter()
        assert len(vocab) == cap and len(merges) == cap - 257 and len(set(vocab.values())) == cap
        tok = Tokenizer(vocab, merges, [EOT])
        tok.save(dest / "vocab.json", dest / "merges.json")
        elapsed = time.perf_counter() - start
    loaded = load(dest)
    assert loaded.vocab == vocab and loaded.merges == merges
    length = max(map(len, vocab.values()))
    longest = [(i, repr(v), v.hex()) for i, v in vocab.items() if len(v) == length]
    info = dict(
        corpus=source.name,
        bytes=seen,
        workers=n,
        pretoken_seconds=mid - start,
        merge_seconds=merged - mid,
        save_seconds=elapsed - (merged - start),
        seconds=elapsed,
        peak_rss_bytes=mem.peak,
        vocab=len(vocab),
        merges=len(merges),
        longest_bytes=length,
        longest=longest,
        avg_bytes=sum(map(len, vocab.values())) / len(vocab),
    )
    record(dest / "train.json", info)


def load(dest):
    return Tokenizer.from_files(dest / "vocab.json", dest / "merges.json", [EOT])


def init_encoder(folder):
    from functools import lru_cache

    global enc
    enc = load(folder)
    enc._cached_word = lru_cache(maxsize=65536)(enc._encode_word)


def encode_block(raw):
    ids = np.fromiter(enc.encode_iterable([raw.decode("utf8")]), dtype="<u2")
    if enc.decode(ids.tolist()).encode("utf8") != raw:
        raise RuntimeError("round trip failed")
    return ids, raw.count(MARK)


def encode(source, dest, n, split):
    assert split in ("train", "valid")
    start = time.perf_counter()
    seen = ntokens = markers = 0
    lo, hi = 65536, 0
    digest = hashlib.sha256()
    path = dest / (split + ".bin")
    scratch = path.with_suffix(".partial")
    if path.exists():
        raise FileExistsError(path)
    with scratch.open("wb") as out:
        for i, (length, (ids, ends)) in enumerate(
            ordered(source, encode_block, n, initializer=init_encoder, initargs=(dest,))
        ):
            assert int(np.count_nonzero(ids == 256)) == ends
            lo = min(lo, int(ids.min()))
            hi = max(hi, int(ids.max()))
            ids.tofile(out)
            digest.update(ids.tobytes())
            markers += ends
            seen += length
            ntokens += len(ids)
            if i % 64 == 0:
                print("encode", seen, ntokens, round(time.perf_counter() - start, 2), flush=True)
    elapsed = time.perf_counter() - start
    with scratch.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").digest() == digest.digest()
    assert scratch.stat().st_size == ntokens * 2 and hi < len(load(dest).vocab)
    scratch.rename(path)
    record(
        dest / (split + "_encoding.json"),
        dict(
            corpus=source.name,
            bytes=seen,
            tokens=ntokens,
            markers=markers,
            min_id=lo,
            max_id=hi,
            bytes_per_token=seen / ntokens,
            workers=n,
            seconds=elapsed,
            bytes_per_second=seen / elapsed,
            sha256=digest.hexdigest(),
            round_trip=True,
        ),
    )


def packed_counts(block):
    batch = count_block(block)
    raw = bytearray()
    for word, freq in batch.items():
        b = word.encode("utf8")
        raw.extend(struct.pack("<II", len(b), freq))
        raw.extend(b)
    return raw


def read_pairs(path, vocab):
    merges = []
    for a, b in struct.iter_unpack("<HH", path.read_bytes()):
        assert a != 256 and b != 256
        merges.append((vocab[a], vocab[b]))
        vocab[len(vocab)] = vocab[a] + vocab[b]
    return merges


def sample_docs(source, seed):
    """Reservoir sample without replacement, excluding delimiter bytes."""
    rng = random.Random(seed)
    sample = []
    number = 0
    for raw in blocks(source):
        for doc in raw.split(MARK):
            if not doc.strip():
                continue
            number += 1
            j = rng.randrange(number) if number > 10 else number - 1
            if j < 10:
                if number <= 10:
                    sample.append((number, doc))
                else:
                    sample[j] = (number, doc)
    if len(sample) != 10:
        raise ValueError("Need at least ten documents")
    return number, sorted(sample)


def compare(ts, owt, ts_valid, owt_valid, out):
    result = {"seed": 336, "samples": {}, "benchmark": {}}
    for name, source, folder in [("ts", ts_valid, ts), ("owt", owt_valid, owt)]:
        count, sample = sample_docs(source, 336)
        docs = [dict(index=i, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()) for i, raw in sample]
        data = dict(population=count, docs=docs, bytes=sum(len(b) for _, b in sample))
        web = load(owt)
        # The first 9,743 merges give an OWT vocabulary of the same size as TinyStories.
        web_small = Tokenizer({k: v for k, v in web.vocab.items() if k < 10000}, web.merges[:9743], [EOT])
        for label, tok in [("ts", load(ts)), ("owt", web), ("owt10k", web_small)]:
            for (_, raw), row in zip(sample, docs):
                ids = tok.encode(raw.decode("utf8"))
                assert tok.decode(ids).encode("utf8") == raw
                row[label] = len(ids)
            n = sum(d[label] for d in docs)
            data[label] = dict(tokens=n, bytes_per_token=data["bytes"] / n)
        result["samples"][name] = data
        # Use the first four document-aligned blocks, with no disk or decode
        # time in the measurement and an empty token cache on every repeat.
        from itertools import islice

        text = b"".join(islice(blocks(source), 4))
        decoded = text.decode("utf8")
        times = []
        for _ in range(3):
            tok = load(folder)
            start = time.perf_counter()
            ids = tok.encode(decoded)
            times.append(time.perf_counter() - start)
            assert tok.decode(ids) == decoded
            del ids
        speed = len(text) / statistics.median(times)
        result["benchmark"][name] = dict(
            bytes=len(text), seconds=times, bytes_per_second=speed, pile_hours=825 * 10**9 / speed / 3600
        )
    result["shared_tokens"] = len(set(load(ts).vocab.values()) & set(load(owt).vocab.values()))
    record(out, result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--native", type=Path)
    p.add_argument("--encode", choices=["train", "valid"])
    p.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("TS_VALID", "OWT_VALID"),
        help="Pass the two vocabulary directories as source and dest",
    )
    a = p.parse_args()
    if a.compare:
        compare(a.source, a.dest, *a.compare, a.dest / "comparison.json")
    elif a.encode:
        encode(a.source, a.dest, a.workers, a.encode)
    else:
        train(a.source, a.dest, a.workers, a.native)


if __name__ == "__main__":
    main()
