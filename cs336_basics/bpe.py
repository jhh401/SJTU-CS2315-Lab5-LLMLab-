"""Byte-level BPE training and the shared GPT-2 pre-tokenization rules."""

import heapq
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import pairwise

import regex

Pair = tuple[bytes, bytes]
BYTE_TOKENS = tuple(bytes([i]) for i in range(256))
_PATTERN = regex.compile(r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")


def split_text(chunks: Iterable[str], special_tokens: Iterable[str]) -> Iterator[tuple[str, bool]]:
    """Yield (piece, is_special), independent of where the input was chunked."""
    markers = sorted(set(special_tokens), key=len, reverse=True)
    if "" in markers:
        raise ValueError("A special token cannot be empty")
    pattern = regex.compile("|".join(map(regex.escape, markers))) if markers else None
    lookahead = len(markers[0]) - 1 if markers else 0
    pending = ""

    def split_block(text: str, final: bool) -> Iterator[tuple[str, bool]]:
        nonlocal pending
        # A marker starting in the last few characters may be incomplete, or
        # may be the prefix of a longer marker. Don't resolve it prematurely.
        stop = len(text) if final else max(0, len(text) - lookahead)
        start = 0
        if pattern is not None:
            for marker in pattern.finditer(text):
                if marker.start() >= stop:
                    break
                for word in _PATTERN.finditer(text, start, marker.start()):
                    yield word.group(), False
                yield marker.group(), True
                start = marker.end()
        # Keep the unfinished word and any short contraction prefix, e.g. 'v.
        # A special token, in contrast, always ends the preceding word.
        if start < stop:
            for word in _PATTERN.finditer(text, start, stop):
                if not final and word.end() > stop - 2:
                    break
                yield word.group(), False
                start = word.end()
        pending = text[start:]

    for chunk in chunks:
        if chunk:
            yield from split_block(pending + chunk, False)
    if pending:
        yield from split_block(pending, True)


def merge_pair(tokens: list[bytes], pair: Pair) -> list[bytes]:
    """Replace non-overlapping occurrences from left to right."""
    left, right = pair
    joined = left + right
    result = []
    i = 0
    while i < len(tokens):
        if tokens[i] == left and i + 1 < len(tokens) and tokens[i + 1] == right:
            result.append(joined)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


@dataclass(slots=True)
class _Candidate:
    frequency: int
    pair: Pair

    def __lt__(self, other: "_Candidate") -> bool:
        # heapq pops the smallest element. Prefer larger counts, then larger bytes.
        if self.frequency != other.frequency:
            return self.frequency > other.frequency
        return self.pair > other.pair


def train_bpe(
    input_path: str | os.PathLike, vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[Pair]]:
    """Learn an ordered merge list from a UTF-8 text file (universal newlines)."""
    specials = list(dict.fromkeys(special_tokens))
    if "" in specials:
        raise ValueError("A special token cannot be empty")
    alphabet = list(dict.fromkeys([*BYTE_TOKENS, *(s.encode("utf-8") for s in specials)]))
    if vocab_size < len(alphabet):
        raise ValueError(f"vocab_size must be at least {len(alphabet)}")
    vocab = dict(enumerate(alphabet))
    merges: list[Pair] = []
    if len(vocab) == vocab_size:
        return vocab, merges

    with open(input_path, encoding="utf-8") as corpus:
        blocks = iter(lambda: corpus.read(1 << 20), "")
        counts = Counter(word for word, special in split_text(blocks, specials) if not special)

    return _learn_merges(counts, vocab, vocab_size)


def _learn_merges(
    counts: Counter[str], vocab: dict[int, bytes], vocab_size: int
) -> tuple[dict[int, bytes], list[Pair]]:
    merges: list[Pair] = []
    # Each distinct word is stored once. The inverted index contains word IDs,
    # while the frequency table also counts repeated pairs within each word.
    words = [[BYTE_TOKENS[b] for b in word.encode("utf-8")] for word in counts]
    weights = list(counts.values())
    del counts
    frequencies: Counter[Pair] = Counter()
    positions: dict[Pair, set[int]] = defaultdict(set)
    for idx, tokens in enumerate(words):
        for pair in pairwise(tokens):
            frequencies[pair] += weights[idx]
            positions[pair].add(idx)

    queue = [_Candidate(n, pair) for pair, n in frequencies.items()]
    heapq.heapify(queue)
    while queue and len(vocab) < vocab_size:
        best = heapq.heappop(queue)
        if frequencies[best.pair] != best.frequency:
            continue  # stale priority from an earlier merge
        merges.append(best.pair)
        vocab[len(vocab)] = b"".join(best.pair)
        changed = set()
        for idx in tuple(positions[best.pair]):
            old = words[idx]
            new = merge_pair(old, best.pair)
            weight = weights[idx]
            for pair in pairwise(old):
                positions[pair].discard(idx)
                frequencies[pair] -= weight
                changed.add(pair)
            for pair in pairwise(new):
                positions[pair].add(idx)
                frequencies[pair] += weight
                changed.add(pair)
            words[idx] = new
        for pair in changed:
            if not frequencies[pair]:
                del frequencies[pair], positions[pair]
            else:
                heapq.heappush(queue, _Candidate(frequencies[pair], pair))
        # Limit the memory consumed by obsolete heap entries on long runs.
        if len(queue) > 4 * len(frequencies) + 1024:
            queue = [_Candidate(n, pair) for pair, n in frequencies.items()]
            heapq.heapify(queue)
    return vocab, merges
