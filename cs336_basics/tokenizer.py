"""Encoding, streaming and lossless on-disk storage for byte-level BPE."""

import json
import os
from collections.abc import Iterable, Iterator
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from .bpe import BYTE_TOKENS, Pair, merge_pair, split_text


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[Pair],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(dict.fromkeys(special_tokens or []))
        self._ids = {token: idx for idx, token in self.vocab.items()}
        self._ranks = {pair: i for i, pair in enumerate(self.merges)}
        next_id = max(self.vocab, default=-1) + 1
        for marker in self.special_tokens:
            if not marker:
                raise ValueError("A special token cannot be empty")
            token = marker.encode("utf-8")
            if token not in self._ids:
                self.vocab[next_id] = token
                self._ids[token] = next_id
                next_id += 1
        # One bounded cache per tokenizer, never shared between different vocabularies.
        self._cached_word = lru_cache(maxsize=2048)(self._encode_word)

    def _encode_word(self, word: str) -> tuple[int, ...]:
        tokens = [BYTE_TOKENS[b] for b in word.encode("utf-8")]
        # Training rank, not the frequency in the input, decides which pair wins.
        while len(tokens) > 1:
            rank = min((self._ranks[p] for p in pairwise(tokens) if p in self._ranks), default=None)
            if rank is None:
                break
            tokens = merge_pair(tokens, self.merges[rank])
        return tuple(self._ids[t] for t in tokens)

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Encode arbitrary text chunks lazily, keeping pre-token boundaries intact."""
        for piece, special in split_text(iterable, self.special_tokens):
            if special:
                yield self._ids[piece.encode("utf-8")]
            elif len(piece) > 128:
                yield from self._encode_word(piece)
            else:
                yield from self._cached_word(piece)

    def encode(self, text: str) -> list[int]:
        return list(self.encode_iterable((text,)))

    def decode(self, ids: Iterable[int]) -> str:
        # An individual token may contain only part of a UTF-8 code point.
        return b"".join(self.vocab[idx] for idx in ids).decode("utf-8", errors="replace")

    def save(self, vocab_filepath: str | os.PathLike, merges_filepath: str | os.PathLike) -> None:
        """Save raw bytes as hex in JSON. Pass the special token list again on reload."""
        vocab = {str(idx): token.hex() for idx, token in self.vocab.items()}
        merges = [[left.hex(), right.hex()] for left, right in self.merges]
        Path(vocab_filepath).write_text(json.dumps(vocab), encoding="utf-8")
        Path(merges_filepath).write_text(json.dumps(merges), encoding="utf-8")

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        vocab = json.loads(Path(vocab_filepath).read_text(encoding="utf-8"))
        merges = json.loads(Path(merges_filepath).read_text(encoding="utf-8"))
        return cls(
            {int(idx): bytes.fromhex(token) for idx, token in vocab.items()},
            [(bytes.fromhex(left), bytes.fromhex(right)) for left, right in merges],
            special_tokens,
        )
