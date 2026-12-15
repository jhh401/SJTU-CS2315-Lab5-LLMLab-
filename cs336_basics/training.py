"""Sampling token windows and saving resumable training state."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import numpy as np
import torch


def load_tokens(path: str | Path) -> np.ndarray:
    """Map an integer .npy array or a headerless little-endian uint16 .bin file."""
    path = Path(path)
    if path.suffix == ".npy":
        tokens = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix == ".bin":
        tokens = np.memmap(path, mode="r", dtype="<u2")
    else:
        raise ValueError(f"Expected a .npy or .bin token file: {path}")
    if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError(f"Expected a one-dimensional integer token array: {path}")
    return tokens


def get_batch(
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    *,
    rng: np.random.Generator | None = None,
    vocab_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample with replacement. Only the selected windows are copied into RAM."""
    if dataset.ndim != 1 or batch_size < 1 or context_length < 1 or len(dataset) <= context_length:
        raise ValueError("Need positive batch and context sizes and at least context_length + 1 tokens in a 1D array")
    windows = np.lib.stride_tricks.sliding_window_view(dataset, context_length + 1)
    sample = np.random.randint if rng is None else rng.integers
    batch = windows[sample(len(windows), size=batch_size)]
    if vocab_size is not None and (batch.min() < 0 or batch.max() >= vocab_size):
        raise ValueError(f"Sampled token ID outside [0, {vocab_size})")
    tokens = torch.from_numpy(batch.astype(np.int64, copy=False)).to(device)
    return tokens[:, :-1], tokens[:, 1:]


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO,
    *,
    metadata: dict | None = None,
) -> None:
    """Save the number of completed updates, model weights and optimizer moments."""
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "metadata": metadata or {},
    }
    if not isinstance(out, (str, os.PathLike)):
        torch.save(state, out)
        return

    # Replace the previous checkpoint only after the new file has closed successfully.
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "checkpoint.pt"
        torch.save(state, pending)
        pending.replace(path)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    metadata: dict | None = None,
) -> int:
    """Restore into the supplied objects, allowing the training device to change."""
    state = torch.load(src, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if metadata is not None:
        metadata.update(state.get("metadata", {}))
    return state["iteration"]
