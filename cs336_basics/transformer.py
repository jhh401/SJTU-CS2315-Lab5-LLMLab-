"""Decoder-only Transformer with pre-normalization, RoPE, and SwiGLU."""

import math

import torch
from einops import rearrange
from torch import Tensor, nn


class Linear(nn.Module):
    """Bias-free projection over the final dimension."""

    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight.T


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        # Squaring half-precision inputs can overflow even if the result fits.
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        inv_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (values * inv_rms * self.weight).to(x.dtype)


def silu(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, device=None, dtype=None):
        super().__init__()
        if d_ff is None:
            d_ff = 64 * math.ceil(8 * d_model / (3 * 64))
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))


class SiLUFeedForward(nn.Module):
    """Ungated comparison for SwiGLU. Use four times the model width."""

    def __init__(self, d_model: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, 4 * d_model, device=device, dtype=dtype)
        self.w2 = Linear(4 * d_model, d_model, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(silu(self.w1(x)))


class RotaryPositionalEmbedding(nn.Module):
    """Rotate adjacent feature pairs by position-dependent angles."""

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        if d_k <= 0 or d_k % 2:
            raise ValueError("RoPE requires a positive, even head dimension")
        frequencies = theta ** (-torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k)
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(positions, frequencies)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        if token_positions is None:
            # The same contiguous positions apply to all batches and heads.
            length = x.size(-2)
            cos, sin = self.cos[:length], self.sin[:length]
        else:
            cos, sin = self.cos[token_positions], self.sin[token_positions]
        even, odd = x[..., 0::2], x[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
        return rotated.flatten(-2).to(x.dtype)


def softmax(x: Tensor, dim: int) -> Tensor:
    # A fully masked row contains only -inf. Keep its numerator zero and
    # denominator one. Every nonempty row already has a term equal to one.
    maximum = x.amax(dim=dim, keepdim=True).clamp_min(torch.finfo(x.dtype).min)
    numerators = (x - maximum).exp()
    return numerators / numerators.sum(dim=dim, keepdim=True).clamp_min(1)


def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
    """Attend over keys in the last score dimension. True means the key is visible."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    return softmax(scores, dim=-1) @ v


class MultiHeadSelfAttention(nn.Module):
    """Causal self-attention, with one projection per Q, K, V across all heads."""

    def __init__(
        self, d_model: int, num_heads: int, rope: RotaryPositionalEmbedding | None = None, device=None, dtype=None
    ):
        super().__init__()
        if num_heads <= 0 or d_model % num_heads:
            raise ValueError("num_heads must be positive and divide d_model")
        self.num_heads = num_heads
        self.rope = rope
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def _split_heads(self, x: Tensor) -> Tensor:
        return rearrange(x, "... seq (heads d) -> ... heads seq d", heads=self.num_heads)

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))
        if self.rope is not None:
            # Insert a singleton head axis so each head uses the same positions.
            positions = None if token_positions is None else token_positions.unsqueeze(-2)
            q, k = self.rope(q, positions), self.rope(k, positions)

        length = x.size(-2)
        causal = torch.ones(length, length, device=x.device, dtype=torch.bool).tril()
        heads = scaled_dot_product_attention(q, k, v, causal)
        return self.output_proj(rearrange(heads, "... heads seq d -> ... seq (heads d)"))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope: RotaryPositionalEmbedding | None,
        device=None,
        dtype=None,
        *,
        norm: str = "pre",
        ffn: str = "swiglu",
    ):
        super().__init__()
        if norm not in ("pre", "post", "none") or ffn not in ("swiglu", "silu"):
            raise ValueError("Invalid normalization or feed-forward variant")
        self.norm = norm
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype) if norm != "none" else None
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype) if norm != "none" else None
        self.ffn = (
            SwiGLU(d_model, d_ff, device=device, dtype=dtype)
            if ffn == "swiglu"
            else SiLUFeedForward(d_model, device=device, dtype=dtype)
        )

    def forward(self, x: Tensor) -> Tensor:
        if self.ln1 is None or self.ln2 is None:
            x = x + self.attn(x)
            return x + self.ffn(x)
        if self.norm == "post":
            x = self.ln1(x + self.attn(x))
            return self.ln2(x + self.ffn(x))
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class TransformerLM(nn.Module):
    """Map token IDs of shape (..., seq) to next-token logits (..., seq, vocab)."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        device=None,
        dtype=None,
        *,
        norm: str = "pre",
        use_rope: bool = True,
        ffn: str = "swiglu",
        tie_embeddings: bool = False,
    ):
        super().__init__()
        if num_heads <= 0 or d_model % num_heads:
            raise ValueError("num_heads must be positive and divide d_model")
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        # All layers use the same fixed table, but have independent learned weights.
        rope = (
            RotaryPositionalEmbedding(rope_theta, d_model // num_heads, context_length, device=device)
            if use_rope
            else None
        )
        self.layers = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, rope, device=device, dtype=dtype, norm=norm, ffn=ffn)
            for _ in range(num_layers)
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype) if norm != "none" else None
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)
        if tie_embeddings:
            # Reuse the smaller output initialization, avoiding unit-scale tied logits.
            self.token_embeddings.weight = self.lm_head.weight

    def forward(self, token_ids: Tensor) -> Tensor:
        if token_ids.size(-1) > self.context_length:
            raise ValueError(f"Input exceeds the context length of {self.context_length} tokens")
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.ln_final(x) if self.ln_final is not None else x)
