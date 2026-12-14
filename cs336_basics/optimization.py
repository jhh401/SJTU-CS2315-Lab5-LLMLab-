"""Loss, optimizer and gradient utilities for language model training."""

import math
from collections.abc import Callable, Iterable

import torch
from torch import Tensor


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """Average negative log likelihood over all dimensions except the vocabulary."""
    if logits.shape[:-1] != targets.shape:
        raise ValueError("targets must match the leading dimensions of logits")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    correct = shifted.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    log_partition = shifted.exp().sum(dim=-1).log()
    return (log_partition - correct).mean()


class AdamW(torch.optim.Optimizer):
    """Adam with decoupled weight decay, following Algorithm 1 of the handout."""

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if lr < 0 or eps < 0 or weight_decay < 0:
            raise ValueError("lr, eps and weight_decay must be nonnegative")
        if not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError("Both betas must be in [0, 1)")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, decay = group["lr"], group["weight_decay"]
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdamW requires dense gradients")

                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(param)
                    state["v"] = torch.zeros_like(param)
                state["step"] += 1
                t = state["step"]
                m, v = state["m"], state["v"]
                step_size = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)

                # Decay uses the original learning rate and the pre-update weight.
                param.mul_(1 - lr * decay)
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                param.addcdiv_(m, v.sqrt().add_(group["eps"]), value=-step_size)
        return loss


def get_lr_cosine_schedule(
    it: int, max_learning_rate: float, min_learning_rate: float, warmup_iters: int, cosine_cycle_iters: int
) -> float:
    """Linear warmup, cosine decay to an absolute end step, then a constant floor."""
    if it < 0 or warmup_iters < 0 or cosine_cycle_iters <= warmup_iters:
        raise ValueError("Require it >= 0 and 0 <= warmup_iters < cosine_cycle_iters")
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    if it >= cosine_cycle_iters:
        return min_learning_rate
    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    factor = 0.5 * (1 + math.cos(math.pi * progress))
    return min_learning_rate + factor * (max_learning_rate - min_learning_rate)


@torch.no_grad()
def gradient_clipping(parameters: Iterable[Tensor], max_l2_norm: float) -> None:
    """Clip one global gradient norm in place, without concatenating the tensors."""
    if max_l2_norm < 0:
        raise ValueError("max_l2_norm must be nonnegative")
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return
    norms = [
        torch.linalg.vector_norm(g, dtype=torch.float64 if g.dtype == torch.float64 else torch.float32) for g in grads
    ]
    total = torch.linalg.vector_norm(torch.stack(norms))
    # Keep the comparison on the training device to avoid synchronizing with the CPU.
    scale = torch.where(total < max_l2_norm, 1.0, max_l2_norm / (total + 1e-6))
    for grad in grads:
        grad.mul_(scale)
