"""Additional Chapter 6 checks, separate from the supplied assignment tests."""

from unittest.mock import patch

import pytest
import torch

from cs336_basics.decoding import generate, top_p_filter
from cs336_basics.transformer import TransformerLM


def tiny_model():
    return TransformerLM(vocab_size=4, context_length=3, d_model=8, num_layers=1, num_heads=2, d_ff=16)


def test_nucleus_boundary_and_original_order():
    probs = torch.tensor([0.125, 0.5, 0.25, 0.125])
    expected = torch.tensor([0.0, 2 / 3, 1 / 3, 0.0])
    torch.testing.assert_close(top_p_filter(probs, 0.75), expected)
    torch.testing.assert_close(top_p_filter(probs, 0.60), expected)
    torch.testing.assert_close(top_p_filter(probs, 0.01), torch.tensor([0.0, 1.0, 0.0, 0.0]))
    torch.testing.assert_close(top_p_filter(probs, 1.0), probs)


def test_temperature_before_nucleus_sampling():
    model = tiny_model()
    # At T=2, unnormalized probabilities are proportional to [1, 4, 2, 1].
    logits = 2 * torch.tensor([1.0, 4.0, 2.0, 1.0]).log()
    with (
        patch.object(model, "forward", return_value=logits.view(1, 1, -1)),
        patch("torch.multinomial", return_value=torch.tensor([1])) as sample,
    ):
        generate(model, [0], eos_token_id=3, temperature=2.0, top_p=0.7, max_new_tokens=1)
    torch.testing.assert_close(sample.call_args.args[0], torch.tensor([0.0, 2 / 3, 1 / 3, 0.0]))


def test_context_window_and_eos():
    model = tiny_model()
    calls = []

    def forward(ids):
        assert not model.training and not torch.is_grad_enabled()
        calls.append(ids.tolist()[0])
        logits = torch.zeros(1, ids.size(1), 4)
        logits[0, -1, 1 if len(calls) == 1 else 3] = 1
        return logits

    with patch.object(model, "forward", side_effect=forward):
        result = generate(model, [0, 0, 1, 2], eos_token_id=3, temperature=0, max_new_tokens=8)
    assert calls == [[0, 1, 2], [1, 2, 1]]
    assert result == [1, 3]
    assert model.training


def test_empty_prompt_and_length_limits():
    model = tiny_model().eval()
    with patch.object(model, "forward", return_value=torch.tensor([[[0.0, 0.0, 1.0, 0.0]]])) as forward:
        assert generate(model, [], eos_token_id=3, max_new_tokens=0) == []
        forward.assert_not_called()
        assert generate(model, [], eos_token_id=3, temperature=0, max_new_tokens=5) == [2] * 5
        assert forward.call_args_list[0].args[0].tolist() == [[3]]
    assert not model.training


def test_seed_reproducibility_and_invalid_settings():
    model = tiny_model()
    outputs = [
        generate(model, [0], eos_token_id=3, generator=torch.Generator().manual_seed(336), max_new_tokens=6)
        for _ in range(2)
    ]
    assert outputs[0] == outputs[1]
    for kwargs in (
        {"temperature": -1},
        {"temperature": float("nan")},
        {"top_p": 0},
        {"top_p": 1.1},
        {"max_new_tokens": -1},
    ):
        with pytest.raises(ValueError):
            generate(model, [0], eos_token_id=3, **kwargs)
