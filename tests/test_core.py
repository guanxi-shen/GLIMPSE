import numpy as np
import pytest
import torch
from PIL import Image

from glimpse.core import (_aggregate, _fuse_heads, _prompt_positions, _residual_write_weights,
                          cap_image_size)


def test_fuse_heads_rows_are_normalized():
    torch.manual_seed(0)
    attn = torch.softmax(torch.randn(4, 6, 6), dim=-1)
    grad = torch.randn(4, 6, 6)
    normed, fused = _fuse_heads(attn, grad, head_temperature=0.5)
    sums = normed.sum(-1)
    assert torch.all((sums == 0) | ((sums - 1).abs() < 1e-5))
    assert torch.all(fused >= 0)


def test_fuse_heads_zero_gradient_gives_zero_maps():
    attn = torch.softmax(torch.randn(2, 5, 5), dim=-1)
    normed, fused = _fuse_heads(attn, torch.zeros(2, 5, 5), head_temperature=0.5)
    assert torch.count_nonzero(normed) == 0
    assert torch.count_nonzero(fused) == 0


def test_residual_write_weights_normalized():
    hidden = [torch.randn(1, 3, 8) for _ in range(11)]  # 10 layers
    s = _residual_write_weights(hidden, 10, list(range(-6, -1)), "cpu")
    assert s.shape == (5,)
    assert abs(float(s.sum()) - 1) < 1e-5
    assert torch.all(s >= 0)


def test_prompt_positions_follow_vision_end():
    tokens = ["<|im_start|>", "system", "<|im_end|>", "<|im_start|>", "user", "<|vision_start|>",
              "<|image_pad|>", "<|vision_end|>", "What", "Ġcolor", "?", "<|im_end|>",
              "<|im_start|>", "assistant", "Red", "."]
    assert _prompt_positions(tokens, n_generated=2) == [8, 9, 10]


def test_prompt_positions_rejects_other_templates():
    with pytest.raises(ValueError):
        _prompt_positions(["<image>", "What"], n_generated=0)


def test_aggregate_weights_and_maps():
    tok_vis = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    tok_prompt_sal = [np.array([0.5, 0.5]), np.array([1.0, 0.0])]
    tok_prompt_rel = [3.0, 1.0]
    conf = np.array([0.5, 0.5])
    visual, prompt_sal, beta_v, beta_p, gamma = _aggregate(tok_vis, tok_prompt_sal, tok_prompt_rel, conf)
    # visual map weights tokens by prompt alignment times confidence
    np.testing.assert_allclose(beta_v, [0.75, 0.25], atol=1e-6)
    np.testing.assert_allclose(visual, [0.75, 0.25], atol=1e-6)
    # prompt map weights tokens by visual alignment times confidence
    np.testing.assert_allclose(beta_p, [0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(prompt_sal, [0.75, 0.25], atol=1e-6)
    np.testing.assert_allclose(gamma, np.sqrt(beta_v * beta_p), atol=1e-9)


def test_cap_image_size():
    img = Image.new("RGB", (709, 503))
    assert cap_image_size(img, 400).size == (400, 283)
    small = Image.new("RGB", (300, 200))
    assert cap_image_size(small, 400) is small
