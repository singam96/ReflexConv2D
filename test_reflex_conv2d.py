import torch
from reflex_conv2d import ReflexConv2d


def test_output_shape():
    layer = ReflexConv2d(in_channels=64, out_channels=128, kernel_size=3)
    x = torch.randn(4, 64, 32, 32)
    y = layer(x)
    assert y.shape == (4, 128, 32, 32), f"Expected (4, 128, 32, 32), got {y.shape}"


def test_varying_spatial_dims():
    for H, W in [(13, 13), (16, 31), (33, 65), (127, 511), (512, 512)]:
        layer = ReflexConv2d(in_channels=16, out_channels=32, kernel_size=3)
        x = torch.randn(2, 16, H, W)
        y = layer(x)
        assert y.shape == (2, 32, H, W), f"Failed at ({H}, {W}): got {y.shape}"


def test_varying_channels():
    for in_ch, out_ch in [(1, 1), (3, 64), (64, 3), (128, 256)]:
        layer = ReflexConv2d(in_channels=in_ch, out_channels=out_ch, kernel_size=3)
        x = torch.randn(2, in_ch, 32, 32)
        y = layer(x)
        assert y.shape == (2, out_ch, 32, 32), f"Failed in_ch={in_ch} out_ch={out_ch}"


def test_kernel_size():
    for k in [1, 3, 5, 7]:
        layer = ReflexConv2d(in_channels=16, out_channels=16, kernel_size=k)
        x = torch.randn(2, 16, 32, 32)
        y = layer(x)
        assert y.shape == (2, 16, 32, 32), f"Failed kernel_size={k}"


def test_batch_independence():
    layer = ReflexConv2d(in_channels=3, out_channels=3, kernel_size=3)
    x = torch.randn(2, 3, 16, 16)
    y = layer(x)
    assert not torch.equal(y[0], y[1]), "Batch items should differ"


def test_squash_preserves_grad():
    layer = ReflexConv2d(in_channels=8, out_channels=16, kernel_size=3)
    x = torch.randn(2, 8, 16, 16)
    y = layer(x)
    loss = y.sum()
    loss.backward()
    assert layer.squash.grad is not None, "squash param should receive gradient"
    assert layer.squash.grad.abs().sum().item() > 0, "squash grad should be non-zero"


def test_different_batch_sizes():
    layer = ReflexConv2d(in_channels=8, out_channels=16, kernel_size=3)
    for b in [1, 2, 8]:
        x = torch.randn(b, 8, 32, 32)
        y = layer(x)
        assert y.shape[0] == b, f"Expected batch {b}, got {y.shape[0]}"


def test_gradient_flows():
    layer = ReflexConv2d(in_channels=4, out_channels=4, kernel_size=3)
    x = torch.randn(2, 4, 16, 16)
    y = layer(x)
    (y.sum()).backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None, f"No gradient for {name}"
        assert p.grad.abs().sum().item() > 0, f"Zero gradient for {name}"


def test_residual_same_channels():
    layer = ReflexConv2d(in_channels=16, out_channels=16, kernel_size=3)
    assert hasattr(layer, 'skip'), "Should have skip attribute"
    assert isinstance(layer.skip, torch.nn.Identity), "Skip should be Identity when channels match"


def test_residual_different_channels():
    layer = ReflexConv2d(in_channels=16, out_channels=32, kernel_size=3)
    assert hasattr(layer, 'skip'), "Should have skip attribute"
    assert isinstance(layer.skip, torch.nn.Conv2d), "Skip should be Conv2d when channels differ"
    assert layer.skip.weight.shape == (32, 16, 1, 1), "Skip conv should be 1x1"


def test_residual_preserves_signal():
    layer = ReflexConv2d(in_channels=8, out_channels=8, kernel_size=3)
    x = torch.randn(2, 8, 16, 16)
    y = layer(x)
    cos_sim = torch.nn.functional.cosine_similarity(
        x.flatten(), y.flatten(), dim=0
    ).item()
    assert cos_sim > 0.5, f"Residual should preserve input signal, got cosine similarity {cos_sim}"
