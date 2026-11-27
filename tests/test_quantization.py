import numpy as np
import pytest
import torch
import torch.nn.functional as F
from quantlab.model import SurfaceClassifier
from quantlab.packing import pack_codes, unpack_codes
from quantlab.quantization import (RangeObserver, affine_params, dequantize, fake_quant,
                                  integer_conv2d, integer_linear, quantize)


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_linear_integer_accumulation_matches_dequantized_reference(bits):
    torch.manual_seed(21)
    x, w, b = torch.randn(3, 19), torch.randn(5, 19), torch.randn(5)
    xp, wp = affine_params(x, bits), affine_params(w, bits, True, 0)
    actual = integer_linear(x, w, b, xp, wp)
    expected = F.linear(dequantize(quantize(x, xp), xp), dequantize(quantize(w, wp), wp), b)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_integer_convolution_handles_asymmetric_zero_and_padding():
    torch.manual_seed(9)
    x, w, b = torch.randn(2, 2, 7, 9) + .7, torch.randn(3, 2, 3, 3), torch.randn(3)
    xp, wp = affine_params(x), affine_params(w, symmetric=True, axis=0)
    actual = integer_conv2d(x, w, b, xp, wp)
    expected = F.conv2d(dequantize(quantize(x, xp), xp), dequantize(quantize(w, wp), wp), b, padding=1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_fake_quant_forward_and_clipped_gradient_match_pytorch_reference():
    x = torch.tensor([-9., -1., -.05, 0., .25, 1., 9.], requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    params = affine_params(torch.tensor([-1., 1.]))
    out = fake_quant(x, params)
    reference = torch.fake_quantize_per_tensor_affine(y, float(params.scale), int(params.zero), params.qmin, params.qmax)
    torch.testing.assert_close(out, reference)
    out.sum().backward()
    reference.sum().backward()
    torch.testing.assert_close(x.grad, y.grad)
    assert x.grad[0] == 0 and x.grad[3] == 1 and x.grad[-1] == 0


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_bit_packing_roundtrip_includes_partial_last_byte(bits):
    codes = np.arange(13) % (2 ** bits)
    packed = pack_codes(codes, bits)
    assert len(packed) == (len(codes) * bits + 7) // 8
    np.testing.assert_array_equal(unpack_codes(packed, bits, len(codes)), codes)


def test_observer_requires_calibration_and_handles_zero_range():
    observer = RangeObserver()
    with pytest.raises(RuntimeError, match="calibration"):
        observer.params()
    observer.observe(torch.zeros(10))
    p = observer.params()
    assert torch.isfinite(p.scale).all() and p.scale > 0
    assert not dequantize(quantize(torch.zeros(10), p), p).any()


def test_full_classifier_fake_integer_parity_with_frozen_ranges():
    torch.set_num_threads(2)
    torch.manual_seed(8)
    model = SurfaceClassifier().eval()
    x = torch.rand(2, 1, 32, 32)
    model.set_mode("observe")
    model(x)
    observed_hi = model.conv1.observer.hi.clone()
    model.set_mode("fake")
    fake = model(x)
    model.set_mode("integer")
    integer = model(x)
    torch.testing.assert_close(fake, integer, rtol=1e-4, atol=1e-5)
    assert model.conv1.observer.hi == observed_hi
