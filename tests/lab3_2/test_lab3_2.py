import numpy as np
import pytest

from lab3_2.degrade import MODES as DEGRADATIONS
from lab3_2.degrade import degrade
from lab3_2.masks import MODES, coverage, make_mask
from lab3_2.metrics import psnr


def test_mask_modes():
    for mode in MODES:
        mask = make_mask(mode, 120, 160)
        assert mask.shape == (120, 160)
        assert mask.dtype == np.float32
        assert set(np.unique(mask)) <= {0.0, 1.0}


def test_full_and_zero_masks():
    assert coverage(make_mask("full", 10, 10)) == 1.0
    assert coverage(make_mask("zero", 10, 10)) == 0.0


def test_combined_mask_has_both_regions():
    mask = make_mask("combined", 100, 100)
    assert 0.2 < coverage(mask) < 0.8
    assert mask[0, 0] == 0.0
    assert mask[50, 30] == 1.0


def test_unknown_mask_rejected():
    with pytest.raises(ValueError):
        make_mask("half", 10, 10)


def test_psnr_identical_is_infinite():
    image = np.zeros((8, 8, 3), np.uint8)
    assert psnr(image, image) == float("inf")


def test_psnr_respects_mask():
    reference = np.zeros((8, 8, 3), np.uint8)
    image = reference.copy()
    image[:4] = 255
    mask = np.zeros((8, 8), np.float32)
    mask[4:] = 1.0
    assert psnr(reference, image, mask) == float("inf")


@pytest.mark.parametrize("mode", DEGRADATIONS)
def test_degradation_shape_and_dtype(mode):
    image = np.random.default_rng(0).integers(0, 256, (64, 48, 3), dtype=np.uint8)
    low = degrade(image, mode, scale=4, seed=3)
    assert low.shape == (16, 12, 3)
    assert low.dtype == np.uint8
    assert np.array_equal(low, degrade(image, mode, scale=4, seed=3))


def test_unknown_degradation_rejected():
    with pytest.raises(ValueError):
        degrade(np.zeros((8, 8, 3), np.uint8), "noise", scale=4)
