"""Apex-base binning of slices (hmx.eval.slices)."""

import numpy as np

from hmx.eval.slices import base_first_from_gt, position_bins


def test_position_bins_both_orders():
    z, gt_zs = np.arange(10), np.arange(2, 8)  # GT on slices 2..7
    p, lab = position_bins(z, gt_zs, base_first=False)  # index increases apex -> base
    assert list(lab) == ["below_apex"] * 2 + ["Q1", "Q1", "Q2", "Q3", "Q4", "Q4"] + ["above_base"] * 2
    assert p[2] == 0 and p[7] == 1
    p_bf, lab_bf = position_bins(z, gt_zs, base_first=True)
    assert list(lab_bf) == list(lab[::-1]) and np.allclose(p_bf, p[::-1])


def test_single_slice_structure():
    _, lab = position_bins(np.arange(5), np.array([2]), base_first=True)
    assert list(lab) == ["above_base", "above_base", "Q2", "below_apex", "below_apex"]


def test_base_first_from_gt():
    heart = np.zeros((4, 4, 6), bool)
    for k, n in enumerate([4, 4, 3, 2, 1, 1]):  # large at z=0 (base), small at the end (apex)
        heart[:n, :n, k] = True
    assert base_first_from_gt(heart) is True
    assert base_first_from_gt(heart[..., ::-1]) is False
