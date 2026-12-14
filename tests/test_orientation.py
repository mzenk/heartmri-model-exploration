"""Header-derived slice order must match the GT-derived order (LV larger at the base) on M&Ms."""

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from hmx.data.datasets import index_all, load_gt
from hmx.data.orientation import flip_slices, slices_run_toward_apex


def test_header_order_matches_gt():
    idx = index_all()
    sample = idx[idx.complete & (idx.dataset == "mnms")].groupby("vendor").head(4)
    for _, r in sample.iterrows():
        lv = np.transpose(sitk.GetArrayFromImage(load_gt(r)["ed"])) == 3
        area = lv.sum((0, 1))
        zs = np.nonzero(area)[0]
        base_first = area[zs[0]] > area[zs[-1]]
        assert slices_run_toward_apex(nib.load(r.image_path).affine) == base_first, r.case_id


def test_acdc_header_uninformative_and_flip_roundtrip():
    r = index_all().query("dataset == 'acdc' and complete").iloc[0]
    assert slices_run_toward_apex(nib.load(r.image_path).affine) is None
    g = load_gt(r)["ed"]
    assert np.array_equal(sitk.GetArrayFromImage(flip_slices(flip_slices(g))), sitk.GetArrayFromImage(g))
