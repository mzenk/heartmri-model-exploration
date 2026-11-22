"""The compact ED/ES export must reproduce the original ED/ES frames, GT and spacing exactly."""

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from hmx.data.datasets import index_all, index_edes, load_case

EDES = Path("~/Datasets/kaggle_edes").expanduser()


@pytest.mark.skipif(not (EDES / "edes_metadata.csv").exists(), reason="export not present")
@pytest.mark.parametrize("dataset", ["acdc", "mnms"])
def test_edes_matches_original(dataset):
    orig = index_all().set_index("case_id")
    edes = index_edes(EDES)
    for _, r in edes[edes.dataset == dataset].sample(3, random_state=0).iterrows():
        a, b = load_case(orig.loc[r.case_id].to_dict() | {"case_id": r.case_id}), load_case(r)
        for ph, t in (("ed", a.ed_index), ("es", a.es_index)):
            fa, fb = a.frame(t), b.frame(0 if ph == "ed" else 1)
            assert fa.GetSpacing() == fb.GetSpacing()
            assert np.array_equal(sitk.GetArrayFromImage(fa), sitk.GetArrayFromImage(fb))
            assert np.array_equal(sitk.GetArrayFromImage(a.gt[ph]), sitk.GetArrayFromImage(b.gt[ph]))
