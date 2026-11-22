import numpy as np
import pytest
import SimpleITK as sitk

from hmx.data.datasets import index_all, load_case
from hmx.data.preprocess import labels_to_native, to_model_space, label_center_phys
from hmx.eval.metrics import structure_metrics


@pytest.fixture(scope="module")
def index():
    return index_all()


def test_index_counts(index):
    acdc = index[index.dataset == "acdc"]
    assert (acdc.split == "train").sum() == 100 and (acdc.split == "test").sum() == 50
    assert (index.dataset == "mnms").sum() == 345


@pytest.mark.parametrize("dataset", ["acdc", "mnms"])
def test_load_and_labels(index, dataset):
    row = index[(index.dataset == dataset) & index.complete].iloc[0]
    case = load_case(row)
    assert case.image.GetDimension() == 4
    for ph in ("ed", "es"):
        g = np.transpose(sitk.GetArrayFromImage(case.gt[ph]))
        assert set(np.unique(g)) <= {0, 1, 2, 3}
        assert g.shape == case.frame(0).GetSize()
    # canonical convention: LV (3) is enclosed by MYO (2); RV (1) is the largest blood pool at ED in most cases,
    # and LV must be larger at ED than ES
    lv_ed = (np.transpose(sitk.GetArrayFromImage(case.gt["ed"])) == 3).sum()
    lv_es = (np.transpose(sitk.GetArrayFromImage(case.gt["es"])) == 3).sum()
    assert lv_ed > lv_es


def test_roundtrip_gt_dice_one(index):
    """GT -> model space crop around LV -> back to native must keep (almost) all of the heart."""
    row = index[(index.dataset == "acdc") & index.complete].iloc[0]
    case = load_case(row)
    frame, gt = case.frame(case.ed_index), case.gt["ed"]
    c = label_center_phys(gt)
    ms = to_model_space(frame, c)
    gt_ms = sitk.Resample(gt, ms.reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    back = labels_to_native(np.transpose(sitk.GetArrayFromImage(gt_ms)), ms.reference, frame)
    rows = {r["structure"]: r["dice"] for r in structure_metrics(back, gt)}
    assert all(d > 0.8 for d in rows.values()), rows  # z-resampling to 10mm costs some overlap
    assert ms.array.shape[:2] == (192, 192)
