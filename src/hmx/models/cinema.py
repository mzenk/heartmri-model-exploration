"""CineMA SAX segmentation adapter (finetuned checkpoints from HF `mathpluscode/CineMA`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk
import torch
from cinema import LV_LABEL, RV_LABEL, ConvUNetR
from monai.inferers import sliding_window_inference

from hmx.data.preprocess import (
    MODEL_XY,
    MODEL_Z,
    array_to_image,
    label_center_phys,
    labels_to_native,
    normalise,
    probs_to_native,
    resample_to_model_spacing,
    to_model_space,
)

HF_REPO = "mathpluscode/CineMA"


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass
class Prediction:
    label: sitk.Image  # native-space label map (uint8, CineMA convention)
    crop_center: tuple[float, float, float] | None  # physical crop centre used
    stats: dict = field(default_factory=dict)  # uncertainty summaries computed in model space
    embedding: np.ndarray | None = None  # (2*D,) = [cls token, mean patch token] of the ViT encoder
    probs: np.ndarray | None = None  # native-space (4, x, y, z) softmax, optional (memory heavy)


def uncertainty_stats(probs: np.ndarray) -> dict[str, float]:
    """probs: (4, x, y, z) softmax in model space (unpadded slices)."""
    ent = -(probs * np.log(np.clip(probs, 1e-8, 1.0))).sum(0)  # (x, y, z)
    lab = probs.argmax(0)
    fg = lab > 0
    out = {
        "entropy_mean_all": float(ent.mean()),
        "entropy_mean_fg": float(ent[fg].mean()) if fg.any() else float("nan"),
        "entropy_sum": float(ent.sum()),
    }
    for c, name in ((1, "RV"), (2, "MYO"), (3, "LV")):
        hard = (lab == c).sum()
        soft = probs[c].sum()
        # disagreement between soft and hard volume: large when the boundary is uncertain
        out[f"soft_hard_vol_ratio_{name}"] = float(soft / hard) if hard > 0 else float("nan")
    return out


class CinemaSegmenter:
    """`trained_on` in {"acdc", "mnms", "mnms2"}; `seed` in {0, 1, 2}.

    crop modes:
      - "gt":     crop around the GT LV centre (CineMA's evaluation protocol; leaks GT location)
      - "iter":   GT-free; start at image centre, re-centre on the predicted LV until stable (recommended)
      - "2pass":  sliding-window pass over the full resampled frame -> predicted LV centre (unreliable: the
                  model has a strong LV-centred positional prior and hallucinates LVs in off-centre windows)
      - "center": plain image-centre crop
    """

    def __init__(self, trained_on: str = "acdc", seed: int = 0, device: str = "auto"):
        self.name = f"cinema_{trained_on}_s{seed}"
        self.device = resolve_device(device)
        sub = f"finetuned/segmentation/{trained_on}_sax"
        self.model = ConvUNetR.from_finetuned(
            repo_id=HF_REPO,
            model_filename=f"{sub}/{trained_on}_sax_{seed}.safetensors",
            config_filename=f"{sub}/config.yaml",
        )
        self.model.eval().to(self.device)
        self._enc_out: torch.Tensor | None = None
        self.model.encoder.register_forward_hook(lambda _m, _i, out: setattr(self, "_enc_out", out))

    # ---- low level -------------------------------------------------------------------------------
    @torch.no_grad()
    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 192, 192, 16) -> logits (B, 4, 192, 192, 16)."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.model({"sax": x})["sax"].float()

    def _prep(self, arr: np.ndarray) -> torch.Tensor:
        """(x, y, z<=16) in [0,1] -> (1, 1, x, y, 16), padded at the end, min-max scaled (ScaleIntensityd)."""
        a = arr - arr.min()
        a = a / max(a.max(), 1e-8)
        pad_z = MODEL_Z - a.shape[2]
        a = np.pad(a, ((0, 0), (0, 0), (0, pad_z)))
        return torch.from_numpy(a)[None, None].to(self.device, torch.float32)

    @torch.no_grad()
    def _full_frame_lv_center(self, frame: sitk.Image) -> tuple[float, float, float] | None:
        """First pass: sliding window over the whole resampled frame (no crop) -> LV centre."""
        img = normalise(resample_to_model_spacing(frame))
        arr = np.transpose(sitk.GetArrayFromImage(img)).astype(np.float32)
        n_z = arr.shape[2]
        x = self._prep(arr)
        # pad xy up to at least 192 so the window fits
        px, py = max(MODEL_XY - arr.shape[0], 0), max(MODEL_XY - arr.shape[1], 0)
        if px or py:
            x = torch.nn.functional.pad(x, (0, 0, 0, py, 0, px))
        logits = sliding_window_inference(
            x,
            roi_size=(MODEL_XY, MODEL_XY, MODEL_Z),
            sw_batch_size=2,
            predictor=self._forward,
            overlap=0.25,
            mode="gaussian",
        )
        lab = torch.argmax(logits, 1)[0, : arr.shape[0], : arr.shape[1], :n_z].cpu().numpy().astype(np.uint8)
        lab_img = array_to_image(lab, img)
        return select_lv_center(lab_img)

    # ---- public -----------------------------------------------------------------------------------
    def crop_center(self, frame: sitk.Image, mode: str, gt: sitk.Image | None = None):
        if mode == "gt":
            if gt is None:
                raise ValueError("crop mode 'gt' needs a GT label")
            return label_center_phys(gt)
        if mode == "2pass":
            return self._full_frame_lv_center(frame)
        if mode == "iter":
            return self._iterative_lv_center(frame)
        if mode == "center":
            return None
        raise ValueError(mode)

    @torch.no_grad()
    def _iterative_lv_center(
        self, frame: sitk.Image, max_iter: int = 4, tol_mm: float = 5.0
    ) -> tuple[float, float, float] | None:
        """Start at the image centre, predict, re-centre the crop on the detected LV, repeat until it settles.

        The ACDC-finetuned model only ever saw LV-centred crops and fails when the heart is far off-centre
        (it then labels the aorta or other round structures), so a sliding-window first pass is unreliable.
        Returns the image centre (None) if no LV is found at all.
        """
        center = None
        for _ in range(max_iter):
            ms = to_model_space(frame, center)
            n_z = ms.array.shape[2]
            lab = torch.argmax(self._forward(self._prep(ms.array)), 1)[0, ..., :n_z].cpu().numpy()
            lab_img = array_to_image(lab.astype(np.uint8), ms.reference)
            crop_mid = ms.reference.TransformContinuousIndexToPhysicalPoint(
                [(s - 1) / 2.0 for s in ms.reference.GetSize()]
            )
            new = select_lv_center(lab_img, prefer_near=crop_mid)
            if new is None:
                return center
            if center is not None and np.linalg.norm(np.subtract(new, center)[:2]) < tol_mm:
                return new
            center = new
        return center

    @torch.no_grad()
    def predict(
        self, frame: sitk.Image, center: tuple[float, float, float] | None, return_probs: bool = False
    ) -> Prediction:
        return self.predict_many([frame], center, return_probs=return_probs)[0]

    @torch.no_grad()
    def predict_many(
        self,
        frames: list[sitk.Image],
        center: tuple[float, float, float] | None,
        batch_size: int = 8,
        return_probs: bool = False,
        with_extras: bool = True,
    ) -> list[Prediction]:
        """Segment several 3D frames of one study with a shared crop centre (e.g. a whole cine sequence)."""
        out: list[Prediction] = []
        for b in range(0, len(frames), batch_size):
            chunk = frames[b : b + batch_size]
            mss = [to_model_space(f, center) for f in chunk]
            x = torch.cat([self._prep(ms.array) for ms in mss])
            logits = self._forward(x)
            probs_b = torch.softmax(logits, 1).cpu().numpy()
            enc = self._enc_out.float().cpu().numpy() if with_extras else None  # (B, 1+N, D)
            for k, (f, ms) in enumerate(zip(chunk, mss, strict=True)):
                n_z = ms.array.shape[2]
                probs = probs_b[k, ..., :n_z]
                lab = probs.argmax(0).astype(np.uint8)
                pred = Prediction(label=labels_to_native(lab, ms.reference, f), crop_center=center)
                if with_extras:
                    pred.stats = uncertainty_stats(probs)
                    pred.embedding = np.concatenate([enc[k, 0], enc[k, 1:].mean(0)]).astype(np.float32)
                if return_probs:
                    pred.probs = probs_to_native(probs, ms.reference, f)
                out.append(pred)
        return out


def select_lv_center(
    lab_img: sitk.Image, rv_radius_mm: float = 20.0, prefer_near: tuple[float, ...] | None = None
) -> tuple[float, float, float] | None:
    """Pick the LV component that is the real heart and return its centre.

    Outside the 192 mm crops seen in finetuning, the model labels round bright structures (aorta,
    subcutaneous fat) as LV+MYO. The real LV is the one with RV next to it, so we score each LV component
    by the number of RV voxels within `rv_radius_mm` (in-plane) and break ties by size. With `prefer_near`,
    components with adjacent RV are ranked by in-plane distance to that point instead (closest first).
    """
    lv = sitk.Cast(lab_img == LV_LABEL, sitk.sitkUInt8)
    rv = sitk.GetArrayFromImage(lab_img == RV_LABEL).astype(bool)
    cc = sitk.ConnectedComponent(lv)
    n = sitk.GetArrayFromImage(cc).max()
    if n == 0:
        return None
    sp = lab_img.GetSpacing()
    radius = [max(round(rv_radius_mm / sp[0]), 1), max(round(rv_radius_mm / sp[1]), 1), 0]
    best, best_score = None, (-1, -1)
    cc_arr = sitk.GetArrayFromImage(cc)
    for k in range(1, n + 1):
        comp = sitk.Cast(cc == k, sitk.sitkUInt8)
        size = int((cc_arr == k).sum())
        dil = sitk.GetArrayFromImage(sitk.BinaryDilate(comp, radius)).astype(bool)
        n_rv = int((dil & rv).sum())
        if prefer_near is not None:
            c = label_center_phys(comp * LV_LABEL)
            dist = float(np.linalg.norm(np.subtract(c, prefer_near)[:2]))
            score = (int(n_rv > 50), -dist)
        else:
            score = (n_rv, size)
        if score > best_score:
            best, best_score = comp, score
    return label_center_phys(best * LV_LABEL)
