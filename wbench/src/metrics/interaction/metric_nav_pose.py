"""Whole-video VGGT-Omega poses in native units, with a separate MoGe2 meter scale."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import zoom
from scipy.stats import trim_mean


def load_models(vggt_checkpoint, moge_checkpoint, device):
    import torch
    from vggt_omega.models import VGGTOmega

    # MoGe releases may refer to the same utils3d torch backend as pt or torch.
    import utils3d

    if getattr(utils3d, "pt", None) is None:
        from utils3d import torch as utils_torch

        utils3d.pt = utils_torch
    from moge.model.v2 import MoGeModel

    vggt = VGGTOmega()
    vggt.load_state_dict(torch.load(vggt_checkpoint, map_location="cpu", weights_only=True))
    moge = MoGeModel.from_pretrained(str(moge_checkpoint))
    return vggt.to(device).eval(), moge.to(device).eval().half()


def sample_video(video):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0 or n < 2:
            raise ValueError(f"cannot read video metadata: {video}")
        indices = np.unique(np.r_[np.rint(np.arange(0, (n - 1) / fps, 1 / 6) * fps).astype(int), n - 1])
        anchors = np.unique(np.rint(np.linspace(0, len(indices) - 1, 5)).astype(int))
        selected = set(indices)
        full_res = set(indices[anchors])
        small, large = [], []
        for i in range(n):
            if not cap.grab():
                raise ValueError(f"video ended before frame {i}")
            if i not in selected:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f"could not decode source frame {i}")
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            size = tuple(max(16, round(dim * 512 / max(w, h) / 16) * 16) for dim in (w, h))
            small.append(np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)))
            if i in full_res:
                large.append(rgb)
        return (
            fps,
            indices,
            np.stack(small).transpose(0, 3, 1, 2).copy(),
            anchors,
            large,
        )
    finally:
        cap.release()


def anchor_scale(depth, confidence, metric_depth, mask):
    if metric_depth.shape != depth.shape:
        factor = np.asarray(depth.shape) / metric_depth.shape
        metric_depth = zoom(metric_depth, factor, order=1)
        mask = zoom(mask.astype(np.float32), factor, order=0) > 0.5
    valid = (
        (confidence > 1)
        & mask
        & np.isfinite(depth)
        & np.isfinite(metric_depth)
        & (depth > 1e-6)
        & (metric_depth > 1e-6)
    )
    count = int(valid.sum())
    return (float(trim_mean(metric_depth[valid] / depth[valid], 0.2)) if count >= 100 else None), count


def extract(video, folder, models, device):
    import torch
    from vggt_omega.utils.pose_enc import encoding_to_camera

    vggt, moge = models
    fps, indices, images, anchors, large = sample_video(video)
    with torch.inference_mode():
        pred = vggt(torch.from_numpy(images).to(device).float().div_(255))
        ext, K = encoding_to_camera(pred["pose_enc"], pred["images"].shape[-2:])
        ext, K = ext[0].float().cpu().numpy(), K[0].float().cpu().numpy()
        depths = pred["depth"][0, ..., 0].float().cpu().numpy()
        conf = pred["depth_conf"][0].float().cpu().numpy()
        del pred
        scales, counts = [], []
        for i, image in zip(anchors, large):
            tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).to(device).float().div_(255)
            metric = moge.infer(tensor, use_fp16=True)
            s, n = anchor_scale(
                depths[i],
                conf[i],
                metric["depth"].float().cpu().numpy(),
                metric["mask"].cpu().numpy(),
            )
            counts.append(n)
            if s is not None:
                scales.append(s)
    if not scales:
        raise ValueError(f"no usable MoGe2 calibration anchors; valid pixel counts: {counts}")
    scale = float(trim_mean(scales, 0.2) if len(scales) >= 4 else np.median(scales))
    centers = np.stack([-e[:3, :3].T @ e[:3, 3] for e in ext])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "vggt_pose.npz.tmp").open("wb") as out:
        np.savez_compressed(
            out,
            extrinsics_w2c=ext,
            intrinsics=K,
            camera_centers_vggt=centers,
            camera_centers_metric_m=centers * scale,
            source_frame_indices=indices,
        )
    (folder / "vggt_pose.npz.tmp").replace(folder / "vggt_pose.npz")
    meta = dict(
        video_fps=fps,
        metric_scale_m_per_vggt_unit=scale,
        sample_fps=6,
        anchor_source_frames=indices[anchors].tolist(),
        anchor_scales=scales,
        anchor_valid_pixels=counts,
    )
    (folder / "metric_scale.json.tmp").write_text(json.dumps(meta, indent=2))
    (folder / "metric_scale.json.tmp").replace(folder / "metric_scale.json")
