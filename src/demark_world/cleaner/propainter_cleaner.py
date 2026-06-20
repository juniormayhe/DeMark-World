import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from loguru import logger

from propainter.propainter_video import (
    FilePathDirSequencer,
    RawFrameSequencer,
    RawMaskSequencer,
    ScaledProPainterIterator,
    run_streaming_propainter,
)
from pytorchcv.models.propainter import propainter
from pytorchcv.models.propainter_rfc import propainter_rfc
from pytorchcv.models.raft import raft_things

from src.demark_world.utils.devices_utils import get_device

# ProPainter (flow-guided propagation + transformer) via the `propainter` pip
# wrapper over pytorchcv. Temporally consistent video inpainting.
#
# Two things make this practical:
#   1. The RAFT / RFC / ProPainter nets are loaded ONCE here and reused, instead
#      of being rebuilt from disk on every clean() call.
#   2. clean() processes only a cropped ROI around the (small, static) logo
#      rather than the whole frame, cutting pixels ~25x.

RAFT_ITERS = 20  # must match RAFTSequencer default for the preloaded-module path


class ProPainterCleaner:
    def __init__(
        self,
        resize_ratio: float = 1.0,
        mask_dilation: int = 4,
        roi_margin: int = 64,
        color_match: bool = True,
        border_width: int = 16,
    ):
        self.resize_ratio = resize_ratio
        self.mask_dilation = mask_dilation
        self.roi_margin = roi_margin
        self.color_match = color_match
        self.border_width = border_width
        self.use_cuda = get_device().type == "cuda"

        # Preload + freeze nets once. The pytorchcv passthrough keeps a given
        # nn.Module as-is and does NOT move it to GPU, so do that here.
        logger.debug("Loading ProPainter nets (raft / rfc / propainter)...")
        self.raft = raft_things(pretrained=True, in_normalize=False, iters=RAFT_ITERS)
        self.rfc = propainter_rfc(pretrained=True)
        self.pp = propainter(pretrained=True)
        for net in (self.raft, self.rfc, self.pp):
            net.eval()
            for p in net.parameters():
                p.requires_grad = False
            if self.use_cuda:
                net.cuda()
        logger.debug("ProPainter nets loaded.")

    def _run(self, frames_dir: Path, masks_dir: Path, resize_ratio: float) -> np.ndarray:
        raw_frames = RawFrameSequencer(data=FilePathDirSequencer(str(frames_dir)))
        raw_masks = RawMaskSequencer(data=FilePathDirSequencer(str(masks_dir)))
        iterator = ScaledProPainterIterator(
            raw_frames=raw_frames,
            raw_masks=raw_masks,
            image_resize_ratio=resize_ratio,
            mask_dilation=self.mask_dilation,
            raft_model=self.raft,
            pprfc_model=self.rfc,
            pp_model=self.pp,
            use_cuda=self.use_cuda,
        )
        return run_streaming_propainter(iterator)

    def _inpaint_sequence(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """Run ProPainter on a (T,H,W,3) RGB sequence with (T,H,W) masks."""
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            masks_dir = Path(tmp) / "masks"
            frames_dir.mkdir()
            masks_dir.mkdir()
            for i, (frame, mask) in enumerate(zip(frames, masks)):
                # RawFrameSequencer reads BGR then converts to RGB -> write BGR.
                cv2.imwrite(str(frames_dir / f"{i:05d}.png"), frame[:, :, ::-1])
                cv2.imwrite(str(masks_dir / f"{i:05d}.png"), mask)
            try:
                return self._run(frames_dir, masks_dir, self.resize_ratio)
            except torch.cuda.OutOfMemoryError:
                fallback = min(self.resize_ratio, 1.0) * 0.5
                logger.warning(
                    f"ProPainter OOM at ratio {self.resize_ratio}, retrying at {fallback}"
                )
                torch.cuda.empty_cache()
                return self._run(frames_dir, masks_dir, fallback)

    def _mean_shift(
        self,
        inpainted: np.ndarray,
        originals: np.ndarray,
        roi_masks: np.ndarray,
    ) -> np.ndarray:
        """Mild per-frame per-channel mean shift: align the inpainted region's
        average colour to the surrounding border ring so any residual tint from
        ProPainter's temporal propagation is removed."""
        bw = self.border_width
        kernel = np.ones((bw * 2 + 1, bw * 2 + 1), np.uint8)
        out = inpainted.copy().astype(np.float32)

        for t in range(len(inpainted)):
            mask_bin = (roi_masks[t] > 0).astype(np.uint8)
            if mask_bin.max() == 0:
                continue
            dilated = cv2.dilate(mask_bin, kernel)
            border_region = (dilated > 0) & (mask_bin == 0)
            if not border_region.any():
                continue
            orig = originals[t].astype(np.float32)
            inp = out[t]
            shift = orig[border_region].mean(axis=0) - inp[mask_bin > 0].mean(axis=0)
            out[t][mask_bin > 0] = np.clip(inp[mask_bin > 0] + shift, 0, 255)

        return out.astype(np.uint8)

    def clean(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """
        frames: (T, H, W, 3) RGB uint8
        masks:  (T, H, W) uint8 in {0, 255}
        returns: (T, H, W, 3) RGB uint8
        """
        T, H, W = masks.shape

        # Union bbox of all masked pixels across the clip.
        ys, xs = np.nonzero(masks.any(axis=0))
        if len(xs) == 0:
            return frames  # nothing to inpaint

        m = self.roi_margin
        x1 = max(0, int(xs.min()) - m)
        y1 = max(0, int(ys.min()) - m)
        x2 = min(W, int(xs.max()) + 1 + m)
        y2 = min(H, int(ys.max()) + 1 + m)
        # Round ROI to a multiple of 8 (ProPainter/flow friendly).
        x1 -= x1 % 8
        y1 -= y1 % 8
        x2 = min(W, x2 + (-x2 % 8))
        y2 = min(H, y2 + (-y2 % 8))
        logger.debug(f"ProPainter ROI: ({x1},{y1})-({x2},{y2}) of {W}x{H}, {T} frames")

        roi_frames = np.ascontiguousarray(frames[:, y1:y2, x1:x2, :])
        roi_masks = np.ascontiguousarray(masks[:, y1:y2, x1:x2])

        inpainted_fwd = self._inpaint_sequence(roi_frames, roi_masks)

        if self.color_match:
            # Check whether the scene has a large brightness transition across
            # the clip (e.g. dark→bright fog).  ProPainter's forward-only
            # optical-flow propagation bleeds dark-frame content into bright
            # frames.  When detected, run a second reversed pass so bright
            # frames fill from bright-context instead, then pick the fill that
            # better matches each frame's surrounding context.
            bw = self.border_width
            kernel = np.ones((bw * 2 + 1, bw * 2 + 1), np.uint8)

            def _border_lum(t: int) -> float:
                mb = (roi_masks[t] > 0).astype(np.uint8)
                if mb.max() == 0:
                    return 0.0
                dil = cv2.dilate(mb, kernel)
                border = (dil > 0) & (mb == 0)
                return float(roi_frames[t][border].mean()) if border.any() else 0.0

            border_lums = [_border_lum(t) for t in range(T)]
            lum_range = max(border_lums) - min(border_lums)

            if lum_range > 60:
                # Large lighting transition detected — run ProPainter reversed.
                logger.debug(
                    f"ProPainter: brightness range {lum_range:.0f} > 60, "
                    "running bidirectional pass to fix dark→bright fill."
                )
                inpainted_rev = self._inpaint_sequence(
                    roi_frames[::-1], roi_masks[::-1]
                )[::-1]

                # Per frame: use whichever fill is closer to the border context.
                inpainted_roi = inpainted_fwd.copy()
                for t in range(T):
                    mb = (roi_masks[t] > 0)
                    if not mb.any():
                        continue
                    bl = border_lums[t]
                    fwd_diff = abs(bl - float(inpainted_fwd[t][mb].mean()))
                    rev_diff = abs(bl - float(inpainted_rev[t][mb].mean()))
                    if rev_diff < fwd_diff:
                        inpainted_roi[t] = inpainted_rev[t]
            else:
                inpainted_roi = inpainted_fwd

            # Final mild mean shift to remove any residual tint.
            inpainted_roi = self._mean_shift(inpainted_roi, roi_frames, roi_masks)
        else:
            inpainted_roi = inpainted_fwd

        # Paste the inpainted ROI back into a copy of the originals.
        out = frames.copy()
        out[:, y1:y2, x1:x2, :] = inpainted_roi[: len(out)]
        return out
