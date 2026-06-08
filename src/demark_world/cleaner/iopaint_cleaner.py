from loguru import logger

import cv2
import numpy as np

from src.demark_world.iopaint.const import DEFAULT_MODEL_DIR
from src.demark_world.iopaint.download import cli_download_model, scan_models
from src.demark_world.iopaint.model_manager import ModelManager
from src.demark_world.iopaint.schema import HDStrategy, InpaintRequest
from src.demark_world.utils.devices_utils import get_device

# Thin generic wrapper over iopaint (https://github.com/Sanster/IOPaint).
# Any iopaint model (GAN: lama/mat/migan/fcf; diffusion: SD/PowerPaint/...) can
# be driven through the same per-frame call.


class IOPaintCleaner:
    def __init__(
        self,
        model_name: str,
        prompt: str = "",
        is_diffusion: bool = False,
        sd_steps: int = 25,
        sd_strength: float = 1.0,
        **mm_kwargs,
    ):
        self.model = model_name
        self.device = get_device()

        # Diffusion model wrappers (sd/sdxl/powerpaint/brushnet) read these keys
        # via direct dict access, so all must be present. Defaults tuned for 16 GB
        # (text encoder on CPU, low-mem attention). Caller mm_kwargs win.
        if is_diffusion:
            diffusion_defaults = {
                "no_half": False,
                "low_mem": True,
                "disable_nsfw": True,
                # CPU text-encoder offload breaks SDPA attention; keep on GPU
                # (SD1.5 is small, fits 16 GB).
                "sd_cpu_textencoder": False,
                "local_files_only": False,
                "cpu_offload": False,
            }
            mm_kwargs = {**diffusion_defaults, **mm_kwargs}

        # Download the weights if iopaint can't find them locally.
        scanned_models = scan_models()
        if self.model not in [it.name for it in scanned_models]:
            logger.info(f"{self.model} not found in {DEFAULT_MODEL_DIR}, downloading...")
            cli_download_model(self.model)

        self.model_manager = ModelManager(name=self.model, device=self.device, **mm_kwargs)

        if is_diffusion:
            # CROP strategy inpaints a high-res crop AROUND the masked region, so
            # the diffusion model completes it from the surrounding context.
            self.inpaint_request = InpaintRequest(
                prompt=prompt,
                negative_prompt="logo, watermark, text, blurry, distorted",
                hd_strategy=HDStrategy.CROP,
                hd_strategy_crop_margin=196,
                hd_strategy_crop_trigger_size=800,
                sd_steps=sd_steps,
                sd_strength=sd_strength,
                sd_keep_unmasked_area=True,
            )
        else:
            self.inpaint_request = InpaintRequest()

    def clean(self, input_image: np.ndarray, watermark_mask: np.ndarray) -> np.ndarray:
        inpaint_result = self.model_manager(input_image, watermark_mask, self.inpaint_request)
        inpaint_result = cv2.cvtColor(inpaint_result, cv2.COLOR_BGR2RGB)
        return inpaint_result
