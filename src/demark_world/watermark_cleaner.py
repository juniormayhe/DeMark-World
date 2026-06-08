from src.demark_world.cleaner.e2fgvi_hq_cleaner import E2FGVIHDCleaner, E2FGVIHDConfig
from src.demark_world.cleaner.iopaint_cleaner import IOPaintCleaner
from src.demark_world.cleaner.lama_cleaner import LamaCleaner
from src.demark_world.cleaner.propainter_cleaner import ProPainterCleaner
from src.demark_world.schemas import CleanerType, DIFFUSION_CLEANER_TYPES
from src.demark_world.utils.devices_utils import is_bf16_supported

# iopaint model name for each per-frame CleanerType.
IOPAINT_MODEL_NAMES = {
    CleanerType.MAT: "mat",
    CleanerType.MIGAN: "migan",
    CleanerType.FCF: "fcf",
    CleanerType.SD_INPAINT: "runwayml/stable-diffusion-inpainting",
    CleanerType.POWERPAINT: "Sanster/PowerPaint-V1-stable-diffusion-inpainting",
}

DEFAULT_INPAINT_PROMPT = "clean photorealistic background, no logo, no watermark"


class WaterMarkCleaner:
    def __new__(
        cls,
        cleaner_type: CleanerType,
        enable_torch_compile: bool = True,
        use_bf16: bool = is_bf16_supported(),
        prompt: str = "",
    ):
        if cleaner_type == CleanerType.LAMA:
            return LamaCleaner()
        elif cleaner_type == CleanerType.E2FGVI_HQ:
            e2fgvi_hq_config = E2FGVIHDConfig(
                enable_torch_compile=enable_torch_compile, use_bf16=use_bf16
            )
            return E2FGVIHDCleaner(config=e2fgvi_hq_config)
        elif cleaner_type == CleanerType.PROPAINTER:
            return ProPainterCleaner()
        elif cleaner_type in IOPAINT_MODEL_NAMES:
            is_diffusion = cleaner_type in DIFFUSION_CLEANER_TYPES
            mm_kwargs = {}
            if is_diffusion:
                # Fit SD / PowerPaint into 16 GB.
                mm_kwargs = {"low_mem": True, "disable_nsfw": True}
            return IOPaintCleaner(
                model_name=IOPAINT_MODEL_NAMES[cleaner_type],
                prompt=(prompt or DEFAULT_INPAINT_PROMPT) if is_diffusion else "",
                is_diffusion=is_diffusion,
                **mm_kwargs,
            )
        else:
            raise ValueError(f"Invalid cleaner type: {cleaner_type}")
