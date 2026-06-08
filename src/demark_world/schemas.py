from enum import StrEnum


class CleanerType(StrEnum):
    LAMA = "lama"
    E2FGVI_HQ = "e2fgvi_hq"
    # Stronger per-frame iopaint engines
    MAT = "mat"
    MIGAN = "migan"
    FCF = "fcf"
    SD_INPAINT = "sd_inpaint"
    POWERPAINT = "powerpaint"
    # Temporally-consistent video inpainting
    PROPAINTER = "propainter"


# Per-frame image inpainters (use the LAMA-style frame-by-frame path in core.run).
IMAGE_CLEANER_TYPES = {
    CleanerType.LAMA,
    CleanerType.MAT,
    CleanerType.MIGAN,
    CleanerType.FCF,
    CleanerType.SD_INPAINT,
    CleanerType.POWERPAINT,
}

# Diffusion engines need a prompt + CROP strategy.
DIFFUSION_CLEANER_TYPES = {
    CleanerType.SD_INPAINT,
    CleanerType.POWERPAINT,
}
