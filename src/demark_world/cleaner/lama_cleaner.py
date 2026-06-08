from src.demark_world.cleaner.iopaint_cleaner import IOPaintCleaner
from src.demark_world.configs import DEFAULT_WATERMARK_REMOVE_MODEL

# This codebase is from https://github.com/Sanster/IOPaint#, thanks for their amazing work!


class LamaCleaner(IOPaintCleaner):
    def __init__(self):
        super().__init__(model_name=DEFAULT_WATERMARK_REMOVE_MODEL)
