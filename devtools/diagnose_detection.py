"""Diagnostic: check whether the YOLO watermark detector fires on a video.

Usage:
    uv run python devtools/diagnose_detection.py <video_path> [num_samples]

Samples frames evenly across the video, runs the detector on each, and prints
per-frame detection / confidence / bbox plus a summary. Useful to confirm a
logo (e.g. Google Veo) is simply not recognized by watermark-best.pt.
"""

import sys
from pathlib import Path

# Allow running from anywhere: put repo root (parent of devtools/) on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.demark_world.utils.video_utils import VideoLoader
from src.demark_world.watermark_detector import DeMarkWorldDetector


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    video_path = Path(sys.argv[1]).expanduser().resolve()
    if not video_path.exists():
        print(f"Error: video not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    num_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    loader = VideoLoader(video_path)
    total = loader.total_frames
    print(f"Video: {video_path}")
    print(f"Resolution: {loader.width}x{loader.height} | fps: {loader.fps:.2f} | frames: {total}")
    print("-" * 60)

    detector = DeMarkWorldDetector()

    # Evenly spaced frame indices across the clip.
    sample_idxs = sorted({int(i * (total - 1) / max(num_samples - 1, 1)) for i in range(num_samples)})

    detected_count = 0
    for idx in sample_idxs:
        frames = loader.get_slice(idx, idx + 1)
        if not frames:
            print(f"frame {idx:>5}: (could not read)")
            continue
        result = detector.detect(frames[0])
        if result["detected"]:
            detected_count += 1
            print(
                f"frame {idx:>5}: DETECTED  conf={result['confidence']:.3f}  bbox={result['bbox']}"
            )
        else:
            print(f"frame {idx:>5}: none")

    print("-" * 60)
    print(f"Detected on {detected_count}/{len(sample_idxs)} sampled frames.")
    if detected_count == 0:
        print(
            "=> Detector recognizes nothing. The logo is not in watermark-best.pt's\n"
            "   training set. Use the manual-region option to remove it."
        )


if __name__ == "__main__":
    main()
