"""Measure detector throughput, frame latency and process peak memory on CPU."""

import argparse
import json
import resource
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np

from floodr.detection.detector import SyntheticDetector, YoloDetector
from floodr.ingest.camera import load_camera
from floodr.ingest.sample import sample_inputs
from floodr.ingest.video import open_video


def main() -> int:
    """Benchmark a generated sample with the selected detector."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=Path("data/sample/synthetic_floodr_v1"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if args.warmup < 0 or not 32 <= args.image_size <= 1280 or args.image_size % 32:
        parser.error("Use a nonnegative warmup and image size divisible by 32, from 32 to 1280")
    inputs = sample_inputs(args.sample)
    measured: list[float] = []
    # Reserve stdout for JSON even when a model backend prints its startup diagnostics.
    with redirect_stdout(sys.stderr):
        detector = YoloDetector(args.model, args.image_size, 0.25) if args.model else SyntheticDetector()
        with open_video(inputs.video, load_camera(inputs.camera)) as (_, frames):
            for index, frame in enumerate(frames):
                start = perf_counter()
                detector.detect(frame)
                elapsed = perf_counter() - start
                if index >= args.warmup:
                    measured.append(elapsed)
    if not measured:
        parser.error("warmup must be shorter than the clip")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / (1024 ** 2 if sys.platform == "darwin" else 1024)
    print(json.dumps({
        "detector": detector.source, "synthetic_input": True, "device": "cpu",
        "checkpoint_format": args.model.suffix.lower() if args.model else None,
        "image_size": args.image_size if args.model else None,
        "measured_frames": len(measured), "detector_fps": round(len(measured) / sum(measured), 2),
        "median_latency_ms": round(float(np.median(measured)) * 1000, 3),
        "p90_latency_ms": round(float(np.percentile(measured, 90)) * 1000, 3),
        "peak_process_memory_mib": round(peak_mib, 1),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
