"""Command-line interface for generating and validating local mission inputs."""

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from floodr.config import load_settings
from floodr.geospatial.imagery import ImageryPaths
from floodr.ingest.mission import MissionInputs, validate_mission
from floodr.ingest.sample import generate_sample, sample_inputs
from floodr.inputs import InputError, integer

_DEFAULT_SAMPLE = Path("data/sample/synthetic_floodr_v1")
LOGGER = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and validate Floodr mission data offline.")
    parser.add_argument("--config", type=Path, metavar="YAML", help="optional YAML settings overrides")
    parser.add_argument("--verbose", action="store_true", help="write progress logs to stderr")
    commands = parser.add_subparsers(dest="command", required=True)

    sample = commands.add_parser("generate-sample", help="create a synthetic offline sample bundle")
    sample.add_argument("--output", type=Path, default=_DEFAULT_SAMPLE, metavar="DIRECTORY",
                        help=f"new sample directory (default: {_DEFAULT_SAMPLE})")

    validate = commands.add_parser("validate", help="decode and align UAV video, telemetry and imagery")
    mission = commands.add_parser("run", help="analyze a recording and write the mission artifacts")
    for parser_with_inputs in (validate, mission):
        parser_with_inputs.add_argument("--sample", type=Path, metavar="DIRECTORY", help="generated sample directory")
        parser_with_inputs.add_argument("--video", type=Path, help="local constant-frame-rate AVI, MP4, or MOV")
        parser_with_inputs.add_argument("--telemetry", type=Path, help="local CSV, JSON, or per-frame SRT")
        parser_with_inputs.add_argument("--camera", type=Path, help="camera calibration JSON")
        parser_with_inputs.add_argument("--before", type=Path, help="optional before-event GeoTIFF")
        parser_with_inputs.add_argument("--after", type=Path, help="optional after-event GeoTIFF")
        parser_with_inputs.add_argument("--before-sar", type=Path, help="optional before-event single-band SAR GeoTIFF")
        parser_with_inputs.add_argument("--after-sar", type=Path, help="optional after-event single-band SAR GeoTIFF")
    mission.add_argument("--output", type=Path, required=True, help="new mission output directory")
    mission.add_argument("--model", type=Path, help="trusted local Ultralytics .pt or ONNX model")
    mission.add_argument("--image-size", type=int, default=640, help="YOLO inference width/height")
    mission.add_argument("--confidence", type=float, default=0.25, help="YOLO confidence threshold")
    mission.add_argument("--frame-stride", type=int, default=1, help="analyze every Nth frame and the final frame")
    mission.add_argument("--context", type=Path, help="local roads, analysis zones and facilities GeoJSON")
    mission.add_argument("--resources", type=Path, help="local priority weights and facility inventory YAML")
    mission.add_argument("--controls", type=Path, help="surveyed control point CSV")
    mission.add_argument("--llm", action="store_true", help="opt in to cloud narration of aggregate facts")
    serve = commands.add_parser("serve", help="open the local dashboard and mission API")
    serve.add_argument("--output-root", type=Path, default=Path("outputs"))
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--resources", type=Path, help="synthetic mission inventory YAML")
    return parser


def _mission(args: argparse.Namespace) -> MissionInputs:
    files = (args.video, args.telemetry, args.camera)
    raster_paths = (args.before, args.after, args.before_sar, args.after_sar)
    if args.sample is not None:
        if any(path is not None for path in (*files, *raster_paths)):
            raise InputError("Use --sample by itself or specify the mission files")
        return sample_inputs(args.sample)
    if not all(files):
        raise InputError("Provide --video, --telemetry and --camera, or use --sample")

    imagery = None
    if any(raster_paths):
        if args.before is None or args.after is None:
            raise InputError("Optional imagery requires both --before and --after")
        imagery = ImageryPaths(*raster_paths)
    return MissionInputs(*files, imagery)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command and return an exit status for scripts and users."""
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    try:
        settings = load_settings(args.config)
        if args.command == "generate-sample":
            path = generate_sample(args.output, settings.sample)
            print(f"Synthetic sample generated in {path}")
        elif args.command == "validate":
            print(json.dumps(asdict(validate_mission(_mission(args), settings)), indent=2, allow_nan=False))
        elif args.command == "run":
            from floodr.pipeline import MissionOptions, run_mission

            result = run_mission(_mission(args), args.output, MissionOptions(
                synthetic_demo=args.sample is not None, model=args.model, image_size=args.image_size,
                confidence=args.confidence, frame_stride=args.frame_stride, context=args.context,
                resources=args.resources, controls=args.controls, use_llm=args.llm,
                timestamp_tolerance_ms=settings.timestamp_tolerance_ms,
            ))
            print(result)
        else:
            from floodr.api.app import serve

            serve(args.output_root, integer(args.port, "port", 1024, 65535), resources=args.resources)
    except (InputError, OSError) as error:
        LOGGER.error("%s", error)
        return 1
    return 0
