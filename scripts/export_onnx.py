"""Export a trusted local Ultralytics detection checkpoint to ONNX on CPU."""

import argparse
from os import link
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from floodr.inputs import local_file


def main() -> int:
    """Export fixed or dynamic ONNX shapes without remote model downloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--dynamic", action="store_true")
    args = parser.parse_args()
    if args.checkpoint.suffix.lower() != ".pt" or args.output.suffix.lower() != ".onnx":
        parser.error("provide a local .pt input and a new .onnx output")
    if not 32 <= args.image_size <= 1280 or args.image_size % 32:
        parser.error("image size must be a multiple of 32 from 32 to 1280")
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists")
    from ultralytics import YOLO

    checkpoint = local_file(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / checkpoint.name
        copyfile(checkpoint, staged)
        result = Path(YOLO(str(staged), task="detect").export(
            format="onnx", device="cpu", imgsz=args.image_size, opset=17,
            dynamic=args.dynamic, simplify=False,
        ))
        link(result, args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
