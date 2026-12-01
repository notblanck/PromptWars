"""Generate and process the complete offline synthetic Floodr mission."""

import argparse
import json
import logging
import webbrowser
from pathlib import Path
from uuid import uuid4

from floodr.config import SampleSettings
from floodr.ingest.sample import generate_sample, sample_inputs
from floodr.inputs import InputError
from floodr.pipeline import MissionOptions, run_mission

_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Generate sample data, publish artifacts and open the standalone report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="only write and print result files")
    parser.add_argument("--output", type=Path, help="new mission output directory")
    parser.add_argument("--llm", action="store_true", help="opt in to cloud narration of aggregate facts")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    bundle = _ROOT / "data" / "sample" / "synthetic_floodr_v1"
    target = (args.output if args.output else _ROOT / "outputs" / f"synthetic-{uuid4().hex[:10]}").resolve()
    try:
        if not bundle.is_dir():
            generate_sample(bundle, SampleSettings())
        run_mission(sample_inputs(bundle), target, MissionOptions(
            synthetic_demo=True, resources=_ROOT / "configs" / "resources.yaml", use_llm=args.llm,
        ))
    except (InputError, OSError) as error:
        parser.exit(1, f"Floodr demo failed: {error}\n")
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    report = target / manifest["files"]["report"]
    print(f"Downloadable mission results: {target}")
    print(f"Offline mission report: {report}")
    if not args.no_browser:
        webbrowser.open(report.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
