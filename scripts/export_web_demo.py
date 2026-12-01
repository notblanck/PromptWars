"""Build the public Vercel demo from a fresh, local synthetic mission."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from floodr.config import SampleSettings
from floodr.ingest.sample import generate_sample, sample_inputs
from floodr.inputs import read_json
from floodr.pipeline import MissionOptions, run_mission
from floodr.viz.report import write_html_report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Publish only the bundled synthetic results and dashboard."""
    # Always generate the source in an isolated directory to avoid uploading field data.
    with TemporaryDirectory(prefix="floodr-web-") as temporary:
        work = Path(temporary)
        sample = generate_sample(work / "synthetic_sample", SampleSettings())
        mission = run_mission(sample_inputs(sample), work / "synthetic-demo", MissionOptions(
            synthetic_demo=True, resources=ROOT / "configs" / "resources.yaml",
        ))
        summary = read_json(mission / "manifest.json", 64 * 1024)
        files = summary["files"]
        map_data = read_json(mission / files["map"], 2 * 1024 * 1024)
        plan = read_json(mission / files["plan"], 2 * 1024 * 1024)
        destination = ROOT / "public"
        destination.mkdir(exist_ok=True)
        for filename in files.values():
            target = destination / "demo" / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(mission / filename, target)
        write_html_report(destination / "index.html", summary, map_data, plan, hosted=True)
        print(f"Public synthetic dashboard and downloads saved to {destination}")


if __name__ == "__main__":
    main()
