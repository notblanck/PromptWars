# Floodr

Floodr is an offline-first disaster assessment prototype for flood response. It combines UAV footage, calibrated per-frame telemetry, optional before/after imagery, and local map context to produce georeferenced tracks, flood and building indicators, and an evidence-backed resource plan. The FastAPI dashboard and the standalone Leaflet report both work without remote map tiles.

## Run the complete demo

Install Python 3.11 and the pinned dependencies from the project directory. The first install downloads packages. The default demo runs on CPU and works offline after setup.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python scripts/run_demo.py
```

The demo creates a new mission in `outputs/` and opens its standalone report. Use `--no-browser` in a shell or CI, and optionally pass `--output outputs/synthetic-my-run` to choose a new directory. The offline HTML contains the imagery toggle, map, metrics, priority explanations, and accuracy summary. For the interactive local service and downloads, run:

```sh
python -m floodr serve --resources configs/resources.yaml
```

Open [the local dashboard](http://127.0.0.1:8000/) and select an existing mission or use **Run synthetic mission**. The API runs the bundled synthetic preset. Process field inputs with the CLI, then place the result in the served output directory to review it in the dashboard. The payload and file download routes are documented at [the local OpenAPI page](http://127.0.0.1:8000/docs).

| Output | Contents |
| --- | --- |
| `*_annotated.webm` | BGR footage with detection boxes, track IDs, frame time and count HUD |
| `*_detections.csv`, `*_detections.geojson` | Per-frame boxes, model confidence, source, timestamp, position and stable ID |
| `*_map.geojson` | Latest mapped tracks, before/after water, affected area, zones, damage indicators, facilities and routes |
| `*_response_plan.json`, `*_agents.jsonl` | Ranked risks, evidence, assignments, remaining inventory, unmet needs, and per-agent evidence trace |
| `*_report.html` | Self-contained Leaflet report |
| `georef_eval/` | Control-point residuals, accuracy metrics, and a synthetic pose-noise plot |

The default mission uses a schematic detector, fictional camera poses and sample control points, simulated RGB and SAR imagery, and fictional road/facility data and population estimates. Each result records provenance. Model scores produced by the schematic detector indicate matching sample colors. The pretrained model path uses actual model scores.


## Validate only the offline inputs

The full demo generates this sample if needed. For ingestion-only checks on a fresh workspace, run:

```sh
python -m floodr --config configs/default.yaml generate-sample
python -m floodr --verbose validate --sample data/sample/synthetic_floodr_v1
```

On Windows, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell. On any platform, `python -m floodr --help` and `python -m floodr validate --help` show the available commands. Place `--config` and `--verbose` before the subcommand.

The default sample has 48 frames at 12 FPS, runs for four seconds, and includes two RGB and two single-band SAR proxy GeoTIFFs. The video contains a drawn person, a vehicle and buildings in a schematic flood scene. The telemetry and calibration are fictional. The projected rasters depict the same schematic scene, and the SAR proxies use two simulated intensity values. Every generated file uses a `synthetic_` prefix. The video includes a visible label, the telemetry and calibration contain a synthetic flag, and the GeoTIFFs carry a synthetic tag in addition to the bundle manifest.

The generator only creates new directories. To generate a second sample, use `generate-sample --output data/sample/synthetic_trial`. Use `sample.include_sar: false` in YAML to omit the SAR proxy pair. Generated input bundles and outputs are local artifacts ignored by Git.

## Validate a recording

```sh
python -m floodr validate \
  --video /path/to/flight.mp4 \
  --telemetry /path/to/flight.csv \
  --camera /path/to/calibration.json \
  --before /path/to/before.tif \
  --after /path/to/after.tif
```

### Video and telemetry

Supply a constant-frame-rate MP4, MOV or AVI and UTF-8 telemetry. Record one sample per decoded frame, in order. The CSV header and JSON array objects use these same fields.

| Field | Meaning |
| --- | --- |
| `frame_index` | Zero-based integer, starting at 0 with no gaps |
| `timestamp_s` | Seconds elapsed from the first video frame |
| `latitude_deg`, `longitude_deg` | UAV GNSS latitude and longitude in WGS 84 decimal degrees |
| `altitude_agl_m` | Height above local ground in meters |
| `altitude_msl_m` | Height above mean sea level in meters, using a consistent vertical datum |
| `yaw_deg` | World-referenced optical heading in degrees, clockwise from true north |
| `pitch_deg` | 0° at the horizon, negative toward the ground and −90° at nadir |
| `roll_deg` | Rotation about optical forward, positive when the image right edge rotates downward |
| `synthetic` | Optional boolean for simulated telemetry |

Use the camera's orientation after gimbal rotation. The SRT reader takes timestamps from the cue starts and requires one sequential, numbered cue per frame. Put telemetry in `[key: value]` fields inside each cue. The reader accepts `latitude`, `longitude` and `gb_yaw` / `gb_pitch` / `gb_roll` as aliases for the corresponding position and orientation fields. The altitude fields must explicitly provide `altitude_agl_m` and `altitude_msl_m`. Convert vendor-relative heights and any non-MSL vertical coordinates using the flight's reference information before importing. Verify that the gimbal angles follow the table's world-referenced convention. The generated bundle includes example CSV, JSON and SRT files.

Floodr matches records by frame index and checks elapsed time against the clip frame rate. The default tolerance is 20 ms or half a frame interval, whichever is smaller. SRT timestamps have millisecond precision. The video check uses decoder presentation timestamps where available; export a constant-frame-rate clip and matching sidecar if the original has variable frame timing. The loader limits telemetry to 16 MiB and 100,000 records and accepts video frames up to 4096 × 2160 pixels by area.

### Camera calibration

Supply JSON calibrated to the unrotated video's pixel dimensions. Pixel coordinates start at the top-left, with x increasing to the right and y downward. Use the lens and camera mode that produced the recording. For imagery that has already been undistorted, use the resulting calibration and an empty distortion array.

```json
{
  "image_width": 480,
  "image_height": 320,
  "fx_px": 400.0,
  "fy_px": 400.0,
  "cx_px": 239.5,
  "cy_px": 159.5,
  "distortion_coefficients": [],
  "synthetic": true
}
```

For physical calibration, replace `fx_px` and `fy_px` with `focal_length_mm`, `sensor_width_mm` and `sensor_height_mm`. Give active sensor dimensions that correspond to the image crop. Floodr converts to pixels using focal length × image pixels ÷ active sensor size on each axis. Supply distortion coefficients in OpenCV order `k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tau_x, tau_y`, with 0, 4, 5, 8, 12 or 14 entries.

### Satellite imagery

Include both `--before` and `--after` to add GeoTIFFs with internal CRS and grid metadata. Use the same CRS, dimensions, transform and band count for the pair. Add `--before-sar` and `--after-sar` for two single-band GeoTIFFs on the same grid. Phase 1 verifies alignment and reads a small pixel window from each file. The Python loader can also read a larger window with nodata masked. Pre-align the imagery before import when native acquisitions use different grids.

Validation prints JSON to stdout so it can be redirected to a file. Diagnostics and optional progress logs go to stderr. A failed validation returns a nonzero exit status.

## Run on field data

Install the optional model runtime in a separate Python 3.11 environment. This avoids installing both OpenCV wheel variants into one environment. On Linux and Windows with x86-64, install the CPU PyTorch wheels first, then Floodr with the detector extra. On other platforms, use the CPU-compatible PyTorch installation for that platform. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
python -m pip install -e '.[yolo]'
```

Place a trusted checkpoint on disk. Floodr accepts Ultralytics YOLO detection models in PT or ONNX format. The small `yolov8n-oiv7.pt` checkpoint includes building, person and vehicle classes. COCO-only checkpoints such as `yolov8n.pt` can supply people and vehicles. Building tracks require a model with a building label. Checkpoint acquisition is a separate one-time step. [Ultralytics Open Images models](https://docs.ultralytics.com/datasets/detect/open-images-v7/#open-images-v7-pretrained-models)

```sh
python -m floodr run \
  --video flight.mp4 --telemetry flight.csv --camera calibration.json \
  --model models/yolov8n-oiv7.pt --image-size 640 --frame-stride 2 \
  --before before.tif --after after.tif \
  --context data/cache/context.geojson --resources configs/field_resources.yaml \
  --controls surveyed_points.csv --output outputs/field-mission
```

`--before`/`--after`, `--context`, `--resources`, and `--controls` are optional. Reuse the video, telemetry and calibration formats in the validation section. The full imagery baseline needs three aligned RGB bands and a bounded study area. Crop large GeoTIFFs or preprocess them into tiles before running a mission. The loader validates an optional SAR pair. The baseline derives area and change from RGB, where it has explicit thresholds and nodata handling. When imagery is absent, the UAV baseline projects sampled blue-water contours to the ground.

To cache OpenStreetMap data, install the optional `osm` extra in an environment with Floodr's runtime. Use your study coordinates and local WGS 84 zone polygons. The command caches Overpass responses under `data/cache/osmnx` and writes a local FeatureCollection reusable offline. Real context needs zone polygons and population values supplied by your study. Use `null` for unknown values.

```sh
python -m pip install -e '.[osm]'
python scripts/cache_osm.py --latitude YOUR_LAT --longitude YOUR_LON --radius-m 500 \
  --zones survey_zones.geojson --output data/cache/context.geojson
```

Each context feature has a string `id` and a `kind`. Use `road` LineStrings with matching endpoint coordinates at junctions and an optional `oneway` flag, `facility` Points with a `name` and `facility_type`, and `zone` Polygons or MultiPolygons with a `name`, optional integer `population` and optional `vulnerability` between 0 and 1. The bundled context provides a complete, labeled example in `src/floodr/geospatial/sample/synthetic_context.geojson`. For a field inventory, copy the structure of `configs/resources.yaml`, set `synthetic: false`, and replace facility IDs and counts with the local inventory.

For positional accuracy, provide surveyed WGS 84 control measurements in a CSV with `frame_index,object_class,latitude,longitude` and optionally `track_id`. Supply a track ID when a frame contains multiple objects of the same class. Compare ground reference points to the same reference used by the projector, which is bottom-center for mobile objects and box center for buildings. The report includes mean, median, RMSE, P90, count, and whether the matched sample meets the 10 m mean target. Missing matches are reported as incomplete. A separate seeded synthetic simulation quantifies sensitivity to GNSS, pose and altitude noise.

## Optional cloud narration

The five agents rank and allocate through transparent Python rules by default. The risk formula combines weighted, normalized person count, building indicator, population, vulnerability and road accessibility. It uses a two-person saturation point, a 200-person population saturation point, and maximum access risk when there is no feasible route. Weights are editable in `configs/resources.yaml`. The planner sends only available inventory from reachable bases to dry staging and keeps unmet needs visible.

Set a provider key in the shell environment and enable `--llm` on `scripts/run_demo.py` or `floodr run` to add a short summary of the computed evidence. The provider receives aggregate counts and ranks, with no imagery, object coordinates or paths in the payload. The provider cannot change resource assignments or routes. The adapter selects the first configured provider in this order: Gemini (`GEMINI_API_KEY` or `GOOGLE_API_KEY`), OpenAI (`OPENAI_API_KEY`), then Anthropic (`ANTHROPIC_API_KEY`). Set `FLOODR_GEMINI_MODEL` to override the Gemini model. On provider errors, the rule-based summary stays available. Provider availability and pricing depend on the account. [Google AI Studio key setup](https://ai.google.dev/gemini-api/docs/api-key)

## CPU benchmark and ONNX export

```sh
python scripts/benchmark.py
python scripts/benchmark.py --model models/yolov8n-oiv7.pt --image-size 320
python scripts/export_onnx.py models/yolov8n-oiv7.pt \
  --output models/yolov8n-oiv7.onnx --image-size 320
python scripts/benchmark.py --model models/yolov8n-oiv7.onnx --image-size 320
```

The benchmark uses the synthetic clip as input and reports detector-only FPS, median and P90 latency, and peak process memory on Linux/macOS. The ONNX export uses a fixed image size by default. Select the same inference size for the exported model, or export with `--dynamic` for a variable-shape runtime. The ONNX artifact can be taken to a Jetson for conversion or deployment. Jetson performance needs a device benchmark.

## Architecture

```mermaid
flowchart LR
    A[UAV video and telemetry] --> B[Detection, tracking and annotations]
    C[Camera and pose] --> D[Ground projection]
    B --> D
    E[Before and after imagery] --> F[Water and change evidence]
    G[Roads, facilities, zones and inventory] --> H[Response agents]
    D --> H
    F --> H
    H --> I[Explained priorities and feasible assignments]
    D --> J[Detection exports and accuracy report]
    I --> K[FastAPI dashboard and offline HTML]
    J --> K
```

The detector adapter implements `Detector.detect` on one BGR frame. A swappable `WaterSegmenter.segment` produces a binary mask used by both imagery and UAV projection. To integrate a trained damage model from an aerial dataset, implement the `DamageModel.assess` contract and pass it to `run_mission(damage_model=...)`. Pass a trained water model as `run_mission(segmenter=...)`. The agent workflow consumes typed evidence, which keeps model-specific code out of route and allocation logic.

## Known limitations

- Verify real flight accuracy against surveyed control points. The projection assumes flat ground with known AGL or a supplied surface height. It does not correct rolling shutter, pose synchronization or terrain variation.
- Track IDs come from centroid association and can change at occlusions or crossings. The sample uses a nadir camera with a simple drawing. Field detection accuracy depends on view angle and model training data.
- Blue-water and RGB change thresholds need local calibration. Building damage levels are indicators of overlap and visible change for field verification. Population and vulnerability are explicit context inputs, with no default estimates for a field mission.
- Road routing respects one-way edges and skips blocked segments. Roads with 1–20% overlap are penalized, and roads at 20% or greater are blocked. Routes end at dry staging. Boat navigation, hospital admission capacity and live road conditions are outside the prototype.
- The local server binds on loopback and runs only the synthetic preset through POST. Use the standalone report to share a result. A production deployment needs authentication, data governance and job isolation.

## Evaluation evidence

```sh
python -m pytest --cov=floodr --cov-report=term-missing
```

| Criterion | How to verify |
| --- | --- |
| Code quality | Review the typed ingest, projection, detector and agent contracts, and trace the complete mission in `src/floodr/pipeline.py`. |
| Security | Inspect strict bounded inputs, typed API payloads, origin and host checks, path-bounded downloads, inert report data, and opt-in provider calls using environment variables. |
| Efficiency | Run the CPU benchmark. Mission processing streams frames and detection exports, skips inference on selected frames, and reads bounded imagery. YOLO and OSMnx are optional dependencies. |
| Testing | Run pytest for input validation, projection and noise cases, flood change, routing feasibility, resource accounting, mocked providers, API security and full artifact generation. |
| Accessibility | Run a synthetic mission in the dashboard with keyboard navigation, labeled map controls and textual priorities, status, and alternatives for key map results. |
| Problem statement alignment | Open the generated report for georeferenced UAV observations, flood and damage evidence, blocked roads, a constrained response plan, and the 10 m georeferencing evaluation. |

## Vercel demo

The public Vercel site serves a precomputed synthetic mission with the same Leaflet map, annotated video, accuracy summary and downloads. Refresh the hosted assets after changing the sample or dashboard:

```sh
python scripts/export_web_demo.py
```

The exporter generates fresh synthetic inputs and writes only public demo artifacts to `public/`. Vercel serves that directory without Python or API credentials. Run the Python CLI or local FastAPI service for mission processing and field data.
