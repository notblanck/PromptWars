# Floodr implementation plan

1. **Foundation and data** — package, YAML settings, logging, synthetic input generation and local validation.
2. **Detection and video analytics** — configurable CPU YOLO, offline schematic detector, tracking, annotated video, CSV/GeoJSON, benchmarking and ONNX export.
3. **Georeferencing** — calibrated pixel-to-ground projection, known-point comparison, synthetic noise study and accuracy reports.
4. **Damage and geospatial analysis** — before/after evidence, building indicators, cached OSM-compatible context, blocked roads and feasible routes.
5. **Response agents** — specialist agents, shared evidence, ranked priorities, constrained inventory allocation and optional provider narration.
6. **Visualization and API** — Leaflet dashboard, mission endpoints, artifact downloads and a standalone offline report.
7. **Polish** — one-command CPU demo, clean-install and browser verification, and project documentation.

The synthetic demo verifies the implementation end to end. Real field evaluation needs survey data, camera calibration and a model suited to the observed scene.
