"""Exercise mission publication, the local API and downloadable artifacts."""

import asyncio
import csv
import json
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from floodr.api.app import create_app
from floodr.detection.detector import Image
from floodr.ingest.sample import sample_inputs
from floodr.inputs import InputError
from floodr.pipeline import MissionOptions, run_mission
from floodr.viz.report import write_html_report


@pytest.fixture
def anyio_backend() -> str:
    """Use the same event-loop backend as the local Uvicorn service."""
    return "asyncio"


@asynccontextmanager
async def api_client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """Use in-process ASGI, including in sandboxes that block socket wakeups."""
    async def tick() -> None:
        while True:
            await asyncio.sleep(0.01)

    keep_awake = None
    reader, writer = socket.socketpair()
    try:
        with reader, writer:
            writer.send(b"x")
    except PermissionError:
        # Allow Starlette's real threadpool callbacks to be collected without a network socket.
        keep_awake = asyncio.create_task(tick())
    try:
        transport = httpx.ASGITransport(app=app)
        async with asyncio.timeout(30), httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
    finally:
        if keep_awake is not None:
            keep_awake.cancel()
            with suppress(asyncio.CancelledError):
                await keep_awake


@pytest.fixture(scope="module")
def published(sample_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Publish the expected offline result through the real mission pipeline."""
    root = tmp_path_factory.mktemp("offline-missions")
    return run_mission(sample_inputs(sample_dir), root / "synthetic-demo", MissionOptions(
        synthetic_demo=True, frame_stride=3,
    ))


def test_offline_mission_exports_real_artifacts(published: Path) -> None:
    summary = json.loads((published / "manifest.json").read_text())
    files = summary["files"]
    assert summary["frames"] == 48 and summary["analyzed_frames"] == 17
    assert summary["objects"] == {"person": 1, "vehicle": 1, "building": 3}
    assert summary["accuracy"]["count"] == summary["expected_controls"] == 4
    assert summary["accuracy"]["mean_m"] < 1 and summary["accuracy"]["passed"]
    assert summary["roads"]["blocked"] >= 1
    assert summary["detection_records"] == summary["mapped_records"] == 85
    assert all((published / name).is_file() for name in files.values())

    exported = json.loads((published / files["geojson"]).read_text())
    with (published / files["csv"]).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(exported["features"]) == 85
    assert len({item["track_id"] for item in rows if item["object_class"] == "person"}) == 1
    item = exported["features"][0]
    assert item["geometry"]["coordinates"] == [item["properties"]["longitude"],
                                                item["properties"]["latitude"]]
    assert item["properties"]["source"] == "synthetic_color_detector"

    video = cv2.VideoCapture(str(published / files["video"]))
    try:
        assert video.isOpened()
        assert sum(1 for _ in iter(lambda: video.grab(), False)) == 48
    finally:
        video.release()


def test_failed_validation_does_not_publish_partial_artifacts(sample_dir: Path, tmp_path: Path) -> None:
    inputs = sample_inputs(sample_dir)
    destination = tmp_path / "failure"
    with pytest.raises(InputError, match="Provide a local YOLO model"):
        run_mission(inputs, destination, MissionOptions())
    assert not destination.exists()


def test_mission_can_use_uav_only_and_a_replacement_segmenter(sample_dir: Path, tmp_path: Path) -> None:
    class DrySegmenter:
        def segment(self, frame: Image) -> Image:
            return np.zeros(frame.shape[:2], dtype=np.uint8)

    inputs = replace(sample_inputs(sample_dir), imagery=None)
    result = run_mission(inputs, tmp_path / "synthetic-uav-only",
                         MissionOptions(synthetic_demo=True, frame_stride=8), segmenter=DrySegmenter())
    summary = json.loads((result / "manifest.json").read_text())
    assert summary["affected_m2"] == 0
    assert summary["imagery"] == []
    assert summary["roads"] == {"open": 10, "degraded": 0, "blocked": 0}


@pytest.mark.anyio
async def test_serving_existing_results_and_secure_downloads(published: Path, tmp_path: Path) -> None:
    async with api_client(create_app(published.parent)) as client:
        dashboard = await client.get("/")
        assert "Mission overview" in dashboard.text
        assert "script-src 'self'" in dashboard.headers["content-security-policy"]
        listed = (await client.get("/api/missions")).json()["missions"]
        assert listed[0]["id"] == published.name
        base = "/api/missions/" + published.name
        data = (await client.get(base)).json()
        assert len(data["plan"]["zones"]) == 3
        assert any(item["properties"]["kind"] == "route" for item in data["map"]["features"])
        assert any(item["properties"]["damage"] != "none" for item in data["map"]["features"]
                   if item["properties"]["kind"] == "damage")
        csv_response = await client.get(base + "/downloads/csv")
        assert csv_response.headers["content-type"].startswith("text/csv")
        assert "attachment" in csv_response.headers["content-disposition"]
        video_url = base + "/downloads/video?inline=true"
        chunk = await client.get(video_url, headers={"Range": "bytes=0-127"})
        assert chunk.status_code == 206 and len(chunk.content) == 128
        assert "inline" in chunk.headers["content-disposition"]
        assert (await client.get(base + "/downloads/nonexistent")).status_code == 404
        secret = tmp_path / "outside.txt"
        secret.write_text("must be out of reach")
        escaping = published.parent / "escaping"
        escaping.mkdir()
        (escaping / "manifest.json").write_text(json.dumps({
            "id": "escaping", "schema_version": 1, "files": {"csv": "link.csv"},
        }))
        (escaping / "link.csv").symlink_to(secret)
        assert (await client.get("/api/missions/escaping/downloads/csv")).status_code == 404


@pytest.mark.anyio
async def test_api_can_run_demo_and_rejects_external_origins(tmp_path: Path) -> None:
    async with api_client(create_app(tmp_path)) as client:
        route = "/api/missions"
        assert (await client.post(route, json={"mode": "field"})).status_code == 422
        assert (await client.post(route, json={"mode": "synthetic", "path": "file"})).status_code == 422
        foreign = await client.post(route, json={"mode": "synthetic"},
                                    headers={"Origin": "https://example.invalid"})
        assert foreign.status_code == 403
        response = await client.post(route, json={"mode": "synthetic"})
        assert response.status_code == 201
        identifier = response.json()["id"]
        assert (await client.get(route + "/" + identifier)).json()["summary"]["frames"] == 48


def test_standalone_report_escapes_embedded_html(tmp_path: Path) -> None:
    output = tmp_path / "report.html"
    write_html_report(output, {}, {"features": []}, {"summary": "</script><img src=x onerror=alert(1)>"})
    data = output.read_text()
    assert '<script type="application/json" id="local-mission">' in data
    assert "</script><img" not in data
    assert "\\u003c/script\\u003e" in data
    assert '<script src="/assets/' not in data
