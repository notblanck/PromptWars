"""Local FastAPI dashboard, synthetic runs and mission artifact downloads."""

import logging
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

from floodr.config import SampleSettings
from floodr.ingest.sample import generate_sample, sample_inputs
from floodr.inputs import InputError, mapping, read_json
from floodr.pipeline import MISSION_ID, MissionOptions, run_mission
from floodr.viz.report import STATIC

LOGGER = logging.getLogger(__name__)
_DOWNLOADS = {
    "video": "video/webm", "csv": "text/csv", "geojson": "application/geo+json",
    "map": "application/geo+json", "plan": "application/json", "trace": "application/x-ndjson",
    "report": "text/html", "accuracy": "application/json", "accuracy_plot": "image/png",
}
_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


class DemoRequest(BaseModel):
    """The web API runs only the bundled synthetic sample."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["synthetic"]


def create_app(output_root: Path | str = "outputs", *, resources: Path | None = None) -> FastAPI:
    """Create the application with access to a single configured output directory."""
    root = Path(output_root).resolve()
    app = FastAPI(title="Floodr", version="1.0.0", redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])
    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")
    mission_lock = Lock()

    def directory(identifier: str) -> Path:
        target = root / identifier
        if MISSION_ID.fullmatch(identifier) is None or target.is_symlink() or not target.is_dir():
            raise HTTPException(404, "Mission not found.")
        return target

    def within(target: Path, relative: str) -> Path:
        resolved = (target / relative).resolve()
        if not resolved.is_relative_to(target) or not resolved.is_file():
            raise HTTPException(404, "Artifact not found.")
        return resolved

    def manifest(target: Path) -> dict:
        try:
            path = within(target, "manifest.json")
            data = mapping(read_json(path, 64 * 1024), "Manifest")
            if data.get("id") != target.name or data.get("schema_version") != 1:
                raise InputError("Invalid mission ID or schema")
            return data
        except (InputError, OSError):
            raise HTTPException(404, "Mission not found.") from None

    def artifact(target: Path, summary: dict, name: str) -> Path:
        files = summary.get("files")
        relative = files.get(name) if isinstance(files, dict) else None
        if name not in _DOWNLOADS or not isinstance(relative, str):
            raise HTTPException(404, "Artifact not found.")
        return within(target, relative)

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={
            "Content-Security-Policy": _CSP, "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        })

    @app.get("/api/missions")
    def list_missions() -> dict:
        missions: list[dict] = []
        if root.is_dir():
            candidates = [item for item in root.iterdir()
                          if MISSION_ID.fullmatch(item.name) and not item.is_symlink() and item.is_dir()]
            for candidate in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    missions.append(manifest(candidate))
                except HTTPException:
                    continue
                if len(missions) == 50:
                    break
        return {"missions": missions}

    @app.get("/api/missions/{identifier}")
    def get_mission(identifier: str) -> dict:
        target = directory(identifier)
        summary = manifest(target)
        try:
            return {"summary": summary,
                    "map": read_json(artifact(target, summary, "map"), 24 * 1024 * 1024),
                    "plan": read_json(artifact(target, summary, "plan"), 8 * 1024 * 1024)}
        except (InputError, OSError):
            raise HTTPException(404, "Mission results could not be read.") from None

    @app.post("/api/missions", status_code=201)
    def start_mission(body: DemoRequest, request: Request) -> dict:
        origin = request.headers.get("origin")
        expected = f"{request.url.scheme}://{request.url.netloc}"
        if origin is not None and origin != expected:
            raise HTTPException(403, "Run missions from the local Floodr dashboard.")
        if not mission_lock.acquire(blocking=False):
            raise HTTPException(409, "A synthetic mission is already running.")
        try:
            bundle = root / ".sample" / "synthetic_floodr_v1"
            if not bundle.is_dir():
                generate_sample(bundle, SampleSettings())
            target = root / f"synthetic-{uuid4().hex[:10]}"
            run_mission(sample_inputs(bundle), target, MissionOptions(synthetic_demo=True, resources=resources))
            return {"id": target.name}
        except (InputError, OSError) as error:
            LOGGER.error("Synthetic mission failed (%s)", type(error).__name__)
            raise HTTPException(500, "The synthetic mission could not be generated.") from None
        finally:
            mission_lock.release()

    @app.get("/api/missions/{identifier}/downloads/{name}")
    def download(identifier: str, name: str, inline: bool = False) -> FileResponse:
        target = directory(identifier)
        path = artifact(target, manifest(target), name)
        return FileResponse(path, media_type=_DOWNLOADS[name], filename=path.name,
                            content_disposition_type="inline" if inline and name == "video" else "attachment",
                            headers={"X-Content-Type-Options": "nosniff"})

    return app


def serve(root: Path, port: int, *, resources: Path | None = None) -> None:
    """Run a loopback-only prototype service."""
    import uvicorn

    uvicorn.run(create_app(root, resources=resources), host="127.0.0.1", port=port)
