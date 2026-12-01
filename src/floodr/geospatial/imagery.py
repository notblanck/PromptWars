"""Read optional GeoTIFF pairs while preserving grid and nodata metadata."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioError
from rasterio.windows import Window

from floodr.inputs import InputError, is_synthetic, local_file

_MAX_READ_BYTES = 64 * 1024 * 1024
_TIFF_HEADERS = {b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"}


@dataclass(frozen=True)
class RasterInfo:
    """Source grid and coverage of a georeferenced raster."""

    width: int
    height: int
    bands: int
    crs: str
    transform: tuple[float, ...]
    bounds: tuple[float, float, float, float]
    synthetic: bool


@dataclass(frozen=True)
class RasterLayer:
    """A masked bands-by-rows-by-columns array and its source grid metadata."""

    info: RasterInfo
    data: np.ma.MaskedArray
    window: Window


@dataclass(frozen=True)
class ImageryPaths:
    """An aligned before/after image pair with optional aligned SAR bands."""

    before: Path
    after: Path
    before_sar: Path | None = None
    after_sar: Path | None = None

    def __post_init__(self) -> None:
        if (self.before_sar is None) != (self.after_sar is None):
            raise InputError("Provide both before and after SAR files")


def load_raster(path: Path, *, window: Window | None = None) -> RasterLayer:
    """Load a GeoTIFF window or a small full raster, masking nodata pixels."""
    source = local_file(path)
    with source.open("rb") as handle:
        if path.suffix.lower() not in {".tif", ".tiff"} or handle.read(4) not in _TIFF_HEADERS:
            raise InputError(f"Expected a GeoTIFF: {path.name!r}")

    try:
        # Read internal georeferencing only and skip scanning unrelated sidecars.
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO"):
            with rasterio.open(source, driver="GTiff") as dataset:
                transform = dataset.transform
                bounds = tuple(dataset.bounds)
                if (
                    dataset.crs is None
                    or not all(map(math.isfinite, transform[:6]))
                    or not all(map(math.isfinite, bounds))
                    or not math.isfinite(transform.determinant)
                    or transform.determinant == 0
                ):
                    raise InputError(f"GeoTIFF requires a CRS and a finite, invertible grid: {path.name!r}")
                full_window = Window(0, 0, dataset.width, dataset.height)
                selection = full_window if window is None else window
                if (
                    any(not math.isfinite(value) or value % 1 for value in selection.flatten())
                    or not 0 <= selection.col_off < selection.col_off + selection.width <= dataset.width
                    or not 0 <= selection.row_off < selection.row_off + selection.height <= dataset.height
                ):
                    raise InputError("Raster window must use whole pixels inside the source grid")
                # Include one byte per sample for the nodata mask.
                item_sizes = [np.dtype(dtype).itemsize + 1 for dtype in dataset.dtypes]
                read_bytes = selection.width * selection.height * sum(item_sizes)
                largest_block = max(
                    (rows * cols * size for (rows, cols), size in zip(dataset.block_shapes, item_sizes)),
                    default=0,
                )
                if not largest_block or max(read_bytes, largest_block) > _MAX_READ_BYTES:
                    raise InputError("Raster read exceeds the memory limit; use a smaller window or tiled GeoTIFF")

                meta = RasterInfo(
                    width=dataset.width,
                    height=dataset.height,
                    bands=dataset.count,
                    crs=dataset.crs.to_string(),
                    transform=tuple(transform[:6]),
                    bounds=bounds,
                    synthetic=is_synthetic(path, dataset.tags().get("synthetic", "").lower() == "true")
                    or is_synthetic(source),
                )
                return RasterLayer(meta, dataset.read(window=selection, masked=True), selection)
    except InputError:
        raise
    except (RasterioError, ValueError) as error:
        raise InputError(f"Could not read GeoTIFF {path.name!r}: {error}") from error


def inspect_imagery(paths: ImageryPaths) -> dict[str, RasterInfo]:
    """Check alignment across inputs and verify that each GeoTIFF can read pixels."""
    sources = {"before": paths.before, "after": paths.after}
    if paths.before_sar is not None and paths.after_sar is not None:
        sources.update(before_sar=paths.before_sar, after_sar=paths.after_sar)
    layers = {
        role: load_raster(path, window=Window(0, 0, 1, 1)).info
        for role, path in sources.items()
    }
    before = layers["before"]
    reference = (before.width, before.height, before.crs, before.transform)
    for role, info in layers.items():
        if (info.width, info.height, info.crs, info.transform) != reference:
            raise InputError(f"{role} GeoTIFF must use the same pixel grid and CRS as before")
    if before.bands != layers["after"].bands:
        raise InputError("The before and after image band counts must match")
    if "before_sar" in layers and any(layers[role].bands != 1 for role in ("before_sar", "after_sar")):
        raise InputError("Each optional SAR GeoTIFF must have exactly one band")
    return layers
