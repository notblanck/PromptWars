"""Verify raster data, metadata, source alignment, and read limits."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

from floodr.geospatial.imagery import ImageryPaths, inspect_imagery, load_raster
from floodr.ingest.sample import sample_inputs
from floodr.inputs import InputError


def test_sample_rasters_show_a_synthetic_change(sample_dir: Path) -> None:
    paths = sample_inputs(sample_dir).imagery
    assert paths is not None
    assert paths.before_sar is not None and paths.after_sar is not None
    before, after = load_raster(paths.before), load_raster(paths.after)
    before_sar, after_sar = load_raster(paths.before_sar), load_raster(paths.after_sar)
    assert before.info == after.info
    assert before.info.synthetic and before.info.crs == "EPSG:32631"
    assert before.data.shape == after.data.shape == (3, 80, 120)
    assert before_sar.data.shape == (1, 80, 120)
    assert np.count_nonzero(after_sar.data == 24) > np.count_nonzero(before_sar.data == 24)


def test_geotiff_window_masks_nodata_and_preserves_tag(tmp_path: Path) -> None:
    path = tmp_path / "tagged.tif"
    with rasterio.open(
        path, "w", driver="GTiff", width=2, height=2, count=1, dtype="uint8",
        crs="EPSG:32631", transform=Affine(1, 0, 1, 0, -1, 2), nodata=0,
    ) as raster:
        raster.write(np.array([[[0, 2], [3, 4]]], dtype="uint8"))
        raster.update_tags(synthetic="true")
    result = load_raster(path, window=Window(0, 0, 2, 1))
    assert result.data.shape == (1, 1, 2)
    assert result.data.mask.tolist() == [[[True, False]]]
    assert result.info.synthetic


def test_geo_pair_requires_aligned_grid(sample_dir: Path, tmp_path: Path) -> None:
    paths = sample_inputs(sample_dir).imagery
    assert paths is not None
    misplaced = tmp_path / "shifted.tif"
    with rasterio.open(paths.after) as source:
        profile = source.profile.copy()
        profile["transform"] = Affine(1, 0, 100, 0, -1, 100)
        with rasterio.open(misplaced, "w", **profile) as target:
            target.write(source.read())
    with pytest.raises(InputError, match="same pixel grid and CRS"):
        inspect_imagery(replace(paths, after=misplaced))


def test_optional_sar_requires_both_files(sample_dir: Path) -> None:
    paths = sample_inputs(sample_dir).imagery
    assert paths is not None
    with pytest.raises(InputError, match="both before and after SAR"):
        ImageryPaths(paths.before, paths.after, before_sar=paths.before_sar)


def test_rejects_large_full_raster_but_allows_window(tmp_path: Path) -> None:
    path = tmp_path / "large.tif"
    with rasterio.open(
        path, "w", driver="GTiff", width=10_000, height=10_000, count=1,
        dtype="uint8", crs="EPSG:32631", transform=Affine(1, 0, 1, 0, -1, 2),
        tiled=True, sparse_ok=True,
    ):
        pass
    with pytest.raises(InputError, match="memory limit"):
        load_raster(path)
    assert load_raster(path, window=Window(0, 0, 5, 5)).data.shape == (1, 5, 5)
    with pytest.raises(InputError, match="whole pixels inside"):
        load_raster(path, window=Window(-1, 0, 5, 5))
