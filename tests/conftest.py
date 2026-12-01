"""Small generated mission shared by the ingest tests."""

from pathlib import Path

import pytest

from floodr.config import SampleSettings
from floodr.ingest.sample import generate_sample


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Exercise the same generator a user runs from the CLI."""
    return generate_sample(tmp_path_factory.mktemp("floodr") / "synthetic_bundle", SampleSettings())
