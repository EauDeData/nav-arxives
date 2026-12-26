"""The toy archive, built once per test run."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="session")
def toy(tmp_path_factory):
    from arxives.toy import open_toy, write_toy

    return open_toy(write_toy(tmp_path_factory.mktemp("toy")))
