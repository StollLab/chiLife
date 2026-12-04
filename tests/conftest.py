import os
from pathlib import Path

import pytest


@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    # Test modules reference data via relative paths such as "test_data/1ubq.pdb",
    # and several load them at import time. Switch to the tests directory before
    # collection so tests work no matter where pytest is launched from. This runs
    # after pytest has resolved testpaths, which a module-level chdir would break,
    # and (trylast) after other plugins have made their output paths absolute.
    os.chdir(Path(__file__).parent)
