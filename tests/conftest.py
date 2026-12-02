import os
from pathlib import Path

# Test modules reference data via relative paths such as "test_data/1ubq.pdb",
# and several load them at import time. Switch to the tests directory before
# collection so tests work no matter where pytest is launched from.
os.chdir(Path(__file__).parent)
