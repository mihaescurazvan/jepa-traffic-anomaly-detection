import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def annotations():
    root = ROOT.parent / "third_party" / "Detection-of-Traffic-Anomaly" / "dataset"
    if not root.exists():
        pytest.skip("DoTA annotations are not available")
    return root
