"""Shared test setup.

The bare `pytest` console script (what CI runs) does not put the repo on
sys.path, so it is added here. The index parquets and the WOA23/GLODAP
reference parquets are committed, so tests that need only those always run;
tests that open a float's profile file skip unless it is cached locally
(argo_local/dac is gitignored).
"""

import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "argo_local"
FIXTURES = REPO / "tests" / "fixtures"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.environ["ARGO_ROOT"] = str(ROOT)

# CI has no float cache; the committed fixture float (profile, meta and tech
# files) fills it, at the same relative path the GDAC uses
for _src in FIXTURES.rglob("*.nc"):
    _dest = ROOT / _src.relative_to(FIXTURES)
    if not _dest.exists():
        _dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_src, _dest)

# fixture floats: a BGC float with nitrate, a deep core float, and a BGC float
# with only 3 cycles (fewer than the Raw section's default stride of 10)
BGC_FLOAT = ("7901065", "dac/coriolis/7901065/7901065_Sprof.nc")
CORE_FLOAT = ("5906932", "dac/aoml/5906932/5906932_prof.nc")
SHORT_FLOAT = ("4903932", "dac/coriolis/4903932/4903932_Sprof.nc")


def local(rel):
    return (ROOT / rel).exists()


def needs(*floats):
    missing = [w for w, rel in floats if not local(rel)]
    return pytest.mark.skipif(bool(missing), reason=f"profile files for {missing} are "
                                                    "not cached locally; run the sync")


@pytest.fixture(scope="session")
def cat():
    from argoui.catalog import Catalog
    c = Catalog.load(str(ROOT))
    assert c is not None, "the committed index parquets are missing"
    return c
