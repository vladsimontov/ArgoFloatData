"""Settings shared by every layer: endpoints, paths, and the app's fixed choices."""

import argparse
import os
import sys

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# WOA23 climatology and GLODAP bottle parquets ship in the repo under the
# data API folder, so on Streamlit Cloud reading them is a local disk read.
REFERENCE_DIR = os.path.join(REPO_DIR, "docs", "api")
ASSETS_DIR = os.path.join(REPO_DIR, "assets")
# a logo image cannot follow the theme by itself, so each theme has its own file
LOGO = {t: os.path.join(ASSETS_DIR, f"logo-{t}.svg") for t in ("light", "dark")}
ICON = {t: os.path.join(ASSETS_DIR, f"icon-{t}.svg") for t in ("light", "dark")}
FAVICON = os.path.join(ASSETS_DIR, "favicon.svg")

GDAC = os.environ.get("ARGO_GDAC", "https://data-argo.ifremer.fr").rstrip("/")
APP_URL = "https://argofloat.streamlit.app"
API_DOCS_URL = "https://vladsimontov.github.io/ArgoFloatData/api.html"
ISSUES_URL = os.environ.get(
    "ARGO_ISSUES_URL", "https://github.com/vladsimontov/ArgoFloatData/issues")
NEW_ISSUE_URL = ISSUES_URL.rstrip("/") + "/new"
ARGO_DOI_URL = "https://doi.org/10.17882/42182"
CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/"

# A float counts as active if it reported a profile within this many days.
# Floats surface about every 10 days, so this is several missed cycles; at 60
# days about 4,300 of the ~20,700 indexed floats are active, in line with the
# ~4,000 floats the Argo Program reports as the live array.
ACTIVE_DAYS = 60

# QC flags treated as usable: good, probably good, changed, estimated
GOOD_QC = ("1", "2", "5", "8")

COMPARE_MAX = 3

FLOAT_TYPES = ("Core", "Core · Deep", "BGC", "BGC · Deep")

# Preset spots for the location search: (lat, lon, radius_km). Chosen from the
# index rather than by hand: each held at least 8 active floats when picked,
# so a new user exploring never lands on empty water.
REGIONS = {
    "Mediterranean (western)": (39.0, 5.0, 500),
    "N Atlantic: Labrador Sea": (57.0, -52.0, 500),
    "N Atlantic: Irminger Sea": (60.0, -38.0, 500),
    "N Atlantic: Norwegian Sea": (67.0, 3.0, 500),
    "N Atlantic: Gulf Stream": (38.0, -70.0, 500),
    "N Atlantic: Sargasso Sea": (32.0, -64.0, 600),
    "N Atlantic: Azores": (36.5, -25.0, 500),
    "S Atlantic: Brazil-Malvinas": (-40.0, -50.0, 600),
    "S Atlantic: Benguela": (-30.0, 5.0, 600),
    "Pacific: subpolar N": (50.0, -145.0, 700),
    "Pacific: Gulf of Alaska": (55.0, -145.0, 600),
    "Pacific: California Current": (35.0, -125.0, 600),
    "Pacific: Station ALOHA": (22.75, -158.0, 600),
    "Pacific: equatorial": (0.0, -140.0, 800),
    "Pacific: Kuroshio": (35.0, 145.0, 600),
    "Pacific: Tasman Sea": (-40.0, 160.0, 600),
    "Indian: Arabian Sea": (15.0, 65.0, 600),
    "Indian: Bay of Bengal": (15.0, 88.0, 500),
    "Indian: Kerguelen": (-48.0, 70.0, 700),
    "Indian: Agulhas": (-35.0, 25.0, 600),
    "Southern Ocean: Drake Passage": (-58.0, -63.0, 700),
}
REGION_DEFAULT = "Mediterranean (western)"


def data_root(argv=None):
    """The local data directory: ``streamlit run app.py -- --root PATH``, else
    $ARGO_ROOT, else ./argo_local. It holds the committed index parquets and
    caches every file fetched from the GDAC."""
    argv = sys.argv if argv is None else argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--root", default=os.environ.get("ARGO_ROOT", "./argo_local"))
    known, _ = ap.parse_known_args(rest)
    return os.path.abspath(known.root)
