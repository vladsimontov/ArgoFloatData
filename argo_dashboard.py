#!/usr/bin/env python3
"""Argo Float Data Explorer: search the global Argo array and explore any float.

Run:  streamlit run argo_dashboard.py -- --root ./argo_local

The app lives in the argoui package; this file is the entry point Streamlit
Community Cloud deploys.
"""

import os
import sys

# the package sits beside this file; make it importable however the script is
# launched (streamlit run, AppTest under `python -m pytest`, or AppTest under
# the bare `pytest` console script, which does not put the cwd on sys.path)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from argoui.ui.app import main  # noqa: E402

main()
