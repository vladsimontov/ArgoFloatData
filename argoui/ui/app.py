"""App shell: page config, theme, deep links and navigation."""

import os

import streamlit as st

from .. import config
from . import about, compare, explore, fleet, nav, services, theme
from .state import K, apply_deep_links


def main():
    st.set_page_config(page_title="Argo Float Data Explorer: BGC, Core & Deep Argo profiles",
                       page_icon="🌊", layout="wide", initial_sidebar_state="expanded")
    if os.path.exists(config.LOGO_PATH):
        st.logo(config.LOGO_PATH, size="large")
    theme.install()
    cat = services.catalog()
    if cat is None:
        st.error(f"No index found in `{services.root()}`.\n\nRun the pipeline first:\n"
                 "```\npython sync_bgc_subset.py --root ./argo_local --budget-gb 5\n"
                 "python build_crosswalk.py --root ./argo_local\n```")
        st.stop()
    apply_deep_links(cat)
    n = len(st.session_state.get(K.COMPARE, []))
    pages = {
        "explore": st.Page(explore.render, title="Explore floats",
                           icon=":material/travel_explore:", default=True),
        "compare": st.Page(compare.render, title=f"Compare floats ({n})" if n else
                           "Compare floats", icon=":material/compare_arrows:",
                           url_path="compare"),
        "fleet": st.Page(fleet.render, title="Fleet overview",
                         icon=":material/monitoring:", url_path="fleet"),
        "about": st.Page(about.render, title="About & data API", icon=":material/info:",
                         url_path="about"),
    }
    nav.register(pages)
    st.navigation(list(pages.values())).run()
