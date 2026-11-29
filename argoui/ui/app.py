"""App shell: page config, theme, deep links and navigation."""

import os

import streamlit as st

from .. import config
from . import about, compare, explore, fleet, float_view, nav, services, theme
from .state import K, apply_deep_links


def main():
    st.set_page_config(page_title="Argo Float Data Explorer: BGC, Core & Deep Argo profiles",
                       page_icon=config.FAVICON if os.path.exists(config.FAVICON) else "🌊",
                       layout="wide", initial_sidebar_state="auto")
    scheme = "dark" if theme.palette().dark else "light"
    if os.path.exists(config.LOGO[scheme]):
        # icon_image is what the header shows while the sidebar is closed (phones)
        st.logo(config.LOGO[scheme], size="large", icon_image=config.ICON[scheme])
    theme.install()
    cat = services.catalog()
    if cat is None:
        st.error(f"No index found in `{services.root()}`.\n\nRun the pipeline first:\n"
                 "```\npython sync_bgc_subset.py --root ./argo_local --budget-gb 5\n"
                 "python build_crosswalk.py --root ./argo_local\n```")
        st.stop()
    apply_deep_links(cat)
    ss = st.session_state
    n = len(ss.get(K.COMPARE, []))
    open_wmo = ss.get(K.OPEN)
    pages = {
        "explore": st.Page(explore.render, title="Explore floats",
                           icon=":material/travel_explore:", default=True),
        # listed right under Explore once a float is open, like a breadcrumb
        "float": st.Page(float_view.render, title=f"Float {open_wmo}" if open_wmo else
                         "Float", icon=":material/sensors:", url_path="float",
                         visibility="visible" if open_wmo else "hidden"),
        "compare": st.Page(compare.render, title=f"Compare floats ({n})" if n else
                           "Compare floats", icon=":material/compare_arrows:",
                           url_path="compare"),
        "fleet": st.Page(fleet.render, title="Fleet overview",
                         icon=":material/monitoring:", url_path="fleet"),
        "about": st.Page(about.render, title="About & data API", icon=":material/info:",
                         url_path="about"),
    }
    nav.register(pages)
    current = st.navigation(list(pages.values()))
    if ss.pop(K.GOTO, False) and open_wmo:
        nav.go_float(open_wmo)          # a callback opened a float last run
    current.run()
