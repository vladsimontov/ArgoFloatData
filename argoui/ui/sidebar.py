"""Sidebar pieces shared by the Explore and float pages."""

import pandas as pd
import streamlit as st

from .. import config
from . import services
from .state import K, open_float, toggle_watch


def watchlist(cat):
    wl = st.session_state.get(K.WATCH, [])
    if not wl:
        return
    sb = st.sidebar
    sb.markdown("**Watchlist**", help="Carried in the page URL, so a bookmark keeps "
                                      "the list. Green means reporting, red means the "
                                      "float has stopped.")
    for w in list(wl):
        status = cat.status(w, services.today())
        dot = {"active": ":green[●]", "inactive": ":red[●]"}.get(status, ":gray[●]")
        r = cat.row(w)
        last = r["last"] if r is not None else pd.NaT
        c1, c2 = sb.columns([5, 1])
        c1.button(f"{dot} {w}" + (f" · {last:%Y-%m-%d}" if pd.notna(last) else ""),
                  key=f"watch_open_{w}", on_click=open_float, args=(w,), width="stretch",
                  help="Open this float. The date is its last reported profile.")
        c2.button("✕", key=f"watch_del_{w}", on_click=toggle_watch, args=(w,),
                  help="Remove from the watchlist.")


def footer():
    st.sidebar.divider()
    st.sidebar.caption(
        f"Data: International Argo Program, [CC BY 4.0]({config.CC_BY_URL}), "
        f"[doi:10.17882/42182]({config.ARGO_DOI_URL}) · "
        f"[Data API]({config.API_DOCS_URL}) · [Report a bug]({config.NEW_ISSUE_URL})")
