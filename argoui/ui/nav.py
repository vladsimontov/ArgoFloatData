"""The app's st.Page objects, kept per session so pages can link to each
other without importing the app module. (A module-level dict would be shared
by every visitor's session, and the Compare page title carries a per-session
count.)"""

import streamlit as st

_KEY = "_nav_pages"


def register(pages):
    st.session_state[_KEY] = pages


def page(name):
    return st.session_state.get(_KEY, {}).get(name)
