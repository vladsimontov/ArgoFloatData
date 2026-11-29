"""The app's st.Page objects, registered at startup so pages can link to
each other without importing the app module."""

PAGES = {}


def page(name):
    return PAGES.get(name)
