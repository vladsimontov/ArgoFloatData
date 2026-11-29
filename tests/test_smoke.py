"""Headless boot smoke test.

Runs the whole app once through Streamlit's AppTest. With no float open the
app makes no GDAC request, so this needs no network: it proves the app
imports and renders on this Python and dependency set. CI runs it on Linux +
Python 3.12 against the pinned requirements, i.e. the environment Streamlit
Community Cloud builds, so a bad wheel, a renamed Streamlit API or an
import-time crash fails the build instead of the live deployment.
"""

from streamlit.testing.v1 import AppTest

from conftest import REPO


def test_app_boots_without_exception():
    at = AppTest.from_file(str(REPO / "argo_dashboard.py"), default_timeout=180)
    at.run()
    # at.exception is an ElementList, empty (falsy) when the boot is clean
    assert not at.exception, f"App raised on boot: {[e.value for e in at.exception]}"
    assert [t.value for t in at.title] == ["Argo Float Data Explorer"]


def test_search_ui_renders():
    at = AppTest.from_file(str(REPO / "argo_dashboard.py"), default_timeout=180)
    at.run()
    assert at.text_input(key="q_box") is not None
    assert {"type_q", "model_q", "project_q", "pi_q", "dac_q"}.issubset(
        {s.key for s in at.selectbox})
    assert any(str(m.value).startswith("#### Matches") for m in at.markdown)
