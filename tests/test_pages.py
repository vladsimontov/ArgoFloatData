"""Every page and every per-float section, driven through Streamlit's AppTest.

Pages are rendered on their own with AppTest.from_function; flows that cross
pages (a lookup that opens a float, a deep link) run the real entry point,
since AppTest follows st.switch_page."""

from streamlit.testing.v1 import AppTest

from conftest import BGC_FLOAT, CORE_FLOAT, REPO, SHORT_FLOAT, needs

COMPARE_FLOAT = ("4903662", "dac/bodc/4903662/4903662_Sprof.nc")


def explore_script():
    from argoui.ui import explore
    explore.render()


def float_script():
    from argoui.ui import float_view
    float_view.render()


def fleet_script():
    from argoui.ui import fleet
    fleet.render()


def about_script():
    from argoui.ui import about
    about.render()


def compare_script():
    from argoui.ui import compare
    compare.render()


def run(script, **state):
    at = AppTest.from_function(script, default_timeout=300)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def app(**state):
    at = AppTest.from_file(str(REPO / "argo_dashboard.py"), default_timeout=300)
    for k, v in state.items():
        at.session_state[k] = v
    return at


def open_float(wmo, section, **state):
    return run(float_script, open_wmo=wmo, float_tab=section, **state)


def charts(at):
    return at.get("plotly_chart")


def captions(at):
    return " ".join(str(c.value) for c in at.caption)


# ------------------------------------------------------------------ pages --
def test_explore_browse_view():
    at = run(explore_script)
    assert any(str(m.value).startswith("#### Matches ·") for m in at.markdown)
    text = captions(at)
    assert "click one to open it" in text and "tick a row's checkbox" in text
    assert not [s for s in at.selectbox if s.key == "wmo_pick"]   # no separate picker


def test_explore_dead_end_names_the_sensor_model():
    at = run(explore_script, q_box="sbe61")
    assert "is a sensor model" in " ".join(str(i.value) for i in at.info)


def test_float_page_without_a_float():
    at = run(float_script)
    assert [t.value for t in at.title] == ["Float"]
    assert "No float is open" in " ".join(str(i.value) for i in at.info)


def test_fleet_page_scopes_and_type_ranking():
    at = run(fleet_script)
    assert [t.value for t in at.title] == ["Fleet overview"]
    assert any("Most active principal investigators" in str(m.value) for m in at.markdown)
    at = run(fleet_script, fleet_who_scope="All time", fleet_who_type="Core · Deep")
    assert any("Largest float deployers of all time (Core · Deep)" in str(m.value)
               for m in at.markdown)


def test_about_page():
    at = run(about_script)
    assert [t.value for t in at.title] == ["About this tool and the data"]
    assert any("10.17882/42182" in str(m.value) for m in at.markdown)


def test_compare_needs_two_floats():
    at = run(compare_script, cmp_list=["7901065"])
    assert "Name at least two floats" in " ".join(str(i.value) for i in at.info)


@needs(BGC_FLOAT, COMPARE_FLOAT)
def test_compare_two_floats():
    at = run(compare_script, cmp_list=["7901065", "4903662"])
    assert len(at.dataframe) >= 1 and len(charts(at)) == 2
    assert any("7901065 vs 4903662" in str(m.value) for m in at.markdown)


# ---------------------------------------------------------- opening floats --
@needs(SHORT_FLOAT)
def test_a_lookup_naming_one_float_opens_its_page():
    at = app(q_box="4903932")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.value for t in at.title] == ["Float 4903932"]
    assert at.session_state["open_wmo"] == "4903932"


def test_a_lookup_naming_several_floats_stays_on_the_results():
    at = app(q_box="SBE61")        # a serial fragment many floats share
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.value for t in at.title] == ["Argo Float Data Explorer"]


@needs(BGC_FLOAT)
def test_old_and_new_deep_links_open_the_float_page():
    at = app()
    at.query_params["wmo"] = "7901065"
    at.query_params["var"] = "PSAL"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.value for t in at.title] == ["Float 7901065"]
    assert at.session_state["float_tab"] == "Profile & Trend"
    assert at.selectbox(key="param_pick").value == "PSAL"


# --------------------------------------------------------------- sections --
@needs(BGC_FLOAT)
def test_every_section_renders_for_a_bgc_float():
    from argoui.ui.float_view import SECTIONS
    for section in SECTIONS:
        if section == "Tech":
            continue                      # needs the tech file from the network
        at = open_float("7901065", section)
        assert at.session_state["float_tab"] == section
        assert [t.value for t in at.title] == ["Float 7901065"]


@needs(COMPARE_FLOAT)
def test_profile_with_every_reference_layer():
    # 4903662 sits in the Gulf Stream, where WOA23, GLODAP and CANYON-B all apply
    at = open_float("4903662", "Profile & Trend", param_pick="NITRATE",
                    woa_overlay=True, glodap_overlay=True, canyonb_overlay=True)
    text = captions(at)
    assert "WOA23 climatology, 1° cell" in text and "float minus climatology median" in text
    assert "GLODAP bottles within 100 km" in text and "deep crossover" in text
    assert "CANYON-B PREDICTION" in text
    assert len(charts(at)) == 3          # profile, depth-time section, time series
    assert any(b.label == "Download comparison (CSV)" for b in at.get("download_button"))


@needs(COMPARE_FLOAT)
def test_temperature_deep_crossover_matches_the_validated_value():
    at = open_float("4903662", "Profile & Trend", param_pick="TEMP", glodap_overlay=True)
    assert "where water varies least) -0.016" in captions(at)


@needs(BGC_FLOAT)
def test_black_sea_float_explains_missing_references():
    # its nitrate is real-time only, so the Adjusted view has nothing to show
    at = open_float("7901065", "Profile & Trend", param_pick="NITRATE",
                    woa_overlay=True, glodap_overlay=True)
    assert "No finite points" in " ".join(str(w.value) for w in at.warning)
    at = open_float("7901065", "Profile & Trend", param_pick="NITRATE",
                    data_view="Real-time (R)", woa_overlay=True, glodap_overlay=True)
    text = captions(at)
    assert "No WOA23 climatology at this float's grid cell" in text
    assert "No GLODAP bottle samples" in text


@needs(CORE_FLOAT)
def test_core_deep_float_profile_and_ts():
    at = open_float("5906932", "Profile & Trend", woa_overlay=True)
    assert "float minus climatology median" in captions(at)
    at = open_float("5906932", "T-S")
    assert len(charts(at)) == 1


@needs(BGC_FLOAT)
def test_widget_choices_survive_switching_sections():
    at = open_float("7901065", "Profile & Trend", woa_overlay=True, param_pick="PSAL")
    at.session_state["float_tab"] = "Overview"
    at.run()
    at.session_state["float_tab"] = "Profile & Trend"
    at.run()
    assert not at.exception
    assert at.toggle(key="woa_overlay").value is True
    assert at.selectbox(key="param_pick").value == "PSAL"


@needs(SHORT_FLOAT)
def test_every_section_renders_for_the_fixture_float():
    # the committed fixture float, so this runs in CI too: a section crash
    # (like a variable another section used to define) fails the build
    from argoui.ui.float_view import SECTIONS
    for section in SECTIONS:
        at = open_float("4903932", section)
        assert at.session_state["float_tab"] == section
    at = open_float("4903932", "Profile & Trend", woa_overlay=True, glodap_overlay=True)
    assert "WOA23 climatology, 1° cell" in captions(at)
    assert len(charts(at)) >= 2


@needs(SHORT_FLOAT)
def test_raw_stride_clamps_to_a_short_record():
    # 4903932 has 3 cycles; a hardcoded default stride of 10 used to exceed
    # the widget's max_value and kill the section before it drew
    at = open_float("4903932", "Raw")
    nth = [n for n in at.number_input if n.label == "Every Nth cycle"]
    assert nth and nth[0].value == 3


@needs(SHORT_FLOAT)
def test_tech_section_with_a_cached_tech_file():
    at = open_float("4903932", "Tech")
    assert any(m.label == "Technical parameters" for m in at.metric)
