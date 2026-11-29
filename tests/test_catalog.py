"""The index: date parsing, type labels, search and whole-array statistics."""

import numpy as np
import pandas as pd

from argoui import fleetstats
from argoui.catalog import (Catalog, Query, exact_sensor_model, floats_near,
                            parse_argo_dates, search)

TODAY = pd.Timestamp("2026-11-28")


def tiny_catalog():
    floats = pd.DataFrame({
        "wmo": [1001, 1002, 1003, 1004],
        "dac": ["aoml", "coriolis", "aoml", "csiro"],
        "data_kind": ["core", "bgc", "core", "bgc"],
        "is_deep": [False, False, True, False],
        "launch_date": ["20260701000000", "20261125120000", "20100101000000", None],
        "last_date": [20261120000000.0, 20261127000000.0, 20200101000000.0, np.nan],
        "last_lat": [38.0, 39.5, -40.0, np.nan],
        "last_lon": [5.0, 4.0, 160.0, np.nan],
        "n_profiles": [40, 2, 300, 0],
        "platform_type": ["APEX", "PROVOR", "SOLO_D", "ARVOR"],
        "parameters": ["PRES TEMP PSAL", "PRES TEMP PSAL DOXY CHLA", "PRES TEMP PSAL", ""],
        "pi_name": ["Steve RISER", "Xavier ANDRE", "DEAN ROEMMICH", "n/a"],
        "project_name": ["US ARGO PROJECT", "Argo France", "US ARGO PROJECT", ""],
    })
    sensors = pd.DataFrame({
        "wmo": ["1001", "1001", "1002", "1003", "1004"],
        "dac": ["aoml", "aoml", "coriolis", "aoml", "csiro"],
        "sensor": ["CTD_TEMP", "CTD_PRES", "CTD_TEMP", "CTD_TEMP", "CTD_TEMP"],
        "sensor_model": ["SBE41CP", "DRUCK", "SBE41CP", "SBE61", None],
        "sensor_serial_no": ["17106", "P41308-22EU002", "8844", "5801", ""],
        "float_serial_no": ["F-1", "F-1", "AI2600-17106", "S-3", "X"],
        "pi_name": ["Steve RISER", "Steve RISER", "Xavier ANDRE", "DEAN ROEMMICH", "n/a"],
        "project_name": ["US ARGO PROJECT"] * 2 + ["Argo France", "US ARGO PROJECT", ""],
    })
    return Catalog.from_frames(floats, sensors, "2026-11-28T00:00:00Z")


def test_argo_dates_parse_strings_floats_and_junk():
    s = parse_argo_dates(["20261120123045", 20261120123045.0, "20261120", None, "nan", ""])
    assert s.iloc[0] == pd.Timestamp("2026-11-20 12:30:45")
    assert s.iloc[1] == pd.Timestamp("2026-11-20 12:30:45")
    assert s.iloc[2] == pd.Timestamp("2026-11-20")
    assert s.iloc[3:].isna().all()
    assert str(s.dtype) == "datetime64[ns]"


def test_type_labels_and_options():
    c = tiny_catalog()
    assert c.floats.loc["1003", "type"] == "Core · Deep"
    assert c.floats.loc["1002", "type"] == "BGC"
    assert c.float_types == ("BGC", "Core", "Core · Deep")
    assert "SBE61" in c.sensor_models and "DRUCK" in c.sensor_models


def test_lookup_ignores_filters_and_says_what_matched():
    c = tiny_catalog()
    res = search(c, Query(text="17106", float_type="BGC", active_only=True), TODAY)
    # a sensor serial on 1001 and a float serial on 1002 both contain 17106
    assert res["wmo"].tolist() == ["1001", "1002"]
    hits = dict(zip(res["wmo"], res["matched on"]))
    assert hits["1001"] == "SBE41CP · 17106"
    assert hits["1002"] == "float s/n AI2600-17106"


def test_lookup_is_case_insensitive_substring():
    res = search(tiny_catalog(), Query(text="p41308-22eu"), TODAY)
    assert res["wmo"].tolist() == ["1001"]


def test_browse_filters_combine():
    c = tiny_catalog()
    assert search(c, Query(active_only=True), TODAY)["wmo"].tolist() == ["1001", "1002"]
    assert search(c, Query(active_only=False, float_type="Core · Deep"),
                  TODAY)["wmo"].tolist() == ["1003"]
    assert search(c, Query(active_only=False, sensor_model="SBE41CP"),
                  TODAY)["wmo"].tolist() == ["1001", "1002"]
    assert search(c, Query(active_only=False, pi_values=frozenset({"DEAN ROEMMICH"})),
                  TODAY)["wmo"].tolist() == ["1003"]


def test_near_sorts_by_distance_and_adds_km():
    c = tiny_catalog()
    res = search(c, Query(active_only=False, near=(39.0, 5.0, 500.0)), TODAY)
    assert res["wmo"].tolist() == ["1002", "1001"]      # ~102 km, then ~111 km
    assert res["km away"].is_monotonic_increasing
    assert set(floats_near(c, 39.0, 5.0, 500).index) == {"1001", "1002"}


def test_result_columns_status_and_sensor_models():
    res = search(tiny_catalog(), Query(active_only=False), TODAY)
    row = res.set_index("wmo").loc["1001"]
    assert row["status"] == "active" and row["sensor_models"] == "DRUCK, SBE41CP"
    assert res.set_index("wmo").loc["1003", "status"] == "inactive"
    assert res.set_index("wmo").loc["1004", "status"] == "unknown"


def test_sensor_model_typed_into_the_box_is_recognised():
    assert exact_sensor_model(tiny_catalog(), "sbe61") == "SBE61"
    assert exact_sensor_model(tiny_catalog(), "17106") is None


def test_churn_showcase_and_history():
    c = tiny_catalog()
    new, silent = fleetstats.weekly_churn(c, TODAY)
    assert new["wmo"].tolist() == ["1002"]
    assert silent.empty
    picks, pool = fleetstats.showcase_picks(c, TODAY)
    assert picks["bgc"] == "1002" and picks["long"] == "1003" and pool == ["1001", "1002"]
    hist = fleetstats.fleet_history(c)
    assert set(hist["wmo"]) == {"1001", "1002", "1003"}


def test_pi_activity_and_top_n():
    from argoui.people import pi_directory
    c = tiny_catalog()
    _labels, groups = pi_directory(c.sensors["pi_name"])
    by_pi, by_proj = fleetstats.pi_activity(c, groups, TODAY, days=None)
    assert by_pi.loc["Dean Roemmich", "Core · Deep"] == 1
    assert by_proj.loc["US ARGO PROJECT"].sum() == 2
    top = fleetstats.top_n(by_proj, 10, "Core · Deep")
    assert top.index.tolist() == ["US ARGO PROJECT"]


def test_real_index_loads_and_searches(cat):
    assert len(cat.floats) > 20000
    assert set(cat.float_types) == {"BGC", "BGC · Deep", "Core", "Core · Deep"}
    res = search(cat, Query(), cat.floats["last"].max())
    assert 2000 < len(res) < 10000          # the live array, roughly 4,000 floats
    assert {"wmo", "type", "status", "lat", "lon"}.issubset(res.columns)


def test_filters_match_values_padded_in_the_meta_files():
    c = tiny_catalog()
    padded = c.sensors.assign(sensor_model=c.sensors["sensor_model"].replace("SBE61", "SBE61 "),
                              dac=c.sensors["dac"].replace("aoml", " aoml"))
    c2 = Catalog.from_frames(c.floats.drop(columns=["type", "launch", "last"]), padded)
    assert "SBE61" in c2.sensor_models          # the menu shows the stripped name
    assert search(c2, Query(active_only=False, sensor_model="SBE61"),
                  TODAY)["wmo"].tolist() == ["1003"]
    assert search(c2, Query(active_only=False, dac="aoml"),
                  TODAY)["wmo"].tolist() == ["1001", "1003"]
