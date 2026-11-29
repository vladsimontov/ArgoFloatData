"""WOA23, GLODAP and CANYON-B references (the reference parquets are committed)."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from argoui import canyonb, reference


def test_woa_cell_snaps_to_centers():
    assert reference.woa_cell(39.7, 5.2) == (39.5, 5.5)
    assert reference.woa_cell(-0.1, 359.9) == (-0.5, -0.5)
    assert reference.woa_cell(90, -180) == (89.5, -179.5)


def test_woa_profile_point_read():
    prof = reference.woa_profile("TEMP", *reference.woa_cell(22.75, -158.0))
    assert prof is not None and len(prof) > 30
    assert {"depth", "val", "sd", "pres"}.issubset(prof.columns)
    assert prof["val"].iloc[0] > prof["val"].iloc[-1]       # warm surface, cold depths


def test_glodap_near_ocean_station_papa():
    g = reference.glodap_near("TEMP", 50.0, -145.0)
    assert g is not None and (g["km"] <= 100).all() and len(g) > 1000
    assert g["pres"].is_monotonic_increasing


def test_match_woa_statistics():
    prof = pd.DataFrame({"pres": [0.0, 1000.0], "val": [10.0, 0.0], "sd": [1.0, 1.0]})
    df = pd.DataFrame({"pres": [0.0, 500.0, 1000.0, 2000.0], "value": [10.5, 6.5, -0.5, 1.0]})
    m = reference.match_woa(df, prof, (0.5, 0.5))
    assert m.n == 3 and np.isnan(m.residual[3])
    # residuals 0.5, 1.5, -0.5 against a 1.0 spread: two of three inside the band
    assert m.median == pytest.approx(0.5) and m.within_band == pytest.approx(2 / 3)


def test_match_bottles_deep_crossover():
    df = pd.DataFrame({"pres": np.arange(0, 2000, 5.0)})
    df["value"] = 2.0 + 0.001 * df["pres"]
    bottles = pd.DataFrame({"pres": [100.0, 1800.0], "val": [2.0, 3.6], "year": [1990, 2005],
                            "month": [3, 9], "km": [10.0, 50.0]})
    m = reference.match_bottles(df, bottles)
    assert m.n_deep == 1 and m.deep_median == pytest.approx(0.21, abs=0.02)


def test_canyonb_reproduces_the_published_check_value():
    weights = canyonb.fetch_weights("NO3", tempfile.mkdtemp())
    if weights is None:
        pytest.skip("CANYON-B weights could not be fetched (offline)")
    year = 2014 + (np.datetime64("2014-12-09T08:45") - np.datetime64("2014-01-01T00:00")) \
        / np.timedelta64(1, "D") / 365.0
    v = canyonb.predict("NO3", [year], [17.6], [-24.3], [180.0], [16.0], [36.1], [104.0],
                        weights)
    assert abs(v[0] - 17.91522) < 2e-3


def test_decimal_years_match_the_reference_convention():
    y = reference.decimal_years(pd.to_datetime(["2014-12-09T08:45"]))
    expected = 2014 + (np.datetime64("2014-12-09T08:45") - np.datetime64("2014-01-01")) \
        / np.timedelta64(1, "D") / 365.0
    assert y[0] == pytest.approx(expected)
