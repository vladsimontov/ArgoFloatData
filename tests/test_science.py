"""Pure science helpers."""

import numpy as np
import pandas as pd

from argoui.science import (binned_median, climate_band, haversine_km, mann_kendall_sen,
                            nearest_per_cycle, ocean_basin, section_grid, stat_profile,
                            with_seasons, years_since_epoch)


def test_haversine_one_degree_of_latitude():
    assert abs(haversine_km(0, 0, 1, 0) - 111.19) < 0.1
    assert np.allclose(haversine_km(0, 0, np.array([0, 0]), np.array([0, 180])),
                       [0, np.pi * 6371.0088])


def test_regions():
    assert climate_band(-20) == "Tropical (S)"
    assert ocean_basin(39, 5) == "Mediterranean Sea"
    assert ocean_basin(30, -40) == "North Atlantic"
    assert ocean_basin(-65, 10) == "Southern Ocean"


def test_sen_slope_recovers_a_linear_trend():
    t = np.arange(20, dtype=float)
    y = 0.5 * t + np.sin(t) * 0.01
    r = mann_kendall_sen(t, y)
    assert abs(r["sen"] - 0.5) < 0.01 and r["p"] < 0.001 and r["n"] == 20
    assert mann_kendall_sen([0, 1, 2], [1, 2, 3]) is None


def test_years_since_epoch_is_resolution_independent():
    times = pd.to_datetime(["2000-01-01", "2010-01-01"])
    for unit in ("ns", "us", "s"):
        y = years_since_epoch(times.as_unit(unit))
        assert abs((y[1] - y[0]) - 10.0) < 0.01


def test_binned_median_centers():
    s = binned_median([1, 9, 12, 19, np.nan], [1.0, 3.0, 10.0, 20.0, 5.0], 10)
    assert s.to_dict() == {5.0: 2.0, 15.0: 15.0}


def float_frame():
    rows = []
    for cyc, day in ((1, "2024-01-15"), (2, "2024-07-15"), (3, "2025-01-15")):
        for p in (5.0, 9.0, 100.0):
            rows.append(dict(cycle=cyc, time=pd.Timestamp(day), pres=p, value=cyc + p / 100,
                             lat=-30.0, lon=10.0))
    return pd.DataFrame(rows)


def test_nearest_level_per_cycle():
    near = nearest_per_cycle(float_frame(), 8.0, 3.0)
    assert near["pres"].tolist() == [9.0, 9.0, 9.0]
    assert nearest_per_cycle(float_frame(), 50.0, 3.0).empty


def test_seasons_flip_in_the_southern_hemisphere():
    near, hemi = with_seasons(nearest_per_cycle(float_frame(), 8.0, 3.0))
    assert hemi == "S"
    assert near["season"].tolist() == ["Summer", "Winter", "Summer"]


def test_section_grid_and_stat_profile():
    pgrid, times, Z = section_grid(float_frame(), n_p=10)
    assert Z.shape == (10, 3) and len(times) == 3
    cen, mean, std = stat_profile(np.r_[0:100], np.r_[0:100] * 2.0, nbins=10)
    assert len(cen) == 10 and np.allclose(mean, cen * 2.0, atol=2.0)


def test_undated_samples_never_reach_a_trend():
    df = float_frame()
    df.loc[df["cycle"] == 2, "time"] = pd.NaT
    near = nearest_per_cycle(df, 8.0, 3.0)
    assert near["cycle"].tolist() == [1, 3]
    assert np.isfinite(years_since_epoch(near["time"])).all()
