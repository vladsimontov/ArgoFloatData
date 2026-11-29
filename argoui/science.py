"""Small, pure ocean-science helpers: geography, trends, binning and seasons."""

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088
KM_TO_MI = 0.621371


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; any argument may be an array."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def climate_band(lat):
    a = abs(lat)
    band = ("Tropical" if a <= 23.5 else
            "Subtropical" if a <= 35 else
            "Temperate" if a <= 55 else
            "Subpolar" if a <= 66.5 else "Polar")
    return f"{band} ({'N' if lat >= 0 else 'S'})"


def ocean_basin(lat, lon):
    """Coarse basin from a position. Marginal seas first; boxes are approximate."""
    L = ((lon + 180) % 360) - 180
    if 40 <= lat <= 48 and 26.5 <= L <= 42:
        return "Black Sea"
    if 30 <= lat <= 47 and -6 <= L <= 36.5:
        return "Mediterranean Sea"
    if 12 <= lat <= 30 and 32 <= L <= 44:
        return "Red Sea"
    if 53 <= lat <= 66 and 10 <= L <= 30:
        return "Baltic Sea"
    if lat <= -60:
        return "Southern Ocean"
    if lat >= 66.5:
        return "Arctic Ocean"
    # the Atlantic's western edge steps along the Americas (very coarse)
    atl_w = -75 if lat < 9 else -85 if lat < 17 else -100
    if atl_w <= L <= 20:
        return "North Atlantic" if lat >= 0 else "South Atlantic"
    if 20 < L <= 146:
        return "Indian Ocean" if lat <= 25 else "North Pacific"
    return "North Pacific" if lat >= 0 else "South Pacific"


def region_label(lat, lon, sep=" · "):
    return f"{climate_band(lat)}{sep}{ocean_basin(lat, lon)}"


def format_position(lat, lon):
    lon = ((float(lon) + 180) % 360) - 180
    return (f"{abs(float(lat)):.2f}°{'N' if lat >= 0 else 'S'}, "
            f"{abs(lon):.2f}°{'E' if lon >= 0 else 'W'}")


def years_since_epoch(times):
    """Datetimes as fractional years since 1970, independent of the pandas
    datetime resolution (pandas 3 may parse to microseconds)."""
    ns = pd.DatetimeIndex(times).as_unit("ns").asi8.astype("float64")
    return ns / (365.25 * 24 * 3600 * 1e9)


def mann_kendall_sen(t_years, y):
    """Sen's slope (per year) and the Mann-Kendall p-value, or None (n < 4)."""
    t = np.asarray(t_years, float)
    y = np.asarray(y, float)
    n = len(y)
    if n < 4:
        return None
    i, j = np.triu_indices(n, 1)
    dt, dy = t[j] - t[i], y[j] - y[i]
    good = dt != 0
    sen = float(np.median(dy[good] / dt[good])) if good.any() else np.nan
    S = float(np.sum(np.sign(dy)))
    _, counts = np.unique(y, return_counts=True)
    tie = np.sum(counts * (counts - 1) * (2 * counts + 5))
    var_s = (n * (n - 1) * (2 * n + 5) - tie) / 18.0
    if var_s <= 0:
        return {"sen": sen, "p": np.nan, "S": S, "n": n}
    Z = ((S - 1) / np.sqrt(var_s) if S > 0 else
         (S + 1) / np.sqrt(var_s) if S < 0 else 0.0)
    from scipy.stats import norm
    return {"sen": sen, "p": float(2 * norm.sf(abs(Z))), "S": S, "Z": Z, "n": n}


def significance(p):
    if not np.isfinite(p) or p >= 0.05:
        return "not significant (p≥0.05)"
    return "significant (p<0.05)" if p >= 0.01 else "highly significant (p<0.01)"


def binned_median(pres, values, width):
    """Median of `values` in pressure bins of `width` dbar, indexed by bin
    center. Empty Series when nothing is finite."""
    p = np.asarray(pres, dtype="float64")
    v = np.asarray(values, dtype="float64")
    ok = np.isfinite(p) & np.isfinite(v)
    if not ok.any():
        return pd.Series(dtype="float64")
    centers = (p[ok] // width) * width + width / 2
    return pd.Series(v[ok]).groupby(centers).median()


def interp_at(x_new, x, y):
    """np.interp that leaves NaN outside the reference range."""
    return np.interp(np.asarray(x_new, dtype="float64"),
                     np.asarray(x, dtype="float64"),
                     np.asarray(y, dtype="float64"),
                     left=np.nan, right=np.nan)


def stat_profile(pres, values, nbins=140):
    """Mean and standard deviation per pressure bin: (centers, means, stds),
    or None when there is too little data."""
    pr = np.asarray(pres, dtype="float64")
    vv = np.asarray(values, dtype="float64")
    m = np.isfinite(pr) & np.isfinite(vv)
    pr, vv = pr[m], vv[m]
    if pr.size < 3 or pr.min() == pr.max():
        return None
    edges = np.linspace(pr.min(), pr.max(), nbins + 1)
    idx = np.clip(np.digitize(pr, edges) - 1, 0, nbins - 1)
    g = pd.Series(vv).groupby(idx)
    mean = g.mean()
    std = g.std().fillna(0.0)          # single-sample bins have no spread
    if len(mean) < 3:
        return None
    centers = (0.5 * (edges[:-1] + edges[1:]))[mean.index.to_numpy()]
    return centers, mean.to_numpy(), std.to_numpy()


def section_grid(df, n_p=120):
    """Each cycle's profile linearly interpolated onto one pressure grid:
    (pgrid, times, Z[pressure, time]) or None. df is a float frame with
    pres, value, cycle and time columns."""
    if df.empty or "time" not in df.columns:
        return None
    pgrid = np.linspace(df["pres"].min(), df["pres"].max(), n_p)
    times, cols = [], []
    for _, g in df.groupby("cycle"):
        g = g.sort_values("pres")
        if len(g) < 3:
            continue
        cols.append(np.interp(pgrid, g["pres"].to_numpy(), g["value"].to_numpy(),
                              left=np.nan, right=np.nan))
        times.append(g["time"].iloc[0])
    if not cols:
        return None
    order = np.argsort(np.array(times))
    return pgrid, np.array(times)[order], np.array(cols)[order].T


def nearest_per_cycle(df, target, max_gap):
    """Each cycle's sample nearest `target` dbar, kept when within max_gap,
    in time order. Undated samples are dropped: a single missing date would
    otherwise sit ~2.9e11 years in the past and dominate any trend fit."""
    d = df.dropna(subset=["time"]).assign(dp=lambda x: (x["pres"] - target).abs())
    if d.empty:
        return d
    near = d.loc[d.groupby("cycle")["dp"].idxmin()]
    return near[near["dp"] <= max_gap].sort_values("time").reset_index(drop=True)


SEASON_OF_MONTH = {12: "Winter", 1: "Winter", 2: "Winter",
                   3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer",
                   9: "Fall", 10: "Fall", 11: "Fall"}
SEASONS = ("Winter", "Spring", "Summer", "Fall")


def with_seasons(near):
    """Add season (hemisphere-aware meteorological), year, cal_month and the
    deseasonalized anomaly. Returns (frame, 'N' or 'S')."""
    near = near.copy()
    lat_med = near["lat"].median() if "lat" in near else 0.0
    cal_month = pd.DatetimeIndex(near["time"]).month.to_numpy()
    southern = pd.notna(lat_med) and lat_med < 0
    month = ((cal_month + 5) % 12) + 1 if southern else cal_month
    near["season"] = pd.Series(month, index=near.index).map(SEASON_OF_MONTH)
    near["year"] = pd.DatetimeIndex(near["time"]).year
    near["cal_month"] = cal_month
    near["anom"] = near["value"] - near.groupby("cal_month")["value"].transform("mean")
    return near, ("S" if southern else "N")
