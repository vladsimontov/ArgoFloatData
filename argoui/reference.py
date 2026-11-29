"""Independent references a float's profile is checked against.

* WOA23: NOAA NCEI World Ocean Atlas 2023 annual 1-degree means with their
  observation spread (build_woa.py extracts them to small parquets).
* GLODAPv2.2023: quality-controlled research-cruise bottle samples
  (build_glodap.py slims the master file to one parquet).
* CANYON-B: nitrate predicted from the float's own T, S and O2, a
  self-consistency check rather than a measurement (see canyonb.py).

The lookups return plain frames; the match_* functions compute the residual
statistics the profile view reports, so captions, charts and the comparison
export all read the same numbers.
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import canyonb
from .config import REFERENCE_DIR
from .science import binned_median, haversine_km, interp_at

WOA_FILES = {"TEMP": "woa23_temperature.parquet",
             "PSAL": "woa23_salinity.parquet",
             "DOXY": "woa23_oxygen.parquet",
             "AOU": "woa23_aou.parquet",
             "NITRATE": "woa23_nitrate.parquet"}
GLODAP_FILE = "glodap_v2_2023.parquet"
GLODAP_COLS = {"TEMP": "temp", "PSAL": "psal", "DOXY": "doxy",
               "AOU": "aou", "NITRATE": "nitrate"}
BOTTLE_RADIUS_KM = 100.0
DEEP_DBAR = 1500.0


def _ref_path(name):
    p = os.path.join(REFERENCE_DIR, name)
    return p if os.path.exists(p) else None


def woa_available(param):
    return param in WOA_FILES and _ref_path(WOA_FILES[param]) is not None


def glodap_available(param):
    return param in GLODAP_COLS and _ref_path(GLODAP_FILE) is not None


def woa_cell(lat, lon):
    """Snap a position to its WOA 1-degree cell center (x.5 values, exactly
    representable, so parquet equality filters match)."""
    la = float(np.clip(np.floor(lat) + 0.5, -89.5, 89.5))
    lo = ((float(lon) + 180.0) % 360.0) - 180.0
    return la, float(np.clip(np.floor(lo) + 0.5, -179.5, 179.5))


def woa_profile(param, cell_lat, cell_lon):
    """WOA23 annual-mean profile at one cell: depth, val, sd, pres; or None.
    The parquet is sorted by lat/lon in modest row groups, so the equality
    filters make this a point read. Depth becomes pressure via TEOS-10 so the
    climatology shares the float's pressure axis."""
    p = _ref_path(WOA_FILES.get(param, ""))
    if p is None:
        return None
    try:
        df = pd.read_parquet(p, filters=[("lat", "==", cell_lat), ("lon", "==", cell_lon)])
    except Exception:
        return None
    if df is None or df.empty:
        return None
    df = df.sort_values("depth").reset_index(drop=True)
    try:
        import gsw
        df["pres"] = gsw.p_from_z(-df["depth"].to_numpy("float64"), cell_lat)
    except Exception:
        df["pres"] = df["depth"]          # dbar is within ~2% of meters anyway
    return df


def glodap_near(param, lat, lon, radius_km=BOTTLE_RADIUS_KM):
    """GLODAP bottle samples of `param` within radius_km: pres, val, year,
    month, km; or None. A latitude-band predicate keeps the read to a slice
    of the parquet; the exact great-circle cut happens in memory."""
    p = _ref_path(GLODAP_FILE)
    col = GLODAP_COLS.get(param)
    if p is None or col is None:
        return None
    dlat = radius_km / 111.0 + 0.01
    try:
        g = pd.read_parquet(p, columns=["lat", "lon", "year", "month", "pres", col],
                            filters=[("lat", ">=", lat - dlat), ("lat", "<=", lat + dlat)])
    except Exception:
        return None
    g = g.dropna(subset=[col])
    if g.empty:
        return None
    g = g.assign(km=haversine_km(lat, lon, g["lat"].to_numpy("float64"),
                                 g["lon"].to_numpy("float64")))
    g = g[g["km"] <= radius_km]
    if g.empty:
        return None
    return (g.rename(columns={col: "val"})[["pres", "val", "year", "month", "km"]]
            .sort_values("pres").reset_index(drop=True))


@dataclass
class WoaMatch:
    cell: tuple
    profile: pd.DataFrame        # pres, val (and sd where WOA has it)
    band: pd.DataFrame           # the rows with a spread estimate
    pres: np.ndarray             # float sample pressures
    residual: np.ndarray         # float minus WOA at each sample, NaN outside
    residual_median: pd.Series   # per 50 dbar bin
    median: float | None
    q1: float | None
    q3: float | None
    n: int
    within_band: float | None    # share of samples inside +-1 sd

    @property
    def has_band(self):
        return len(self.band) > 1


def match_woa(df, profile, cell):
    """Residuals of float samples (df: pres, value) against a WOA profile."""
    band = (profile.dropna(subset=["sd"]) if "sd" in profile.columns
            else profile.iloc[0:0])
    pres = df["pres"].to_numpy("float64")
    res = df["value"].to_numpy("float64") - interp_at(pres, profile["pres"], profile["val"])
    ok = np.isfinite(res)
    med = q1 = q3 = within = None
    if ok.any():
        med = float(np.nanmedian(res[ok]))
        q1, q3 = (float(x) for x in np.nanpercentile(res[ok], [25, 75]))
        if len(band) > 1:
            sd = interp_at(pres, band["pres"], band["sd"])
            inb = ok & np.isfinite(sd)
            if inb.any():
                within = float((np.abs(res[inb]) <= sd[inb]).mean())
    return WoaMatch(cell=cell, profile=profile, band=band, pres=pres, residual=res,
                    residual_median=binned_median(pres[ok], res[ok], 50),
                    median=med, q1=q1, q3=q3, n=int(ok.sum()), within_band=within)


@dataclass
class BottleMatch:
    bottles: pd.DataFrame        # pres, val, year, month, km
    float_at_bottle: np.ndarray  # float's 20 dbar median profile at each bottle
    median: float | None         # float minus bottle
    deep_median: float | None    # same, at or below DEEP_DBAR
    n_deep: int

    @property
    def residual(self):
        return self.float_at_bottle - self.bottles["val"].to_numpy("float64")


def match_bottles(df, bottles):
    """Float minus bottle at matching depths, via the float's median profile
    per 20 dbar bin. Deep water varies little, so the deep median is the bias
    check delayed-mode QC trusts most."""
    fm = binned_median(df["pres"], df["value"], 20)
    bp = bottles["pres"].to_numpy("float64")
    at = (interp_at(bp, fm.index, fm.to_numpy()) if len(fm) > 1
          else np.full(len(bottles), np.nan))
    r = at - bottles["val"].to_numpy("float64")
    ok = np.isfinite(r)
    deep = ok & (bp >= DEEP_DBAR)
    return BottleMatch(bottles=bottles, float_at_bottle=at,
                       median=float(np.nanmedian(r[ok])) if ok.any() else None,
                       deep_median=float(np.nanmedian(r[deep])) if deep.any() else None,
                       n_deep=int(deep.sum()))


def decimal_years(times):
    """Year plus the fraction of it elapsed, as CANYON-B's reference code
    computes it (elapsed days / 365)."""
    t = pd.to_datetime(pd.Series(times), errors="coerce")
    jan1 = pd.to_datetime(t.dt.year.astype("Int64").astype(str) + "-01-01", errors="coerce")
    return (t.dt.year + (t - jan1).dt.total_seconds() / 86400.0 / 365.0).to_numpy("float64")


def canyonb_inputs_ok(f, view):
    return ("JULD" in f.ds
            and all(f.pick(v, view.adjusted) is not None for v in ("TEMP", "PSAL", "DOXY")))


def canyonb_nitrate(f, view, weights_path):
    """CANYON-B nitrate implied by the float's own T, S, O2, position and date,
    as a median per 20 dbar bin (empty when no sample has finite inputs)."""
    ds, adj = f.ds, view.adjusted
    T, S, O = (ds[f.pick(v, adj)].values for v in ("TEMP", "PSAL", "DOXY"))
    P = ds[f.pick("PRES", adj)].values
    nlev = P.shape[1]
    pred = canyonb.predict(
        "NO3", np.repeat(decimal_years(np.asarray(ds["JULD"].values).ravel()), nlev),
        np.repeat(np.asarray(ds["LATITUDE"].values).ravel(), nlev),
        np.repeat(np.asarray(ds["LONGITUDE"].values).ravel(), nlev),
        P.ravel(), T.ravel(), S.ravel(), O.ravel(), weights_path)
    return binned_median(P.ravel(), pred, 20)


def match_prediction(df, profile):
    """Median float-minus-prediction over the float's samples, or None."""
    r = df["value"].to_numpy("float64") - interp_at(df["pres"], profile.index, profile.to_numpy())
    return float(np.nanmedian(r)) if np.isfinite(r).any() else None
