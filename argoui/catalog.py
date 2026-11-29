"""The float index and searching it.

floats.parquet (one row per float) and sensors.parquet (one row per sensor)
are rebuilt daily from every float's meta.nc by the refresh workflow. The
Catalog loads them once, normalizes types (WMO as text, dates parsed, a float
type label), and answers the Explore page's searches.
"""

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ACTIVE_DAYS
from .science import haversine_km

KIND_LABEL = {"bgc": "BGC", "core": "Core"}


def parse_argo_dates(values):
    """Argo dates ('YYYYMMDDHHMMSS', often stored as a float) -> datetime64[ns]
    Series, NaT where unparseable. Falls back to the date part alone."""
    s = (pd.Series(values, dtype="object").astype(str)
         .str.replace(r"\D", "", regex=True))
    full = pd.to_datetime(s.str.slice(0, 14), format="%Y%m%d%H%M%S", errors="coerce")
    short = pd.to_datetime(s.str.slice(0, 8), format="%Y%m%d", errors="coerce")
    return full.fillna(short).astype("datetime64[ns]")


def parse_argo_date(value):
    return parse_argo_dates([value]).iloc[0]


def type_labels(floats):
    """'Core' or 'BGC', with ' · Deep' for deep floats ('-' when unknown)."""
    if "data_kind" in floats:
        base = floats["data_kind"].astype(str).map(KIND_LABEL).fillna("-")
    else:
        base = pd.Series("-", index=floats.index)
    deep = (floats["is_deep"].eq(True) if "is_deep" in floats
            else pd.Series(False, index=floats.index))
    return base.where(~deep, base + " · Deep")


def read_manifest(root):
    p = os.path.join(root, "manifest.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def _options(series):
    s = series.dropna().astype(str).str.strip()
    return sorted(s[s != ""].unique().tolist())


@dataclass(frozen=True)
class Catalog:
    """Read-only after load: cached once per process and shared by sessions."""

    floats: pd.DataFrame      # one row per float, indexed by WMO text
    sensors: pd.DataFrame     # one row per (float, sensor)
    synced_utc: str
    sensor_models: tuple
    projects: tuple
    dacs: tuple
    float_types: tuple

    @classmethod
    def load(cls, root):
        fp = os.path.join(root, "floats.parquet")
        sp = os.path.join(root, "sensors.parquet")
        if not (os.path.exists(fp) and os.path.exists(sp)):
            return None
        return cls.from_frames(pd.read_parquet(fp), pd.read_parquet(sp),
                               read_manifest(root).get("synced_utc", "-"))

    @classmethod
    def from_frames(cls, floats, sensors, synced_utc="-"):
        f = floats.copy()
        f["wmo"] = f["wmo"].astype(str)
        f = f.drop_duplicates("wmo")
        f.index = f["wmo"].to_numpy()
        f["type"] = type_labels(f)
        f["launch"] = (parse_argo_dates(f["launch_date"]).to_numpy()
                       if "launch_date" in f else pd.NaT)
        f["last"] = (parse_argo_dates(f["last_date"]).to_numpy()
                     if "last_date" in f else pd.NaT)
        f["n_profiles"] = pd.to_numeric(f.get("n_profiles"), errors="coerce")

        s = sensors.copy()
        s["wmo"] = s["wmo"].astype(str)
        for col in ("sensor_serial_no", "float_serial_no", "sensor_model",
                    "sensor", "project_name", "pi_name", "dac"):
            if col not in s:
                s[col] = None
        # serials lowercased once for the case-insensitive substring lookup
        s["_ssn"] = s["sensor_serial_no"].fillna("").astype(str).str.lower()
        s["_fsn"] = s["float_serial_no"].fillna("").astype(str).str.lower()
        return cls(
            floats=f, sensors=s, synced_utc=str(synced_utc),
            sensor_models=tuple(_options(s["sensor_model"])),
            projects=tuple(_options(s["project_name"])),
            dacs=tuple(_options(s["dac"])),
            float_types=tuple(sorted(t for t in f["type"].unique() if t != "-")))

    # ---- lookups ----
    def has(self, wmo):
        return str(wmo) in self.floats.index

    def row(self, wmo):
        wmo = str(wmo)
        return self.floats.loc[wmo] if wmo in self.floats.index else None

    def sensors_of(self, wmo):
        return self.sensors[self.sensors["wmo"] == str(wmo)]

    def ages(self, today):
        """Days since each float's last profile (NaN when unknown)."""
        return (pd.Timestamp(today) - self.floats["last"]).dt.days

    def active_mask(self, today, days=ACTIVE_DAYS):
        return self.ages(today).le(days)

    def status(self, wmo, today, days=ACTIVE_DAYS):
        r = self.row(wmo)
        if r is None or pd.isna(r["last"]):
            return "unknown"
        return "active" if (pd.Timestamp(today) - r["last"]).days <= days else "inactive"


@dataclass(frozen=True)
class Query:
    """What the Explore sidebar asks for.

    A non-empty `text` is a direct lookup (a WMO or a serial fragment): it
    names a float, so every filter is ignored and a stale filter can never
    hide it. With no text the filters narrow the browse set."""

    text: str = ""
    float_type: str | None = None
    sensor_model: str | None = None
    project: str | None = None
    pi_values: frozenset | None = None     # raw pi_name values of one person
    dac: str | None = None
    active_only: bool = True
    near: tuple | None = None              # (lat, lon, radius_km)

    @property
    def is_lookup(self):
        return bool(self.text.strip())


def floats_near(cat, lat, lon, km):
    """Distance (km) from a point to each float's last fix, within `km`."""
    f = cat.floats.dropna(subset=["last_lat", "last_lon"])
    d = pd.Series(haversine_km(lat, lon, f["last_lat"].to_numpy("float64"),
                               f["last_lon"].to_numpy("float64")), index=f.index)
    return d[d <= km]


def search(cat, q, today):
    """One row per matching float: wmo, type, status, last profile, profiles,
    [km away], [matched on], float_serial_no, dac, n_sensors, sensor_models,
    plus lat/lon of the last fix for the map."""
    s = cat.sensors
    near_km = None
    if q.is_lookup:
        t = q.text.strip().lower()
        by_wmo = s["wmo"].str.contains(t, regex=False)
        by_ssn = s["_ssn"].str.contains(t, regex=False)
        by_fsn = s["_fsn"].str.contains(t, regex=False)
        keep = by_wmo | by_ssn | by_fsn
        s = s[keep]
        model = s["sensor_model"].fillna("").astype(str)
        model = model.where(model != "", s["sensor"].fillna("sensor").astype(str))
        ssn = s["sensor_serial_no"].fillna("").astype(str)
        fsn = s["float_serial_no"].fillna("").astype(str)
        s = s.assign(matched_on=np.where(
            by_ssn[keep], model + " · " + ssn,
            np.where(by_fsn[keep], "float s/n " + fsn,
                     np.where(by_wmo[keep], "WMO " + s["wmo"], ""))))
    else:
        def clean(col):        # the same normalization _options used for the menus
            return s[col].fillna("").astype(str).str.strip()

        if q.sensor_model:
            s = s[clean("sensor_model") == q.sensor_model]
        if q.project:
            s = s[clean("project_name") == q.project]
        if q.pi_values is not None:
            s = s[clean("pi_name").isin(q.pi_values)]
        if q.dac:
            s = s[clean("dac") == q.dac]
        if q.float_type:
            s = s[s["wmo"].map(cat.floats["type"]) == q.float_type]
        if q.active_only:
            act = cat.active_mask(today)
            s = s[s["wmo"].isin(act.index[act.to_numpy()])]
        if q.near:
            near_km = floats_near(cat, *q.near)
            s = s[s["wmo"].isin(near_km.index)]

    if s.empty:
        return _empty_results(q.is_lookup, near_km is not None)

    g = s.groupby("wmo", sort=True)
    out = pd.DataFrame({
        "float_serial_no": g["float_serial_no"].first(),
        "dac": g["dac"].first(),
        "n_sensors": g["sensor"].nunique(),
        "sensor_models": (s.dropna(subset=["sensor_model"])
                          .drop_duplicates(["wmo", "sensor_model"])
                          .sort_values(["wmo", "sensor_model"])
                          .groupby("wmo")["sensor_model"].agg(", ".join)),
    })
    out["sensor_models"] = out["sensor_models"].fillna("")
    if q.is_lookup:
        out["matched on"] = (s[s["matched_on"] != ""]
                             .groupby("wmo")["matched_on"]
                             .agg(lambda x: ", ".join(sorted(set(x)))))
        out["matched on"] = out["matched on"].fillna("")

    f = cat.floats.reindex(out.index)
    age = (pd.Timestamp(today) - f["last"]).dt.days
    out.insert(0, "wmo", out.index.astype(str))
    out.insert(1, "type", f["type"].fillna("-"))
    out.insert(2, "status", np.where(f["last"].isna(), "unknown",
                                     np.where(age <= ACTIVE_DAYS, "active", "inactive")))
    out.insert(3, "last profile", f["last"])
    out.insert(4, "profiles", f["n_profiles"].astype("Int64"))
    if near_km is not None:
        out.insert(5, "km away", near_km.reindex(out.index).round(0))
    if q.is_lookup:
        out.insert(5, "matched on", out.pop("matched on"))
    out["lat"] = f["last_lat"]
    out["lon"] = f["last_lon"]
    if near_km is not None:
        out = out.sort_values("km away", kind="stable")
    return out.reset_index(drop=True)


def _empty_results(lookup, near):
    cols = ["wmo", "type", "status", "last profile", "profiles"]
    cols += ["km away"] if near else []
    cols += ["matched on"] if lookup else []
    cols += ["float_serial_no", "dac", "n_sensors", "sensor_models", "lat", "lon"]
    return pd.DataFrame(columns=cols)


def exact_sensor_model(cat, text):
    """The catalog's spelling of `text` when it is a sensor model name (people
    type 'SBE61' into the WMO/serial box), else None."""
    t = text.strip().lower()
    return next((m for m in cat.sensor_models if m.lower() == t), None)
