"""One float's profile file (prof.nc or Sprof.nc) and what the app reads from it."""

import collections
import enum
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xarray as xr

from .config import GOOD_QC

try:
    import gsw                     # TEOS-10; derived physics are skipped without it
except Exception:                  # pragma: no cover
    gsw = None

DERIVED = ("SIGMA0", "PT", "CT", "SA", "AOU")
_NOT_A_MEASURAND = ("_QC", "_ADJUSTED", "_ADJUSTED_QC", "_ADJUSTED_ERROR")
PROFILE_DIMS = ("N_PROF", "N_LEVELS")


class View(str, enum.Enum):
    """How a parameter is read. A display choice, not the Argo data mode."""

    REALTIME = "Real-time (R)"
    QC = "QC-filtered"
    ADJUSTED = "Adjusted (A/D)"

    @property
    def adjusted(self):
        return self is View.ADJUSTED

    @property
    def qc(self):
        return self is not View.REALTIME

    @classmethod
    def of(cls, label):
        try:
            return cls(label)
        except ValueError:
            return cls.ADJUSTED


VIEW_LABELS = [v.value for v in View]
VIEW_HELP = (
    "**Real-time (R)**: the reported value, no adjustment (shown whatever the "
    "parameter's data mode). **QC-filtered**: the reported value, keeping only "
    "good QC flags {1,2,5,8}. **Adjusted (A/D)**: delayed-mode/adjusted, "
    "science-ready values (QC-filtered). The parameter's actual data mode "
    "(R/A/D) is shown just below.")


def decode_flags(a):
    """NetCDF char cells (b'1', numpy bytes, str, NaN) -> stripped str array.
    Flags arrive as bytes, so comparing them undecoded silently matches
    nothing and a QC filter would drop every point."""
    a = np.asarray(a)
    if a.dtype.kind == "S":
        return np.char.strip(np.char.decode(a, "ascii", "ignore"))
    if a.dtype.kind == "U":
        return np.char.strip(a)
    flat = [x.decode("ascii", "ignore").strip() if isinstance(x, bytes)
            else ("" if x is None else str(x).strip()) for x in a.ravel()]
    return np.array(flat, dtype=str).reshape(a.shape)


def text_cells(a):
    """Flatten a char variable into a list of stripped strings."""
    return decode_flags(a).ravel().tolist()


def _best(ds, base):
    """Adjusted field if it has any finite value, else raw; None if absent."""
    adj = f"{base}_ADJUSTED"
    if adj in ds and np.isfinite(ds[adj].values).any():
        return ds[adj].values
    return ds[base].values if base in ds else None


def mixed_layer_depth(P, SIG0):
    """de Boyer Montegut: first pressure where sigma0 exceeds its 10 dbar
    value by 0.03 kg/m3; NaN for profiles without a near-surface sample."""
    mld = np.full(P.shape[0], np.nan)
    for i in range(P.shape[0]):
        m = np.isfinite(P[i]) & np.isfinite(SIG0[i])
        if m.sum() < 3:
            continue
        o = np.argsort(P[i][m])
        pp, dd = P[i][m][o], SIG0[i][m][o]
        if pp[0] > 20:
            continue
        below = np.where(dd >= np.interp(10.0, pp, dd) + 0.03)[0]
        if len(below):
            mld[i] = pp[below[0]]
    return mld


def add_derived(ds):
    """Attach TEOS-10 SA, CT, PT, SIGMA0, AOU and the mixed-layer depth."""
    if gsw is None or not all(v in ds for v in ("PRES", "TEMP", "PSAL",
                                                "LATITUDE", "LONGITUDE")):
        return ds
    P, T, S = _best(ds, "PRES"), _best(ds, "TEMP"), _best(ds, "PSAL")
    if P is None or T is None or S is None or P.ndim != 2:
        return ds
    nprof, nlev = P.shape
    lat = np.repeat(np.asarray(ds["LATITUDE"].values).reshape(nprof, 1), nlev, 1)
    lon = np.repeat(np.asarray(ds["LONGITUDE"].values).reshape(nprof, 1), nlev, 1)
    with np.errstate(invalid="ignore"):
        SA = gsw.SA_from_SP(S, P, lon, lat)
        CT = gsw.CT_from_t(SA, T, P)
        PT = gsw.pt0_from_t(SA, T, P)
        SIG0 = gsw.sigma0(SA, CT)

    def put(name, arr, units, long_name):
        ds[name] = (PROFILE_DIMS, np.asarray(arr))
        ds[name].attrs.update(units=units, long_name=long_name)

    put("SA", SA, "g/kg", "Absolute Salinity (TEOS-10)")
    put("CT", CT, "degree_Celsius", "Conservative Temperature (TEOS-10)")
    put("PT", PT, "degree_Celsius", "Potential temperature (ref 0 dbar)")
    put("SIGMA0", SIG0, "kg/m3", "Potential density anomaly sigma-0")
    O2 = _best(ds, "DOXY")
    if O2 is not None:
        with np.errstate(invalid="ignore"):
            put("AOU", gsw.O2sol(SA, CT, P, lon, lat) - O2,
                "micromole/kg", "Apparent Oxygen Utilization")
    ds["MLD"] = (("N_PROF",), mixed_layer_depth(P, SIG0))
    ds["MLD"].attrs.update(units="dbar",
                           long_name="Mixed layer depth (sigma0 +0.03 from 10 dbar)")
    return ds


def open_profile_file(path):
    """Read a profile file fully into memory (so the handle closes and the
    dataset can be shared read-only) and add the derived fields."""
    with xr.open_dataset(path, decode_times=True) as ds:
        ds = ds.load()
    return add_derived(ds)


def is_missing(v):
    """None, NaN, NaT or pd.NA (pandas 3 strings use the latter)."""
    try:
        return v is None or bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _per_profile(ds, name, nprof):
    if name not in ds:
        return np.full(nprof, np.nan)
    v = np.asarray(ds[name].values).ravel()
    return v[:nprof] if len(v) >= nprof else np.full(nprof, np.nan)


@dataclass
class ArgoFloat:
    """A float's data plus its catalog record. Treat `ds` as read-only: it is
    cached once and shared between sessions."""

    wmo: str
    ds: xr.Dataset
    path: str
    row: pd.Series | None = None
    sensors: pd.DataFrame | None = None
    _frames: dict = field(default_factory=dict, repr=False)

    # ---- identity ----
    def meta(self, key):
        v = self.row.get(key) if self.row is not None else None
        return None if is_missing(v) else v

    @property
    def dac(self):
        return self.meta("dac")

    @property
    def is_bgc(self):
        return self.meta("data_kind") == "bgc"

    @property
    def type_label(self):
        return self.meta("type") or "-"

    @property
    def n_profiles(self):
        return int(self.ds.sizes.get("N_PROF", 0))

    @property
    def latest(self):
        if "JULD" not in self.ds:
            return pd.NaT
        return pd.Series(np.asarray(self.ds["JULD"].values).ravel()).max()

    @property
    def tag(self):
        """Stamped on every chart: which float, and how fresh."""
        bits = [f"Float {self.wmo}"]
        if pd.notna(self.latest):
            bits.append(f"latest profile {pd.Timestamp(self.latest):%Y-%m-%d}")
        if self.n_profiles:
            bits.append(f"{self.n_profiles} cycles")
        return "  ·  ".join(bits)

    # ---- parameters ----
    def measurands(self):
        for key in ("parameters", "parameters_meta"):
            v = self.meta(key)
            if v and str(v).strip():
                return str(v).split()
        return [v for v in self.ds.data_vars
                if self.ds[v].dims == PROFILE_DIMS and not v.endswith(_NOT_A_MEASURAND)]

    def plottable(self):
        """Measurands present in the file, then the TEOS-10 fields computed."""
        meas = self.measurands()
        have = [p for p in meas if p in self.ds or f"{p}_ADJUSTED" in self.ds]
        have += [d for d in DERIVED if d in self.ds and d not in have]
        return have or meas

    def pick(self, base, adjusted):
        """<base>_ADJUSTED when asked for and it holds any finite value."""
        adj = f"{base}_ADJUSTED"
        if adjusted and adj in self.ds and np.isfinite(self.ds[adj].values).any():
            return adj
        return base if base in self.ds else None

    def units(self, var):
        return self.ds[var].attrs.get("units") if var in self.ds else None

    def label(self, var):
        u = self.units(var)
        return f"{var} [{u}]" if u else var

    def frame(self, param, view):
        """Tidy samples of one parameter under a data view: (df, pres_var,
        value_var). df has pres, value, cycle, lat, lon, time and (when QC
        applies) qc."""
        view = View(view)
        return self.samples(param, adjusted=view.adjusted, qc=view.qc)

    def samples(self, param, *, adjusted, qc):
        """frame() with the two choices separate (the Overlay section lets QC
        filtering be switched off while reading adjusted values)."""
        key = (param, bool(adjusted), bool(qc))
        if key not in self._frames:
            self._frames[key] = self._build_frame(param, *key[1:])
        return self._frames[key]

    def _build_frame(self, param, adjusted, qc):
        ds = self.ds
        pcol, vcol = self.pick("PRES", adjusted), self.pick(param, adjusted)
        if pcol is None or vcol is None or ds[vcol].dims != ds[pcol].dims:
            return pd.DataFrame(), None, None
        pres, val = ds[pcol].values, ds[vcol].values
        if pres.ndim != 2:
            return pd.DataFrame(), None, None
        nprof, nlev = pres.shape

        def bcast(name):
            return np.repeat(_per_profile(ds, name, nprof).reshape(nprof, 1), nlev, 1).ravel()

        df = pd.DataFrame({"pres": pres.ravel(), "value": val.ravel(),
                           "cycle": bcast("CYCLE_NUMBER"),
                           "lat": bcast("LATITUDE"), "lon": bcast("LONGITUDE")})
        if "JULD" in ds:
            df["time"] = np.repeat(np.asarray(ds["JULD"].values).reshape(nprof, 1),
                                   nlev, 1).ravel()
        qc_var = f"{vcol}_QC"
        if qc and qc_var in ds and ds[qc_var].shape == pres.shape:
            flags = decode_flags(ds[qc_var].values).ravel()
            df["qc"] = pd.to_numeric(pd.Series(flags), errors="coerce").to_numpy()
            df = df[np.isin(flags, GOOD_QC)]
        return df.dropna(subset=["pres", "value"]).reset_index(drop=True), pcol, vcol

    def data_mode(self, param):
        """Per-parameter data mode counts across profiles, e.g. 'D:120, R:4'."""
        ds = self.ds
        try:
            if "PARAMETER_DATA_MODE" in ds and "STATION_PARAMETERS" in ds:
                names = decode_flags(ds["STATION_PARAMETERS"].values)
                modes = decode_flags(ds["PARAMETER_DATA_MODE"].values)
                hit = np.where(names[0] == param)[0] if names.ndim == 2 else []
                if len(hit):
                    vals, cnts = np.unique(modes[:, hit[0]], return_counts=True)
                    return ", ".join(f"{v}:{c}" for v, c in zip(vals, cnts) if v)
        except Exception:
            pass
        if "DATA_MODE" in ds:
            vals, cnts = np.unique(decode_flags(ds["DATA_MODE"].values), return_counts=True)
            return "(float) " + ", ".join(f"{v}:{c}" for v, c in zip(vals, cnts))
        return "unknown"

    def adjusted_error(self, param):
        """Median reported <param>_ADJUSTED_ERROR, or None."""
        name = f"{param}_ADJUSTED_ERROR"
        if name not in self.ds:
            return None
        ev = np.asarray(self.ds[name].values, dtype="float64")
        return float(np.nanmedian(ev)) if np.isfinite(ev).any() else None

    # ---- positions and cycles ----
    def positions(self):
        """One row per profile: cycle, time, lat, lon (rows with no fix dropped)."""
        n = self.n_profiles
        df = pd.DataFrame({"cycle": _per_profile(self.ds, "CYCLE_NUMBER", n),
                           "time": (np.asarray(self.ds["JULD"].values).ravel()[:n]
                                    if "JULD" in self.ds else pd.NaT),
                           "lat": _per_profile(self.ds, "LATITUDE", n),
                           "lon": _per_profile(self.ds, "LONGITUDE", n)})
        return df.dropna(subset=["lat", "lon"]).reset_index(drop=True)

    def median_position(self):
        p = self.positions()
        return (float(p["lat"].median()), float(p["lon"].median())) if len(p) else None

    def cycles(self):
        if "CYCLE_NUMBER" not in self.ds:
            return []
        c = np.asarray(self.ds["CYCLE_NUMBER"].values, dtype="float64").ravel()
        return sorted({int(x) for x in c[np.isfinite(c)]})

    def cycle_table(self):
        """First profile of each cycle: cycle, date, lat, lon."""
        n = self.n_profiles
        df = pd.DataFrame({"cycle": _per_profile(self.ds, "CYCLE_NUMBER", n),
                           "date": (pd.to_datetime(np.asarray(self.ds["JULD"].values)
                                                   .ravel()[:n], errors="coerce")
                                    if "JULD" in self.ds else pd.NaT),
                           "lat": _per_profile(self.ds, "LATITUDE", n),
                           "lon": _per_profile(self.ds, "LONGITUDE", n)})
        df = df.dropna(subset=["cycle"]).drop_duplicates("cycle")
        df["cycle"] = df["cycle"].astype(int)
        return df.sort_values("cycle").reset_index(drop=True)

    def window_summary(self, first, last):
        """(start, end, median lat, median lon) of the profiles in a cycle range."""
        n = self.n_profiles
        cyc = _per_profile(self.ds, "CYCLE_NUMBER", n).astype("float64")
        m = np.isfinite(cyc) & (cyc >= first) & (cyc <= last)
        times = (pd.to_datetime(pd.Series(np.asarray(self.ds["JULD"].values).ravel()[:n][m]),
                                errors="coerce").dropna()
                 if "JULD" in self.ds else pd.Series(dtype="datetime64[ns]"))
        la, lo = _per_profile(self.ds, "LATITUDE", n)[m], _per_profile(self.ds, "LONGITUDE", n)[m]
        fin = np.isfinite(la) & np.isfinite(lo)
        return (times.min() if len(times) else None, times.max() if len(times) else None,
                float(np.median(la[fin])) if fin.any() else None,
                float(np.median(lo[fin])) if fin.any() else None)

    def mld(self):
        if "MLD" not in self.ds or "JULD" not in self.ds:
            return pd.DataFrame(columns=["time", "mld"])
        return (pd.DataFrame({"time": np.asarray(self.ds["JULD"].values).ravel(),
                              "mld": np.asarray(self.ds["MLD"].values).ravel()})
                .dropna().sort_values("time"))

    def ts_samples(self):
        """(frame of sal/temp/pres/time, x var, y var) for a T-S diagram:
        TEOS-10 SA/CT when computed, else PSAL/TEMP."""
        ds = self.ds
        xn, yn = ("SA", "CT") if ("SA" in ds and "CT" in ds) else ("PSAL", "TEMP")
        P = _best(ds, "PRES")
        if P is None or xn not in ds or yn not in ds:
            return None
        nprof, nlev = P.shape
        juld = (np.repeat(np.asarray(ds["JULD"].values).reshape(nprof, 1), nlev, 1).ravel()
                if "JULD" in ds else np.full(nprof * nlev, np.datetime64("NaT")))
        df = pd.DataFrame({"sal": ds[xn].values.ravel(), "temp": ds[yn].values.ravel(),
                           "pres": P.ravel(), "time": juld})
        return df.dropna(subset=["sal", "temp", "pres"]), xn, yn

    # ---- quality and calibration ----
    def qc_summary(self):
        """Per-parameter flag breakdown and the position/time QC tallies."""
        valid, good, grades = set("0123458"), set("1258"), set("ABCDEF")

        def counts(arr, keep):
            return collections.Counter(x for x in decode_flags(arr).ravel().tolist()
                                       if x in keep)

        rows = []
        for v in self.ds.data_vars:
            if not v.endswith("_QC") or v.endswith("_ADJUSTED_QC"):
                continue
            base = v[:-3]
            if base.startswith("PROFILE_") or v in ("JULD_QC", "POSITION_QC"):
                continue
            c = counts(self.ds[v].values, valid)
            n = sum(c.values())
            if not n:
                continue
            n3, n4 = c.get("3", 0), c.get("4", 0)
            gr = self.ds.get(f"PROFILE_{base}_QC")
            g = counts(gr.values, grades) if gr is not None else {}
            rows.append({
                "parameter": base, "measurements": n,
                "good %": round(100 * sum(c.get(k, 0) for k in good) / n, 1),
                "questionable %": round(100 * n3 / n, 1),
                "bad %": round(100 * n4 / n, 1),
                "flagged (3+4)": n3 + n4,
                "cycle grades": " ".join(f"{k}:{g[k]}" for k in "ABCDEF" if g.get(k)),
            })
        df = (pd.DataFrame(rows).sort_values("flagged (3+4)", ascending=False)
              .reset_index(drop=True)) if rows else pd.DataFrame()
        pos = {}
        for k, label in (("POSITION_QC", "Position"), ("JULD_QC", "Time")):
            if k in self.ds:
                cc = counts(self.ds[k].values, valid)
                if sum(cc.values()):
                    pos[label] = (sum(cc.get(x, 0) for x in good), sum(cc.values()))
        return df, pos

    def scientific_calibration(self):
        """Delayed-mode SCIENTIFIC_CALIB rows from the latest profile."""
        ds = self.ds
        need = {"SCIENTIFIC_CALIB_COEFFICIENT", "STATION_PARAMETERS",
                "SCIENTIFIC_CALIB_EQUATION", "SCIENTIFIC_CALIB_COMMENT"}
        if not need.issubset(ds.variables):
            return []
        rows, seen = [], set()
        try:
            names = decode_flags(ds["STATION_PARAMETERS"].values)
            co = decode_flags(ds["SCIENTIFIC_CALIB_COEFFICIENT"].values)
            eq = decode_flags(ds["SCIENTIFIC_CALIB_EQUATION"].values)
            cm = decode_flags(ds["SCIENTIFIC_CALIB_COMMENT"].values)
            dt = (decode_flags(ds["SCIENTIFIC_CALIB_DATE"].values)
                  if "SCIENTIFIC_CALIB_DATE" in ds else None)
            if names.ndim != 2 or co.ndim != 3:
                return []
            nprof, ncal, npar = co.shape
            p = nprof - 1
            for j in range(npar):
                pn = names[min(p, names.shape[0] - 1), j] if names.shape[1] > j else ""
                if not pn:
                    continue
                for k in range(ncal):
                    c, e, m = co[p, k, j], eq[p, k, j], cm[p, k, j]
                    if not (c or e or m) or (pn, c, e) in seen:
                        continue
                    seen.add((pn, c, e))
                    rows.append({"measurand": pn, "source": "delayed-mode (DMQC)",
                                 "coefficient": c, "equation": e, "comment": m,
                                 "date": dt[p, k, j] if dt is not None else ""})
        except Exception:
            return rows
        return rows


def predeployment_calibration(meta_ds):
    """Factory PREDEPLOYMENT_CALIB rows from a float's meta.nc."""
    def cells(name):
        return text_cells(meta_ds[name].values) if name in meta_ds else []

    co = cells("PREDEPLOYMENT_CALIB_COEFFICIENT")
    eq, cm, pn = (cells("PREDEPLOYMENT_CALIB_EQUATION"),
                  cells("PREDEPLOYMENT_CALIB_COMMENT"), cells("PARAMETER"))
    rows = []
    for i, c in enumerate(co):
        e = eq[i] if i < len(eq) else ""
        m = cm[i] if i < len(cm) else ""
        if not (c or e or m):
            continue
        rows.append({"measurand": pn[i] if i < len(pn) else "",
                     "source": "factory (predeployment)",
                     "coefficient": c, "equation": e, "comment": m, "date": ""})
    return rows
