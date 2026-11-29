"""Per-cycle raw files and the engineering (tech) file.

A cycle file (B-file for BGC floats, core file otherwise) carries every
parameter the float reported, including intermediate sensor signals (raw
fluorescence, optode phase, ...) that never reach the synthetic Sprof.
"""

import numpy as np
import pandas as pd
import xarray as xr

from .floatdata import decode_flags, text_cells

META_COLS = ("cycle", "n_prof", "sampling", "pres", "time", "lat", "lon")


def _flags_for_csv(a):
    f = decode_flags(a).ravel().astype(object)
    return np.where(np.isin(f, ("", "nan", "None", "--")), "", f)


def _as_2d(a):
    a = np.asarray(a)
    return a.reshape(1, -1) if a.ndim == 1 else a


def _read(path):
    with xr.open_dataset(path, decode_times=True) as ds:
        return ds.load()


def cycle_frame(path, cycle, core_path=None):
    """One cycle file -> a wide frame on its PRES grid: cycle, n_prof,
    sampling, pres, every numeric measurand and each decoded QC flag, plus
    time/lat/lon. For a BGC B-file, pass core_path to bring in the CTD's TEMP
    and PSAL from the core file of the same cycle. Returns (frame, units)."""
    rds = _read(path)
    if "PRES" not in rds:
        return None, {}
    P = _as_2d(rds["PRES"].values).astype("float64")
    nprof, nlev = P.shape
    dims = rds["PRES"].dims
    cols, units = {"pres": P.ravel()}, {}
    for v in rds.data_vars:
        if v == "PRES" or rds[v].dims != dims:
            continue
        a = _as_2d(rds[v].values)
        if a.shape != (nprof, nlev):
            continue
        if v.endswith("_QC"):
            cols[v] = _flags_for_csv(a)
        elif np.issubdtype(rds[v].dtype, np.number):
            cols[v] = a.astype("float64").ravel()
            units[v] = rds[v].attrs.get("units")
    df = pd.DataFrame(cols)
    df.insert(0, "cycle", cycle)
    # a cycle file can hold several profiles (N_PROF), typically a primary
    # sampling scheme and a near-surface one: separate casts, never joined
    df.insert(1, "n_prof", np.repeat(np.arange(nprof), nlev))
    if "VERTICAL_SAMPLING_SCHEME" in rds:
        schemes = [(s.split(":")[0].strip() or "profile")
                   for s in text_cells(rds["VERTICAL_SAMPLING_SCHEME"].values)][:nprof]
        if len(schemes) == nprof:
            df.insert(2, "sampling", np.repeat(np.array(schemes, dtype=object), nlev))
    for name, key in (("time", "JULD"), ("lat", "LATITUDE"), ("lon", "LONGITUDE")):
        if key in rds:
            v = np.asarray(rds[key].values).ravel()
            if len(v) >= nprof:
                df[name] = np.repeat(v[:nprof], nlev)
    if core_path:
        df = _merge_core_ts(df, core_path, nprof, nlev, units)
    return df, units


def _merge_core_ts(df, core_path, nprof, nlev, units):
    """Splice the CTD's TEMP/PSAL (and QC) from the core file onto a B-file
    frame. The two usually share the PRES grid exactly, so columns drop on by
    position; otherwise align on (n_prof, pressure) and leave gaps blank
    rather than invent values."""
    try:
        cds = _read(core_path)
    except Exception:
        return df
    if "PRES" not in cds:
        return df
    CP = _as_2d(cds["PRES"].values).astype("float64")
    want = {}
    for v in ("TEMP", "PSAL"):
        if v not in cds or cds[v].dims != cds["PRES"].dims:
            continue
        a = _as_2d(cds[v].values).astype("float64")
        if a.shape != CP.shape:
            continue
        want[v] = a.ravel()
        units[v] = cds[v].attrs.get("units")
        q = f"{v}_QC"
        if q in cds and _as_2d(cds[q].values).shape == CP.shape:
            want[q] = _flags_for_csv(cds[q].values)
    if not want:
        return df
    if CP.shape == (nprof, nlev):
        for k, arr in want.items():
            df[k] = arr
    else:
        # drop fill pressures first so repeated 99999 padding cannot fan the
        # join out into a many-to-many blow-up
        core = pd.DataFrame({"n_prof": np.repeat(np.arange(CP.shape[0]), CP.shape[1]),
                             "pres": CP.ravel(), **want})
        core = core[np.isfinite(core["pres"]) & (core["pres"] < 90000)]
        core = core.drop_duplicates(subset=["n_prof", "pres"])
        df = df.merge(core, on=["n_prof", "pres"], how="left")
    added = [c for c in want if c in df.columns]
    rest = [c for c in df.columns if c not in added]
    i = rest.index("pres") + 1
    return df[rest[:i] + added + rest[i:]]


def measurand_columns(df):
    return [c for c in df.columns if c not in META_COLS and not c.endswith("_QC")]


def default_measurands(cols):
    """A real measurand to start with: the first raw column is often MTIME, a
    time offset whose fill values swamp the axis."""
    plain = [c for c in cols if not c.endswith("_ADJUSTED")]
    for p in ("TEMP", "PSAL", "DOXY", "CHLA", "BBP700", "PRES"):
        if p in plain:
            return [p]
    return [c for c in plain if c != "MTIME"][:1] or plain[:1]


def csv_frame(df, wmo):
    """Everything pulled, metadata columns first, for offline work."""
    meta = [c for c in ("cycle", "n_prof", "sampling", "time", "lat", "lon", "pres")
            if c in df.columns]
    out = df[meta + [c for c in df.columns if c not in meta]].copy()
    out.insert(0, "wmo", wmo)
    return out


def read_tech(path):
    """Tidy (cycle, name, value, num) frame from <wmo>_tech.nc, or None.
    Values are text; `num` is the numeric reading (NaN for text ones).
    Parameter names vary by float model and DAC, so nothing assumes any."""
    try:
        tds = _read(path)
    except Exception:
        return None
    if "TECHNICAL_PARAMETER_NAME" not in tds or "TECHNICAL_PARAMETER_VALUE" not in tds:
        return pd.DataFrame(columns=["cycle", "name", "value", "num"])
    names = text_cells(tds["TECHNICAL_PARAMETER_NAME"].values)
    vals = text_cells(tds["TECHNICAL_PARAMETER_VALUE"].values)
    n = min(len(names), len(vals))
    cyc = (pd.to_numeric(pd.Series(np.asarray(tds["CYCLE_NUMBER"].values).ravel()[:n]),
                         errors="coerce").to_numpy()
           if "CYCLE_NUMBER" in tds else np.full(n, np.nan))
    df = pd.DataFrame({"cycle": cyc, "name": names[:n], "value": vals[:n]})
    df = df[df["name"] != ""]
    df["num"] = pd.to_numeric(df["value"], errors="coerce")
    return df.reset_index(drop=True)
