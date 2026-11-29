"""Whole-array statistics computed from the index alone (no GDAC fetches)."""

import numpy as np
import pandas as pd

from .config import ACTIVE_DAYS, FLOAT_TYPES
from .people import people_by_raw


def weekly_churn(cat, today, days=ACTIVE_DAYS):
    """(new, silent) frames of wmo/type: floats launched in the last 7 days,
    and floats whose last report crossed the `days` inactivity line in the
    last 7 days."""
    now = pd.Timestamp(today)
    f = cat.floats
    launched = (now - f["launch"]).dt.days
    age = (now - f["last"]).dt.days
    cols = ["wmo", "type"]
    new = f.loc[launched.between(0, 7), cols]
    silent = f.loc[(age > days) & (age <= days + 7), cols]
    return (new.sort_values("wmo").reset_index(drop=True),
            silent.sort_values("wmo").reset_index(drop=True))


def count_by_type(df):
    """'8 Core, 3 BGC, 1 Core · Deep', largest group first ('none' if empty)."""
    if not len(df):
        return "none"
    return ", ".join(f"{int(n)} {t}" for t, n in df["type"].value_counts().items())


def net_by_type(new, silent):
    net = (new["type"].value_counts()
           .sub(silent["type"].value_counts(), fill_value=0).astype(int))
    return net[net != 0].sort_values()


def showcase_picks(cat, today, days=ACTIVE_DAYS):
    """Crowd-pleasers chosen live from the index so they never go stale: the
    longest-record active BGC float with oxygen and chlorophyll, the
    longest-record active deep float, the longest record overall, and the
    active pool for a random pick."""
    f = cat.floats
    active = cat.active_mask(today, days)
    prof = f["n_profiles"].fillna(0)
    params = (f["parameters"].fillna("").astype(str) if "parameters" in f
              else pd.Series("", index=f.index))
    picks = {}
    bgc = (active & f.get("data_kind", pd.Series("", index=f.index)).eq("bgc")
           & params.str.contains("DOXY") & params.str.contains("CHLA"))
    if bgc.any():
        picks["bgc"] = prof[bgc].idxmax()
    deep = active & f.get("is_deep", pd.Series(False, index=f.index)).eq(True)
    if deep.any():
        picks["deep"] = prof[deep].idxmax()
    if float(prof.max()) > 0:
        picks["long"] = prof.idxmax()
    return picks, sorted(f.index[active.to_numpy()])


def fleet_history(cat):
    """Per-float launch and last-profile times with type and platform model."""
    f = cat.floats
    out = pd.DataFrame({
        "wmo": f["wmo"], "type": f["type"],
        "platform": (f["platform_type"].fillna("?").astype(str).str.strip()
                     if "platform_type" in f else "?"),
        "launch": f["launch"], "last": f["last"]}).dropna(subset=["launch", "last"])
    return out[out["launch"] <= out["last"]].reset_index(drop=True)


def present_types(history):
    return [t for t in FLOAT_TYPES if (history["type"] == t).any()]


def reporting_counts(history, months, types):
    """Floats reporting in each month (launched before it, last report after
    it), one column per type."""
    mv = np.asarray(months.values, dtype="datetime64[ns]")
    out = {}
    for t in types:
        sub = history[history["type"] == t]
        starts = np.sort(sub["launch"].to_numpy("datetime64[ns]"))
        ends = np.sort(sub["last"].to_numpy("datetime64[ns]"))
        out[t] = (np.searchsorted(starts, mv, side="right")
                  - np.searchsorted(ends, mv, side="left"))
    return pd.DataFrame(out, index=months)


def deployments_per_year(history, types, first=1998, last=None):
    dep = (history.assign(year=history["launch"].dt.year)
           .groupby(["year", "type"]).size().unstack(fill_value=0))
    last = last or int(dep.index.max())
    keep = [t for t in types if t in dep.columns]
    return dep.loc[(dep.index >= first) & (dep.index <= last), keep]


def completed_lifespans(history, now, days=ACTIVE_DAYS):
    """Launch-to-last-profile years for floats that have stopped reporting."""
    done = history[(pd.Timestamp(now) - history["last"]).dt.days > days]
    return ((done["last"] - done["launch"]).dt.days / 365.25).clip(lower=0)


def survival_curves(history, now, n_models=4, grid=None, min_cohort=50):
    """Among floats launched at least t years ago, the fraction still reporting
    t years after launch, for the most common platform models. Points where
    the cohort drops below min_cohort floats are NaN. Returns (grid, {model:
    fractions})."""
    grid = np.arange(0, 10.01, 0.25) if grid is None else grid
    models = (history["platform"].replace("?", np.nan).dropna()
              .value_counts().head(n_models).index.tolist())
    now = pd.Timestamp(now)
    curves = {}
    for m in models:
        sub = history[history["platform"] == m]
        lived = (sub["last"] - sub["launch"]).dt.days.to_numpy("float64")
        aged = (now - sub["launch"]).dt.days.to_numpy("float64")
        fr = []
        for ty in grid:
            td = ty * 365.25
            cohort = aged >= td
            fr.append(float((lived[cohort] >= td).mean())
                      if cohort.sum() >= min_cohort else np.nan)
        curves[m] = fr
    return grid, curves


def pi_activity(cat, groups, today, days=ACTIVE_DAYS):
    """Floats per person and per program, one column per float type.

    days=None counts every float ever indexed (the all-time view). A team
    float credits every named PI, so per-person counts overlap by design."""
    f = cat.floats if days is None else cat.floats[cat.active_mask(today, days).to_numpy()]
    if not len(f):
        return pd.DataFrame(), pd.DataFrame()
    to_people = people_by_raw(groups)
    ppl = (f.assign(person=f["pi_name"].fillna("").astype(str).str.strip()
                    .map(to_people))
           .explode("person").dropna(subset=["person"]))
    by_pi = ppl.groupby(["person", "type"])["wmo"].nunique().unstack(fill_value=0)
    proj = f.assign(project=f["project_name"].fillna("").astype(str).str.strip())
    proj = proj[proj["project"] != ""]
    by_proj = proj.groupby(["project", "type"])["wmo"].nunique().unstack(fill_value=0)
    return by_pi, by_proj


def top_n(table, n=10, float_type=None):
    """The n biggest rows (ascending, for a horizontal bar chart), ranked by
    the total, or by one float type alone when given."""
    if table is None or not len(table):
        return table
    if float_type:
        if float_type not in table.columns:
            return table.iloc[0:0]
        return table[table[float_type] > 0].sort_values(float_type)[[float_type]].tail(n)
    order = table.sum(axis=1).sort_values(kind="stable").index
    return table.loc[order].tail(n)
