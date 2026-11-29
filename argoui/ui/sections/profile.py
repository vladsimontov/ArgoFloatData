"""Profile & Trend: one parameter as a profile with optional independent
references (WOA23 climatology, GLODAP bottles, CANYON-B prediction), a
depth-time section, and a time series at one pressure with a robust trend."""

import functools
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from ... import config, reference
from ...charts.profile import profile_figure, section_figure, timeseries_figure
from ...floatdata import VIEW_HELP, VIEW_LABELS, View
from ...science import (mann_kendall_sen, nearest_per_cycle, section_grid,
                        significance, with_seasons, years_since_epoch)
from .. import services, theme
from ..state import K, remember

PREFERRED = ("TEMP", "PSAL", "CT", "PT", "DOXY")


@dataclass
class Refs:
    woa: bool
    glodap: bool
    canyon: bool


def render(cat, f):
    param, view = _controls(f)
    if not param:
        st.info("No plottable parameters for this float.")
        return
    refs = _reference_toggles(f, param, view)
    df, pcol, vcol = f.frame(param, view)
    err = f.adjusted_error(param) if view.adjusted else None
    st.caption(f"Data mode for {param}: {f.data_mode(param)}"
               + (f" · median reported adjusted-value uncertainty {err:.3g}"
                  if err is not None else ""))
    if df.empty:
        st.warning("No finite points after selection. Try a different **Data view**, "
                   "since this parameter may only exist as real-time values (no "
                   "QC-passing or adjusted values) for this float.")
        return

    woa, bottles, canyon, notes = _references(f, df, param, view, refs)
    st.plotly_chart(profile_figure(
        df, value_name=vcol, pres_name=pcol, value_label=f.label(vcol),
        pres_label=f.label(pcol), title=f"{f.tag} · {param} profile",
        palette=theme.palette(), woa=woa, bottles=bottles, canyon=canyon),
        width="stretch")
    for note in notes:
        st.caption(note)
    _downloads(cat, f, df, param, view, woa, bottles, canyon)
    _depth_time(f, df, param, vcol)
    _time_series(f, df, param, vcol, bottles)


# ---------------------------------------------------------------- controls --
def _default_param(opts):
    for p in PREFERRED:
        if p in opts:
            return p
    return next((o for o in opts if o not in ("PRES", "MTIME")), opts[0] if opts else None)


def _controls(f):
    """Parameter and data view, deep-linkable (?var=) and remembered across
    sections and floats (a pick the new float lacks falls back to TEMP)."""
    ss = st.session_state
    opts = f.plottable()
    pending = ss.pop(K.PENDING_VAR, None)
    if pending in opts:
        ss[K.PARAM] = pending
    c1, c2 = st.columns(2)
    param = remember(c1.selectbox, "Parameter to plot", opts, key=K.PARAM,
                     default=_default_param(opts), valid=lambda p: p in opts,
                     help="Includes TEOS-10 derived fields (SIGMA0, CT, PT, SA, AOU) "
                          "when computable.")
    label = remember(c2.radio, "Data view", VIEW_LABELS, key=K.VIEW,
                     default=View.ADJUSTED.value, valid=lambda v: v in VIEW_LABELS,
                     horizontal=True, help=VIEW_HELP)
    if param and st.query_params.get("var") != param:
        st.query_params["var"] = param
    return param, View(label)


def _reference_toggles(f, param, view):
    only = " Available for TEMP, PSAL, DOXY, AOU and NITRATE."
    woa_ok = reference.woa_available(param)
    glo_ok = reference.glodap_available(param)
    cb_ok = param == "NITRATE" and reference.canyonb_inputs_ok(f, view)
    c1, c2, c3 = st.columns(3)
    woa = remember(
        c1.toggle, "WOA23 climatology", key="woa_overlay", default=False,
        disabled=not woa_ok,
        help="World Ocean Atlas 2023 (NOAA NCEI): the long-term annual mean profile "
             "for the 1-degree cell at this float's median position, with the ±1 "
             "standard deviation of the observations behind it, plus a residual "
             "panel (float minus climatology). A climatology is a decades-long mean, "
             "so an offset is not by itself a sensor problem." + ("" if woa_ok else only))
    glo = remember(
        c2.toggle, "GLODAP bottles (100 km)", key="glodap_overlay", default=False,
        disabled=not glo_ok,
        help="Real quality-controlled bottle measurements from the GLODAP v2.2023 "
             "cruise synthesis within 100 km of this float's median position. "
             "Bottles from other years differ for real reasons (seasons, eddies, "
             "trends), not only sensor error." + ("" if glo_ok else only))
    cb = remember(
        c3.toggle, "CANYON-B prediction", key="canyonb_overlay", default=False,
        disabled=not cb_ok,
        help="A Bayesian neural network (Bittig et al. 2018) trained on GLODAP bottle "
             "data predicts what the nitrate sensor should read from the float's own "
             "temperature, salinity, oxygen, position and date: a self-consistency "
             "check of the BGC sensor against the physical sensors, NOT an "
             "independent measurement. Weights are fetched once from the authors' "
             "repository and cached." + ("" if cb_ok else " Available when NITRATE is "
                                         "plotted and the float carries TEMP, PSAL "
                                         "and DOXY."))
    return Refs(woa=woa and woa_ok, glodap=glo and glo_ok, canyon=cb and cb_ok)


# -------------------------------------------------------------- references --
def _references(f, df, param, view, refs):
    pos = f.median_position()
    notes, woa, bottles, canyon = [], None, None, None
    if refs.woa and pos:
        cell = reference.woa_cell(*pos)
        prof = services.woa(param, *cell)
        if prof is not None and len(prof):
            woa = reference.match_woa(df, prof, cell)
            notes.append(_woa_note(woa))
        else:
            notes.append("No WOA23 climatology at this float's grid cell.")
    if refs.glodap and pos:
        g = services.bottles(param, *pos)
        if g is None:
            notes.append(f"No GLODAP bottle samples with good {param} within 100 km of "
                         "this float's median position.")
        else:
            bottles = reference.match_bottles(df, g)
            notes.append(_bottle_note(bottles))
    if refs.canyon:
        out = services.canyon(f, view)
        if isinstance(out, str):
            notes.append(out)
        else:
            canyon = out
            med = reference.match_prediction(df, canyon)
            notes.append(
                "Dash-dot line: CANYON-B PREDICTION (Bittig et al. 2018), nitrate "
                "inferred from this float's own temperature, salinity and oxygen: a "
                "self-consistency check of the nitrate sensor, not an independent "
                "measurement."
                + (f" Float minus prediction: median {med:+.3g} umol/kg."
                   if med is not None else ""))
    return woa, bottles, canyon, notes


def _woa_note(m):
    la, lo = m.cell
    note = (f"Dashed line: WOA23 annual climatology (1° cell at {la:.1f}, {lo:.1f}), "
            "NOAA NCEI. A decades-long mean, so offsets include real variability and "
            "trends, not just sensor error.")
    if m.n:
        note += (f" Residuals (right panel, float minus WOA23): median {m.median:+.3g}, "
                 f"middle half {m.q1:+.3g} to {m.q3:+.3g}, {m.n:,} samples within the "
                 "WOA depth range.")
    if not m.has_band:
        note += (" WOA23 reports no spread estimate at this grid cell, so no "
                 "uncertainty band is shown.")
    elif m.within_band is not None:
        note += (f" {m.within_band:.0%} of samples sit inside the shaded band: ±1 "
                 "standard deviation of the observations behind the climatology, i.e. "
                 "the cell's natural spread, not an instrument error bar.")
    return note


def _bottle_note(m):
    g = m.bottles
    note = (f"{len(g):,} GLODAP bottle samples within 100 km "
            f"({int(g['year'].min())} to {int(g['year'].max())}).")
    if m.median is None:
        return note + " None sit at depths this float samples, so there is no " \
                      "float-minus-bottle comparison."
    note += f" Float minus bottle at matching depths: median {m.median:+.3g}."
    if m.deep_median is not None:
        note += (f" Deep crossover (at or below 1500 dbar): median {m.deep_median:+.3g} "
                 f"over {m.n_deep} bottles; deep water varies little, so this is the "
                 "bias check DMQC trusts most.")
    return note + (" Bottles from other years differ for real reasons (seasons, eddies, "
                   "trends), not only sensor error. Cite GLODAPv2.2023 (Lauvset et al. "
                   "2024).")


# --------------------------------------------------------------- downloads --
def _downloads(cat, f, df, param, view, woa, bottles, canyon):
    c1, c2 = st.columns(2)
    c1.download_button("Download this parameter (CSV)", icon=":material/download:",
                       data=lambda: df.to_csv(index=False).encode(),
                       file_name=f"{f.wmo}_{param}.csv", mime="text/csv")
    c2.download_button("Download full float (NetCDF)", icon=":material/download:",
                       data=functools.partial(_read_bytes, f.path),
                       file_name=os.path.basename(f.path), mime="application/x-netcdf")
    if woa is None and bottles is None and canyon is None:
        return
    c1.download_button(
        "Download comparison (CSV)", icon=":material/download:", key="cmp_csv_dl",
        data=lambda: _comparison_csv(cat, f, df, param, view, woa, bottles, canyon).encode(),
        file_name=f"{f.wmo}_{param}_comparison.csv", mime="text/csv",
        help="Exactly what the figure shows: float samples plus the matched reference "
             "values and residuals, with the method recorded in the header lines.")
    with st.expander("Cite this view (for papers)", icon=":material/format_quote:"):
        st.code("\n\n".join(_citations(cat, f, param, woa, bottles, canyon)), language=None)


def _read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def _comparison_csv(cat, f, df, param, view, woa, bottles, canyon):
    fd = df.copy()
    fd["source"] = "float"
    if woa is not None:
        fd["woa23_val"] = fd["value"] - woa.residual
        fd["minus_woa23"] = woa.residual
    parts = [fd]
    if bottles is not None:
        gd = bottles.bottles.rename(columns={"val": "value"}).copy()
        gd["source"] = "glodap_bottle"
        gd["float_median_at_pres"] = bottles.float_at_bottle
        gd["float_minus_bottle"] = bottles.residual
        parts.append(gd)
    if canyon is not None:
        parts.append(pd.DataFrame({"pres": canyon.index.to_numpy("float64"),
                                   "value": canyon.to_numpy("float64"),
                                   "source": "canyon_b"}))
    head = [f"# {config.APP_URL.split('//')[1]} comparison export",
            f"# float WMO {f.wmo} · parameter {param} · data view {view.value}",
            "# float data: Argo GDAC (doi:10.17882/42182; cite a dated snapshot DOI in "
            f"publications), index synced {cat.synced_utc}"]
    if woa is not None:
        head.append("# WOA23: NOAA NCEI World Ocean Atlas 2023, 1-degree annual analyzed "
                    "mean at the float's cell")
    if canyon is not None:
        head.append("# CANYON-B: predicted nitrate from the float's own T, S, O2 (Bittig "
                    "et al. 2018, doi:10.3389/fmars.2018.00328); a prediction, not a "
                    "measurement")
    if bottles is not None:
        head.append("# GLODAP: GLODAPv2.2023 (doi:10.5194/essd-16-2047-2024), flag-2 "
                    "bottles within 100 km of the float's median position; "
                    "float_minus_bottle uses the float's 20 dbar median profile")
    return "\n".join(head) + "\n" + pd.concat(parts, ignore_index=True).to_csv(index=False)


def _citations(cat, f, param, woa, bottles, canyon):
    cites = ["Argo (2026). Argo float data and metadata from Global Data Assembly "
             f"Centre (Argo GDAC). SEANOE. {config.ARGO_DOI_URL} · cite a dated snapshot "
             f"DOI; this view used the index synced {cat.synced_utc}"]
    if woa is not None:
        cites.append("World Ocean Atlas 2023. NOAA National Centers for Environmental "
                     "Information. https://www.ncei.noaa.gov/access/world-ocean-atlas-2023/")
    if bottles is not None:
        cites.append("Lauvset, S. K., et al. (2024). GLODAPv2.2023: the latest version of "
                     "the global interior ocean biogeochemical data product. Earth Syst. "
                     "Sci. Data 16, 2047-2072. https://doi.org/10.5194/essd-16-2047-2024")
    if canyon is not None:
        cites.append("Bittig, H. C., et al. (2018). An alternative to static "
                     "climatologies: robust estimation of open ocean CO2 variables and "
                     "nutrient concentrations from T, S, and O2 data using Bayesian "
                     "neural networks. Front. Mar. Sci. 5:328. "
                     "https://doi.org/10.3389/fmars.2018.00328")
    cites.append(f"View: {config.APP_URL}/?wmo={f.wmo}&var={param}")
    return cites


# ----------------------------------------------------------- depth-time --
def _depth_time(f, df, param, vcol):
    st.markdown("---")
    st.subheader(f"{param} depth-time section")
    sec = section_grid(df)
    if sec is None:
        st.info("Not enough profiles or time information to build a section.")
        return
    pgrid, times, Z = sec
    st.plotly_chart(section_figure(pgrid, times, Z, z_label=f.label(vcol), mld=f.mld(),
                                   title=f"{f.tag} · {param} depth-time section"),
                    width="stretch")
    st.caption("Each profile linearly interpolated onto a common pressure grid. White "
               "dotted line = mixed-layer depth (where computed).")


# ------------------------------------------------------------- time series --
def _time_series(f, df, param, vcol, bottles):
    st.markdown("---")
    st.subheader(f"{param} time series at a pressure level")
    if "time" not in df.columns:
        st.info("This float has no JULD/time coordinate; can't build a time series.")
        return
    pmin, pmax = float(df["pres"].min()), float(df["pres"].max())
    c1, c2 = st.columns(2)
    target = c1.number_input(
        "Target pressure (dbar)", min_value=pmin, max_value=pmax,
        value=min(max(pmin, round(pmin, 1)), pmax), step=1.0,
        help="Defaults to the shallowest available level (closest to the surface). "
             "For each profile the nearest available level is used.")
    max_gap = c2.number_input(
        "Max distance from target (dbar)", min_value=0.0, value=3.0, step=1.0,
        help="Drop profiles whose nearest sample is farther than this from the target "
             "pressure. Tight by default (3 dbar) so a point reflects that pressure; "
             "widen it if the record is sparsely sampled and profiles drop out.")
    near = nearest_per_cycle(df, target, max_gap)
    if near.empty:
        st.warning(f"No profiles have a sample within {max_gap:g} dbar of {target:g} "
                   "dbar. Widen the max distance.")
        return
    deseason = remember(st.toggle, "Deseasonalize (remove monthly climatology)",
                        key="deseason", default=False,
                        help="Subtract each calendar month's mean so a long-term trend "
                             "isn't masked by the seasonal cycle.")
    near, hemi = with_seasons(near)
    ycol = "anom" if deseason else "value"
    units = f.units(vcol)
    base = f"{param} anomaly" if deseason else param
    t_years = years_since_epoch(near["time"])
    trend = mann_kendall_sen(t_years, near[ycol].to_numpy("float64"))
    level_bottles = None
    if bottles is not None and not deseason:
        g = bottles.bottles
        level_bottles = g[(g["pres"] - target).abs() <= max_gap]
    st.plotly_chart(timeseries_figure(
        near, ycol=ycol, y_label=f"{base} [{units}]" if units else base, value_name=base,
        title=f"{f.tag} · {param} at {target:g} dbar", palette=theme.palette(),
        sen=trend, t_years=t_years, bottles=level_bottles), width="stretch")
    if level_bottles is not None and len(level_bottles):
        st.caption(f"x marks: {len(level_bottles):,} GLODAP bottle samples within 100 km "
                   f"and {max_gap:g} dbar of the target level "
                   f"({int(level_bottles['year'].min())} to "
                   f"{int(level_bottles['year'].max())}): the historical record this "
                   "float extends. Bottles are context only; the Sen trend is fit to the "
                   "float alone.")
    elif bottles is not None and deseason:
        st.caption("GLODAP bottles are hidden while deseasonalize is on, since the "
                   "float's short record cannot deseasonalize decades-old samples "
                   "honestly.")
    if trend and np.isfinite(trend["sen"]):
        _trend_metrics(trend, units, deseason)
    st.caption(f"{len(near)} profiles · nearest-level pressures "
               f"{near['pres'].min():.1f}-{near['pres'].max():.1f} dbar (target "
               f"{target:g}) · {hemi}-hemisphere meteorological seasons.")
    cols = ["time", "year", "season", "pres", "value", "anom", "cycle"]
    st.download_button("Download time series (CSV)", icon=":material/download:",
                       data=lambda: near[cols].to_csv(index=False).encode(),
                       file_name=f"{f.wmo}_{param}_ts_{target:.0f}dbar.csv",
                       mime="text/csv", key="ts_download")


def _trend_metrics(trend, units, deseason):
    p = trend["p"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Sen's slope", f"{trend['sen']:+.3g} {units or ''}/yr",
              help="How big the trend is, in units per year: the **median** of the "
                   "slopes between every pair of points, so a few bad or spiky samples "
                   "barely move it (unlike ordinary linear regression). This is the "
                   "*how much* number. Check the Mann-Kendall p to see if it is real.")
    m2.metric("Mann-Kendall p", "n/a" if not np.isfinite(p) else f"{p:.3g}",
              help="Whether the series really trends one way or is just noise. This "
                   "non-parametric test compares every pair of points and counts how "
                   "often later values exceed earlier ones, assuming nothing about the "
                   "data's distribution and resisting outliers. **p < 0.05** means the "
                   "trend is unlikely to be chance; **p >= 0.05** means it could just be "
                   "noise. This is the *is it real* number.")
    m3.metric("Trend", significance(p),
              help="The plain verdict from the p-value. If it says not significant, the "
                   "Sen's slope could easily be noise, so do not over-read it. In the "
                   "Real-time view, uncorrected sensor drift can itself look like a "
                   "trend; the Adjusted view guards against that. A float that drifts "
                   "across a front also shows a trend that is geography, not change.")
    st.caption(f"n={trend['n']} profiles · Sen's slope = median pairwise rate "
               "(outlier-robust); Mann-Kendall tests for a monotonic trend. "
               + ("Series shown is the deseasonalized anomaly." if deseason else
                  "Turn on deseasonalize to remove the annual cycle first."))
