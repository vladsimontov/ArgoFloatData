"""Raw: per-cycle files pulled straight from the GDAC, every parameter they
report (intermediate sensor signals included), unadjusted and unfiltered."""

import numpy as np
import pandas as pd
import streamlit as st

from ... import gdac, rawfiles
from ...charts.stacked import casts_figure, mean_profiles_figure
from ...science import stat_profile
from .. import services
from ..state import remember

# everything below is per float, so it is dropped when the float changes:
# a previous float's pulled profiles must never read as this one's
_PER_FLOAT = ("raw_data", "raw_units", "raw_report", "raw_pick")


def render(cat, f):
    st.subheader("Raw profiles (per-cycle diagnostics)")
    st.caption("Pulls per-cycle raw NetCDFs straight from the GDAC, with every parameter "
               "they report, including intermediate sensor signals (raw fluorescence, "
               "backscatter, optode phase, and so on) that are not carried into the "
               "synthetic product. Unadjusted and with no QC filtering. Each cycle is a "
               "separate download, so pulling many takes a while.")
    table = f.cycle_table()
    if not f.dac or table.empty:
        st.info("No per-cycle files are available for this float.")
        return
    ss = st.session_state
    if ss.get("_raw_wmo") != f.wmo:
        ss["_raw_wmo"] = f.wmo
        for k in _PER_FLOAT:
            ss.pop(k, None)
        ss["raw_pick_ver"] = ss.get("raw_pick_ver", 0) + 1
    cycles = table["cycle"].tolist()
    chosen = _cycle_picker(f, table, cycles)
    if not chosen:
        st.info("Tick at least one cycle above, then pull.")
        return
    if len(chosen) > 25:
        st.warning(f"{len(chosen)} cycles is {len(chosen)} separate GDAC downloads, "
                   f"roughly {max(1, round(len(chosen) / 8 * 1.5))}s or more, and it "
                   "re-runs if you touch another control while it works. Consider "
                   "'Every Nth' to sample the record instead.")
    if st.button(f"Pull {len(chosen)} profile(s) from the GDAC", type="primary",
                 icon=":material/cloud_download:"):
        _pull(f, chosen)
    if "raw_report" in ss:
        _report(*ss["raw_report"])        # also when nothing came back at all
    data = ss.get("raw_data")
    if data is None:
        st.caption("Nothing pulled yet.")
        return
    _plots(f, data, ss.get("raw_units", {}))


def _set_pick(cycles):
    st.session_state["raw_pick"] = set(cycles)
    st.session_state["raw_pick_ver"] = st.session_state.get("raw_pick_ver", 0) + 1


def _cycle_picker(f, table, cycles):
    """Quick-select buttons plus a tick-box table of cycles (date and fix for
    context). Returns the ticked cycle numbers."""
    ss = st.session_state
    picked = ss.setdefault("raw_pick", {cycles[-1]})
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        st.button("Latest", help="Select only the most recent cycle.",
                  on_click=_set_pick, args=([cycles[-1]],))
        st.button("All", help=f"Select all {len(cycles)} cycles.",
                  on_click=_set_pick, args=(cycles,))
        st.button("None", help="Clear the selection.", on_click=_set_pick, args=([],))
        # a young float can have fewer cycles than the default stride, and a
        # value above max_value raises before the widget ever draws
        top = max(1, len(cycles))
        nth = st.number_input("Every Nth cycle", min_value=1, max_value=top,
                              value=min(10, top), step=1, width=150,
                              help="Sample the whole record without pulling every "
                                   "cycle. Press Apply to tick those boxes.")
        st.button(f"Apply every {int(nth)}th", on_click=_set_pick,
                  args=(cycles[::int(nth)],))
    grid = table.assign(pull=table["cycle"].isin(picked))[["pull", "cycle", "date",
                                                          "lat", "lon"]]
    edited = st.data_editor(
        grid, hide_index=True, height=260, disabled=["cycle", "date", "lat", "lon"],
        key=f"raw_tbl_{f.wmo}_{ss.get('raw_pick_ver', 0)}",
        column_config={
            "pull": st.column_config.CheckboxColumn("pull",
                                                    help="Tick the cycles to download."),
            "cycle": st.column_config.NumberColumn("cycle", format="%d"),
            "date": st.column_config.DatetimeColumn("date", format="YYYY-MM-DD"),
            "lat": st.column_config.NumberColumn("lat", format="%.2f"),
            "lon": st.column_config.NumberColumn("lon", format="%.2f")})
    return [int(c) for c in edited.loc[edited["pull"], "cycle"].tolist()]


def _pull(f, chosen):
    """Download the chosen cycles. A BGC B-file lacks the CTD's TEMP and PSAL,
    so for BGC floats the matching core files come too and are merged in."""
    root = services.root()
    kind = "B-file" if f.is_bgc else "profile file"
    phases = 2 if f.is_bgc else 1
    with st.status(f"Downloading {len(chosen)} {kind}(s) from the GDAC",
                   expanded=True) as status:
        bar = st.progress(0.0, text="Starting…")

        def tick(phase, what):
            def _t(done, total, cyc):
                bar.progress((phase + done / total) / phases,
                             text=f"{done}/{total} {what} (cycle {cyc})")
            return _t

        got = gdac.fetch_cycles(root, f.dac, f.wmo, chosen, f.is_bgc, tick(0, f"{kind}s"))
        ok = {c: rel for c, (rel, _s) in got.items() if rel}
        missing = [c for c, (rel, s) in got.items() if not rel and s is gdac.Fetch.MISSING]
        unreachable = [c for c, (rel, s) in got.items()
                       if not rel and s is gdac.Fetch.UNREACHABLE]
        core = {}
        if f.is_bgc and ok:
            core = {c: rel for c, (rel, _s) in
                    gdac.fetch_cycles(root, f.dac, f.wmo, sorted(ok), False,
                                      tick(1, "core T/S file")).items() if rel}
        bar.progress(1.0, text=f"{len(ok)}/{len(chosen)} downloaded")
        frames, units = [], {}
        for c in sorted(ok):
            df, u = rawfiles.cycle_frame(gdac.local(root, ok[c]), c,
                                         core_path=(gdac.local(root, core[c])
                                                    if c in core else None))
            if df is not None:
                frames.append(df)
                units.update({k: v for k, v in u.items() if v})
        merged = f" · T/S merged for {len(core)}/{len(ok)}" if f.is_bgc else ""
        status.update(label=(f"{len(ok)} downloaded · {len(missing)} missing · "
                             f"{len(unreachable)} unreachable{merged}"),
                      state="complete", expanded=False)
    st.session_state["raw_data"] = pd.concat(frames, ignore_index=True) if frames else None
    st.session_state["raw_units"] = units
    st.session_state["raw_report"] = (len(ok), missing, unreachable)


def _listed(cycles):
    return ", ".join(map(str, cycles[:8])) + ("…" if len(cycles) > 8 else "")


def _report(n_ok, missing, unreachable):
    if unreachable:
        st.error(f"Couldn't reach the GDAC for {len(unreachable)} cycle(s) "
                 f"({_listed(unreachable)}). That's a connection problem, not a missing "
                 "file; pull again to retry.")
    if missing:
        st.warning(f"No raw file exists at the GDAC for {len(missing)} cycle(s) "
                   f"({_listed(missing)}).")


def _plots(f, data, units):
    pulled = sorted(data["cycle"].unique().tolist())
    params = rawfiles.measurand_columns(data)
    if not params:
        st.info("These raw files report no plottable measurands.")
        return
    c1, c2 = st.columns([2, 1])
    chosen = c1.multiselect(
        "Measurands (raw, up to 4)", params, max_selections=4,
        default=rawfiles.default_measurands(params) or params[:1],
        help="Every parameter in the raw files, including intermediate sensor signals. "
             "Each gets its own color-matched x-axis over the shared pressure axis.")
    mode = remember(c2.radio, "Show", ["Individual casts", "Mean ± 1σ"], key="raw_mode",
                    default="Individual casts",
                    valid=lambda m: m in ("Individual casts", "Mean ± 1σ"),
                    help="Individual casts draws every profile separately (colored by "
                         "date for a single measurand), best for spotting drift or an "
                         "odd cast. Mean ± 1σ averages across the pulled profiles, best "
                         "for comparing measurands.")
    st.caption(f"{len(pulled)} profile(s) pulled · cycles {pulled[0]} to {pulled[-1]} · "
               f"{len(data):,} levels.")
    if not chosen:
        st.info("Pick a measurand to plot.")
    elif mode == "Individual casts":
        _casts(data, chosen, units, pulled)
    else:
        profiles = []
        for m in chosen:
            stats = stat_profile(data["pres"], data[m])
            if stats is not None:
                profiles.append((m, *stats, units.get(m)))
        if not profiles:
            st.warning("No finite samples for these measurands.")
        else:
            st.plotly_chart(mean_profiles_figure(profiles, len(pulled) > 1),
                            width="stretch")
            st.caption(f"Mean over {len(pulled)} pulled profile(s)"
                       + (", shaded to ±1 standard deviation" if len(pulled) > 1 else "")
                       + "; each measurand keeps its own color and x-axis.")
    out = rawfiles.csv_frame(data, f.wmo)
    st.download_button(
        f"Download all {len(pulled)} raw profile(s) as one CSV ({len(out):,} rows × "
        f"{len(out.columns)} cols)", icon=":material/download:", key="raw_csv_all",
        data=lambda: out.to_csv(index=False).encode(),
        file_name=f"{f.wmo}_raw_{pulled[0]}-{pulled[-1]}.csv", mime="text/csv",
        help="Everything pulled, not just what's plotted: one row per level per cycle, "
             "with every parameter the raw files report and its QC flag, plus cycle, "
             "time and position. Ready to load straight into MATLAB, pandas or R.")
    st.caption(f"CSV carries all {len(params)} measurand(s) the raw files report, plus "
               "their QC flags, not only the ones plotted above.")


def _casts(data, chosen, units, pulled):
    """One line per (cycle, N_PROF): a cycle's primary and near-surface
    schemes are separate casts; joining them would draw a line from the
    deepest point back to the surface."""
    rank = {c: i for i, c in enumerate(pulled)}
    by = ["cycle", "n_prof"] if "n_prof" in data.columns else ["cycle"]
    series = []
    for m in chosen:
        casts = []
        for key, s in data.groupby(by, sort=True):
            c = key[0] if isinstance(key, tuple) else key
            ok = np.isfinite(s["pres"].to_numpy("float64")) & np.isfinite(s[m].to_numpy("float64"))
            if not ok.any():
                continue
            label = f"cycle {c}"
            if "sampling" in s.columns and str(s["sampling"].iloc[0]) not in ("", "nan"):
                label += f" · {s['sampling'].iloc[0]}"
            when = pd.to_datetime(s["time"].iloc[0], errors="coerce") if "time" in s else pd.NaT
            if pd.notna(when):
                label += f" · {when:%Y-%m-%d}"
            casts.append((label, s.loc[ok, "pres"].to_numpy(), s.loc[ok, m].to_numpy(),
                          rank.get(c, 0) / max(1, len(pulled) - 1)))
        if casts:
            series.append((m, casts))
    if not series:
        st.warning("No finite samples for these measurands.")
        return
    schemes = data["sampling"].nunique() if "sampling" in data.columns else 1
    st.plotly_chart(casts_figure(series, units), width="stretch")
    st.caption(f"Every cast drawn separately, no averaging · "
               f"{max(len(c) for _, c in series)} cast(s) per measurand"
               + (f" ({schemes} sampling schemes, drawn as separate lines)"
                  if schemes > 1 else "")
               + " · " + ("dark to light = oldest to newest cycle." if len(series) == 1
                          else "colored by measurand, each on its own x-axis."))
