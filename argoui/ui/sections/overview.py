"""Overview: who the float is, where it has been, what it carries, how its
data is flagged, and how its sensors are calibrated."""

import pandas as pd
import streamlit as st

from ...floatdata import is_missing
from ...science import format_position, region_label
from .. import services

DATA_FILE = {"core": "core (prof.nc, physical T/S)", "bgc": "BGC (Sprof.nc, synthetic)"}


def _kv(pairs):
    def show(v):
        s = "" if is_missing(v) else str(v).strip()
        return s or "-"
    return "\n".join(f"**{k}:** {show(v)}  " for k, v in pairs)


def render(cat, f):
    st.subheader(f"Float {f.wmo}")
    if f.row is not None:
        _dossier(f)
    st.markdown("---")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Sensors on this float**")
        cols = ["sensor", "sensor_model", "sensor_maker", "sensor_serial_no"]
        st.dataframe(f.sensors[[c for c in cols if c in f.sensors]].reset_index(drop=True),
                     width="stretch", height=260, hide_index=True)
    with c2:
        st.markdown("**Measurands on board**")
        st.write(", ".join(f.measurands()) or "_(not listed in the index; read from "
                                               "the data file)_")
    st.markdown("---")
    _quality(f)
    _calibration(f)


def _dossier(f):
    launch, last = f.meta("launch"), f.meta("last")
    if last is None and pd.notna(f.latest):
        last = pd.Timestamp(f.latest)
    lat, lon = f.meta("last_lat"), f.meta("last_lon")
    if lat is None or lon is None:
        pos = f.positions()
        if len(pos):
            lat, lon = float(pos["lat"].iloc[-1]), float(pos["lon"].iloc[-1])
    deployed = "-"
    if launch is not None and last is not None and last >= launch:
        days = (last - launch).days
        deployed = f"{days:,} days (~{days / 365.25:.1f} yr)"
    have_pos = lat is not None and lon is not None
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Identity**")
        st.markdown(_kv([("WMO", f.wmo),
                         ("Float serial no.", f.meta("float_serial_no")),
                         ("Platform type", f.meta("platform_type")),
                         ("Platform maker", f.meta("platform_maker")),
                         ("WMO inst type", f.meta("wmo_inst_type")),
                         ("Data file", DATA_FILE.get(f.meta("data_kind"), "-")),
                         ("DAC", f.dac)]))
    with c2:
        st.markdown("**Deployment**")
        st.markdown(_kv([("Launch date", f"{launch:%Y-%m-%d}" if launch is not None
                          else f.meta("launch_date")),
                         ("Days deployed", deployed),
                         ("Last profile", f"{last:%Y-%m-%d}" if last is not None else "-"),
                         ("Last position", format_position(lat, lon) if have_pos else "-"),
                         ("Region (approx.)",
                          region_label(float(lat), float(lon)) if have_pos else "-")]))
    with c3:
        st.markdown("**Project**")
        st.markdown(_kv([("Project", f.meta("project_name")), ("PI", f.meta("pi_name"))]))


def _quality(f):
    st.markdown("**Data quality (QC flags)**")
    table, pos = f.qc_summary()
    if table.empty:
        st.caption("No QC flags are reported in this float's file.")
        return
    st.caption("Argo flags every measurement: 1 good, 2 probably good, 3 probably bad, "
               "4 bad, 5 changed, 8 estimated, 0 not assessed. **good %** counts flags "
               "1/2/5/8, **questionable %** is flag 3, **bad %** is flag 4 (any "
               "remainder is flag 0, not assessed). **cycle grades** grade each cycle "
               "by its fraction of good data (A = 100%, B = 75 to 100%, down to F = "
               "0%). These are the reported flags; delayed-mode QC may refine them.")
    st.dataframe(table, width="stretch", hide_index=True)
    if pos:
        st.caption("Per-cycle location and time QC: "
                   + ", ".join(f"{k} {g}/{t} cycles good" for k, (g, t) in pos.items())
                   + ".")


def _calibration(f):
    with st.expander("Calibration coefficients (all measurands)",
                     icon=":material/tune:"):
        st.caption("How each parameter is calibrated: factory / pre-deployment sensor "
                   "coefficients (from meta.nc) that convert raw counts to physical "
                   "units, and delayed-mode (DMQC) adjustments (from the profile file). "
                   "Blank where a float doesn't report them.")
        rows = (services.factory_calibration(f.dac, f.wmo) if f.dac else []) \
            + f.scientific_calibration()
        if not rows:
            st.info("No calibration coefficients are reported in this float's files.")
            return
        df = pd.DataFrame(rows)[["measurand", "source", "coefficient", "equation",
                                 "comment", "date"]]
        st.dataframe(df, width="stretch", hide_index=True,
                     height=min(80 + 28 * len(df), 460))
