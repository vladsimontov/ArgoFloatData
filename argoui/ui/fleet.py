"""Fleet overview: today's counts, this week's churn, the array's history,
and who runs it. Everything comes from the daily-refreshed index."""

import pandas as pd
import streamlit as st

from .. import config, fleetstats
from ..charts.fleet import (deployments_figure, lifespan_figure, reporting_figure,
                            survival_figure, top_bar_figure)
from . import services, theme
from .state import remember


def render():
    cat = services.catalog()
    st.title("Fleet overview")
    st.caption("The whole array at a glance: today's counts, this week's churn, and the "
               "array's history, all from the daily-refreshed metadata index.")
    _counts(cat)
    _churn()
    pal = theme.palette()
    hist = services.history()
    with st.expander("Fleet analytics · deployments, lifespans and survival since 1999",
                     icon=":material/insights:"):
        if hist.empty:
            st.info("The index has no launch or last-profile dates to chart.")
        else:
            _analytics(hist, pal)
    _who_runs_the_fleet(pal)


def _counts(cat):
    f, s = cat.floats, cat.sensors
    kind = f.get("data_kind", pd.Series(dtype=object))
    deep = int(f["is_deep"].eq(True).sum()) if "is_deep" in f else 0
    sbe61 = s.loc[s["sensor_model"].fillna("").str.contains("SBE61"), "wmo"].nunique()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Floats indexed", f"{len(f):,}", help="Every float searchable in this tool.")
    c2.metric("BGC floats", f"{int((kind == 'bgc').sum()):,}",
              help="Carry biogeochemical sensors (Sprof).")
    c3.metric("Core floats", f"{int((kind == 'core').sum()):,}",
              help="Physical T/S floats (prof.nc).")
    c4.metric("Deep floats", f"{deep:,}",
              help=f"PLATFORM_FAMILY = FLOAT_DEEP · {sbe61:,} with SBE61 (6000 m).")
    c5.metric("Last synced (UTC)", cat.synced_utc,
              help="When the metadata index was last refreshed.")


def _churn():
    new, silent = services.churn()
    net = len(new) - len(silent)
    c1, c2, c3 = st.columns(3)
    c1.metric("New floats (7 days)", f"{len(new):,}",
              help="Floats whose launch date (from their meta file) falls within the last "
                   "7 days. A float joins the index once it starts reporting.")
    c1.caption(fleetstats.count_by_type(new))
    c2.metric("Fell silent (7 days)", f"{len(silent):,}",
              help=f"Floats whose last report crossed the {config.ACTIVE_DAYS}-day "
                   "inactivity line within the last 7 days. Argo floats surface about "
                   "every 10 days, so a longer gap almost always means the float has "
                   "stopped.")
    c2.caption(fleetstats.count_by_type(silent))
    c3.metric("Weekly trend", "growing" if net > 0 else "shrinking" if net < 0 else "steady",
              delta=f"{net:+d} floats" if net else None,
              help="New floats minus newly-silent floats over the last 7 days: the net "
                   "change in the actively reporting array.")
    by_type = fleetstats.net_by_type(new, silent)
    if len(by_type):
        c3.caption(", ".join(f"{t} {int(v):+d}" for t, v in by_type.items()))
    if len(new) or len(silent):
        with st.expander("This week's additions and losses (WMOs)"):
            e1, e2 = st.columns(2)
            e1.markdown("**New**  \n" + _grouped(new))
            e2.markdown("**Fell silent**  \n" + _grouped(silent))


def _grouped(df):
    if df.empty:
        return "none"
    lines = []
    for t, grp in df.groupby("type", sort=True):
        ws = grp["wmo"].tolist()
        lines.append(f"**{t}** ({len(ws)}): " + ", ".join(ws[:30])
                     + (" …" if len(ws) > 30 else ""))
    return "  \n".join(lines)


def _analytics(hist, pal):
    now = services.today()
    types = fleetstats.present_types(hist)
    life = fleetstats.completed_lifespans(hist, now)
    years = hist["launch"].dt.year
    a1, a2, a3 = st.columns(3)
    a1.metric("Reporting now", f"{len(hist) - len(life):,}",
              help=f"Floats whose last profile is within {config.ACTIVE_DAYS} days.")
    a2.metric("Median completed lifespan", f"{life.median():.1f} yr",
              help="Across floats that have stopped reporting: launch to last profile. "
                   "Active floats are not counted, so this is not biased by floats still "
                   "going strong.")
    a3.metric("Busiest deployment year", str(int(years.value_counts().idxmax())),
              help="The calendar year with the most float launches.")

    months = pd.date_range("1999-01-01", now, freq="MS")
    reporting = fleetstats.reporting_counts(hist, months, types)
    deployments = fleetstats.deployments_per_year(hist, types, last=now.year)
    grid, curves = fleetstats.survival_curves(hist, now)
    g1, g2 = st.columns(2)
    g1.markdown("**Reporting floats over time**")
    g1.plotly_chart(reporting_figure(reporting, pal), width="stretch")
    g2.markdown("**Deployments per year**")
    g2.plotly_chart(deployments_figure(deployments, pal), width="stretch")
    g3, g4 = st.columns(2)
    g3.markdown("**Completed lifespans (launch to last profile)**")
    g3.plotly_chart(lifespan_figure(life, pal), width="stretch")
    g4.markdown("**Survival by platform model (top 4)**")
    g4.plotly_chart(survival_figure(grid, curves, pal), width="stretch")
    st.caption("All four charts come from the metadata index alone (launch date, last "
               "profile date, type, platform model), refreshed daily. A float counts as "
               "reporting between its launch and its last profile. Survival curves stop "
               "where a cohort drops below 50 floats.")
    if st.checkbox("Show the numbers as tables", value=False,
                   help="The same data as the charts, for reading exact values or "
                        "copying out."):
        t1, t2 = st.columns(2)
        t1.markdown("**Deployments per year**")
        t1.dataframe(deployments, width="stretch", height=240)
        t2.markdown("**Reporting floats by month**")
        t2.dataframe(reporting.set_axis(months.strftime("%Y-%m")).iloc[::-1],
                     width="stretch", height=240)


def _who_runs_the_fleet(pal):
    st.subheader("Who runs the fleet")
    c1, c2 = st.columns([1, 2])
    scope = remember(c1.segmented_control, "Scope", ["Active now", "All time"],
                     key="fleet_who_scope", default="Active now", required=True,
                     valid=lambda v: v in ("Active now", "All time"),
                     label_visibility="collapsed")
    all_time = scope == "All time"
    by_pi, by_proj = services.activity(all_time)
    types = [t for t in config.FLOAT_TYPES
             if t in by_pi.columns or t in by_proj.columns]
    options = ["All types", *types]
    pick = remember(c2.segmented_control, "Float type", options, key="fleet_who_type",
                    default="All types", required=True, valid=lambda v: v in options,
                    label_visibility="collapsed",
                    help="Pick one float type to re-rank the charts by that type alone; "
                         "a Deep specialist can top the Deep list without cracking the "
                         "overall top 10.")
    only = None if pick == "All types" else pick
    word = "ever" if all_time else "active"
    suffix = f" ({only})" if only else ""
    p1, p2 = st.columns(2)
    for col, table, title in (
            (p1, by_pi, ("Largest float deployers of all time" if all_time
                         else "Most active principal investigators") + suffix),
            (p2, by_proj, ("Largest programs of all time" if all_time
                           else "Biggest programs right now") + suffix)):
        top = fleetstats.top_n(table, 10, only)
        col.markdown(f"**{title}**")
        if top is None or top.empty:
            col.info(f"No {only} floats in this view." if only else
                     "No attribution data in the index.")
        else:
            col.plotly_chart(top_bar_figure(top, pal, word=word, legend=only is None),
                             width="stretch")
    st.caption(("Every float ever indexed at the GDAC since 1997, active or not"
                if all_time else f"Floats reporting within {config.ACTIVE_DAYS} days")
               + ", split by float type. A float run by a team credits every named PI, "
                 "so PI counts can overlap; spelling variants are grouped into people the "
                 "same way as the search filter.")
