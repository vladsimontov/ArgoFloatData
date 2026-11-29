"""Single-float figures: the profile with its reference layers, the depth-time
section, the time series at one pressure, and the T-S diagram."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..science import SEASONS
from .style import finish

try:
    import gsw
except Exception:                  # pragma: no cover
    gsw = None


# untitled and slim: on a phone a rotated colorbar title plus its tick labels
# took a third of the width. What the color means goes in the chart title.
COLORBAR = dict(thickness=10, xpad=4, tickfont=dict(size=11))


def time_coloring(df):
    """Marker colors (time as ns, or cycle), colorbar, hover data and hover tail."""
    if "time" in df.columns:
        t = pd.to_datetime(df["time"], errors="coerce")
        c = t.to_numpy("datetime64[ns]").astype("int64").astype("float64")
        c[t.isna().to_numpy()] = np.nan
        lo, hi = (np.nanmin(c), np.nanmax(c)) if np.isfinite(c).any() else (np.nan, np.nan)
        ticks = list(np.linspace(lo, hi, 5)) if np.isfinite(lo) else []
        cbar = dict(COLORBAR, tickvals=ticks,
                    ticktext=[pd.Timestamp(int(x)).strftime("%b %Y") for x in ticks])
        return c, cbar, t.dt.strftime("%Y-%m-%d").to_numpy(), "<br>%{customdata}"
    c = df["cycle"].to_numpy()
    return c, dict(COLORBAR), c, \
        "<br>cycle %{customdata}"


def _band(fig, lo, hi, pres, fill, col):
    """A shaded band between two x curves, drawn under the data."""
    fig.add_trace(go.Scatter(x=lo, y=pres, mode="lines", legendgroup="woa",
                             line=dict(width=0), hoverinfo="skip", showlegend=False),
                  row=1, col=col)
    fig.add_trace(go.Scatter(x=hi, y=pres, mode="lines", legendgroup="woa",
                             line=dict(width=0), fill="tonextx", fillcolor=fill,
                             hoverinfo="skip", showlegend=False), row=1, col=col)


def _band_edges(fig, lo, hi, pres, ink, col):
    """Dotted envelope edges over the scatter, so the band reads even where
    the data cloud covers its fill."""
    for x, tag in ((lo, "-1 sd"), (hi, "+1 sd")):
        fig.add_trace(go.Scatter(
            x=x, y=pres, mode="lines", showlegend=False, legendgroup="woa",
            line=dict(color=ink, width=2.4, dash="dot"),
            hovertemplate="%{x:.4g} at %{y:.0f} dbar<extra>WOA23 " + tag + "</extra>"),
            row=1, col=col)


def _padded(lo, hi, frac=0.05):
    pad = frac * ((hi - lo) or 1.0)
    return [lo - pad, hi + pad]


def profile_figure(df, *, value_name, pres_name, value_label, pres_label, title,
                   palette, woa=None, bottles=None, canyon=None):
    """Every sample of one parameter against pressure, colored by date.

    woa (a reference.WoaMatch) turns the chart into two panels sharing one
    reversed pressure axis: profile plus climatology on the left, float minus
    WOA23 on the right, each with the +-1 sd spread. bottles (BottleMatch)
    adds GLODAP samples as x marks; canyon (binned Series) adds the CANYON-B
    prediction. Plotly legend groups let each family be hidden by clicking.
    Axes are pinned to the float's extent so hiding a reference family never
    rescales the view."""
    colors, cbar, cdata, tail = time_coloring(df)
    hover = (f"{value_name}=%{{x:.4g}}<br>{pres_name}=%{{y:.1f}} dbar{tail}"
             "<extra></extra>")
    main = go.Scattergl(x=df["value"], y=df["pres"], mode="markers",
                        name="Float data", legendgroup="float",
                        marker=dict(size=4, color=colors, colorscale="Viridis",
                                    colorbar=cbar),
                        customdata=cdata, hovertemplate=hover)
    ink = palette.ref
    if woa is not None:
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                            column_widths=[0.62, 0.38], horizontal_spacing=0.05)
        b = woa.band
        bp = b["pres"] if woa.has_band else None
        if woa.has_band:
            _band(fig, b["val"] - b["sd"], b["val"] + b["sd"], bp, palette.band, 1)
        fig.add_trace(main, row=1, col=1)
        fig.add_trace(go.Scatter(
            x=woa.profile["val"], y=woa.profile["pres"], mode="lines",
            name="WOA23 mean ± 1 sd", legendgroup="woa",
            line=dict(color=ink, width=3, dash="dash"),
            hovertemplate="%{x:.4g} at %{y:.0f} dbar<extra>WOA23 climatology</extra>"),
            row=1, col=1)
        if woa.has_band:
            _band_edges(fig, b["val"] - b["sd"], b["val"] + b["sd"], bp, ink, 1)
            _band(fig, -b["sd"], b["sd"], bp, palette.band, 2)
        ok = np.isfinite(woa.residual)
        fig.add_trace(go.Scattergl(
            x=woa.residual[ok], y=woa.pres[ok], mode="markers",
            legendgroup="float", showlegend=False,
            marker=dict(size=4, color=np.asarray(colors)[ok], colorscale="Viridis",
                        showscale=False),
            customdata=np.asarray(cdata)[ok],
            hovertemplate="Δ %{x:.4g}<br>%{y:.1f} dbar<br>%{customdata}"
                          "<extra>float minus WOA23</extra>"), row=1, col=2)
        if ok.any():
            fig.add_trace(go.Scatter(
                x=woa.residual_median.to_numpy(), y=woa.residual_median.index,
                mode="lines", name="Median residual", legendgroup="med",
                line=dict(color=ink, width=3),
                hovertemplate="median Δ %{x:.4g} at %{y:.0f} dbar<extra></extra>"),
                row=1, col=2)
            if woa.has_band:
                _band_edges(fig, -b["sd"], b["sd"], bp, ink, 2)
        fig.add_vline(x=0, row=1, col=2, line_color=palette.neutral,
                      line_dash="dot", line_width=1)
        xv = df["value"].to_numpy("float64")
        fig.update_xaxes(range=_padded(float(np.nanmin(xv)), float(np.nanmax(xv))),
                         title_text=value_label, row=1, col=1)
        if ok.any():
            fig.update_xaxes(range=_padded(min(float(np.nanmin(woa.residual[ok])), 0.0),
                                           max(float(np.nanmax(woa.residual[ok])), 0.0)),
                             row=1, col=2)
        fig.update_xaxes(title_text="float minus WOA23", row=1, col=2)
        fig.update_yaxes(range=[float(np.nanmax(woa.pres)) * 1.03, 0])
        fig.update_yaxes(title_text=pres_label, row=1, col=1)
        target = dict(row=1, col=1)
    else:
        fig = go.Figure(main)
        fig.update_xaxes(title=value_label)
        fig.update_yaxes(autorange="reversed", title=pres_label)
        target = {}

    if bottles is not None:
        g = bottles.bottles
        fig.add_trace(go.Scattergl(
            x=g["val"], y=g["pres"], mode="markers",
            name="Bottle samples (GLODAP)", legendgroup="bottles",
            marker=dict(symbol="x", size=6, color=ink),
            customdata=np.stack([g["year"].to_numpy("float64"),
                                 g["km"].to_numpy("float64")], axis=1),
            hovertemplate="%{x:.4g} at %{y:.0f} dbar<br>cruise year %{customdata[0]:.0f}"
                          " · %{customdata[1]:.0f} km away<extra>GLODAP bottle</extra>"),
            **target)
    if canyon is not None and len(canyon) > 1:
        fig.add_trace(go.Scatter(
            x=canyon.to_numpy(), y=canyon.index.to_numpy("float64"), mode="lines",
            name="CANYON-B prediction", legendgroup="canyonb",
            line=dict(color=ink, width=2.5, dash="dashdot"),
            hovertemplate="%{x:.4g} at %{y:.0f} dbar<extra>CANYON-B prediction</extra>"),
            **target)

    layered = woa is not None or bottles is not None or (canyon is not None and len(canyon) > 1)
    return finish(fig, height=600 if layered else 560, title=title,
                  legend="below" if layered else "none", legend_y=-0.12,
                  margin=dict(b=80))


def section_figure(pgrid, times, Z, *, z_label, mld, title):
    """Depth-time section (Hovmoller) with the mixed-layer depth on top."""
    fig = go.Figure(go.Heatmap(
        x=times, y=pgrid, z=Z, colorscale="Viridis",
        colorbar=dict(COLORBAR),
        hovertemplate="time=%{x|%Y-%m-%d}<br>pres=%{y:.0f} dbar"
                      "<br>" + z_label + "=%{z:.3g}<extra></extra>"))
    if mld is not None and len(mld):
        fig.add_trace(go.Scatter(x=mld["time"], y=mld["mld"], mode="lines",
                                 line=dict(color="white", width=1.5, dash="dot"),
                                 name="Mixed-layer depth"))
    fig.update_yaxes(autorange="reversed", title="PRES [decibar]")
    fig.update_xaxes(nticks=6)
    return finish(fig, height=460, title=title, legend="below", legend_y=-0.16,
                  margin=dict(l=0, r=0))


def timeseries_figure(near, *, ycol, y_label, value_name, title, palette,
                      sen=None, t_years=None, bottles=None):
    """One parameter at one pressure over time, colored by season, with the
    Sen trend line and (optionally) nearby bottle samples as x marks."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=near["time"], y=near[ycol], mode="lines",
                             line=dict(color="rgba(150,150,150,0.4)", width=1),
                             showlegend=False, hoverinfo="skip"))
    for s in SEASONS:
        sub = near[near["season"] == s]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["time"], y=sub[ycol], mode="markers", name=s,
            marker=dict(size=8, color=palette.seasons[s]), customdata=sub["pres"],
            hovertemplate=(f"{value_name}=%{{y:.3g}}<br>time=%{{x|%Y-%m-%d}}"
                           f"<br>pres=%{{customdata:.1f}} dbar<br>season={s}"
                           "<extra></extra>")))
    if sen is not None and np.isfinite(sen.get("sen", np.nan)):
        y = near[ycol].to_numpy("float64")
        intercept = np.median(y) - sen["sen"] * np.median(t_years)
        fig.add_trace(go.Scatter(x=near["time"], y=sen["sen"] * t_years + intercept,
                                 mode="lines", name=f"Sen slope {sen['sen']:+.3g}/yr",
                                 line=dict(color=palette.ref, width=2, dash="dash")))
    if bottles is not None and len(bottles):
        when = pd.to_datetime(dict(year=bottles["year"],
                                   month=bottles["month"].clip(lower=1, upper=12),
                                   day=15), errors="coerce")
        fig.add_trace(go.Scatter(
            x=when, y=bottles["val"], mode="markers", name="GLODAP bottles",
            marker=dict(symbol="x", size=7, color=palette.ref),
            customdata=np.stack([bottles["pres"].to_numpy("float64"),
                                 bottles["km"].to_numpy("float64")], axis=1),
            hovertemplate=(f"{value_name}=%{{y:.3g}}<br>time=%{{x|%Y-%m}}<br>"
                           "pres=%{customdata[0]:.0f} dbar · %{customdata[1]:.0f} km away"
                           "<extra>GLODAP bottle</extra>")))
    fig.update_layout(yaxis_title=y_label)
    fig.update_xaxes(nticks=6)
    return finish(fig, height=500, title=title, legend="below", legend_y=-0.2,
                  margin=dict(l=0, r=0, b=90))


def ts_figure(tsdf, xn, yn, *, title):
    """T-S diagram colored by pressure, with sigma-0 contours when TEOS-10
    absolute salinity and conservative temperature are available."""
    fig = go.Figure()
    if gsw is not None and xn == "SA":
        sa = np.linspace(tsdf["sal"].min(), tsdf["sal"].max(), 60)
        ct = np.linspace(tsdf["temp"].min(), tsdf["temp"].max(), 60)
        SAg, CTg = np.meshgrid(sa, ct)
        with np.errstate(invalid="ignore"):
            dens = gsw.sigma0(SAg, CTg)
        fig.add_trace(go.Contour(x=sa, y=ct, z=dens, showscale=False,
                                 contours=dict(coloring="lines", showlabels=True),
                                 line=dict(width=1), colorscale="Greys",
                                 hoverinfo="skip", name="sigma0"))
    fig.add_trace(go.Scattergl(
        x=tsdf["sal"], y=tsdf["temp"], mode="markers", name="samples",
        marker=dict(size=3, color=tsdf["pres"], colorscale="Viridis_r", showscale=True,
                    colorbar=dict(COLORBAR)),
        hovertemplate=f"{xn}=%{{x:.2f}}<br>{yn}=%{{y:.2f}}"
                      "<br>pres=%{marker.color:.0f} dbar<extra></extra>"))
    fig.update_layout(xaxis_title=f"{xn} [{'g/kg' if xn == 'SA' else 'psu'}]",
                      yaxis_title=f"{yn} [degree_Celsius]")
    return finish(fig, height=540, title=title, legend="none", margin=dict(l=0, r=0))
