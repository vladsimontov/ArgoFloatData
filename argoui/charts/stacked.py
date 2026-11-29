"""Several measurands on one reversed pressure axis, each with its own
color-matched x-axis (the first along the bottom, the rest stacked on top)."""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from .style import MEASURAND_HEX, rgba


def stacked_layout(items, colors=MEASURAND_HEX):
    """Layout for [(name, units)]: returns (layout dict, x-axis refs). Each top
    axis gets its own band of height for its title and ticks, so stacked
    titles never smear into the neighbouring tick labels."""
    ntop = len(items) - 1
    plot_px, band_px, head_px = 560, 88, 44
    height = plot_px + (band_px * ntop + head_px if ntop else 0)
    step = band_px / height if ntop else 0.0
    ytop = plot_px / height if ntop else 1.0
    layout = {"height": height, "margin": dict(l=64, r=24, t=10, b=46),
              "showlegend": False, "font": dict(size=15),
              "yaxis": dict(title="PRES [decibar]", autorange="reversed",
                            domain=[0.0, ytop])}
    refs = []
    for i, (name, units) in enumerate(items):
        color = colors[i % len(colors)]
        refs.append("x" if i == 0 else f"x{i + 1}")
        ax = dict(title=dict(text=f"{name} [{units}]" if units else name,
                             font=dict(color=color, size=14)),
                  tickfont=dict(color=color, size=12), showgrid=(i == 0),
                  zeroline=False)
        if i == 0:
            layout["xaxis"] = dict(ax, side="bottom")
        else:
            layout[f"xaxis{i + 1}"] = dict(
                ax, overlaying="x", side="top", anchor="free",
                position=min(1.0, ytop + step * (i - 1) + step * 0.18))
    return layout, refs


def mean_profiles_figure(profiles, show_band=True, colors=MEASURAND_HEX):
    """profiles: [(name, pres, mean, std, units)]; each mean line optionally
    shaded to +-1 standard deviation."""
    layout, refs = stacked_layout([(p[0], p[4]) for p in profiles], colors)
    fig = go.Figure()
    for i, (name, pres, mean, std, _units) in enumerate(profiles):
        color, xa = colors[i % len(colors)], refs[i]
        if show_band and np.any(std > 0):
            fig.add_trace(go.Scatter(
                x=np.concatenate([mean + std, (mean - std)[::-1]]),
                y=np.concatenate([pres, pres[::-1]]),
                fill="toself", fillcolor=rgba(color, 0.13), line=dict(width=0),
                hoverinfo="skip", showlegend=False, xaxis=xa, yaxis="y"))
        fig.add_trace(go.Scatter(
            x=mean, y=pres, mode="lines", line=dict(color=color, width=2), name=name,
            xaxis=xa, yaxis="y", customdata=std,
            hovertemplate=f"{name}=%{{x:.4g}} ± %{{customdata:.3g}}"
                          "<br>PRES=%{y:.0f} dbar<extra></extra>"))
    fig.update_layout(**layout)
    return fig


def casts_figure(series, units, colors=MEASURAND_HEX):
    """Every cast drawn on its own, never averaged. series is
    [(name, [(label, pres, values, date_fraction)])]. One measurand colors its
    casts oldest to newest (the drift view); several take their measurand's
    color at low opacity."""
    layout, refs = stacked_layout([(name, units.get(name)) for name, _ in series], colors)
    fig = go.Figure()
    single = len(series) == 1
    for i, (name, casts) in enumerate(series):
        base = colors[i % len(colors)]
        ramp = (px.colors.sample_colorscale("Viridis", [c[3] for c in casts])
                if single and casts else None)
        for j, (label, pres, vals, _frac) in enumerate(casts):
            fig.add_trace(go.Scattergl(
                x=vals, y=pres, mode="lines",
                line=dict(color=ramp[j] if ramp else rgba(base, 0.45), width=1.3),
                xaxis=refs[i], yaxis="y", showlegend=False,
                hovertemplate=(f"{label}<br>{name}=%{{x:.4g}}"
                               "<br>PRES=%{y:.1f} dbar<extra></extra>")))
    fig.update_layout(**layout)
    return fig
