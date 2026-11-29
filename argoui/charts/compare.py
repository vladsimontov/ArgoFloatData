"""Figures for the Compare page."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..science import KM_TO_MI
from .style import finish

PAIR_DASHES = ("solid", "dash", "dot")


def median_profiles_figure(series, *, param, palette):
    """series: [(label, wmo, binned median Series)] on a shared pressure axis."""
    fig = go.Figure()
    for i, (label, wmo, prof) in enumerate(series):
        fig.add_trace(go.Scatter(
            x=prof.to_numpy(), y=prof.index, mode="lines", name=label,
            line=dict(color=palette.models[i % len(palette.models)], width=2),
            hovertemplate="%{x} at %{y} dbar<extra>" + wmo + "</extra>"))
    fig.update_layout(xaxis_title=param, yaxis_title="pressure (dbar)",
                      yaxis_autorange="reversed")
    return finish(fig, height=540, legend_y=-0.14)


def value_traces(series, palette):
    """series: [(label, wmo, frame with time/value)] -> one trace per float."""
    return [go.Scatter(x=df["time"], y=df["value"], mode="lines+markers", name=label,
                       marker=dict(size=4),
                       line=dict(color=palette.models[i % len(palette.models)], width=2),
                       hovertemplate="%{x|%Y-%m-%d} · %{y}<extra>" + wmo + "</extra>")
            for i, (label, wmo, df) in enumerate(series)]


def distance_traces(pairs, palette):
    """pairs: [(name, frame with time/km)] -> one gray line per float pair."""
    return [go.Scatter(x=df["time"], y=df["km"], mode="lines", name=name,
                       line=dict(color=palette.neutral, width=2,
                                 dash=PAIR_DASHES[k % len(PAIR_DASHES)]),
                       customdata=df["km"] * KM_TO_MI,
                       hovertemplate="%{x|%Y-%m-%d} · %{y:,.0f} km "
                                     "(%{customdata:,.0f} mi) apart<extra>"
                                     + name + "</extra>")
            for k, (name, df) in enumerate(pairs)]


def over_time_figure(values, distances, *, param, pressure, overlay):
    """The measurand at one pressure over time, with the floats' separation.

    overlay=False: two stacked panels on one shared time axis, so zooming
    either zooms both. overlay=True: one panel, separation on a right axis."""
    if values and distances and overlay:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for t in values:
            fig.add_trace(t, secondary_y=False)
        for t in distances:
            t.update(showlegend=True, name=f"{t.name} · right axis")
            fig.add_trace(t, secondary_y=True)
        fig.update_yaxes(title_text=param, secondary_y=False)
        fig.update_yaxes(title_text="separation (km)", rangemode="tozero",
                         showgrid=False, secondary_y=True)
        fig.update_xaxes(title_text="date")
        return finish(fig, height=520, margin=dict(t=50))
    if values and distances:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                            row_heights=[0.62, 0.38],
                            subplot_titles=(f"{param} at {pressure:.0f} dbar",
                                            "Distance apart"))
        for t in values:
            fig.add_trace(t, row=1, col=1)
        for t in distances:
            if len(distances) == 1:
                t.update(showlegend=False)        # the subplot title names it
            fig.add_trace(t, row=2, col=1)
        fig.update_yaxes(title_text=param, row=1, col=1)
        fig.update_yaxes(title_text="separation (km)", rangemode="tozero", row=2, col=1)
        fig.update_xaxes(title_text="date", row=2, col=1)
        return finish(fig, height=680, legend_y=-0.12, margin=dict(t=50))
    if values:
        fig = go.Figure(data=values)
        fig.update_layout(xaxis_title="date", yaxis_title=param)
        return finish(fig, height=400, legend_y=-0.2)
    fig = go.Figure(data=distances)
    fig.update_layout(xaxis_title="date", yaxis_title="separation (km)",
                      yaxis_rangemode="tozero")
    return finish(fig, height=340, legend="below" if len(distances) > 1 else "none",
                  legend_y=-0.25)
