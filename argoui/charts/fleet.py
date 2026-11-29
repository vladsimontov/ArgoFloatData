"""Whole-array figures for the Fleet page, plus the simple line chart the Tech
section uses."""

import plotly.graph_objects as go

from .style import finish


def reporting_figure(counts, palette):
    """counts: months x float types, floats reporting in each month."""
    fig = go.Figure()
    for t in counts.columns:
        fig.add_trace(go.Scatter(
            x=counts.index, y=counts[t], name=t, mode="lines",
            line=dict(color=palette.type_color(t), width=2),
            hovertemplate="%{x|%Y-%m} · %{y:,} reporting<extra>" + t + "</extra>"))
    fig.update_layout(yaxis_title="floats")
    return finish(fig, height=380, legend_y=-0.12)


def deployments_figure(dep, palette):
    """dep: years x float types, launches per year (stacked)."""
    fig = go.Figure()
    for t in dep.columns:
        fig.add_trace(go.Bar(
            x=dep.index, y=dep[t], name=t, marker_color=palette.type_color(t),
            hovertemplate="%{x} · %{y:,} launched<extra>" + t + "</extra>"))
    fig.update_layout(barmode="stack", yaxis_title="floats launched")
    return finish(fig, height=380, legend_y=-0.12)


def lifespan_figure(years, palette):
    fig = go.Figure(go.Histogram(
        x=years, xbins=dict(start=0, end=12, size=0.5),
        marker_color=palette.type_color("Core"),
        hovertemplate="%{x} yr · %{y:,} floats<extra></extra>"))
    fig.update_layout(xaxis_title="years", yaxis_title="floats")
    return finish(fig, height=380, legend="none")


def survival_figure(grid, curves, palette):
    fig = go.Figure()
    for (model, fractions), color in zip(curves.items(), palette.models):
        fig.add_trace(go.Scatter(
            x=grid, y=fractions, name=model, mode="lines", line=dict(color=color, width=2),
            hovertemplate="%{x:.2f} yr · %{y:.0%} still reporting<extra>" + model + "</extra>"))
    fig.update_layout(xaxis_title="years since launch", yaxis_title="still reporting",
                      yaxis_tickformat=".0%")
    return finish(fig, height=380, legend_y=-0.22)


def top_bar_figure(table, palette, *, word, legend=True):
    """Horizontal stacked bars, one segment per float type, biggest on top."""
    fig = go.Figure()
    for t in [c for c in palette.types if c in table.columns]:
        fig.add_trace(go.Bar(
            y=table.index, x=table[t], name=t, orientation="h",
            marker_color=palette.type_color(t),
            hovertemplate="%{y} · %{x:,} " + word + "<extra>" + t + "</extra>"))
    fig.update_layout(barmode="stack", xaxis_title=f"{word} floats")
    return finish(fig, height=440, legend="below" if legend else "none",
                  margin=dict(t=20))


def line_figure(x, y, *, x_title, y_title, color):
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers",
                               line=dict(color=color, width=2), marker=dict(size=5),
                               hovertemplate="cycle %{x:.0f} · %{y}<extra></extra>"))
    fig.update_layout(xaxis_title=x_title, yaxis_title=y_title)
    return finish(fig, height=340, legend="none")
