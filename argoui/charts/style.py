"""Chart conventions every figure shares.

Legends sit below the plot so the plotly toolbar (top right) never covers
them; reference layers (climatology, bottles, predictions, trend lines) use a
neutral ink that stays legible on both light and dark surfaces.
"""

from dataclasses import dataclass, field

import plotly.graph_objects as go

# Float-type and platform palettes were validated (lightness band, chroma
# floor, colour-vision-deficiency and normal-vision separation) on light and
# dark chart surfaces.
TYPE_HEX_LIGHT = {"Core": "#4FA3DC", "Core · Deep": "#1D5FBF",
                  "BGC": "#4DAE54", "BGC · Deep": "#1E7E46"}
TYPE_HEX_DARK = {"Core": "#4399D6", "Core · Deep": "#1D5FBF",
                 "BGC": "#4CAC53", "BGC · Deep": "#167339"}
MODEL_HEX_LIGHT = ("#4269D0", "#D29A0B", "#239E86", "#E05B44")
MODEL_HEX_DARK = ("#4269D0", "#C08A0C", "#239E86", "#E05B44")

# deck.gl maps sit on an always-light Carto basemap, so they keep light colors
TYPE_RGBA = {"Core": [79, 163, 220, 190], "Core · Deep": [29, 95, 191, 220],
             "BGC": [77, 174, 84, 190], "BGC · Deep": [30, 126, 70, 220]}
OTHER_RGBA = [150, 150, 150, 180]
POINT_RGBA = [214, 40, 40, 255]
TRACK_RGB = [10, 110, 189]

SEASON_HEX = {"Winter": "#4C72B0", "Spring": "#55A868",
              "Summer": "#C44E52", "Fall": "#DD8452"}
MEASURAND_HEX = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")


@dataclass(frozen=True)
class Palette:
    dark: bool
    types: dict
    models: tuple
    ref: str                                  # reference ink
    neutral: str = "#808A95"
    band: str = "rgba(128,138,149,0.25)"
    measurands: tuple = MEASURAND_HEX
    seasons: dict = field(default_factory=lambda: dict(SEASON_HEX))

    def type_color(self, t):
        return self.types.get(t, self.neutral)


LIGHT = Palette(dark=False, types=TYPE_HEX_LIGHT, models=MODEL_HEX_LIGHT, ref="#3D4852")
DARK = Palette(dark=True, types=TYPE_HEX_DARK, models=MODEL_HEX_DARK, ref="#C7CFD8")


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def legend_below(y=-0.18):
    return dict(orientation="h", y=y, yanchor="top", x=0, xanchor="left")


def finish(fig, *, height, title=None, legend="below", legend_y=-0.18, margin=None):
    """Apply the shared typography, title, legend placement ("below", "right"
    for plotly's default column, or "none") and margins."""
    m = dict(l=10, r=10, t=48 if title else 30, b=70 if legend == "below" else 10)
    m.update(margin or {})
    fig.update_layout(height=height, margin=m, font=dict(size=15))
    fig.update_xaxes(title_font_size=16)
    fig.update_yaxes(title_font_size=16)
    if title:
        fig.update_layout(title=dict(text=title, x=0.0, xanchor="left",
                                     font=dict(size=16)))
    if legend == "none":
        fig.update_layout(showlegend=False)
    elif legend == "below":
        fig.update_layout(showlegend=True, legend=legend_below(legend_y))
    else:
        fig.update_layout(showlegend=True)
    return fig


def empty_figure():
    return go.Figure()
