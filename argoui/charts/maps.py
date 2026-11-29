"""deck.gl maps: the search results and a float's trajectory.

deck.gl draws every float on one WebGL canvas; an SVG map (plotly geo) gave
each of the ~4,300 live floats its own DOM node and dragged.
"""

import numpy as np
import pandas as pd
import pydeck as pdk

from .style import OTHER_RGBA, POINT_RGBA, TRACK_RGB, TYPE_RGBA


def _fit_zoom(span, steps, fallback):
    return next((z for limit, z in steps if span < limit), fallback)


def results_deck(points, *, near=None):
    """points: wmo, type, lat, lon (and km away). near=(lat, lon, radius_km)
    centers on the search point and marks it in red; otherwise the view fits
    the hits, so a single float is not one pixel lost in an ocean."""
    pts = points.copy()
    pts["color"] = [TYPE_RGBA.get(t, OTHER_RGBA) for t in pts["type"]]
    lat, lon = pts["lat"].to_numpy("float64"), pts["lon"].to_numpy("float64")
    if near:
        center = (near[0], near[1])
        zoom = _fit_zoom(near[2], [(150, 5), (400, 4), (900, 3), (2000, 2)], 1)
    else:
        span = max(float(lat.max() - lat.min()), float(lon.max() - lon.min()), 0.5)
        center = (float(np.median(lat)), float(np.median(lon)))
        zoom = _fit_zoom(span, [(1, 4), (3, 3.5), (8, 3), (20, 2.5), (50, 2), (120, 1.2)], 0.9)
    layers = [pdk.Layer("ScatterplotLayer", id="hits", data=pts,
                        get_position="[lon, lat]", get_fill_color="color",
                        get_radius=18000, radius_min_pixels=4, radius_max_pixels=9,
                        pickable=True, auto_highlight=True)]
    if near:
        layers.append(pdk.Layer("ScatterplotLayer", id="point",
                                data=pd.DataFrame({"lat": [near[0]], "lon": [near[1]]}),
                                get_position="[lon, lat]", get_fill_color=POINT_RGBA,
                                get_radius=26000, radius_min_pixels=7,
                                radius_max_pixels=11, pickable=False))
    tip = "float {wmo} · {type}" + ("\n{km away} km away" if near else "")
    return pdk.Deck(map_style=None, layers=layers, tooltip={"text": tip},
                    initial_view_state=pdk.ViewState(latitude=center[0],
                                                     longitude=center[1], zoom=zoom))


def trajectory_deck(track):
    """track: cycle, lat, lon in time order. Green launch, red latest."""
    path = pdk.Layer("PathLayer",
                     data=pd.DataFrame({"path": [track[["lon", "lat"]].values.tolist()]}),
                     get_path="path", get_color=TRACK_RGB, get_width=4, width_min_pixels=2)
    fixes = pdk.Layer("ScatterplotLayer", data=track, get_position="[lon, lat]",
                      get_fill_color=TRACK_RGB + [140], get_radius=500,
                      radius_min_pixels=2, pickable=True)
    ends = pdk.Layer("ScatterplotLayer",
                     data=pd.DataFrame({"lon": [track["lon"].iloc[0], track["lon"].iloc[-1]],
                                        "lat": [track["lat"].iloc[0], track["lat"].iloc[-1]],
                                        "color": [[0, 170, 70], [210, 40, 20]]}),
                     get_position="[lon, lat]", get_fill_color="color",
                     get_radius=1600, radius_min_pixels=6, pickable=False)
    span = max(float(track["lat"].max() - track["lat"].min()),
               float(track["lon"].max() - track["lon"].min()), 0.5)
    return pdk.Deck(map_style=None, layers=[path, fixes, ends],
                    tooltip={"text": "cycle {cycle}"},
                    initial_view_state=pdk.ViewState(
                        latitude=float(track["lat"].mean()),
                        longitude=float(track["lon"].mean()),
                        zoom=_fit_zoom(span, [(1, 7), (3, 6), (8, 5), (20, 4), (50, 3)], 2)))


def legend_html(points, *, near=False):
    """Colored dots for the types actually on the map, with counts."""
    def dot(c, label):
        return (f"<span style='display:inline-block;width:9px;height:9px;"
                f"border-radius:50%;vertical-align:middle;margin:0 4px 2px 0;"
                f"background:rgba({c[0]},{c[1]},{c[2]},{c[3] / 255:.2f})'></span>{label}")
    items = [dot(TYPE_RGBA[t], f"{t} ({int((points['type'] == t).sum()):,})")
             for t in TYPE_RGBA if (points["type"] == t).any()]
    if (~points["type"].isin(TYPE_RGBA)).any():
        items.append(dot(OTHER_RGBA, "other"))
    if near:
        items.append(dot(POINT_RGBA, "your search point"))
    return ("<div style='font-size:0.95rem;opacity:0.85'>"
            + " &nbsp;·&nbsp; ".join(items) + "</div>")
