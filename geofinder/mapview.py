"""Interactive map of a LocateResult (folium / Leaflet)."""

from __future__ import annotations

import html

import folium
from folium.plugins import HeatMap

from .pipeline import LocateResult

SATELLITE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
REGION_COLORS = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#7f7f7f"]


def _popup(title: str, lat: float, lon: float, lines: list[str]) -> folium.Popup:
    gmaps = f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}"
    earth = f"https://earth.google.com/web/@{lat:.6f},{lon:.6f},500a,8000d,35y,0h,60t,0r"
    body = "<br>".join(html.escape(x) for x in lines)
    return folium.Popup(
        f"<b>{html.escape(title)}</b><br>{body}<br>{lat:.5f}, {lon:.5f}<br>"
        f'<a href="{gmaps}" target="_blank">Google Maps</a> · '
        f'<a href="{earth}" target="_blank">Google Earth 3D</a>',
        max_width=320,
    )


def build_map(res: LocateResult) -> folium.Map:
    m = folium.Map(location=[res.lat, res.lon], zoom_start=6, control_scale=True, tiles=None)
    folium.TileLayer("OpenStreetMap", name="Streets").add_to(m)
    folium.TileLayer(SATELLITE, attr="Tiles &copy; Esri, Maxar, Earthstar Geographics", name="Satellite", show=False).add_to(m)

    if res.candidates:
        top = max(p for _, _, p in res.candidates) or 1.0
        HeatMap(
            [[a, b, p / top] for a, b, p in res.candidates],
            name="Model belief (heatmap)",
            radius=18,
            blur=14,
            min_opacity=0.25,
        ).add_to(m)

    regions = folium.FeatureGroup(name="Guessed regions")
    for i, r in enumerate(res.regions):
        color = REGION_COLORS[i % len(REGION_COLORS)]
        lines = [r.place.get("label", ""), f"confidence {r.confidence:.0%}", f"±{r.radius_km:.0f} km"]
        if r.place.get("address"):
            lines.insert(1, r.place["address"])
        folium.Circle([r.lat, r.lon], radius=max(r.radius_km, 1) * 1000, color=color, weight=2,
                      fill=True, fill_opacity=0.08).add_to(regions)
        folium.Marker(
            [r.lat, r.lon],
            tooltip=f"#{i + 1}: {r.place.get('label', '')} ({r.confidence:.0%})",
            popup=_popup(f"Guess #{i + 1}", r.lat, r.lon, lines),
            icon=folium.Icon(color="red" if i == 0 else "orange", icon="camera" if i == 0 else "question-sign"),
        ).add_to(regions)
    regions.add_to(m)

    if res.source == "exif":
        lines = [res.place.get("address") or res.place.get("label", ""), "from the photo's GPS metadata"]
        if res.photo.camera:
            lines.append(res.photo.camera)
        if res.photo.taken_at:
            lines.append(f"taken {res.photo.taken_at}")
        folium.Marker([res.lat, res.lon], tooltip="Exact GPS from photo",
                      popup=_popup("Exact location (EXIF GPS)", res.lat, res.lon, lines),
                      icon=folium.Icon(color="green", icon="ok-sign")).add_to(m)
        m.location = [res.lat, res.lon]
        m.options["zoom"] = 14
    else:
        r = res.regions[0]
        d = max(r.radius_km, 5) / 111.0 * 1.5
        m.fit_bounds([[r.lat - d, r.lon - d], [r.lat + d, r.lon + d]])

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def map_html(res: LocateResult, height: int = 560) -> str:
    """Self-contained iframe snippet for embedding in a web page."""
    m = build_map(res)
    fig = folium.Figure(height=height)
    m.add_to(fig)
    return fig._repr_html_()
