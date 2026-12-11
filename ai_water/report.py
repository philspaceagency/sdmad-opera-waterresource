"""Report figures for the monthly product: maps of the month's COGs, and the water-area time series against rainfall.

    maps = report.map_figure(cog_dir, "2026-11", outlines=sites, path="maps.png")
    rain = report.rainfall_gee(sites, months)                       # Earth Engine: catchment rainfall per site and month
    report.timeseries_rain_figure(table, per_date, rain, months, path="timeseries_rain.png")

Rainfall: monthly total (mm) averaged over each reservoir's **upstream catchment**, built from HydroBASINS level 8
(`WWF/HydroSHEDS/v1/Basins/hybas_8`: the basins touching the reservoir outline and every basin draining into them). Source
`era5land` (ECMWF ERA5-Land daily aggregates, about a week behind real time, ~11 km) by default, or `chirps` (CHIRPS daily,
5 km, a few weeks behind). `days` in the table says how many days of the month the source has, so a month the source does not
fully cover yet is visible instead of silently low.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

WATER, LAND, NODATA = "#1f6fb4", "#efe9dc", "#bdbdbd"
RAIN = "#9ecae1"
LABEL_FIX = {"ambukalo dam": "Ambuklao Dam"}                     # spelling in data/ph_dam.gpkg -> display name


def display_label(label):
    label = LABEL_FIX.get(str(label).lower(), label)
    return label[:-4] + " Dam" if label.endswith(" dam") else label

RAIN_SOURCES = {
    "era5land": dict(collection="ECMWF/ERA5_LAND/DAILY_AGGR", band="total_precipitation_sum", scale_to_mm=1000.0, res_m=11132,
                     label="ERA5-Land"),
    "chirps": dict(collection="UCSB-CHG/CHIRPS/DAILY", band="precipitation", scale_to_mm=1.0, res_m=5566, label="CHIRPS"),
}


# ------------------------------------------------------------------------------------------------ maps
def _scalebar(ax, extent_m, y_frac=0.05):
    """A round-length scale bar in the lower left of a UTM-metre map."""
    w = extent_m[1] - extent_m[0]
    length = next(l for l in (500, 1000, 2000, 5000, 10000, 20000, 50000) if l >= w / 6)
    x0 = extent_m[0] + 0.05 * w
    y0 = extent_m[2] + y_frac * (extent_m[3] - extent_m[2])
    ax.plot([x0, x0 + length], [y0, y0], color="black", lw=3, solid_capstyle="butt")
    ax.text(x0 + length / 2, y0 + 0.015 * (extent_m[3] - extent_m[2]), f"{length / 1000:g} km", ha="center", va="bottom", fontsize=8)


def _outline_utm(site, crs):
    if site is None or getattr(site, "geometry", None) is None:
        return None
    from pyproj import Transformer
    from shapely.ops import transform
    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return transform(t.transform, site.geometry)


def _plot_outline(ax, geom):
    if geom is None:
        return
    polys = getattr(geom, "geoms", [geom])
    for p in polys:
        rings = [p.exterior] + list(getattr(p, "interiors", [])) if hasattr(p, "exterior") else [p]
        for r in rings:
            x, y = r.xy
            ax.plot(x, y, color="#d62728", lw=0.8, alpha=0.8)


def map_figure(cog_dir, month, outlines=None, areas=None, path=None, cols=3, title=None, crop=True, draw_outline=False):
    """One panel per site: the month's water extent COG (water / land / not observed), the water area (the mapped area's outline in red with `draw_outline`),
    a scale bar; `crop` zooms on the water. `outlines`: Site list (from sites.resolve_aoi) to draw the outlines and use the labels. `areas`: DataFrame
    (site, water_km2) to print; default the area counted from the COG."""
    import matplotlib
    import matplotlib.pyplot as plt
    import rasterio
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    by_name = {s.name: s for s in (outlines or [])}
    tag = pd.Period(str(month), "M").strftime("%Y%m")
    files = sorted((d, os.path.join(cog_dir, d, f)) for d in os.listdir(cog_dir) if os.path.isdir(os.path.join(cog_dir, d))
                   for f in os.listdir(os.path.join(cog_dir, d)) if f"-monthly_{tag}_" in f and f.endswith("_surfacewater.tif"))
    if not files:
        raise FileNotFoundError(f"no *monthly_{tag}_*_surfacewater.tif under {cog_dir}")
    n = len(files)
    cols = min(cols, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.9 * rows), squeeze=False)
    cmap = ListedColormap([LAND, WATER, NODATA])
    for ax, (site, f) in zip(axes.flat, files):
        with rasterio.open(f) as s:
            a, b, crs, s_transform = s.read(1), s.bounds, s.crs, s.transform
            px_km2 = abs(s.transform.a * s.transform.e) / 1e6
        img = np.select([a == 1, a == 0], [1, 0], 2)
        ext = (b.left, b.right, b.bottom, b.top)
        ax.imshow(img, cmap=cmap, vmin=0, vmax=2, extent=ext, interpolation="nearest")
        st = by_name.get(site)
        if draw_outline:
            _plot_outline(ax, _outline_utm(st, crs))
        if areas is not None and site in set(areas["site"]):
            km2 = float(areas.loc[areas["site"] == site, "water_km2"].iloc[0])
        else:
            km2 = float((a == 1).sum()) * px_km2
        lab = display_label(st.label if st is not None else site.replace("_", " ").title())
        ax.set_title(f"{lab}\n{pd.Period(str(month), 'M').strftime('%B %Y')}: {km2:.2f} km²", fontsize=10)
        view = ext
        if crop and (a == 1).any():
            rr, cc = np.nonzero(a == 1)
            t = s_transform
            x0, x1 = t.c + t.a * cc.min(), t.c + t.a * (cc.max() + 1)
            y1, y0 = t.f + t.e * rr.min(), t.f + t.e * (rr.max() + 1)
            pad = 0.12 * max(x1 - x0, y1 - y0)
            view = (max(ext[0], x0 - pad), min(ext[1], x1 + pad), max(ext[2], y0 - pad), min(ext[3], y1 + pad))
        _scalebar(ax, view)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(view[0], view[1]); ax.set_ylim(view[2], view[3])
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.legend(handles=[Patch(color=WATER, label="water"), Patch(color=LAND, label="land"), Patch(color=NODATA, label="not observed / outside area")]
               + ([matplotlib.lines.Line2D([], [], color="#d62728", lw=1, label="mapped area outline")] if draw_outline else []),
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(title or f"Monthly surface water extent, {pd.Period(str(month), 'M').strftime('%B %Y')} (Sentinel-1, ai_water)", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    if path:
        fig.savefig(path, dpi=200)
    return fig


# ------------------------------------------------------------------------------------------------ rainfall (Earth Engine)
def catchment_gee(site, level=8, search_km=150):
    """ee.Geometry of the upstream catchment of `site` from HydroBASINS: the basins touching the outline (or the site box) and all
    basins that drain into them, searched within `search_km` of the site."""
    import ee
    geom = site.geometry if getattr(site, "geometry", None) is not None else None
    import json
    from shapely.geometry import mapping
    region = ee.Geometry(json.loads(json.dumps(mapping(geom)))) if geom is not None else ee.Geometry.Rectangle(list(site.bbox))
    basins = ee.FeatureCollection(f"WWF/HydroSHEDS/v1/Basins/hybas_{level}")
    near = basins.filterBounds(region.buffer(search_km * 1000))
    info = near.reduceColumns(ee.Reducer.toList(2), ["HYBAS_ID", "NEXT_DOWN"]).get("list").getInfo()
    touching = set(basins.filterBounds(region).aggregate_array("HYBAS_ID").getInfo())
    up, original = {}, {}
    for hid, nxt in info:
        up.setdefault(int(nxt), []).append(int(hid))
        original[int(hid)] = hid                                       # filter with the values as stored (int or float)
    keep, stack = set(), [int(h) for h in touching]
    while stack:
        h = stack.pop()
        if h in keep:
            continue
        keep.add(h)
        stack.extend(up.get(h, []))
    if not keep:
        return region.buffer(20000), "outline + 20 km (no HydroBASINS match)"
    area = basins.filter(ee.Filter.inList("HYBAS_ID", [original.get(h, h) for h in keep])).geometry().dissolve(maxError=100)
    return area, f"HydroBASINS L{level} upstream catchment ({len(keep)} basins)"


def rainfall_gee(sites, months, source="era5land", level=8, log=print):
    """Monthly rainfall (mm) over each site's upstream catchment: DataFrame site, label, month, rain_mm, days, days_in_month,
    catchment_km2, area_note, source. Needs an initialised Earth Engine (jrc.init_gee)."""
    import ee
    cfg = RAIN_SOURCES[source]
    col = ee.ImageCollection(cfg["collection"]).select(cfg["band"])
    rows = []
    for st in sites:
        area, note = catchment_gee(st, level)
        km2 = area.area(maxError=100).getInfo() / 1e6
        log(f"{st.label}: {note}, {km2:,.0f} km2")
        for m in months:
            c = col.filterDate(str(m.start_time.date()), str((m.end_time + pd.Timedelta(days=1)).date()))
            n = c.size().getInfo()
            mm = None
            if n:
                v = c.sum().multiply(cfg["scale_to_mm"]).reduceRegion(ee.Reducer.mean(), area, cfg["res_m"], maxPixels=1e9, bestEffort=True)
                mm = v.get(cfg["band"]).getInfo()
            rows.append({"site": st.name, "label": st.label, "month": str(m), "rain_mm": None if mm is None else round(float(mm), 1),
                         "days": int(n), "days_in_month": int(m.days_in_month), "catchment_km2": round(km2, 1), "area_note": note,
                         "source": cfg["label"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ time series + rainfall
def timeseries_rain_figure(table, per_date, rain, months, path=None, cols=3, title=None, source_label=None):
    """One panel per site: monthly rainfall bars (right axis) under the water area (per-date points and the monthly median line,
    left axis). The lowest month of water area is marked. `table`: monthly.monthly_table (or monthly_timeseries.csv);
    `per_date`: areas / per_date.csv; `rain`: rainfall_gee (or None for no bars)."""
    import matplotlib.pyplot as plt

    months = [pd.Period(str(m), "M") for m in months]
    t = table.assign(month=table["month"].astype(str))
    d = per_date.assign(date=pd.to_datetime(per_date["date"]))
    labels = list(dict.fromkeys(t.sort_values("label")["label"]))
    n = len(labels)
    cols = min(cols, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 3.9 * rows), squeeze=False)
    mid = {str(m): m.start_time + (m.end_time - m.start_time) / 2 for m in months}
    lo, hi = months[0].start_time, months[-1].end_time
    for ax, lab in zip(axes.flat, labels):
        tt = t[t["label"] == lab].set_index("month").reindex([str(m) for m in months])
        site = t.loc[t["label"] == lab, "site"].iloc[0]
        axr = ax.twinx()
        ax.set_zorder(axr.get_zorder() + 1); ax.patch.set_visible(False)
        if rain is not None and len(rain):
            rr = rain[rain["site"] == site].set_index("month").reindex([str(m) for m in months])
            xs = [mid[m] for m in rr.index]
            partial = (rr["days"] < rr["days_in_month"]).fillna(True).values
            axr.bar(xs, rr["rain_mm"].fillna(0), width=22, color=[("#d9e8f3" if p else RAIN) for p in partial],
                    edgecolor=[("#6b8fb5" if p else RAIN) for p in partial], hatch=None, zorder=1)
            for x, v, p in zip(xs, rr["rain_mm"], partial):
                if pd.notna(v):
                    axr.text(x, v, f"{v:.0f}" + ("*" if p else ""), ha="center", va="bottom", fontsize=7, color="#41729f")
            top = np.nanmax(rr["rain_mm"].astype(float).values) if rr["rain_mm"].notna().any() else 1
            axr.set_ylim(0, top * 2.2)                                  # bars in the lower half, under the water line
            axr.set_ylabel("rainfall (mm / month)", color="#41729f", fontsize=8)
            axr.tick_params(axis="y", colors="#41729f", labelsize=7)
        else:
            axr.set_yticks([])
        dd = d[(d["label"] == lab) & (d["date"] >= lo) & (d["date"] <= hi)]
        ax.plot(dd["date"], dd["water_km2"], ".", ms=4, color="#7f7f7f", alpha=0.6, label="each Sentinel-1 date")
        y = tt["water_km2_median"].astype(float)
        ax.plot([mid[m] for m in tt.index], y, "-o", color="#08306b", lw=2.2, ms=5, label="monthly median water area")
        if y.notna().any():
            k = y.idxmin()
            ax.annotate(f"low: {y[k]:.1f} km²", (mid[k], y[k]), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8,
                        color="#b2182b")
            ax.plot([mid[k]], [y[k]], "o", ms=9, mfc="none", mec="#b2182b", mew=1.5)
            pts = dd["water_km2"].values
            pts = pts[(pts >= 0.6 * np.nanmin(y.values)) & (pts <= 1.4 * np.nanmax(y.values))]   # a stray date does not squash the axis
            yl, yh = np.nanmin(np.r_[y.values, pts]), np.nanmax(np.r_[y.values, pts])
            pad = 0.15 * max(yh - yl, 0.1)
            ax.set_ylim(yl - 2 * pad, yh + pad)
        ax.set_title(display_label(lab), fontsize=11)
        ax.set_ylabel("water area (km²)", fontsize=8)
        ax.set_xlim(lo, hi)
        ax.set_xticks([mid[str(m)] for m in months])
        ax.set_xticklabels([m.strftime("%b") for m in months], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    from matplotlib.patches import Patch
    h, lb = axes.flat[0].get_legend_handles_labels()
    if rain is not None and len(rain):
        src = source_label or (rain["source"].iloc[0] if "source" in rain else "rainfall")
        h += [Patch(color=RAIN, label=f"catchment rainfall ({src})")]
        lb += [f"catchment rainfall ({src})"]
        if (rain["days"] < rain["days_in_month"]).any():
            h += [Patch(facecolor="#d9e8f3", edgecolor="#6b8fb5", label="* month not fully covered yet")]
            lb += ["* month not fully covered by the rainfall data yet"]
    fig.legend(h, lb, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(title or f"Reservoir water area and catchment rainfall, {months[0].strftime('%B')} to {months[-1].strftime('%B %Y')}",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    if path:
        fig.savefig(path, dpi=200)
    return fig


# ------------------------------------------------------------------------------------------------ water occurrence within the month
OCC_CLASSES = [  # (low %, high %, colour, label): share of the month's Sentinel-1 passes on which the pixel was water
    (100, 100, "#0a14c8", "all {d} days"),
    (75, 99, "#3d7fe0", "about {a}–{b} days"),
    (50, 74, "#8fd3f0", "about {a}–{b} days"),
    (1, 49, "#7ccd3c", "fewer than {b1} days (shoreline change)"),
]


def occurrence_figure(cog_dir, month, outlines=None, path=None, cols=3, title=None):
    """One panel per site from the month's frequency COG (`*_surfacewaterfreq.tif`): how often each pixel was water over the
    month's passes, in the classes of OCC_CLASSES (white = never water, grey = not observed), with the area of each class.
    Shows where the shoreline moved during the month (lighter colours) against the water that stayed (dark blue)."""
    import matplotlib.pyplot as plt
    import rasterio
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    by_name = {s.name: s for s in (outlines or [])}
    tag = pd.Period(str(month), "M").strftime("%Y%m")
    files = sorted((d, os.path.join(cog_dir, d, f)) for d in os.listdir(cog_dir) if os.path.isdir(os.path.join(cog_dir, d))
                   for f in os.listdir(os.path.join(cog_dir, d)) if f"-monthly_{tag}_" in f and f.endswith("_surfacewaterfreq.tif"))
    if not files:
        raise FileNotFoundError(f"no *monthly_{tag}_*_surfacewaterfreq.tif under {cog_dir}")
    n = len(files)
    cols = min(cols, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 5.3 * rows), squeeze=False)
    colours = ["#ffffff"] + [c[2] for c in OCC_CLASSES] + [NODATA]
    cmap = ListedColormap(colours)
    for ax, (site, f) in zip(axes.flat, files):
        with rasterio.open(f) as s:
            fr, b, t = s.read(1), s.bounds, s.transform
        px = abs(t.a * t.e) / 1e6
        cls = np.zeros(fr.shape, np.uint8)                              # 0 never water
        for k, (lo, hi, _, _) in enumerate(OCC_CLASSES, start=1):
            cls[(fr >= lo) & (fr <= hi)] = k
        cls[fr == 255] = len(colours) - 1
        ext = (b.left, b.right, b.bottom, b.top)
        ax.imshow(cls, cmap=cmap, vmin=0, vmax=len(colours) - 1, extent=ext, interpolation="nearest")
        wet = (fr != 255) & (fr >= 1)
        if wet.any():
            rr, cc = np.nonzero(wet)
            x0, x1 = t.c + t.a * cc.min(), t.c + t.a * (cc.max() + 1)
            y1, y0 = t.f + t.e * rr.min(), t.f + t.e * (rr.max() + 1)
            pad = 0.12 * max(x1 - x0, y1 - y0)
            view = (max(ext[0], x0 - pad), min(ext[1], x1 + pad), max(ext[2], y0 - pad), min(ext[3], y1 + pad))
        else:
            view = ext
        _scalebar(ax, view)
        ax.set_xlim(view[0], view[1]); ax.set_ylim(view[2], view[3]); ax.set_xticks([]); ax.set_yticks([])
        perm = (cls == 1).sum() * px
        part = sum((cls == k).sum() for k in range(2, len(OCC_CLASSES) + 1)) * px
        st = by_name.get(site)
        lab = display_label(st.label if st is not None else site.replace("_", " ").title())
        ax.set_title(f"{lab}\nUnder water all month: {perm:.1f} km²   |   Only some days: {part:.1f} km²", fontsize=9)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    m = pd.Period(str(month), "M")
    nd = m.days_in_month

    def days_label(lo, hi, tpl):
        import math
        a = math.ceil(lo / 100 * nd)
        nxt = [c[0] for c in OCC_CLASSES if c[0] > hi]                  # the class above starts where this one ends
        b = (math.ceil(min(nxt) / 100 * nd) - 1) if nxt else nd
        return "Under water " + tpl.format(d=nd, a=a, b=b, b1=b + 1)
    fig.legend(handles=[Patch(facecolor=c, label=days_label(lo, hi, l)) for lo, hi, c, l in OCC_CLASSES]
               + [Patch(facecolor="#ffffff", edgecolor="#999999", label="Dry land (never under water)"), Patch(facecolor=NODATA, label="No data")],
               loc="lower center", ncol=3, frameon=False, fontsize=9, title="Days under water in the month", title_fontsize=9)
    first, last = m.start_time.strftime("%d"), m.end_time.strftime("%d %B %Y")
    fig.suptitle(title or f"How many days each area was under water, {first}–{last}\n"
                 f"(estimated from the Sentinel-1 satellite images taken every few days during the month)", fontsize=13)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    if path:
        fig.savefig(path, dpi=200)
    return fig


# ------------------------------------------------------------------------------------------------ water extent on chosen dates
def pick_dates(available, targets):
    """For each target day, the nearest available Sentinel-1 date not already picked (keeps the order of the targets)."""
    avail = sorted({pd.Timestamp(d) for d in available})
    out = []
    for t in (pd.Timestamp(x) for x in targets):
        left = [d for d in avail if d not in out]
        if not left:
            break
        out.append(min(left, key=lambda d: (abs(d - t), d)))
    return sorted(out)


def date_extent_figure(per_date_dir, sites_, targets, path=None, title=None):
    """Rows = sites, columns = the Sentinel-1 dates nearest to `targets` (e.g. the 1st, 10th, 20th and 30th of the month): the
    water extent of that single date (`<per_date_dir>/<site>/..._weekly_YYYYMMDD_..._surfacewater.tif`, written by a run with
    write=("water",)), with its date and area. Same window for every date of a site."""
    import re
    import matplotlib.pyplot as plt
    import rasterio
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    rows = []
    for st in sites_:
        d = os.path.join(per_date_dir, st.name)
        files = {}
        for f in (os.listdir(d) if os.path.isdir(d) else []):
            mm = re.search(r"-weekly_(\d{8})_.*_surfacewater\.tif$", f)
            if mm:
                files[pd.Timestamp(mm.group(1))] = os.path.join(d, f)
        if files:
            rows.append((st, {k: files[k] for k in pick_dates(files, targets)}))
    if not rows:
        raise FileNotFoundError(f"no per-date *_surfacewater.tif under {per_date_dir}: run the month with write=('water',)")
    ncol = max(len(r[1]) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.3 * ncol, 3.6 * len(rows)), squeeze=False)
    cmap = ListedColormap([LAND, WATER, NODATA])
    for i, (st, sel) in enumerate(rows):
        arrs = {}
        for k, f in sel.items():
            with rasterio.open(f) as s:
                a, t, nod = s.read(1), s.transform, s.nodata
            arrs[k] = np.where(a == nod, 255, a) if nod is not None else a
        h, w = next(iter(arrs.values())).shape
        ext = (t.c, t.c + t.a * w, t.f + t.e * h, t.f)
        any_w = np.zeros((h, w), bool)
        for a in arrs.values():
            any_w |= (a == 1)
        if any_w.any():
            rr, cc = np.nonzero(any_w)
            x0, x1 = t.c + t.a * cc.min(), t.c + t.a * (cc.max() + 1)
            y1, y0 = t.f + t.e * rr.min(), t.f + t.e * (rr.max() + 1)
            pad = 0.1 * max(x1 - x0, y1 - y0)
            view = (max(ext[0], x0 - pad), min(ext[1], x1 + pad), max(ext[2], y0 - pad), min(ext[3], y1 + pad))
        else:
            view = ext
        px = abs(t.a * t.e) / 1e6
        for j in range(ncol):
            ax = axes[i][j]
            ax.set_xticks([]); ax.set_yticks([])
            if j >= len(arrs):
                ax.axis("off")
                continue
            k = sorted(arrs)[j]
            a = arrs[k]
            ax.imshow(np.select([a == 1, a == 0], [1, 0], 2), cmap=cmap, vmin=0, vmax=2, extent=ext, interpolation="nearest")
            ax.set_xlim(view[0], view[1]); ax.set_ylim(view[2], view[3])
            ax.set_title(f"{k.strftime('%d %b %Y')}\n{(a == 1).sum() * px:.2f} km²", fontsize=9)
            if j == 0 and len(rows) > 1:
                ax.set_ylabel(display_label(st.label), fontsize=11)
        _scalebar(axes[i][0], view)
    fig.legend(handles=[Patch(color=WATER, label="water"), Patch(color=LAND, label="land"), Patch(color=NODATA, label="no data")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    one = display_label(rows[0][0].label) + ": " if len(rows) == 1 else ""
    fig.suptitle(title or f"{one}surface water extent on each satellite date (Sentinel-1)", fontsize=13)
    fig.tight_layout(rect=(0, 0.06 if len(rows) == 1 else 0.03, 1, 0.9 if len(rows) == 1 else 0.96))
    if path:
        fig.savefig(path, dpi=200)
    return fig


def date_extent_figures(per_date_dir, sites_, targets, out_dir, prefix="water_by_date"):
    """date_extent_figure once per site: one PNG per dam, `<out_dir>/<prefix>_<site>.png`. Returns the paths written."""
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for st in sites_:
        try:
            p = os.path.join(out_dir, f"{prefix}_{st.name}.png")
            fig = date_extent_figure(per_date_dir, [st], targets, path=p)
            plt.close(fig)
            paths.append(p)
        except FileNotFoundError as e:
            print(f"{st.name}: {e}")
    return paths
