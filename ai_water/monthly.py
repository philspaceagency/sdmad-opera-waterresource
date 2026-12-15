"""Monthly product: ONE month of water-extent COGs per water body, plus a water-area time series over the last N months.

    run_monthly(sites, model, "2026-11", n_months=6, out_dir="outputs/monthly", ...)

maps every Sentinel-1 date from the first day of the series (June 2026 for November and 6 months) to the end of the report month,
but keeps rasters for the report month only:

    <out_dir>/<YYYYMM>/
        series/areas.csv           water area per site, date and pass, months 1 .. N-1 (no rasters written)
        month/areas.csv            the same for the report month, + month/<site>/frequency.tif (the month's composite, see batch.py)
        cog/<site>/philsa_multimodal-surfacewater-monthly_<YYYYMM>_v0.1.0_r01_surfacewater.tif       1 water, 0 land, 255 not observed
        cog/<site>/philsa_multimodal-surfacewater-monthly_<YYYYMM>_v0.1.0_r01_surfacewaterfreq.tif   water frequency of the month, %
        cog/monthly_extent_areas.csv   area of the monthly extent per site
        timeseries/monthly_timeseries.csv   one row per site and month: median water area of the month's dates (+ min, max, counts, flag)
        timeseries/report_month.csv         the report month per site, with the change vs the month before and the first month
        timeseries/per_date.csv             every date used
        timeseries/timeseries.png           one panel per site

With product="per_date" the report month is delivered instead as the per-date set of the earlier weekly products (batch.py,
naming.py), and no monthly COG is written:

    <out_dir>/<YYYYMM>/
        perdate/<site>/philsa_multimodal-surfacewater-weekly_<YYYYMMDD>_v0.1.0_r01_{surfacewater.tif, flags.tif, preview.png,
                       surfacewater.gpkg}   one set per Sentinel-1 date of the report month
        perdate/<site>/frequency.tif, frequency_ascending.tif, frequency_descending.tif, n_obs.tif   the report month's composite
        perdate/areas.csv
        timeseries/...             as above

A pixel is water for the month when it was water on at least `min_freq` % (default 50) of its valid observations, the frequency being the
minimum over the two pass directions (radar shadow, see batch.py). Both runs resume: re-running the same month reads no pass twice.
"""
from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pandas as pd

from . import batch, naming

MIN_FREQ = 50
PRODUCTS = ("monthly", "per_date")
PER_DATE_WRITE = ("water", "flags", "preview", "gpkg")   # the per-date set of the weekly products


# ------------------------------------------------------------------------------------------------ months
def months_window(report_month, n_months=6):
    """[first, ..., report] as pandas monthly Periods."""
    end = pd.Period(str(report_month), "M")
    if n_months < 1:
        raise ValueError("n_months must be >= 1")
    return [end - i for i in range(n_months - 1, -1, -1)]


def _day(p, last=False):
    return str((p.end_time if last else p.start_time).date())


def monthly_cog_name(month, kind="surfacewater", version=naming.PRODUCT_VERSION, revision=naming.REVISION):
    """File name of the monthly product: kind 'surfacewater' (extent) or 'surfacewaterfreq' (frequency)."""
    return f"{naming.PREFIX}-surfacewater-monthly_{pd.Period(str(month), 'M').strftime('%Y%m')}_v{version}_{revision}_{kind}.tif"


# ------------------------------------------------------------------------------------------------ COG
def _write_cog(path, arr, src_profile, tags):
    import rasterio
    p = {k: src_profile[k] for k in ("crs", "transform", "width", "height")}
    p.update(driver="COG", count=1, dtype="uint8", nodata=255, compress="DEFLATE", blocksize=512, overview_resampling="nearest")
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype(np.uint8), 1)
        dst.update_tags(**tags)


def write_month_cogs(month_dir, cog_dir, month, min_freq=MIN_FREQ, version=naming.PRODUCT_VERSION, revision=naming.REVISION):
    """COGs of the month from every `<month_dir>/<site>/frequency.tif`; returns a DataFrame of the monthly extent area per site."""
    import rasterio
    rows = []
    for site in sorted(os.listdir(month_dir)) if os.path.isdir(month_dir) else []:
        f = os.path.join(month_dir, site, "frequency.tif")
        if not os.path.isfile(f):
            continue
        with rasterio.open(f) as src:
            freq, prof = src.read(1), src.profile
            px_km2 = abs(src.transform.a * src.transform.e) / 1e6
        observed = freq != 255
        extent = np.where(observed, (freq >= min_freq).astype(np.uint8), 255)
        d = os.path.join(cog_dir, site)
        os.makedirs(d, exist_ok=True)
        tags = {"site": site, "month": str(month), "source": "Sentinel-1 RTC (both pass directions), ai_water TerraMind",
                "rule": f"water if water on >= {min_freq}% of valid observations (minimum over pass directions)"}
        _write_cog(os.path.join(d, monthly_cog_name(month, "surfacewater", version, revision)), extent, prof,
                   {**tags, "values": "1 water, 0 land, 255 not observed"})
        _write_cog(os.path.join(d, monthly_cog_name(month, "surfacewaterfreq", version, revision)), freq, prof,
                   {**tags, "values": "water frequency %, 255 not observed"})
        rows.append({"site": site, "month": str(month), "water_km2": round(float((extent == 1).sum()) * px_km2, 4),
                     "not_observed_km2": round(float((~observed).sum()) * px_km2, 4)})
    out = pd.DataFrame(rows, columns=["site", "month", "water_km2", "not_observed_km2"])
    if len(out):
        os.makedirs(cog_dir, exist_ok=True)
        out.to_csv(os.path.join(cog_dir, "monthly_extent_areas.csv"), index=False)
    return out


# ------------------------------------------------------------------------------------------------ time series
def load_areas(paths):
    """areas.csv files (missing ones skipped) as one frame, a re-processed (site, date, orbit) keeping its last row."""
    frames = [pd.read_csv(p) for p in paths if os.path.isfile(p) and os.path.getsize(p) > 0]
    if not frames:
        return pd.DataFrame(columns=batch.AREA_COLUMNS)
    d = pd.concat(frames, ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    return d.drop_duplicates(["site", "date", "orbit"], keep="last").sort_values(["site", "date"]).reset_index(drop=True)


def monthly_table(areas, months, spread_flag=0.5):
    """One row per site and month: median / min / max water area of the month's dates, date and pass counts, and a flag
    (ok, no data, single date, or large spread within month when max - min > `spread_flag` x median)."""
    d = areas.assign(month=pd.to_datetime(areas["date"]).dt.to_period("M"))
    d = d[d["month"].isin(months)]
    sites_ = areas[["site", "label"]].drop_duplicates()
    full = pd.DataFrame([(s, l, m) for s, l in sites_.itertuples(index=False) for m in months], columns=["site", "label", "month"])
    if len(d):
        g = d.groupby(["site", "month"])
        agg = g["water_km2"].agg(water_km2_median="median", water_km2_min="min", water_km2_max="max", n_dates="count")
        agg["n_ascending"] = g["orbit"].apply(lambda s: int((s == "ascending").sum()))
        agg["n_descending"] = g["orbit"].apply(lambda s: int((s == "descending").sum()))
        full = full.merge(agg.reset_index(), on=["site", "month"], how="left")
    else:
        for c in ("water_km2_median", "water_km2_min", "water_km2_max", "n_dates", "n_ascending", "n_descending"):
            full[c] = np.nan
    for c in ("n_dates", "n_ascending", "n_descending"):
        full[c] = full[c].fillna(0).astype(int)
    spread = (full["water_km2_max"] - full["water_km2_min"]) / full["water_km2_median"]
    full["flag"] = np.select([full["n_dates"] == 0, full["n_dates"] == 1, spread > spread_flag],
                             ["no data", "single date", "large spread within month"], "ok")
    return full.sort_values(["label", "month"]).reset_index(drop=True)


def report_table(table, months, monthly_extent=None):
    """The report month per site, with the change vs the month before and vs the first month (km2 and %)."""
    cur = months[-1]
    p = table.pivot(index=["site", "label"], columns="month", values="water_km2_median")
    r = pd.DataFrame({"month": str(cur), "water_km2": p[cur]}, index=p.index)
    for ref in dict.fromkeys(m for m in (months[-2] if len(months) > 1 else None, months[0]) if m is not None and m != cur):
        r[f"change_vs_{ref}_km2"] = p[cur] - p[ref]
        r[f"change_vs_{ref}_pct"] = 100 * (p[cur] - p[ref]) / p[ref]
    r = r.join(table[table["month"] == cur].set_index(["site", "label"])[["n_dates", "flag"]]).reset_index()
    if monthly_extent is not None and len(monthly_extent):
        r = r.merge(monthly_extent[["site", "water_km2"]].rename(columns={"water_km2": "extent_cog_km2"}), on="site", how="left")
    return r.round(3)


def plot_timeseries(areas, table, months, path, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = sorted(table["label"].unique())
    if not labels:
        return None
    cols = min(len(labels), 3)
    rows = -(-len(labels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.3 * rows), squeeze=False)
    lo, hi = months[0].start_time, months[-1].end_time
    d = areas.assign(date=pd.to_datetime(areas["date"]))
    for ax, lab in zip(axes.flat, labels):
        dd = d[(d["label"] == lab) & (d["date"] >= lo) & (d["date"] <= hi)]
        for orbit, mk in (("ascending", "^"), ("descending", "v")):
            o = dd[dd["orbit"] == orbit]
            ax.plot(o["date"], o["water_km2"], mk, ms=4, alpha=0.5, color="#6b8fb5", label=f"{orbit} pass")
        t = table[table["label"] == lab]
        mid = [m.start_time + (m.end_time - m.start_time) / 2 for m in t["month"]]
        ax.plot(mid, t["water_km2_median"], "-o", color="#1f4e79", lw=2, label="monthly median")
        ax.set_title(lab, fontsize=11)
        ax.set_ylabel("water area (km²)")
        ax.set_xlim(lo, hi)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    for ax in list(axes.flat)[len(labels):]:
        ax.axis("off")
    h, lb = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(title or f"Surface water extent from Sentinel-1, {months[0]} to {months[-1]}", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_timeseries(areas, months, ts_dir, monthly_extent=None):
    """Writes the time-series products to `ts_dir`; returns (monthly table, report table)."""
    os.makedirs(ts_dir, exist_ok=True)
    table = monthly_table(areas, months)
    report = report_table(table, months, monthly_extent)
    table.assign(month=table["month"].astype(str)).round(4).to_csv(os.path.join(ts_dir, "monthly_timeseries.csv"), index=False)
    report.to_csv(os.path.join(ts_dir, "report_month.csv"), index=False)
    lo, hi = months[0].start_time, months[-1].end_time
    a = areas.assign(date=pd.to_datetime(areas["date"]))
    a[(a["date"] >= lo) & (a["date"] <= hi)].assign(date=lambda x: x["date"].dt.date).to_csv(os.path.join(ts_dir, "per_date.csv"), index=False)
    plot_timeseries(areas, table, months, os.path.join(ts_dir, "timeseries.png"))
    return table, report


# ------------------------------------------------------------------------------------------------ the run
def run_monthly(sites, model, report_month, n_months=6, out_dir="outputs/monthly", base: batch.MapConfig | None = None,
                month_write=(), min_freq=MIN_FREQ, product="monthly", log=print):
    """Map `sites` for the N months ending with `report_month`, rasters for the report month only (see module docstring).

    `base` carries the model / scene settings (threshold, slope rule, device, cache ...); its dates, out_dir, write and
    composite are set here. `product`: "monthly" (COGs of the month) or "per_date" (the per-date set for every date of the report
    month, in `perdate/`, no COGs). `month_write`: per-date outputs to keep for the report month (monthly: default none, e.g.
    ("gpkg",); per_date: default PER_DATE_WRITE).
    Returns a dict with the output folder, the areas, the monthly and report tables, the COG areas and the failures."""
    if product not in PRODUCTS:
        raise ValueError(f"product must be one of {PRODUCTS}, not {product!r}")
    per_date = product == "per_date"
    if per_date and not month_write:
        month_write = PER_DATE_WRITE
    base = base or batch.MapConfig()
    months = months_window(report_month, n_months)
    root = os.path.join(out_dir, months[-1].strftime("%Y%m"))
    series_dir, month_dir = os.path.join(root, "series"), os.path.join(root, "perdate" if per_date else "month")
    failures = []
    if len(months) > 1:
        log(f"series: {_day(months[0])} .. {_day(months[-2], last=True)} (areas only, no rasters)")
        cfg = replace(base, start=_day(months[0]), end=_day(months[-2], last=True), out_dir=series_dir, write=(), composite=False)
        failures += [dict(f, part="series") for f in batch.map_sites(sites, model, cfg, log=log).failures]
    log(f"report month: {_day(months[-1])} .. {_day(months[-1], last=True)} "
        + (f"(per-date products {', '.join(month_write)} + composite)" if per_date else "(monthly composite -> COG)"))
    cfg = replace(base, start=_day(months[-1]), end=_day(months[-1], last=True), out_dir=month_dir, write=tuple(month_write), composite=True)
    failures += [dict(f, part="month") for f in batch.map_sites(sites, model, cfg, log=log).failures]

    extent = None if per_date else write_month_cogs(month_dir, os.path.join(root, "cog"), months[-1], min_freq, base.version, base.revision)
    areas = load_areas([os.path.join(series_dir, "areas.csv"), os.path.join(month_dir, "areas.csv")])
    table, report = write_timeseries(areas, months, os.path.join(root, "timeseries"), extent)
    log(f"done: {root}")
    return {"out_dir": root, "product": product, "product_dir": month_dir if per_date else os.path.join(root, "cog"), "months": months,
            "areas": areas, "table": table, "report": report, "extent": extent, "failures": failures}
