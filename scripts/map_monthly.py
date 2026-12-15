"""Monthly product: ONE month of water-extent COGs per water body + a water-area time series over the last N months.

    # November 2026 for five dams, time series June .. November 2026
    python scripts/map_monthly.py --month 2026-11 --months 6 --aoi data/ph_dam.gpkg --name-col dam_name \\
        --names "Angat dam" "La Mesa dam" "Magat dam" "San Roque dam" "Ambukalo dam" --gee-project <id>

Output under --out/<YYYYMM>/ (see ai_water/monthly.py): cog/<site>/..._surfacewater-monthly_<YYYYMM>_..._surfacewater.tif (1 water,
0 land, 255 not observed) and ..._surfacewaterfreq.tif, timeseries/monthly_timeseries.csv, report_month.csv, per_date.csv,
timeseries.png. Only the report month leaves rasters; the earlier months give areas only. Re-running resumes.

    # the report month as per-date products instead of a monthly COG (surfacewater.tif, flags.tif, preview.png, surfacewater.gpkg
    # per Sentinel-1 date + frequency*.tif, n_obs.tif, under --out/<YYYYMM>/perdate/<site>/), same 6-month time series
    python scripts/map_monthly.py --month 2026-11 --product per_date --aoi data/ph_dam.gpkg --name-col dam_name --names ... --gee-project <id>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ai_water import batch, infer, jrc, monthly, scene, sites  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="report month, YYYY-MM")
    ap.add_argument("--months", type=int, default=6, help="length of the time series, report month included (default 6)")
    ap.add_argument("--model", default="models/terramind_water_decoder.pt")
    ap.add_argument("--out", default="outputs/monthly")
    ap.add_argument("--cache", default="cache")
    g = ap.add_argument_group("area (default: Angat Dam)")
    g.add_argument("--aoi", default=None, help="vector file of the water bodies, or a sites CSV")
    g.add_argument("--names", nargs="*", default=None, help="only these features of --aoi")
    g.add_argument("--multiple", action="store_true", help="map every feature of --aoi")
    g.add_argument("--name-col", default=None)
    g.add_argument("--buffer-km", type=float, default=1.0)
    g.add_argument("--kind", default=None)
    ap.add_argument("--gee-project", default=None)
    o = ap.add_argument_group("product")
    o.add_argument("--product", default="monthly", choices=list(monthly.PRODUCTS),
                   help="monthly: COGs of the month (default); per_date: the per-date set for every date of the month, no COGs")
    o.add_argument("--min-freq", type=int, default=monthly.MIN_FREQ, help="%% of the month's observations that must be water (default 50)")
    o.add_argument("--month-write", nargs="*", default=[], choices=list(infer.ALL_OUTPUTS),
                   help="per-date outputs to keep for the report month (default: none for monthly, water flags preview gpkg for per_date)")
    o.add_argument("--threshold", type=float, default=0.5)
    o.add_argument("--max-slope", type=float, default=infer.MAX_SLOPE_DEG)
    o.add_argument("--no-landcover", action="store_true")
    a = ap.parse_args()

    model, meta, device = infer.load_model(a.model)
    print(f"model {a.model} on {device}")
    try:
        jrc.init_gee(a.gee_project)
    except Exception as e:                                          # noqa: BLE001
        sys.exit(f"error: Earth Engine could not be initialised ({e.__class__.__name__}: {e}): run `earthengine authenticate` and pass --gee-project.")
    kw = {k: v for k, v in dict(name_col=a.name_col, kind=a.kind).items() if v}
    try:
        chosen = sites.resolve_aoi(a.aoi, a.names, a.multiple,
                                   **({"buffer_km": a.buffer_km, **kw} if a.aoi and not a.aoi.lower().endswith(".csv") else {}))
    except (ValueError, KeyError, FileNotFoundError, ImportError) as e:
        sys.exit(f"error: {e.args[0] if e.args else e}")
    print("mapping:", ", ".join(s.label for s in chosen))
    base = batch.MapConfig(cache_dir=a.cache, threshold=a.threshold, max_slope_deg=a.max_slope or None, use_landcover=not a.no_landcover,
                           scene=scene.SceneConfig())
    r = monthly.run_monthly(chosen, model, a.month, a.months, a.out, base, month_write=tuple(a.month_write), min_freq=a.min_freq,
                            product=a.product)
    print(r["report"].to_string(index=False))
    if r["failures"]:
        print(f"{len(r['failures'])} failure(s): see failures.csv under {r['out_dir']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
