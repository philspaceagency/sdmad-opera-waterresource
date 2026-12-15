"""Monthly product: one month of COGs, N months of areas (Planetary Computer, Earth Engine and the model replaced by stand-ins)."""
import numpy as np
import pandas as pd
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("pyproj")
pytest.importorskip("matplotlib")

from ai_water import batch, infer, monthly, synthetic as syn  # noqa: E402
from test_batch import FLAT, FakeModel, N, geobox, site  # noqa: E402


def dated_fake(monkeypatch, plan):
    """iter_window that honours start / end, like the real one; records the passes read."""
    reads = []

    def iter_window(st, start, end, scene_cfg=None, cache_dir=None, log=print, skip_days=None):
        def gen():
            for day, orbit, sc in plan[st.name]:
                if not (pd.Timestamp(start) <= pd.Timestamp(day) <= pd.Timestamp(end)):
                    continue
                if skip_days and f"{day}:{orbit}" in skip_days:
                    continue
                reads.append((st.name, day))
                yield day, orbit, sc["vv"], sc["vh"]
        return geobox(), gen()
    monkeypatch.setattr(infer, "iter_window", iter_window)
    return reads


def six_months(seed):
    days = ["2026-06-05", "2026-06-20", "2026-07-10", "2026-08-12", "2026-09-03", "2026-10-15", "2026-11-04", "2026-11-16", "2026-11-28"]
    out = []
    for i, d in enumerate(days):
        sc = syn.make_scene((N, N), water_frac=0.1 + 0.02 * i, looks=4, seed=seed + i)
        out.append((d, "ascending" if i % 2 else "descending", sc))
    return out


def test_months_window_and_names():
    m = monthly.months_window("2026-11", 6)
    assert [str(p) for p in m] == ["2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11"]
    assert monthly.months_window("2026-02", 3)[0] == pd.Period("2025-12", "M")
    assert monthly.monthly_cog_name("2026-11") == "philsa_multimodal-surfacewater-monthly_202611_v0.1.0_r01_surfacewater.tif"


def test_run_monthly_writes_one_month_of_cogs_and_six_months_of_areas(tmp_path, monkeypatch):
    reads = dated_fake(monkeypatch, {"alpha": six_months(1), "beta": six_months(50)})
    base = batch.MapConfig(cache_dir=str(tmp_path / "c"), terrain_source=FLAT)
    r = monthly.run_monthly([site("alpha"), site("beta")], FakeModel(), "2026-11", 6, str(tmp_path / "out"), base, log=lambda *_: None)
    root = tmp_path / "out" / "202611"
    assert r["out_dir"] == str(root) and not r["failures"]
    assert len(reads) == 18                                                     # every pass of the 6 months read once

    # rasters: the report month only
    tifs = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.tif"))
    assert not list((root / "series").rglob("*.tif"))
    assert not [t for t in tifs if "weekly" in t]                              # no per-date rasters anywhere
    cog = root / "cog" / "alpha" / "philsa_multimodal-surfacewater-monthly_202611_v0.1.0_r01_surfacewater.tif"
    with rasterio.open(cog) as s:
        a = s.read(1)
        assert s.nodata == 255 and set(np.unique(a)) <= {0, 1, 255} and (a == 1).any()
        assert s.tags()["month"] == "2026-11"
    assert (root / "cog" / "beta" / "philsa_multimodal-surfacewater-monthly_202611_v0.1.0_r01_surfacewaterfreq.tif").exists()
    ext = pd.read_csv(root / "cog" / "monthly_extent_areas.csv")
    assert set(ext["site"]) == {"alpha", "beta"} and (ext["water_km2"] > 0).all()

    # time series: 6 months x 2 sites, June to November
    ts = pd.read_csv(root / "timeseries" / "monthly_timeseries.csv")
    assert len(ts) == 12 and sorted(ts["month"].unique()) == ["2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11"]
    nov = ts[(ts.site == "alpha") & (ts.month == "2026-11")].iloc[0]
    assert nov["n_dates"] == 3 and nov["flag"] == "ok"
    assert ts[(ts.site == "alpha") & (ts.month == "2026-07")].iloc[0]["flag"] == "single date"
    rep = pd.read_csv(root / "timeseries" / "report_month.csv")
    assert len(rep) == 2 and "change_vs_2026-10_km2" in rep and "change_vs_2026-06_pct" in rep and "extent_cog_km2" in rep
    assert (root / "timeseries" / "timeseries.png").exists() and len(pd.read_csv(root / "timeseries" / "per_date.csv")) == 18

    # re-running reads nothing again
    monthly.run_monthly([site("alpha"), site("beta")], FakeModel(), "2026-11", 6, str(tmp_path / "out"), base, log=lambda *_: None)
    assert len(reads) == 18


def test_month_without_passes_is_flagged_not_dropped():
    areas = pd.DataFrame({"site": ["a"] * 2, "label": ["A"] * 2, "date": ["2026-10-02", "2026-11-03"], "orbit": ["ascending"] * 2,
                          "water_km2": [10.0, 8.0]})
    months = monthly.months_window("2026-11", 3)
    t = monthly.monthly_table(areas, months)
    assert list(t["flag"]) == ["no data", "single date", "single date"]
    r = monthly.report_table(t, months)
    assert r.loc[0, "water_km2"] == 8.0 and r.loc[0, "change_vs_2026-10_km2"] == -2.0 and np.isnan(r.loc[0, "change_vs_2026-09_km2"])


def test_run_monthly_per_date_product(tmp_path, monkeypatch):
    """product="per_date": the report month as the weekly per-date set + composite, no COGs; the time series is unchanged."""
    pytest.importorskip("geopandas")
    dated_fake(monkeypatch, {"alpha": six_months(1)})
    base = batch.MapConfig(cache_dir=str(tmp_path / "c"), terrain_source=FLAT)
    r = monthly.run_monthly([site("alpha")], FakeModel(), "2026-11", 6, str(tmp_path / "out"), base, product="per_date", log=lambda *_: None)
    root = tmp_path / "out" / "202611"
    d = root / "perdate" / "alpha"
    assert r["product_dir"] == str(root / "perdate") and r["extent"] is None
    assert not (root / "cog").exists() and not (root / "month").exists()
    assert not list((root / "series").rglob("*.tif"))
    for day in ("20261104", "20261116", "20261128"):
        for kind in ("surfacewater.tif", "flags.tif", "preview.png", "surfacewater.gpkg"):
            assert (d / f"philsa_multimodal-surfacewater-weekly_{day}_v0.1.0_r01_{kind}").is_file(), (day, kind)
    assert not list(d.glob("*_202610*"))                                       # earlier months: areas only
    for f in ("frequency.tif", "frequency_ascending.tif", "frequency_descending.tif", "n_obs.tif"):
        assert (d / f).is_file(), f
    assert len(r["table"]) == 6 and (root / "timeseries" / "timeseries.png").is_file()
    assert "extent_cog_km2" not in r["report"].columns


def test_run_monthly_rejects_unknown_product(tmp_path):
    with pytest.raises(ValueError):
        monthly.run_monthly([site("alpha")], FakeModel(), "2026-11", 6, str(tmp_path), product="weekly")
