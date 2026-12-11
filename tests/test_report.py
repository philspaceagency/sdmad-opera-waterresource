"""Report figures from the monthly products (no Earth Engine: rainfall is given as a table)."""
import numpy as np
import pandas as pd
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("matplotlib")
from rasterio.transform import from_origin  # noqa: E402

from ai_water import monthly, report  # noqa: E402


def _cog(tmp_path, site, water_frac):
    d = tmp_path / "cog" / site
    d.mkdir(parents=True)
    a = np.zeros((300, 400), np.uint8)
    a[100:100 + int(200 * water_frac), 120:300] = 1
    a[:10] = 255
    with rasterio.open(d / monthly.monthly_cog_name("2026-11"), "w", driver="GTiff", width=400, height=300, count=1, dtype="uint8",
                       nodata=255, crs="EPSG:32651", transform=from_origin(300000, 1650000, 10, 10)) as f:
        f.write(a, 1)


def test_map_figure_one_panel_per_site_with_area(tmp_path):
    _cog(tmp_path, "angat_dam", 0.5)
    _cog(tmp_path, "ambukalo_dam", 0.3)
    fig = report.map_figure(str(tmp_path / "cog"), "2026-11", path=str(tmp_path / "maps.png"))
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert len(titles) == 2 and "Ambuklao Dam" in titles[0] and "1.80 km²" in titles[1]      # 100 x 180 px x 100 m2
    assert (tmp_path / "maps.png").stat().st_size > 10000
    with pytest.raises(FileNotFoundError):
        report.map_figure(str(tmp_path / "cog"), "2026-10")


def test_timeseries_rain_figure_with_and_without_rain(tmp_path):
    months = monthly.months_window("2026-11", 3)
    areas = pd.DataFrame({"site": "a", "label": "Angat dam", "date": ["2026-09-03", "2026-10-02", "2026-10-20", "2026-11-05"],
                          "orbit": "ascending", "water_km2": [10.0, 6.0, 6.5, 12.0]})
    table = monthly.monthly_table(areas, months)
    rain = pd.DataFrame({"site": "a", "month": [str(m) for m in months], "rain_mm": [300.0, 80.0, 250.0], "days": [30, 31, 20],
                         "days_in_month": [30, 31, 30], "source": "ERA5-Land"})
    fig = report.timeseries_rain_figure(table, areas, rain, months, path=str(tmp_path / "ts.png"))
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert "low: 6.2 km²" in texts and "250*" in texts                           # October is the low; November not fully covered
    report.timeseries_rain_figure(table, areas, None, months, path=str(tmp_path / "ts0.png"))
    assert (tmp_path / "ts.png").exists() and (tmp_path / "ts0.png").exists()


def test_occurrence_figure_classes_from_the_frequency_cog(tmp_path):
    d = tmp_path / "cog" / "angat_dam"
    d.mkdir(parents=True)
    f = np.zeros((200, 200), np.uint8)
    f[50:150, 50:150] = 100                     # 1 km2 water on every pass
    f[50:150, 150:160] = 60                     # 0.1 km2 on about half the passes
    f[:5] = 255
    with rasterio.open(d / monthly.monthly_cog_name("2026-11", "surfacewaterfreq"), "w", driver="GTiff", width=200, height=200, count=1,
                       dtype="uint8", nodata=255, crs="EPSG:32651", transform=from_origin(300000, 1650000, 10, 10)) as o:
        o.write(f, 1)
    fig = report.occurrence_figure(str(tmp_path / "cog"), "2026-11", path=str(tmp_path / "occ.png"))
    assert "Under water all month: 1.0 km²   |   Only some days: 0.1 km²" in [ax.get_title() for ax in fig.axes if ax.get_title()][0]
