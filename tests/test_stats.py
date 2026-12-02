import numpy as np
from pyproj import Transformer

import h3
import h3.api.basic_int as h3i
from ugm.builtup import NODATA
from ugm.stats import add_land, aggregate, hex_polygons, land_counts, pixel_cells


def test_aggregate_shares_and_nodata():
    c1 = h3i.latlng_to_cell(19.07, 72.87, 9)
    c2 = h3i.latlng_to_cell(19.20, 72.90, 9)
    cells = np.array([c1, c1, c2, c2, c2], dtype=np.uint64)
    mask = np.array([1, 0, 1, NODATA, 1], dtype=np.uint8)
    ndvi = np.array([0.1, 0.3, 0.2, 0.9, 0.4], dtype="float32")
    ones = np.ones(5, dtype="float32")
    vv = np.array([-10, -10, np.nan, np.nan, np.nan], dtype="float32")
    df = aggregate(cells, mask, ndvi, ones, ones, vv).set_index("cell_id")
    a, b = df.loc[h3.int_to_str(c1)], df.loc[h3.int_to_str(c2)]
    assert (a["n_valid"], b["n_valid"]) == (2, 2)
    assert (a["builtup_share"], b["builtup_share"]) == (0.5, 1.0)
    assert np.isclose(a["ndvi_mean"], 0.2) and np.isclose(b["ndvi_mean"], 0.3)
    assert np.isclose(a["vv_mean_db"], -10.0)
    assert np.isnan(b["vv_mean_db"])


def test_backscatter_mean_is_linear():
    cells = np.full(2, h3i.latlng_to_cell(19.07, 72.87, 9), dtype=np.uint64)
    mask = np.array([1, 1], dtype=np.uint8)
    ones = np.ones(2, dtype="float32")
    vv = np.array([-10.0, 0.0], dtype="float32")
    df = aggregate(cells, mask, ones, ones, ones, vv)
    assert np.isclose(df["vv_mean_db"].iloc[0], 10 * np.log10(0.55), atol=1e-4)


def test_pixel_cells_near_pixel_centre():
    x = np.array([300_000.0, 300_010.0])
    y = np.array([2_100_010.0, 2_100_000.0])
    cells = pixel_cells(x, y, 32643, 9)
    assert cells.shape == (2, 2) and cells.dtype == np.uint64
    lon, lat = Transformer.from_crs(32643, 4326, always_xy=True).transform(x[0], y[0])
    clat, clon = h3.cell_to_latlng(h3.int_to_str(int(cells[0, 0])))
    assert abs(clat - lat) < 0.003 and abs(clon - lon) < 0.003


def test_hex_polygons():
    ones = np.ones(2, dtype="float32")
    cells = np.full(2, h3i.latlng_to_cell(19.07, 72.87, 9), dtype=np.uint64)
    df = aggregate(cells, np.array([1, 0], dtype=np.uint8), ones, ones, ones, ones)
    gdf = hex_polygons(df)
    assert len(gdf) == 1 and gdf.crs.to_epsg() == 4326
    assert gdf.geometry.iloc[0].is_valid
    area_km2 = gdf.to_crs(32643).area.iloc[0] / 1e6
    assert 0.05 < area_km2 < 0.2


def test_land_share_excludes_water():
    c1 = h3i.latlng_to_cell(19.07, 72.87, 9)
    cells = np.full(4, c1, dtype=np.uint64)
    mask = np.array([1, 0, 0, 0], dtype=np.uint8)
    ones = np.ones(4, dtype="float32")
    mndwi = np.array([-0.3, -0.2, 0.4, 0.5], dtype="float32")
    r = aggregate(cells, mask, ones, ones, mndwi, ones).iloc[0]
    assert r["n_valid"] == 4 and r["n_land"] == 2
    assert np.isclose(r["builtup_share"], 0.25) and np.isclose(r["builtup_share_land"], 0.5)


def test_all_water_cell_has_no_land_share():
    cells = np.full(2, h3i.latlng_to_cell(19.07, 72.87, 9), dtype=np.uint64)
    ones = np.ones(2, dtype="float32")
    r = aggregate(cells, np.array([0, 0], dtype=np.uint8), ones, ones, ones, ones).iloc[0]
    assert r["n_land"] == 0 and np.isnan(r["builtup_share_land"])


def test_add_land_matches_aggregate():
    c1 = h3i.latlng_to_cell(19.07, 72.87, 9)
    c2 = h3i.latlng_to_cell(19.20, 72.90, 9)
    cells = np.array([c1, c1, c1, c2, c2], dtype=np.uint64)
    mask = np.array([1, 0, 0, 1, NODATA], dtype=np.uint8)
    ones = np.ones(5, dtype="float32")
    mndwi = np.array([-0.3, -0.2, 0.4, -0.1, 0.9], dtype="float32")
    full = aggregate(cells, mask, ones, ones, mndwi, ones)
    old = full.drop(columns=["n_land", "builtup_share_land"])
    new = add_land(old, land_counts(cells, mask, mndwi))
    assert list(new.columns) == list(full.columns)
    assert np.allclose(new["builtup_share_land"], full["builtup_share_land"])
    assert (new["n_land"].values == full["n_land"].values).all()
