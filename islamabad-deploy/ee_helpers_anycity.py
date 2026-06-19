# ee_helpers.py
import ee

# ---------------------------------------------------------------------
# Earth Engine initialization
# ---------------------------------------------------------------------
def initialize(project_id=None):
    """
    Initialize Earth Engine (Python API).
    Assumes `earthengine authenticate` has been run on this machine.
    """
    if project_id:
        ee.Initialize(project=project_id)
    else:
        ee.Initialize()

# ---------------------------------------------------------------------
# Your existing exported assets (Islamabad baseline)
# ---------------------------------------------------------------------
_ASSET_PREFIX = "users/ahsanahsan520"

def get_year_image(year: int) -> ee.Image:
    """Baseline per-year image asset (likely clipped to Islamabad)."""
    asset_id = f"{_ASSET_PREFIX}/yearly_{int(year)}"
    return ee.Image(asset_id)

def get_uhi_mask(year: int) -> ee.Image:
    """Baseline per-year UHI mask asset (likely clipped to Islamabad)."""
    asset_id = f"{_ASSET_PREFIX}/uhi_{int(year)}"
    return ee.Image(asset_id)

def get_lc_image(year: int) -> ee.Image:
    """Baseline per-year land cover asset (likely clipped to Islamabad)."""
    year = int(year)
    base = ee.Image(f"{_ASSET_PREFIX}/lc_{year}")
    lst  = get_year_image(year).select("LST_C")
    return base.updateMask(lst.mask())

def get_urban_image(year: int) -> ee.Image:
    """Baseline per-year urban mask asset (likely clipped to Islamabad)."""
    year = int(year)
    base = ee.Image(f"{_ASSET_PREFIX}/urban_{year}")
    lst  = get_year_image(year).select("LST_C")
    return base.updateMask(lst.mask())

def get_greening_priority_mean() -> ee.Image:
    """Baseline greening priority mean asset."""
    return ee.Image(f"{_ASSET_PREFIX}/GreeningPriority_Mean_2015_2025")

# ---------------------------------------------------------------------
# GeoJSON -> ee.Geometry helper (AOI upload)
# ---------------------------------------------------------------------
def geojson_to_ee_geometry(geojson_obj) -> ee.Geometry:
    """
    Convert a GeoJSON object (FeatureCollection / Feature / Geometry) to ee.Geometry.
    Recommended AOI: Polygon or MultiPolygon.
    """
    if geojson_obj is None:
        raise ValueError("GeoJSON is empty")

    if isinstance(geojson_obj, str):
        import json as _json
        geojson_obj = _json.loads(geojson_obj)

    gtype = geojson_obj.get("type")

    if gtype == "FeatureCollection":
        feats = geojson_obj.get("features") or []
        if not feats:
            raise ValueError("GeoJSON FeatureCollection has no features")
        geoms = []
        for f in feats:
            if not isinstance(f, dict):
                continue
            geom = f.get("geometry") if f.get("type") == "Feature" else f
            if geom:
                geoms.append(ee.Geometry(geom))
        if not geoms:
            raise ValueError("No valid geometries in FeatureCollection")
        merged = ee.Geometry(geoms[0])
        for g in geoms[1:]:
            merged = merged.union(g, maxError=1)
        return merged.buffer(0, 1)

    if gtype == "Feature":
        geom = geojson_obj.get("geometry")
        if not geom:
            raise ValueError("GeoJSON Feature missing geometry")
        return ee.Geometry(geom).buffer(0, 1)

    if gtype in ("Polygon", "MultiPolygon", "GeometryCollection", "LineString", "MultiLineString", "Point", "MultiPoint"):
        return ee.Geometry(geojson_obj).buffer(0, 1)

    raise ValueError(f"Unsupported GeoJSON type: {gtype}")

# ---------------------------------------------------------------------
# ✅ Dynamic imagery for "Any City AOI" (minimal-work, no new assets)
# ---------------------------------------------------------------------
def _mask_landsat_c2_l2(img: ee.Image) -> ee.Image:
    """Cloud/shadow mask for Landsat Collection 2 Level-2 using QA_PIXEL."""
    qa = img.select('QA_PIXEL')
    # Bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow
    mask = (qa.bitwiseAnd(1 << 0).eq(0)
            .And(qa.bitwiseAnd(1 << 1).eq(0))
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0))
            .And(qa.bitwiseAnd(1 << 5).eq(0)))
    return img.updateMask(mask)

def _scale_sr(img: ee.Image, band: str) -> ee.Image:
    """Scale Landsat C2 L2 surface reflectance band to reflectance."""
    return img.select(band).multiply(2.75e-05).add(-0.2)

def _scale_st(img: ee.Image) -> ee.Image:
    """Scale Landsat C2 L2 surface temperature ST_B10 to Kelvin."""
    return img.select('ST_B10').multiply(0.00341802).add(149.0)

def get_dynamic_year_image(year: int, region: ee.Geometry) -> ee.Image:
    """
    Build an annual (warm-season) composite for any AOI using Landsat 8/9 C2 L2,
    and compute bands:
      - LST_C
      - NDVI
      - NDBI
    """
    year = int(year)
    start = ee.Date.fromYMD(year, 3, 1)
    end   = ee.Date.fromYMD(year, 10, 31)

    l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2') \
        .filterDate(start, end).filterBounds(region)
    l9 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2') \
        .filterDate(start, end).filterBounds(region)

    col = l8.merge(l9).map(_mask_landsat_c2_l2)

    # If no images, return an empty image (caller will handle)
    # (We keep server-side objects; no getInfo here.)
    median = col.median()

    nir  = _scale_sr(median, 'SR_B5')
    red  = _scale_sr(median, 'SR_B4')
    swir = _scale_sr(median, 'SR_B6')

    ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')
    ndbi = swir.subtract(nir).divide(swir.add(nir)).rename('NDBI')

    lst_k = _scale_st(median)
    lst_c = lst_k.subtract(273.15).rename('LST_C')

    out = ee.Image.cat([lst_c, ndvi, ndbi]).clip(region)

    # Mask where LST is valid (keeps consistent footprint)
    out = out.updateMask(lst_c.mask())

    return out

def get_dynamic_lc(year: int, region: ee.Geometry) -> ee.Image:
    """
    Simple LC proxy derived from NDVI + NDBI (keeps app functional for any city).
    Classes:
      1 water, 2 vegetation, 3 built-up, 4 bare/other
    """
    img = get_dynamic_year_image(year, region)
    ndvi = img.select('NDVI')
    ndbi = img.select('NDBI')

    water = ndvi.lt(0.05)  # tends to capture water/coast/river
    veg   = ndvi.gte(0.4)
    built = ndbi.gte(0.2).And(ndvi.lt(0.4))
    bare  = ee.Image(1).subtract(water.Or(veg).Or(built))

    lc = (ee.Image(0)
          .where(water, 1)
          .where(veg,   2)
          .where(built, 3)
          .where(bare,  4)
          .rename('LC'))
    lc = lc.updateMask(img.select('LST_C').mask()).clip(region)
    return lc

def get_dynamic_uhi_mask(year: int, region: ee.Geometry) -> ee.Image:
    """
    UHI hotspot mask for any AOI/year:
      hotspot if LST > (mean + 1*std) within AOI.
    """
    img = get_dynamic_year_image(year, region)
    lst = img.select('LST_C')

    stats = lst.reduceRegion(
        reducer=ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True),
        geometry=region,
        scale=30,
        bestEffort=True,
        maxPixels=1e9
    )
    mean = ee.Number(stats.get('LST_C_mean'))
    std  = ee.Number(stats.get('LST_C_stdDev'))
    thr  = mean.add(std)

    mask = lst.gt(thr).rename('UHI_mask')
    mask = mask.updateMask(mask).clip(region)
    return mask

def get_dynamic_greening_priority(year: int, region: ee.Geometry) -> ee.Image:
    """
    Greening priority proxy for any AOI:
      priority = HeatRisk * (1 - NDVI)
    scaled/clamped to 0..1
    """
    img = get_dynamic_year_image(year, region)
    ndvi = img.select('NDVI').clamp(0, 1)
    lst = img.select('LST_C')

    pop = ee.Image("WorldPop/GP/100m/pop/PAK_2020")
    pop_resampled = pop.resample("bilinear").reproject(lst.projection())

    lst_norm = lst.subtract(20).divide(25).clamp(0, 1)
    pop_norm = pop_resampled.divide(130).clamp(0, 1)
    heat = lst_norm.multiply(0.6).add(pop_norm.multiply(0.4)).clamp(0, 1)

    priority = heat.multiply(ee.Image(1).subtract(ndvi)).rename('Greening')
    priority = priority.updateMask(lst.mask()).clip(region)
    return priority
