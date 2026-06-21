# main.py  —  Islamabad Urban Climate Explorer backend
# Changes vs original:
#   • lru_cache replaced with TTLCache (50-min TTL) so GEE tile URLs
#     never silently expire while a user is viewing the app.
#   • flask-cors kept; all other logic unchanged.

from flask import Flask, request, jsonify
import os
import uuid
import time
from datetime import datetime, timezone
import requests

# ── TTL cache (replaces lru_cache) ──────────────────────────────────────────
from cachetools import TTLCache
import threading

# GEE tile URLs expire after ~1 hour; we refresh at 50 min to be safe.
_tile_cache = TTLCache(maxsize=512, ttl=3000)   # 3000 s = 50 min
_tile_cache_lock = threading.Lock()

def get_mapid_cached(layer: str, year: int, aoi_id: str = "") -> str:
    key = (layer.upper(), int(year), (aoi_id or "").strip())
    with _tile_cache_lock:
        if key in _tile_cache:
            return _tile_cache[key]
    url = _compute_tile_url(*key)
    with _tile_cache_lock:
        _tile_cache[key] = url
    return url

import ee
from flask_cors import CORS

from ee_helpers_anycity import (
    initialize,
    geojson_to_ee_geometry,

    # Baseline (Islamabad assets)
    get_year_image,
    get_uhi_mask,
    get_lc_image,
    get_urban_image,
    get_greening_priority_mean,

    # Any-city dynamic (Landsat-derived)
    get_dynamic_year_image,
    get_dynamic_lc,
    get_dynamic_uhi_mask,
    get_dynamic_greening_priority,
)

app = Flask(__name__, static_folder="public", static_url_path="")
CORS(app)

# ---------------------------------------------------------------------
# Real-time weather & AQI configuration
# ---------------------------------------------------------------------
OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY", "")
WAQI_API_TOKEN      = os.environ.get("WAQI_API_TOKEN", "")

DEFAULT_LAT = 33.7
DEFAULT_LON = 73.1

# ---------------------------------------------------------------------
# AOI store
# ---------------------------------------------------------------------
AOI_STORE = {}
AOI_TTL_SECONDS = 8 * 60 * 60  # 8 hours

def _cleanup_aoi_store():
    now = time.time()
    expired = [k for k, v in AOI_STORE.items() if (now - v.get("created", now)) > AOI_TTL_SECONDS]
    for k in expired:
        AOI_STORE.pop(k, None)

def get_aoi_geometry(aoi_id: str):
    if not aoi_id:
        return None
    _cleanup_aoi_store()
    rec = AOI_STORE.get(aoi_id)
    return rec.get("geom") if rec else None

@app.route("/aoi", methods=["POST"])
def set_aoi():
    payload = request.get_json(force=True) or {}
    geojson_obj = payload.get("geojson")
    label = payload.get("label", "Uploaded AOI")

    if not geojson_obj:
        return jsonify({"error": "Missing 'geojson' in request body."}), 400

    def _iter_lonlat(obj):
        if not isinstance(obj, dict):
            return
        t = obj.get("type")
        if t == "FeatureCollection":
            for f in obj.get("features", []) or []:
                yield from _iter_lonlat(f)
            return
        if t == "Feature":
            g = obj.get("geometry")
            if g:
                yield from _iter_lonlat(g)
            return
        if t == "GeometryCollection":
            for g in obj.get("geometries", []) or []:
                yield from _iter_lonlat(g)
            return
        coords = obj.get("coordinates")
        if not coords:
            return
        if t == "Polygon":
            for ring in coords:
                for lon, lat in ring:
                    yield float(lon), float(lat)
        elif t == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    for lon, lat in ring:
                        yield float(lon), float(lat)
        elif t in ("LineString",):
            for lon, lat in coords:
                yield float(lon), float(lat)
        elif t == "Point":
            yield float(coords[0]), float(coords[1])

    xs, ys = [], []
    for lon, lat in _iter_lonlat(geojson_obj):
        xs.append(lon); ys.append(lat)

    if not xs or not ys:
        return jsonify({"error": "GeoJSON has no coordinates."}), 400

    centroid = {"lat": (min(ys)+max(ys))/2, "lon": (min(xs)+max(xs))/2}
    bbox = [min(xs), min(ys), max(xs), max(ys)]

    try:
        geom = geojson_to_ee_geometry(geojson_obj)
    except Exception as e:
        return jsonify({"error": f"Invalid GeoJSON geometry: {e}"}), 400

    aoi_id = f"aoi_{uuid.uuid4().hex[:10]}"
    AOI_STORE[aoi_id] = {"label": label, "geom": geom, "centroid": centroid,
                          "bbox": bbox, "created": time.time()}
    return jsonify({"aoi_id": aoi_id, "label": label, "centroid": centroid, "bbox": bbox})


# ---------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------
@app.route("/ping")
def ping():
    return "ok"

# ---------------------------------------------------------------------
# Initialize Earth Engine once at startup
# Supports BOTH:
#   • Deployment: service account JSON in env var GEE_SERVICE_ACCOUNT_KEY
#   • Local: your normal `earthengine authenticate` login
# ---------------------------------------------------------------------
EE_PROJECT = "ee-ahsanahsan520"

def init_earth_engine():
    key_json = os.environ.get("GEE_SERVICE_ACCOUNT_KEY")
    if key_json:
        # Deployment path — authenticate with the service account
        import json, tempfile
        try:
            info = json.loads(key_json)
            sa_email = info.get("client_email")
            # write key to a temp file (ee needs a file path)
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
                json.dump(info, f)
                key_path = f.name
            credentials = ee.ServiceAccountCredentials(sa_email, key_path)
            ee.Initialize(credentials, project=EE_PROJECT)
            print(f"[EE] Initialized with service account: {sa_email}")
            return
        except Exception as e:
            print(f"[EE] Service account init failed: {e}; falling back to local auth.")
    # Local path — your machine's existing authentication
    initialize(project_id=EE_PROJECT)
    print("[EE] Initialized with local credentials.")

init_earth_engine()

# ---------------------------------------------------------------------
# Real-time Weather & AQI helpers
# ---------------------------------------------------------------------
def fetch_openweather(lat: float, lon: float):
    if not OPENWEATHER_API_KEY or OPENWEATHER_API_KEY.startswith("YOUR_"):
        return None
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": lat, "lon": lon, "appid": OPENWEATHER_API_KEY, "units": "metric"}
    try:
        r = requests.get(url, params=params, timeout=6)
        r.raise_for_status()
        data = r.json()
    except Exception:
        return None
    main = data.get("main", {}); wind = data.get("wind", {})
    wind_ms = wind.get("speed")
    return {
        "temp_c": main.get("temp"), "feels_like_c": main.get("feels_like"),
        "humidity": main.get("humidity"),
        "wind_kmh": wind_ms * 3.6 if isinstance(wind_ms, (int, float)) else None,
        "raw": data
    }

def categorize_aqi(v):
    if v is None: return "Unknown"
    try: aqi = float(v)
    except: return "Unknown"
    if aqi <= 50:  return "Good"
    if aqi <= 100: return "Moderate"
    if aqi <= 150: return "Unhealthy for sensitive groups"
    if aqi <= 200: return "Unhealthy"
    if aqi <= 300: return "Very Unhealthy"
    return "Hazardous"

def fetch_waqi(lat: float, lon: float):
    if not WAQI_API_TOKEN or WAQI_API_TOKEN.startswith("YOUR_"):
        return None
    url = f"https://api.waqi.info/feed/geo:{lat:.4f};{lon:.4f}/"
    try:
        r = requests.get(url, params={"token": WAQI_API_TOKEN}, timeout=6)
        r.raise_for_status()
        data = r.json()
    except Exception:
        return None
    if data.get("status") != "ok":
        return None
    aqi_value = data.get("data", {}).get("aqi")
    return {"aqi": aqi_value, "category": categorize_aqi(aqi_value), "raw": data}

def compute_heat_alert(temp_c, aqi):
    level, msg = "normal", "Normal conditions."
    t = q = None
    try: t = float(temp_c) if temp_c is not None else None
    except: pass
    try: q = float(aqi) if aqi is not None else None
    except: pass
    if t is not None:
        if t < 35:   level, msg = "normal",          "Normal temperature."
        elif t < 40: level, msg = "hot",              "Hot day – stay hydrated."
        elif t < 43: level, msg = "heatwave",         "Heatwave warning – avoid midday exposure."
        else:        level, msg = "severe_heatwave",  "Severe heatwave – high risk for vulnerable groups."
    if q is not None:
        if q > 200 and level in ("normal", "hot"):
            level, msg = "heatwave",        "High pollution – avoid outdoor activity."
        if q > 300:
            level, msg = "severe_heatwave", "Very poor air quality – stay indoors if possible."
    return level, msg

@app.route("/realtime/conditions")
def realtime_conditions():
    try:
        lat = float(request.args.get("lat", DEFAULT_LAT))
        lon = float(request.args.get("lon", DEFAULT_LON))
    except Exception:
        return jsonify({"error": "Invalid lat/lon parameters"}), 400

    weather  = fetch_openweather(lat, lon)
    aqi_info = fetch_waqi(lat, lon)

    if weather is None and aqi_info is None:
        return jsonify({"error": "Failed to fetch both weather and AQI"}), 502

    temp_c       = weather.get("temp_c")       if weather  else None
    feels_like_c = weather.get("feels_like_c") if weather  else None
    humidity     = weather.get("humidity")     if weather  else None
    wind_kmh     = weather.get("wind_kmh")     if weather  else None
    aqi_value    = aqi_info.get("aqi")         if aqi_info else None
    aqi_category = aqi_info.get("category")    if aqi_info else "Unknown"

    alert_level, alert_message = compute_heat_alert(temp_c, aqi_value)

    return jsonify({
        "city": "Pakistan", "lat": lat, "lon": lon,
        "temp_c": temp_c, "feels_like_c": feels_like_c,
        "humidity": humidity, "wind_kmh": wind_kmh,
        "aqi": aqi_value, "aqi_category": aqi_category,
        "alert_level": alert_level, "alert_message": alert_message,
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {"weather": "OpenWeatherMap", "aqi": "WAQI (aqicn.org)"},
    })

# ---------------------------------------------------------------------
# Tile computation (called by TTL cache wrapper above)
# ---------------------------------------------------------------------
def _heat_risk_from_year_image(base: ee.Image) -> ee.Image:
    lst = base.select("LST_C")
    pop = ee.Image("WorldPop/GP/100m/pop/PAK_2020")
    pop_r = pop.resample("bilinear").reproject(lst.projection())
    lst_n = lst.subtract(20).divide(25).clamp(0, 1)
    pop_n = pop_r.divide(130).clamp(0, 1)
    return lst_n.multiply(0.6).add(pop_n.multiply(0.4)).rename("HeatRisk").clamp(0, 1).updateMask(lst.mask())

def _dynamic_night_lst(year: int, region: ee.Geometry) -> ee.Image:
    """Night-time LST for ANY AOI using global MODIS MOD11A2 (Mar–Oct mean, °C)."""
    year = int(year)
    start = ee.Date.fromYMD(year, 3, 1)
    end   = ee.Date.fromYMD(year, 10, 31)
    col = (ee.ImageCollection("MODIS/061/MOD11A2")
           .filterBounds(region)
           .filterDate(start, end)
           .select("LST_Night_1km"))
    def _to_c(img):
        return img.multiply(0.02).subtract(273.15).updateMask(img.neq(0))
    night = col.map(_to_c).mean().clip(region).rename("LST_Night_C")
    return night

def _compute_tile_url(layer: str, year: int, aoi_id: str) -> str:
    """Pure computation — called only on cache miss."""
    aoi_geom = get_aoi_geometry(aoi_id) if aoi_id else None

    if aoi_geom is not None:
        # Dynamic imagery for any uploaded city
        base = get_dynamic_year_image(year, aoi_geom)
        if layer == "LST":
            img = base.select("LST_C")
            vis = {"min": 20, "max": 45, "palette": ["blue","cyan","yellow","orange","red"]}
        elif layer == "NDVI":
            img = base.select("NDVI")
            vis = {"min": 0.0, "max": 0.8, "palette": ["brown","beige","yellow","lightgreen","green"]}
        elif layer == "NDBI":
            img = base.select("NDBI")
            vis = {"min": -0.2, "max": 0.4, "palette": ["lightblue","khaki","orange","orangered","maroon"]}
        elif layer == "HEAT":
            img = _heat_risk_from_year_image(base)
            vis = {"min": 0.0, "max": 1.0, "palette": ["#ffffcc","#fed976","#fd8d3c","#f03b20","#bd0026"]}
        elif layer == "LC":
            img = get_dynamic_lc(year, aoi_geom).select("LC")
            vis = {"min": 1, "max": 4, "palette": ["#2b83ba","#1a9850","#d7191c","#fdae61"]}
        elif layer == "UHI":
            img = get_dynamic_uhi_mask(year, aoi_geom).select("UHI_mask")
            vis = {"min": 0, "max": 1, "palette": ["white","red"]}
        elif layer == "GREEN":
            img = get_dynamic_greening_priority(year, aoi_geom).select("Greening")
            vis = {"min": 0.05, "max": 0.45,
                   "palette": ["#1a9850","#91cf60","#d9ef8b","#fee08b","#fc8d59","#d73027"]}
        elif layer == "NIGHT":
            img = _dynamic_night_lst(year, aoi_geom)
            vis = {"min": 12, "max": 30, "palette": ["#0000ff","#00ffff","#ffff00","#ff8000","#ff0000"]}
        elif layer == "DELTA":
            night = _dynamic_night_lst(year, aoi_geom)
            day   = base.select("LST_C")
            img = day.subtract(night).rename("DayNight_Delta")
            vis = {"min": 5, "max": 25, "palette": ["#ffffcc","#fd8d3c","#bd0026"]}
        else:
            raise ValueError(f"Unknown layer: {layer}")
    else:
        # Baseline Islamabad pre-exported assets
        if layer == "LST":
            img = get_year_image(year).select("LST_C")
            vis = {"min": 20, "max": 45, "palette": ["blue","cyan","yellow","orange","red"]}
        elif layer == "NDVI":
            img = get_year_image(year).select("NDVI")
            vis = {"min": 0.0, "max": 0.8, "palette": ["brown","beige","yellow","lightgreen","green"]}
        elif layer == "NDBI":
            img = get_year_image(year).select("NDBI")
            vis = {"min": -0.2, "max": 0.4, "palette": ["lightblue","khaki","orange","orangered","maroon"]}
        elif layer == "LC":
            img = get_lc_image(year).select("LC")
            vis = {"min": 1, "max": 5, "palette": ["#2b83ba","#1a9850","#d7191c","#fdae61","#cccccc"]}
        elif layer == "URBAN":
            img = get_urban_image(year).select("URBAN").updateMask(get_urban_image(year).select("URBAN"))
            vis = {"min": 0, "max": 1, "palette": ["#ff00ff"]}
        elif layer == "UHI":
            img = get_uhi_mask(year).select("UHI_mask")
            vis = {"min": 0, "max": 1, "palette": ["white","red"]}
        elif layer == "HEAT":
            img = _heat_risk_from_year_image(get_year_image(year))
            vis = {"min": 0.0, "max": 1.0, "palette": ["#ffffcc","#fed976","#fd8d3c","#f03b20","#bd0026"]}
        elif layer == "GREEN":
            img = get_greening_priority_mean().updateMask(get_year_image(year).select("LST_C").mask())
            # Lower max so the full low→high gradient is visible (values cluster low).
            # Green (low priority) → yellow → orange → red (high priority to green).
            vis = {"min": 0.05, "max": 0.45,
                   "palette": ["#1a9850","#91cf60","#d9ef8b","#fee08b","#fc8d59","#d73027"]}
        elif layer == "NIGHT":
            img = ee.Image(f"users/ahsanahsan520/night_{int(year)}").select("LST_Night_C")
            vis = {"min": 12, "max": 30, "palette": ["#0000ff","#00ffff","#ffff00","#ff8000","#ff0000"]}
        elif layer == "DELTA":
            day_img   = get_year_image(year).select("LST_C")
            night_img = ee.Image(f"users/ahsanahsan520/night_{int(year)}").select("LST_Night_C")
            img = day_img.subtract(night_img).rename("DayNight_Delta")
            vis = {"min": 5, "max": 25, "palette": ["#ffffcc","#fd8d3c","#bd0026"]}
        else:
            raise ValueError(f"Unknown layer: {layer}")

    mapid = img.getMapId(vis)
    return mapid["tile_fetcher"].url_format

# ---------------------------------------------------------------------
# /tiles route
# ---------------------------------------------------------------------
@app.route("/tiles", methods=["GET"])
def tiles():
    layer  = request.args.get("layer")
    year   = request.args.get("year")
    aoi_id = request.args.get("aoi_id", "").strip()
    if not layer or not year:
        return jsonify({"error": "layer and year required"}), 400
    try:
        url = get_mapid_cached(layer, int(year), aoi_id)
        return jsonify({"tile_url": url})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------------------------------------------------------------
# Pixel sampling
# ---------------------------------------------------------------------
def sample_pixel(lat: float, lon: float, year: int, aoi_geom=None):
    pt = ee.Geometry.Point([float(lon), float(lat)])
    if aoi_geom is not None:
        base  = get_dynamic_year_image(year, aoi_geom)
        uhi   = get_dynamic_uhi_mask(year, aoi_geom)
        lc    = get_dynamic_lc(year, aoi_geom)
        green = get_dynamic_greening_priority(year, aoi_geom)
    else:
        base  = get_year_image(year)
        uhi   = get_uhi_mask(year)
        lc    = get_lc_image(year)
        green = get_greening_priority_mean().updateMask(get_year_image(year).select("LST_C").mask())

    green_band = ee.Image(green).select([0]).rename("Greening")
    bands = [base.select(["LST_C","NDVI","NDBI"]),
             uhi.select(["UHI_mask"]), lc.select(["LC"]), green_band]

    # Night LST + Day-Night delta — only for baseline Islamabad assets
    if aoi_geom is None:
        try:
            night = ee.Image(f"users/ahsanahsan520/night_{int(year)}").select("LST_Night_C")
            day   = base.select("LST_C")
            delta = day.subtract(night).rename("DayNight_Delta")
            bands.append(night.rename("LST_Night_C"))
            bands.append(delta)
        except Exception:
            pass

    img = ee.Image.cat(bands)
    if aoi_geom is not None:
        img = img.clip(aoi_geom)
    try:
        feat = img.sample(pt, 30, 1).first()
        if feat is None: return None
        return feat.toDictionary().getInfo()
    except Exception:
        try:
            vals = img.reduceRegion(ee.Reducer.mean(), pt.buffer(30), 30, bestEffort=True, maxPixels=1e9)
            return vals.getInfo() if vals else None
        except Exception:
            return None

@app.route("/sample", methods=["GET"])
def sample():
    try:
        lat  = float(request.args.get("lat"))
        lon  = float(request.args.get("lon"))
        year = int(request.args.get("year"))
    except Exception:
        return jsonify({"error": "lat, lon, year required"}), 400

    aoi_id  = request.args.get("aoi_id", "").strip()
    aoi_geom = get_aoi_geometry(aoi_id) if aoi_id else None

    if aoi_geom is not None:
        try:
            inside = aoi_geom.contains(ee.Geometry.Point([lon, lat]), 1)
            if not bool(ee.Boolean(inside).getInfo()):
                return jsonify({"error": "point outside AOI"}), 404
        except Exception:
            pass

    data = sample_pixel(lat, lon, year, aoi_geom=aoi_geom)
    if not data:
        return jsonify({"error": "no data at this location"}), 404

    return jsonify({
        "lat": lat, "lon": lon, "year": year,
        "LST_C":    data.get("LST_C"),
        "NDVI":     data.get("NDVI"),
        "NDBI":     data.get("NDBI"),
        "UHI_mask": bool(data.get("UHI_mask")) if data.get("UHI_mask") is not None else None,
        "LC":       data.get("LC"),
        "Greening": data.get("Greening"),
        "LST_Night_C":    data.get("LST_Night_C"),
        "DayNight_Delta": data.get("DayNight_Delta"),
    })

@app.route("/pixel-info", methods=["GET"])
def pixel_info_alias():
    return sample()

@app.route("/pixel-timeseries", methods=["GET"])
def pixel_timeseries():
    try:
        lat = float(request.args.get("lat"))
        lon = float(request.args.get("lon"))
    except Exception:
        return jsonify({"error": "lat, lon required"}), 400

    aoi_id   = request.args.get("aoi_id", "").strip()
    aoi_geom = get_aoi_geometry(aoi_id) if aoi_id else None
    years    = list(range(2015, 2026))
    lst_vals = []; ndvi_vals = []; ndbi_vals = []; uhi_vals = []

    for y in years:
        d = sample_pixel(lat, lon, y, aoi_geom=aoi_geom)
        if not d:
            lst_vals.append(None); ndvi_vals.append(None)
            ndbi_vals.append(None); uhi_vals.append(None)
        else:
            lst_vals.append(d.get("LST_C")); ndvi_vals.append(d.get("NDVI"))
            ndbi_vals.append(d.get("NDBI"))
            uhi_vals.append(bool(d.get("UHI_mask")) if d.get("UHI_mask") is not None else None)

    return jsonify({"lat": lat, "lon": lon, "years": years,
                    "LST_C": lst_vals, "NDVI": ndvi_vals,
                    "NDBI": ndbi_vals, "UHI_mask": uhi_vals})

# ---------------------------------------------------------------------
# AOI yearly stats
# ---------------------------------------------------------------------
@app.route("/stats/yearly", methods=["GET"])
def stats_yearly():
    aoi_id = request.args.get("aoi_id", "").strip()
    if not aoi_id:
        return jsonify({"error": "aoi_id required"}), 400
    aoi_geom = get_aoi_geometry(aoi_id)
    if aoi_geom is None:
        return jsonify({"error": "Unknown or expired aoi_id"}), 404

    years = list(range(2015, 2026))
    mean_lst=[]; mean_ndvi=[]; mean_ndbi=[]; uhi_pct=[]

    for y in years:
        base = get_dynamic_year_image(y, aoi_geom)
        lst  = base.select("LST_C")
        md   = base.reduceRegion(ee.Reducer.mean(), aoi_geom, 30,
                                  bestEffort=True, maxPixels=1e9).getInfo() or {}
        mean_lst.append(md.get("LST_C"))
        mean_ndvi.append(md.get("NDVI"))
        mean_ndbi.append(md.get("NDBI"))

        uhi       = get_dynamic_uhi_mask(y, aoi_geom).unmask(0).rename("UHI_mask")
        area_img  = ee.Image.pixelArea().updateMask(lst.mask())
        total_a   = area_img.reduceRegion(ee.Reducer.sum(), aoi_geom, 30, bestEffort=True, maxPixels=1e9).get("area")
        uhi_a     = area_img.updateMask(uhi).reduceRegion(ee.Reducer.sum(), aoi_geom, 30, bestEffort=True, maxPixels=1e9).get("area")
        try: ta = ee.Number(total_a).getInfo() if total_a is not None else None
        except: ta = None
        try: ua = ee.Number(uhi_a).getInfo() if uhi_a is not None else None
        except: ua = None
        uhi_pct.append(round(float(ua)/float(ta)*100, 3) if (ta and ua) else None)

    return jsonify({"years": years, "mean_lst_c": mean_lst,
                    "mean_ndvi": mean_ndvi, "mean_ndbi": mean_ndbi, "uhi_area_pct": uhi_pct})


@app.route("/")
def index():
    # Serve the WebGIS frontend
    return app.send_static_file("index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), debug=False)
