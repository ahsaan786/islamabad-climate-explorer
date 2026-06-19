# Islamabad Urban Climate Explorer

Interactive WebGIS for urban heat analysis of Islamabad (2015–2025).
Built with Flask + Google Earth Engine + Leaflet.

## Deployment (Render)
1. Push this repo to GitHub.
2. On Render: New → Web Service → connect this repo.
3. Add environment variable `GEE_SERVICE_ACCOUNT_KEY` = full contents of your service-account JSON.
4. Render auto-builds from render.yaml.

## Local run
```
pip install -r requirements.txt
python main_anycity.py        # backend on :8080
# serve frontend separately, or open via the / route
```
