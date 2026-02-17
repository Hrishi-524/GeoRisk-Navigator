"""
api.py — FastAPI server for road safety risk prediction.

Endpoints:
    GET /api/health       → health check
    GET /api/risk         → risk score + heatmap GeoJSON
    GET /                 → serves frontend
"""

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

# Lazy import to avoid circular dependency during startup
_model_bundle = None
_grid_loaded = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    global _model_bundle, _grid_loaded
    import joblib

    model_path = os.path.join(ROOT, "models", "road_risk_model.pkl")
    grid_path  = os.path.join(ROOT, "grid", "static_grid.parquet")

    if os.path.exists(model_path):
        _model_bundle = joblib.load(model_path)
        print(f"✅ Model loaded from {model_path}")
    else:
        print(f"⚠️  No model found at {model_path}")

    _grid_loaded = os.path.exists(grid_path)
    if _grid_loaded:
        print(f"✅ Grid found at {grid_path}")
    else:
        print(f"⚠️  No grid found at {grid_path}")

    yield

    print("🛑 Server shutting down")


app = FastAPI(
    title="Road Safety Risk Predictor",
    description="AI-powered road safety risk prediction API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
frontend_dir = os.path.join(ROOT, "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/")
async def serve_frontend():
    """Serve the main frontend page."""
    index_path = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "Frontend not found. Place index.html in frontend/"})


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": _model_bundle is not None,
        "grid_loaded": _grid_loaded,
    }


@app.get("/api/risk")
async def get_risk(
    lat: float = Query(..., description="Latitude", ge=-90, le=90),
    lng: float = Query(..., description="Longitude", ge=-180, le=180),
    include_traffic: bool = Query(False, description="Include live traffic factor"),
):
    """
    Get risk prediction for a location.

    Returns user risk score, heatmap GeoJSON, and current conditions.
    """
    if _model_bundle is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Model not loaded. Run train.py first."}
        )

    if not _grid_loaded:
        return JSONResponse(
            status_code=503,
            content={"error": "Static grid not found. Run static_grid.py first."}
        )

    try:
        from grid.risk_engine import compute_grid_risk
        result = compute_grid_risk(
            model_path=os.path.join(ROOT, "models", "road_risk_model.pkl"),
            grid_path=os.path.join(ROOT, "grid", "static_grid.parquet"),
            center_lat=lat,
            center_lng=lng,
            use_traffic=include_traffic,
        )
        return result
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Risk computation failed: {str(e)}"}
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server.api:app", host="0.0.0.0", port=8000, reload=True)
