"""
Optional FastAPI inference service — independent of the Streamlit UI.

Why an API?
-----------
It decouples inference from the dashboard: any script, notebook or external
tool can score flows against a saved model bundle without importing
Streamlit. It is deliberately thin (no database, no auth layer) because this
is an educational project, NOT a production service.

Run:
    uvicorn src.api.app:app --host 127.0.0.1 --port 8000

The bundle directory defaults to ``models_saved/`` and can be overridden
with the ``THREATLENS_MODEL_DIR`` environment variable. Create a bundle by
running ``python train.py`` first.

Every response carries the data-source label of the training data and a
reminder that predictions are statistical estimates, not confirmed attacks.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover
    FASTAPI_AVAILABLE = False

from src.models.trainer import ModelTrainer

DISCLAIMER = (
    "Predictions are statistical estimates, NOT confirmed attacks. "
    "Human review is required before any security decision."
)


class PredictRequest(BaseModel):
    records: List[Dict[str, Any]] = Field(..., min_length=1, max_length=5000)
    model: str = "random_forest"


def create_app(bundle_dir: Optional[str] = None) -> "FastAPI":
    if not FASTAPI_AVAILABLE:
        raise ImportError(
            "FastAPI is not installed. Install with: pip install fastapi uvicorn"
        )
    bundle_dir = bundle_dir or os.environ.get("THREATLENS_MODEL_DIR", "models_saved")
    state: Dict[str, Any] = {"trainer": None, "bundle_dir": bundle_dir, "error": None}

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app):
        try:
            state["trainer"] = ModelTrainer.load_bundle(bundle_dir)
        except Exception as e:
            state["error"] = str(e)
            logger.error("Could not load model bundle from %s: %s", bundle_dir, e)
        yield

    app = FastAPI(
        title="ThreatLens ML Inference API",
        version="2.0.0",
        description="Educational intrusion-detection inference. Not a production system.",
        lifespan=lifespan,
    )

    def _trainer() -> ModelTrainer:
        if state["trainer"] is None:
            raise HTTPException(
                status_code=503,
                detail=f"No model bundle loaded from '{bundle_dir}'. "
                       f"Run 'python train.py' first. ({state['error']})",
            )
        return state["trainer"]

    @app.get("/health")
    def health() -> Dict:
        t = state["trainer"]
        return {
            "status": "ok" if t is not None else "no_model",
            "bundle_dir": bundle_dir,
            "models": list(t.models) if t else [],
            "data_source": (t.provenance.get("source_type") if t else None),
        }

    @app.get("/model/info")
    def model_info() -> Dict:
        t = _trainer()
        return {
            "models": {name: t.get_model_info(name) for name in t.models},
            "thresholds": t.thresholds,
            "feature_names": t.feature_names,
            "provenance": t.provenance,
            "disclaimer": DISCLAIMER,
        }

    @app.post("/predict")
    def predict(req: PredictRequest) -> Dict:
        t = _trainer()
        if req.model not in t.models:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown model '{req.model}'. Available: {list(t.models)}",
            )
        if t.preprocessor is None:
            raise HTTPException(status_code=503, detail="Bundle has no preprocessor")
        df = pd.DataFrame(req.records)
        try:
            X = t.preprocessor.transform_features(df)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Invalid input: {e}")

        results = []
        if req.model == "isolation_forest":
            scores = t.anomaly_score(req.model, X)
            preds = t.predict(req.model, X)
            for i in range(len(df)):
                results.append({
                    "prediction": int(preds[i]),
                    "label": "Attack" if preds[i] == 1 else "Normal",
                    "anomaly_score": float(scores[i]),
                })
        else:
            proba = t.predict_proba(req.model, X)[:, 1]
            thr = t.thresholds.get(req.model, 0.5)
            preds = (proba >= thr).astype(int)
            for i in range(len(df)):
                results.append({
                    "prediction": int(preds[i]),
                    "label": "Attack" if preds[i] == 1 else "Normal",
                    "attack_probability": float(proba[i]),
                    "threshold": float(thr),
                })
        return {
            "model": req.model,
            "n_records": len(df),
            "data_source": t.provenance.get("source_type", "unknown"),
            "results": results,
            "disclaimer": DISCLAIMER,
        }

    return app


# Module-level app for `uvicorn src.api.app:app`
if FASTAPI_AVAILABLE:
    app = create_app()
