"""HTTP layer for the house-price model (Session 7; same-origin page, InvalidListing and form labels in Session 9).

Run from the repo root:   uvicorn server.main:app --reload     then open http://127.0.0.1:8000/

Everything about prices and input rules lives in model/pricing.py. This file only does the translation:
JSON in -> predict_price -> JSON out, and every failure becomes a readable {"detail": "..."} response.
The page in client/ is served by this same app, after the API routes, so a browser needs no CORS for it.
"""
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model.pricing import ARTIFACTS, InvalidListing, load_artifacts, predict_price

logger = logging.getLogger("uvicorn.error")                  # shows up in the server console, never in a response
METRICS = "metrics_from_the_model_fit_on_80_percent_of_rows"
DEFAULT_ORIGINS = "http://localhost:5500,http://127.0.0.1:5500"                  # only for a page served from somewhere else
CLIENT_DIR = Path(__file__).resolve().parent.parent / "client"
LABELS = {"location": "Location", "total_sqft": "Area", "bath": "Bathrooms", "bhk": "Bedrooms"}      # the words of the form


def allowed_origins():
    """Origins that may call the API from a browser: the CORS_ORIGINS environment variable, comma separated."""
    origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]
    if "*" in origins:
        raise RuntimeError("CORS_ORIGINS must list explicit origins such as http://localhost:5500, not *")
    return origins


def check_scikit_learn_version():
    """Refuse to start when the installed scikit-learn is not the one that wrote the pickle.
    The metadata is read first, so the pickle is not even loaded on a mismatch."""
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    fitted_with = metadata["libraries"]["scikit-learn"]
    if sklearn.__version__ != fitted_with:
        message = (f"Refusing to start: the model was fitted with scikit-learn {fitted_with} but {sklearn.__version__} is installed. "
                   f"Install the pinned versions with: pip install -r server/requirements.txt")
        logger.critical(message)
        raise RuntimeError(message)


@asynccontextmanager
async def lifespan(app):
    check_scikit_learn_version()
    app.state.artifacts = load_artifacts()                   # once, at startup; requests never load anything
    yield


app = FastAPI(title="Bengaluru house price API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=allowed_origins(), allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Content-Type"])


class PredictRequest(BaseModel):
    """Types and sanity bounds only. The domain rules (area per bedroom, bathrooms, training range) are in model/pricing.py.
    strict=True means the numbers must be JSON numbers: true, "2" and 2.0 are not accepted for a whole number."""
    location: str = Field(min_length=1, max_length=100, description="A place in Bengaluru; a name that is not in /locations is treated as 'other'")
    total_sqft: float = Field(strict=True, gt=0, allow_inf_nan=False, description="Total area in square feet (a JSON number)")
    bath: int = Field(strict=True, ge=1, description="Number of bathrooms (a whole JSON number)")
    bhk: int = Field(strict=True, ge=1, description="Number of bedrooms (a whole JSON number)")


class PredictResponse(BaseModel):
    estimate_lakh: float = Field(description="Estimated price in lakh INR (1 lakh = 100,000 INR), rounded to one decimal")
    location_used: str = Field(description="The location the model used: the matched name, or 'other'")
    location_type: Literal["named", "other"]
    typical_error_percent: float = Field(description="Median error of the model for this location type: in testing, half the estimates were within this percentage of the real price")


# ---------------------------------------------------------------- errors: always {"detail": "<one readable sentence>"}

def readable(error):
    """One sentence for the first Pydantic error, in the words of the form (Area, Bedrooms, ...), not the field names."""
    loc, kind, ctx = error["loc"], error["type"], error.get("ctx", {})
    field = loc[1] if len(loc) > 1 and isinstance(loc[1], str) else None
    if field is None:
        return "The request body must be a JSON object with location, total_sqft, bath and bhk."
    label = LABELS.get(field, field)
    sentences = {
        "missing": f"Enter a value for {label}.",
        "string_type": f"{label} must be text.",
        "string_too_short": f"{label} must not be empty.",
        "string_too_long": f"{label} must be at most {ctx.get('max_length')} characters.",
        "float_type": f"{label} must be a number.",
        "float_parsing": f"{label} must be a number.",
        "finite_number": f"{label} must be a finite number.",
        "int_type": f"{label} must be a whole number.",
        "int_parsing": f"{label} must be a whole number.",
        "int_from_float": f"{label} must be a whole number.",
        "greater_than": f"{label} must be greater than {ctx.get('gt', 0):g}.",
        "greater_than_equal": f"{label} must be at least {ctx.get('ge', 0):g}.",
    }
    return sentences.get(kind, f"{label}: {error['msg']}.")


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": readable(error.errors()[0])})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, error: Exception):
    logger.error("unexpected error on %s %s", request.method, request.url.path, exc_info=error)      # details stay on the server
    return JSONResponse(status_code=500, content={"detail": "Something went wrong on the server. Please try again later."})


# ---------------------------------------------------------------- endpoints (plain def: the work is CPU-bound, FastAPI runs it in a thread)

@app.get("/health")
def health(request: Request):
    metadata = request.app.state.artifacts["metadata"]
    return {"status": "ok", "scikit_learn_version": sklearn.__version__, "model_created": metadata["created"]}


@app.get("/locations")
def locations(request: Request):
    return {"locations": request.app.state.artifacts["locations"]["display_names"]}       # 240 names, then "other"


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    try:
        result = predict_price(body.location, body.total_sqft, body.bath, body.bhk)
    except InvalidListing as error:                            # the input rules of pricing.py, already worded for a person
        raise HTTPException(status_code=422, detail=str(error)) from None        # any other ValueError is a bug: the 500 handler
    typical = request.app.state.artifacts["metadata"][METRICS]["typical_error_percent"]
    return {"estimate_lakh": result["price_lakh"], "location_used": result["location"],
            "location_type": result["location_type"], "typical_error_percent": typical[result["location_type"]]}


# ---------------------------------------------------------------- the website: mounted last, so it cannot shadow the routes above
app.mount("/", StaticFiles(directory=CLIENT_DIR, html=True), name="client")
