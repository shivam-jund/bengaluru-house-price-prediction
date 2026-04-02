"""API tests (Session 7). Run from the repo root:  pytest -v

TestClient runs the app in this process, without a network, so the lifespan (the model load) runs once per `with` block."""
import pytest
from fastapi.testclient import TestClient

from model.pricing import load_artifacts, predict_price
from server import main

GOOD = {"location": "Whitefield", "total_sqft": 1200, "bath": 2, "bhk": 2}
ALLOWED = "http://localhost:5500"


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as client:                  # entering the block runs the lifespan: the artifacts load here, once
        yield client


# ---------------------------------------------------------------- /health and /locations

def test_health(client):
    body = client.get("/health").json()
    metadata = load_artifacts()["metadata"]
    assert body == {"status": "ok", "scikit_learn_version": metadata["libraries"]["scikit-learn"], "model_created": metadata["created"]}


def test_locations_count_and_order(client):
    names = client.get("/locations").json()["locations"]
    assert len(names) == 241
    assert names[-1] == "other"                           # other last
    assert names[:-1] == sorted(names[:-1])               # the 240 named places in alphabetical order
    assert len(set(names)) == 241 and "Whitefield" in names


# ---------------------------------------------------------------- /predict: the same numbers as the function

@pytest.mark.parametrize("location, sqft, bath, bhk, expected", [
    ("Whitefield", 1200, 2, 2, 48.0),
    ("Sarjapur Road", 1600, 3, 3, 97.4),
    ("Nowhere Layout", 1200, 2, 2, 73.0),
])
def test_predict_equals_the_function(client, location, sqft, bath, bhk, expected):
    body = client.post("/predict", json={"location": location, "total_sqft": sqft, "bath": bath, "bhk": bhk})
    assert body.status_code == 200
    direct = predict_price(location, sqft, bath, bhk)
    result = body.json()
    assert result["estimate_lakh"] == direct["price_lakh"] == expected
    assert result["location_used"] == direct["location"]
    assert result["location_type"] == direct["location_type"]
    assert isinstance(result["estimate_lakh"], float)     # a number, not text


def test_unknown_place_is_other(client):
    result = client.post("/predict", json={**GOOD, "location": "Nowhere Layout"}).json()
    assert result["location_type"] == "other" and result["location_used"] == "other"


def test_name_is_cleaned_before_matching(client):
    result = client.post("/predict", json={**GOOD, "location": "  whitefield , "}).json()
    assert result["location_type"] == "named" and result["location_used"] == "Whitefield"


def test_typical_error_comes_from_the_metadata_by_group(client):
    typical = load_artifacts()["metadata"][main.METRICS]["typical_error_percent"]
    assert client.post("/predict", json=GOOD).json()["typical_error_percent"] == typical["named"] == 12.7
    assert client.post("/predict", json={**GOOD, "location": "Nowhere Layout"}).json()["typical_error_percent"] == typical["other"] == 26.9


# ---------------------------------------------------------------- 422: one readable sentence, nothing internal

BAD_INPUTS = [
    ("500 sqft for a 3 BHK", {**GOOD, "total_sqft": 500, "bhk": 3, "bath": 2}, "3 BHK needs at least 900 sqft"),
    ("bath above bhk + 2", {**GOOD, "total_sqft": 1000, "bath": 6, "bhk": 2}, "bath can be at most bhk + 2"),
    ("a missing field", {"location": "Whitefield", "total_sqft": 1200, "bath": 2}, "bhk is required"),
    ("abc as total_sqft", {**GOOD, "total_sqft": "abc"}, "total_sqft must be a number"),
    ("negative sqft", {**GOOD, "total_sqft": -100}, "total_sqft must be greater than 0"),
    ("40,000 sqft", {**GOOD, "total_sqft": 40000}, "total_sqft must be between 300 and 30,400"),
    ("an empty location", {**GOOD, "location": ""}, "location must not be empty"),
    ("a 101-character location", {**GOOD, "location": "x" * 101}, "location must be at most 100 characters"),
    ("a blank location (pricing.py rule)", {**GOOD, "location": "   "}, "location must not be empty"),
    ("2.5 bathrooms", {**GOOD, "bath": 2.5}, "bath must be a whole number"),
    ("0 bedrooms", {**GOOD, "bhk": 0}, "bhk must be at least 1"),
    ("true as a number", {**GOOD, "bath": True}, "bath must be a whole number"),
    ("sqft as a string", {**GOOD, "total_sqft": "1200"}, "total_sqft must be a number"),
]


@pytest.mark.parametrize("name, payload, expected", BAD_INPUTS, ids=[b[0] for b in BAD_INPUTS])
def test_invalid_input_gives_422_with_a_readable_detail(client, name, payload, expected):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert list(body) == ["detail"] and isinstance(body["detail"], str)
    assert expected in body["detail"]
    assert body["detail"].endswith(".")
    assert "Traceback" not in response.text and "/home" not in response.text and ".py" not in response.text


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", ""])
def test_a_body_that_is_not_an_object_gives_422(client, content):
    response = client.post("/predict", content=content, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert response.json() == {"detail": "The request body must be a JSON object with location, total_sqft, bath and bhk."}


# ---------------------------------------------------------------- 500: generic message, details only in the log

def test_unexpected_failure_gives_a_generic_500(monkeypatch, caplog):
    def broken(*args):
        raise RuntimeError("secret detail from /home/someone/model.pkl")
    monkeypatch.setattr(main, "predict_price", broken)
    with TestClient(main.app, raise_server_exceptions=False) as client:
        response = client.post("/predict", json=GOOD)
    assert response.status_code == 500
    assert response.json() == {"detail": "Something went wrong on the server. Please try again later."}
    assert "secret" not in response.text and "/home" not in response.text
    assert "secret detail" in caplog.text                 # it is in the server log


# ---------------------------------------------------------------- CORS

def test_allowed_origin_is_echoed(client):
    response = client.get("/health", headers={"Origin": ALLOWED})
    assert response.headers["access-control-allow-origin"] == ALLOWED       # the origin itself, never *


def test_other_allowed_origin_from_the_default_list(client):
    response = client.get("/health", headers={"Origin": "http://127.0.0.1:5500"})
    assert response.headers["access-control-allow-origin"] == "http://127.0.0.1:5500"


@pytest.mark.parametrize("origin", ["http://evil.example", "null", "http://localhost:8000"])
def test_disallowed_origin_gets_no_cors_header(client, origin):
    response = client.get("/health", headers={"Origin": origin})
    assert response.status_code == 200                    # the server still answers; the browser is the one that blocks
    assert "access-control-allow-origin" not in response.headers


def test_preflight_for_a_json_post_works(client):
    response = client.options("/predict", headers={"Origin": ALLOWED, "Access-Control-Request-Method": "POST",
                                                   "Access-Control-Request-Headers": "content-type"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED
    allowed = {m.strip() for m in response.headers["access-control-allow-methods"].split(",")}
    assert allowed == {"GET", "POST", "OPTIONS"}
    assert "content-type" in response.headers["access-control-allow-headers"].lower()


def test_preflight_from_a_disallowed_origin_is_refused(client):
    response = client.options("/predict", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert response.status_code == 400 and "access-control-allow-origin" not in response.headers


def test_origins_come_from_the_environment(monkeypatch):
    assert main.allowed_origins() == ["http://localhost:5500", "http://127.0.0.1:5500"]
    monkeypatch.setenv("CORS_ORIGINS", "https://example.com, http://localhost:3000")
    assert main.allowed_origins() == ["https://example.com", "http://localhost:3000"]
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(RuntimeError, match="not \\*"):
        main.allowed_origins()


# ---------------------------------------------------------------- startup refuses a scikit-learn mismatch

def test_version_mismatch_stops_the_startup(monkeypatch):
    monkeypatch.setattr(main.sklearn, "__version__", "0.0.1")          # pretend another scikit-learn is installed
    monkeypatch.setattr(main, "load_artifacts", lambda: pytest.fail("the pickle must not be loaded on a mismatch"))
    with pytest.raises(RuntimeError, match=r"Refusing to start: the model was fitted with scikit-learn 1\.9\.1 but 0\.0\.1 is installed"):
        with TestClient(main.app):
            pass
