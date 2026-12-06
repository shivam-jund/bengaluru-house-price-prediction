# Bengaluru House Price Prediction

Estimate the price of a home in Bengaluru from its location, area (sqft), bedrooms and bathrooms. A scikit-learn model trained on a public Kaggle dataset, a FastAPI server that loads it, and a plain HTML/CSS/JavaScript page on top. Prices are in **lakh INR** (1 lakh = 100,000 INR) everywhere; the page shows crore from 100 lakh up.

**A learning project, not a valuation.** The data has no listing dates, the model is least reliable for expensive homes and for places outside its list, and the page says so. See Limitations before relying on a number.

![The result for Sarjapur Road, 1,600 sqft, 3 bedrooms, 3 bathrooms](docs/screenshot_result.png)

## Quick start

Python 3.13 (tested with 3.13.18). From the repository root:

```bash
python3 -m venv server-venv
source server-venv/bin/activate        # Windows: server-venv\Scripts\activate
pip install -r server/requirements.txt
uvicorn server.main:app
```

Open http://127.0.0.1:8000/ for the page (the API's own docs are at `/docs`). Installing takes about 10 seconds on a fast connection, the server is ready in about 1.6 s, and an estimate appears in the browser in about 0.15 s. Do not open `client/index.html` by double-click: the page calls the API with relative paths, so it must be served by the API.

- **Tests:** in the same environment, `pytest` (47 tests, about 6 s).
- **Notebook:** needs its own environment. It uses the included `data/bengaluru_house_prices.csv` (see `data/README.md` for the dataset source). `python3 -m venv venv`, activate it, `pip install -r requirements.txt` (about 2 minutes), then `jupyter notebook model/price_prediction.ipynb`. It takes about 7 minutes, and running it rewrites `model/artifacts/`, including the `created` date in `metadata.json`.
- **Page on another origin:** set `<meta name="api-base" content="http://127.0.0.1:8000">` in `client/index.html`, serve `client/` yourself, and list the page's origin in `CORS_ORIGINS` (comma separated, no `*`; default `http://localhost:5500,http://127.0.0.1:5500`).

## How it works

```
Kaggle CSV -> notebook -> model/artifacts/ -> model/pricing.py -> server/main.py -> client/
              (clean, fit)  (pickle, json)      (rules, predict)    (FastAPI)       (the page)
```

- **Data.** 13,320 raw rows. 88 are dropped for missing values or land-parcel area units that cannot be converted, and 1,802 more as repeats, impossible room and area combinations and per-location price outliers. That leaves 11,430 (1,890 rows, 14.2%, in all). Locations with 10 or fewer listings become `other`: 240 named locations plus `other`.
- **Model.** A random forest (100 trees) inside a scikit-learn `Pipeline` that one-hot encodes `location` and passes `total_sqft`, `bath` and `bhk` through. Chosen by cross-validation over linear regression, lasso and a decision tree. The deployed model is refitted on all 11,430 rows.
- **Rules.** `pricing.py` rejects homes the model never saw: under 300 sqft per bedroom, more than `bhk + 2` bathrooms, area outside 300 to 30,400 sqft. Every such failure is an `InvalidListing`, which the API answers with a 422 and one readable sentence. Any other exception is a bug and gives a generic 500.
- **API.** `GET /health`, `GET /locations`, `POST /predict` with `{"location": "Whitefield", "total_sqft": 1200, "bath": 2, "bhk": 2}`, which returns `estimate_lakh`, `location_used`, `location_type` and `typical_error_percent`. The server refuses to start if the installed scikit-learn is not the version that wrote the pickle.
- **Page.** Sends numbers, shows the server's own sentences, and builds a typical range from `typical_error_percent`. It warns above 6 bedrooms or bathrooms (99.3% of the training homes have 6 or fewer) and from 200 lakh up. It is a typical range, not a guarantee: in testing the real price fell outside such a range about half of the time.
- **Trust.** A pickle runs code when loaded: load `house_price_model.pkl` only from a source you trust. The server never loads a path chosen by a client.

## Results

Test set of 2,286 homes the model had not seen (the model fitted on 80% of the rows; median % error means half of the estimates are closer than this):

| | Rows | Median % error | MAE (lakh) |
|:--|--:|--:|--:|
| Always the median price | 2,286 | 38.2 | 54.17 |
| Median price per sqft × area | 2,286 | 22.9 | 35.43 |
| **Final model** | 2,286 | **14.9** | **25.92** |
| of which named locations | 1,786 | 12.7 | 19.31 |
| of which `other` | 500 | 26.9 | 49.53 |
| of which actual price 300 lakh and above | 123 | 26.3 | 143.80 |

Cross-validation MAE on the training rows was 26.39 ± 1.22 lakh. The deployed refit has no held-out score of its own. Reference estimates from the deployed model: Whitefield, 1,200 sqft, 2 bedrooms, 2 bathrooms 48.0 lakh; Sarjapur Road, 1,600 sqft, 3 and 3 97.4 lakh; an unlisted place, 1,200 sqft, 2 and 2 73.0 lakh. The page itself was checked with a scripted browser run (Chromium; 48 checks in the same-origin setup) and Lighthouse (13.6.0) at 100 in every category on both the mobile and the desktop setting.

## Limitations

The five that matter most; the full list is in `docs/project-log.md`, and `docs/summary.md` is the one-page version for a non-technical reader.

1. **Places outside the 240 named ones have about twice the error** (26.9% against 12.7% median). `other` mixes many different places, so its estimate says little about the one typed.
2. **Expensive homes are under-predicted.** For homes of 300 lakh and above the mean error is −63.35 lakh (123 test rows); part of that gap comes from how it is measured, since grouping homes by their real price makes any model look low at the top, but the advice not to rely on it for expensive homes holds either way. The cleaning rules removed 216 of the 779 listings of 300 lakh or more (27.7%), and the page warns from 200 lakh.
3. **The data is a snapshot with no listing dates**, so prices may be out of date, and it is not known whether they are asking or sale prices. The column `area_type` (carpet or super built-up area) was not used; adding it gained 0.43 lakh, under the 1 lakh bar set in advance.
4. **The accuracy figures rest on one random split (seed 10).** The location grouping and the cleaning rules were computed on all rows before the split, and the deployed model has no test score of its own.
5. **What was not tested:** Firefox, Safari, phones, screen readers (the page was checked in Chromium by script), how each browser draws the location list, and real users.

## Repository layout

```
bengaluru-house-price-prediction/
├── README.md                      this file
├── requirements.txt               what the notebook imports, pinned
├── .gitignore
├── data/
│   └── README.md                  where to get the CSV (the CSV is not in the repository)
├── model/
│   ├── price_prediction.ipynb     the whole analysis, executed top to bottom
│   ├── pricing.py                 input rules, InvalidListing, predict_price
│   └── artifacts/                 what the server loads
│       ├── house_price_model.pkl  the fitted pipeline (16 MB)
│       ├── locations.json         the 240 named locations plus "other"
│       └── metadata.json          versions, limits, metrics, reference predictions
├── server/
│   ├── __init__.py                empty; lets `uvicorn server.main:app` and `pytest` run from the root
│   ├── main.py                    FastAPI app; also serves client/
│   ├── requirements.txt           pinned versions for the server and the tests
│   └── tests/
│       ├── __init__.py            empty
│       └── test_api.py            47 tests
├── client/
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── docs/
    ├── summary.md                 one page for the business manager
    ├── project-log.md             the history, session by session
    ├── screenshot_result.png      screenshots used here and in the log
    ├── screenshot_error.png
    ├── screenshot_360.png
    └── archive/                   dated notebook copies from Sessions 4b and 5
```

## Version control

Not under version control in this delivery: the folder was handed over as files, and the owner creates and pushes the repository, so there is no `.git` here. `.gitignore` already skips virtual environments, `__pycache__`, `.pytest_cache`, `.ipynb_checkpoints`, `.DS_Store` and `data/*.csv`. The 16 MB model file is fine to commit. The CSV is left out because the licence on the Kaggle dataset page has not been checked for redistribution.

History: `docs/project-log.md` (session by session) and `docs/archive/` (earlier notebook copies, dated).
