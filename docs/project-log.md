# Project log

The history of the project, session by session, moved here from the README in Session 9. Each section is the text written at the end of its session; where a later session changed something, a note at the top of the section or the last section ("Session 9") says so. For what the project is and how to run it today, read `README.md`.

| Session | Topic | Section |
|:--|:--|:--|
| 1-2 | Loading and cleaning the raw data | Goal and data; the notebook |
| 3 | Location handling | below |
| 4 / 4b | Duplicate and outlier removal | below |
| 5 | Model building and selection | below |
| 6 | Robustness checks, predict function, export | below |
| 7 | API server | below |
| 8 | Website | below |
| 9 | Wrap-up and hardening | last section |

## Goal (Sessions 1-2)

A real-estate business (think Zillow's Zestimate, or MagicBricks in India) wants an automatic price estimate for a listing. This project builds that estimator end to end:

1. **Model**: clean the data, engineer features, remove outliers, reduce dimensionality and fit a regression model (pandas, Matplotlib, scikit-learn).
2. **Export**: save the final model as a pickle file.
3. **API**: a FastAPI server that loads the pickle and exposes HTTP endpoints for price prediction.
4. **Website**: an HTML/CSS/JavaScript page that calls those endpoints.

The target variable is `price`, in **lakhs of INR** (1 lakh = 100,000 INR). Prices stay in lakhs everywhere in the project so the website output matches the training data.

## Data

Kaggle, [Bengaluru House Price Data](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data) (file `Bengaluru_House_Data.csv`). Terms of use are those on the dataset page.

Columns: `area_type`, `availability`, `location`, `size`, `society`, `total_sqft`, `bath`, `balcony`, `price`.

Save the CSV in `data/`. The notebook accepts `bengaluru_house_prices.csv` (the copy used in Session 1) or `Bengaluru_House_Data.csv` (the file name on Kaggle).

## Location handling (Session 3)

`location` starts with 1,299 distinct raw names and ends with 241 categories:

1. **Clean the names.** Strip and collapse whitespace (1,299 names become 1,288), merge case variants (1,276), then remove trailing commas and periods (1,266). If a place is written in several ways, its most frequent spelling is used, so the website can later show names like "JP Nagar".
2. **Group rare locations.** A location with 10 or fewer listings is replaced by `other`. That leaves 240 named locations plus `other`, 241 categories in all. At the end of Session 3, `other` held 2,868 of the 13,232 rows (21.7%) and was the largest category (the largest named location, Whitefield, has 537).
3. **No hand edits.** Nine names with a digit glued to a letter (for example "1Hanuman Nagar") are left as they are. Each has one listing, so all of them fall into `other`.

The threshold of 10 is a convention. On those 13,232 rows the notebook compares it with 5 (386 named locations, 13.3% of the rows in `other`) and 20 (143 named locations, 32.3%); Session 6 then compared them by cross-validation, counting listings on these 13,232 rows, and kept 10 (see Robustness checks).

## Duplicate and outlier removal (Session 4, revised as 4b)

Four rules, applied in this order. The notebook counts each one, prints 10 random removed rows per rule for a check by eye, and ends with this table:

| Rule | What it removes | Rows before | Removed | Rows after |
|:--|:--|--:|--:|--:|
| 1. Repeats | rows that repeat an earlier row on all nine raw columns (the first copy stays) | 13,232 | 529 | 12,703 |
| 2a. Area | fewer than 300 sqft per bedroom (`total_sqft / bhk`) | 12,703 | 737 | 11,966 |
| 2b. Bathrooms | more than `bhk + 2` bathrooms | 11,966 | 9 | 11,957 |
| 3. Location fences | `log(price_per_sqft)` outside `Q1 − 1.5 × IQR` to `Q3 + 1.5 × IQR` of its own location (230 locations with 10 or more rows; the fences are turned back into INR per sqft) | 11,957 | 447 | 11,510 |
| 4. Pooled fence | the same fence on `log(price_per_sqft)` for all rows of places with fewer than 10 rows (2,589 rows from 956 places; fences 1,625 to 22,224 INR per sqft) | 11,510 | 80 | 11,430 |
| **Total** | | 13,232 | **1,802 (13.6%)** | **11,430** |

Counted from the 13,320 raw rows, 1,890 rows (14.2%) are gone: 88 in Sessions 1 and 2 and 1,802 in Session 4.

**Why this order.** Quartiles come from the rows present when a rule runs: a repeated row counts twice, and an impossible row (120 lakh for 1 sqft) widens the fences of its location. So the repeats go first, then the domain rules, then the fences.

**Choices.**

- **Repeats are tested on all nine raw columns.** On the five columns the frame kept the count would be 888, and 359 of those rows differ in `society`, `area_type`, `availability` or `balcony`, so they can be different flats.
- **300 sqft per bedroom is a convention.** The notebook shows what 250 and 350 would do: 250 keeps 132 of the 737 rows, 350 removes 349 more.
- **Rules 3 and 4 work on the logarithm of `price_per_sqft`.** The first version of Session 4 used the raw values. `price_per_sqft` is right-skewed and an error usually scales a value, but fences on the raw values are symmetric in rupees: `Q1 − 1.5 × IQR` is below zero in 28 of the 230 locations and in the pooled group (−1,667), so there the rules could only cut the top of the market. On the log scale the fences are positive and can flag cheap rows too (118 of the 447 location flags are below the lower fence). The notebook keeps the raw results next to the log ones, on the same 11,957 rows:

  | Version | Rows flagged (Rule 3 + Rule 4) | Rows left | Listings of 300 lakh or more removed (of 779) | `price_per_sqft`, min to max | SD | Rows under 1,000 left |
  |:--|--:|--:|--:|--:|--:|--:|
  | Raw fences (first version) | 575 + 235 | 11,147 | 373 (47.9%) | 267.8 to 29,166.7 | 2,507.2 | 11 |
  | Raw Rule 3, log Rule 4 | 575 + 80 | 11,302 | 285 (36.6%) | 405.4 to 29,166.7 | 2,858.8 | 2 |
  | **Log fences (used)** | 447 + 80 | 11,430 | 216 (27.7%) | 1,666.7 to 34,050.2 | 3,006.1 | 0 |

- **IQR fences, not mean ± 1 SD.** On the same rows mean ± 1 SD would flag 1,805 rows (15.1%), about four times the 447 (3.7%) that the location fences flag.
- **Fences use the cleaned location names, not the grouped `location`.** Its `other` bucket mixes 1,026 different places, so a fence over it would mean nothing.
- **Report only, nothing removed:** 1,570 of the 3,974 comparable 3 BHK rows (39.5%) cost less per sqft than the 2 BHK average of their location. That is too common to be a sign of error.

**Result.** 11,430 rows × 6 columns (`location`, `total_sqft`, `bath`, `price`, `bhk`, `price_per_sqft`), no nulls. `price_per_sqft` has minimum 1,666.7, maximum 34,050.2 and standard deviation 3,006.1 (before: maximum 12,000,000, standard deviation 106,601.3). The smallest `total_sqft` is 300 (before: 1).

## Model building and selection (Session 5)

**Setup.** `price_per_sqft` is dropped first (it is built from the target) and the notebook asserts that it is gone. Features: `location` (241 categories), `total_sqft`, `bath`, `bhk`. Target: `price`, in lakh. The 11,430 rows are split with `train_test_split(test_size=0.2, random_state=10)` into 9,144 training and 2,286 test rows. The same seed (10) is used for the cross-validation folds and the forests. The split is random, not stratified. The test set holds 500 `other` rows (21.9%) and 123 rows priced 300 lakh or more (5.4%); the training set holds 1,942 (21.2%) and 440 (4.8%).

**Preprocessing.** Every model is a scikit-learn `Pipeline`: a `ColumnTransformer` that one-hot encodes `location` (`OneHotEncoder(handle_unknown="ignore")`) and passes `total_sqft`, `bath` and `bhk` through, then the model. Cross-validation fits the whole Pipeline on each training fold, so the encoder never sees the validation fold or the test set. A location the encoder has not seen is encoded as zeros instead of raising an error. The numbers are not scaled.

**Metrics.** MAE in lakh (the average size of the error); median absolute percentage error, "median % error" (the typical error relative to the price of the home); R² for reference. R² is mostly a score on the dearest homes: the listings priced 300 lakh or more are 4.8% of the training rows and hold 79.8% of the variation around the mean. Models are therefore chosen by MAE, with the median % error beside it.

**Baselines, scored on the test set** (both fitted on the training rows only):

| Baseline | MAE (lakh) | Median % error | R² |
|:--|--:|--:|--:|
| `DummyRegressor(strategy="median")` (always 69.1 lakh) | 54.17 | 38.2 | −0.103 |
| Median INR per sqft × `total_sqft` (5,272 INR per sqft) | 35.43 | 22.9 | 0.454 |

**Cross-validation, training rows only.** 5-fold shuffled `KFold`, the same folds for every model and for the baselines, `GridSearchCV` choosing by `neg_mean_absolute_error`. Mean ± standard deviation over the five folds:

| Model (grid) | Best hyperparameters | CV MAE (lakh) | CV median % error | CV R² |
|:--|:--|--:|--:|--:|
| Median baseline | | 55.29 ± 1.04 | 39.5 ± 0.8 | −0.080 ± 0.011 |
| Area baseline | | 35.85 ± 0.71 | 23.4 ± 0.6 | 0.464 ± 0.045 |
| `LinearRegression` (none) | | 31.34 ± 1.38 | 22.5 ± 0.4 | 0.703 ± 0.037 |
| `Lasso` (`alpha` 0.01, 0.1, 1) | `alpha=0.01` | 31.09 ± 1.35 | 22.4 ± 0.5 | 0.703 ± 0.036 |
| `DecisionTreeRegressor` (`max_depth` 5, 10, 20 × `min_samples_leaf` 1, 5, 20) | `max_depth=20`, `min_samples_leaf=1` | 29.97 ± 0.62 | 18.9 ± 0.6 | 0.626 ± 0.057 |
| **`RandomForestRegressor`** (100 trees; `max_depth` 10, 20, None × `min_samples_leaf` 1, 5) | `max_depth=None`, `min_samples_leaf=1` | **26.39 ± 1.22** | **15.2 ± 0.7** | 0.710 ± 0.065 |

The forest has the lowest MAE on all five folds, by at least 2.6 lakh over the best other model on that fold. R² does not separate the models (the forest and linear regression differ by 0.007, and the decision tree beats both linear models on MAE and loses to them on R²), because a few very expensive homes dominate it. R² near 0.7 is what this data supports; it is not a reason to remove more outliers.

**A `log(price)` target** (`TransformedTargetRegressor` around the whole Pipeline, so the metrics stay in lakh), on the same folds:

| Model | CV MAE (lakh) | CV median % error | CV R² |
|:--|--:|--:|--:|
| `LinearRegression` | 31.34 ± 1.38 | 22.5 ± 0.4 | 0.703 ± 0.037 |
| `LinearRegression`, log target | 360.42 ± 433.95 | 20.1 ± 0.4 | −35,334.842 ± 53,811.871 |
| `Lasso` | 31.09 ± 1.35 | 22.4 ± 0.5 | 0.703 ± 0.036 |
| `Lasso`, log target (`alpha=0.0001`) | 399.92 ± 486.84 | 20.2 ± 0.4 | −44,485.996 ± 67,932.791 |
| `RandomForestRegressor` | 26.39 ± 1.22 | 15.2 ± 0.7 | 0.710 ± 0.065 |
| `RandomForestRegressor`, log target | 26.62 ± 0.92 | 15.3 ± 0.6 | 0.697 ± 0.039 |

R² fell for a real reason. A model of `log(price)` multiplies the price by 1.34 for every extra 1,000 sqft, so it explodes on the ten training listings above 10,000 sqft: the 30,400 sqft listing, which sold for 1,824 lakh, is predicted (out of fold) at 1,954,432 lakh, and one row holds 79.6% of the squared error (the exact digits depend on the solver; an exact least-squares fit gives the same pattern). The log target does improve the linear models' median % error (22.5% to 20.1%) and the small homes (up to 1,500 sqft), but R² and MAE are measured in lakh, where those few rows decide. The forest averages training prices, so it cannot leave their range and does not change. The target stays `price` in lakh.

**Final model.** `RandomForestRegressor(n_estimators=100, max_depth=None, min_samples_leaf=1, random_state=10)` inside the Pipeline, fitted on all 9,144 training rows and evaluated once on the 2,286 test rows, in a single notebook cell:

| | MAE (lakh) | Median % error | R² |
|:--|--:|--:|--:|
| Median baseline | 54.17 | 38.2 | −0.103 |
| Area baseline | 35.43 | 22.9 | 0.454 |
| **Final model** | **25.92** | **14.9** | **0.695** |

Cross-validation expected an MAE of 26.39 ± 1.22 lakh, so the test score agrees with it. The typical home is predicted within about 15% of its price.

**Where it fails** (test set; mean signed error = predicted − actual, so negative means under-prediction):

| Group | Rows | Mean actual price (lakh) | MAE (lakh) | Median % error | Mean signed error (lakh) |
|:--|--:|--:|--:|--:|--:|
| all test rows | 2,286 | 103.3 | 25.92 | 14.9 | −1.15 |
| named locations | 1,786 | 96.7 | 19.31 | 12.7 | −2.99 |
| `other` | 500 | 126.9 | 49.53 | 26.9 | +5.45 |
| actual price under 75 lakh | 1,242 | 51.0 | 10.65 | 13.9 | +5.26 |
| 75 to 150 | 685 | 101.2 | 21.93 | 13.1 | +0.22 |
| 150 to 300 | 236 | 202.7 | 56.42 | 20.8 | −6.43 |
| 300 and above | 123 | 453.2 | 143.80 | 26.3 | −63.35 |

`other` has about twice the error of the named locations, and the 300+ lakh band is under-predicted by 63 lakh on average, with only 123 rows behind it. The notebook also draws predicted against actual price on log axes with the line y = x.

**Sanity predictions** (hand-made inputs; the comparison listings are training rows, not test rows):

| Listing | Predicted (lakh) | Median of similar training listings (same location and BHK, area within 15%) | Middle half | At exactly this area (median, mean; listings) |
|:--|--:|:--|:--|:--|
| Whitefield, 2 BHK, 1,200 sqft, 2 bathrooms | 48.0 | 58.0 (156 listings) | 45 to 73 | 45.8, 48.1 (10) |
| Sarjapur Road, 3 BHK, 1,600 sqft, 3 bathrooms | 103.2 | 95.0 (69 listings) | 65 to 110 | 102.5, 102.5 (2) |
| `other`, 2 BHK, 1,200 sqft, 2 bathrooms | 71.9 | 55.0 (510 listings) | 46 to 68 | 61.5, 71.6 (66) |

Two of the three are inside the middle half of their comparable listings. Whitefield is at the low end (17% under the median): 1,200 sqft is a heaped area (5.1% of the training rows) and Whitefield prices climb steeply around it, so the window of ±15% mixes cheaper and dearer listings, and the ten listings at exactly 1,200 sqft have a mean of 48.1. The `other` case is 31% above the median and above the middle half; the forest follows the 66 `other` listings at exactly 1,200 sqft (mean 71.6), and its prediction moves between 60.1 and 84.5 for area changes of 50 sqft or less. Nothing was changed because of these checks.

## Robustness checks and export (Session 6)

### Robustness checks

Cross-validation as in Session 5 (training rows only, the same 5 folds and seed, the forest fixed to the Session 5 winner, no test set). The rule, fixed before the runs: change a setting only if the mean MAE improves by at least 1 lakh **and** the variant wins on at least 4 of the 5 folds, compared with the current setup on the same folds.

| Variant | Rows | Categories | Rows in `other` | CV MAE ± std (lakh) | Lower than current by | Folds won | Decision |
|:--|--:|--:|--:|--:|--:|--:|:--|
| Current (threshold 10) | 11,430 | 241 | 21.4% | 26.39 ± 1.22 | | | baseline |
| Threshold 5 | 11,430 | 387 | 13.1% | 25.62 ± 1.03 | 0.77 | 4 of 5 | keep the current setup |
| Threshold 20 | 11,430 | 144 | 31.5% | 27.65 ± 1.29 | −1.27 | 0 of 5 | keep the current setup |
| `area_type` added (one-hot) | 11,430 | 241 | 21.4% | 25.96 ± 1.37 | 0.43 | 5 of 5 | keep the current setup |
| Repeats left in (diagnostic) | 11,878 | 241 | 20.7% | 25.30 ± 1.32 | 1.09 | | diagnostic only: repeats stay removed |

- **No setting changes.** Threshold 5 and `area_type` each help a little, consistently, but by less than the rule's 1 lakh, which is also under the fold standard deviation of about 1.2. They are recorded as candidates, not findings. Threshold 20 is worse.
- **The repeats are a leak.** With rule 1 switched off the CV MAE looks 1.1 lakh better, because copies of one listing sit on both sides of a fold and the model is scored on homes it has seen. The rows differ between the two runs, so this is a diagnostic, not a paired comparison.
- **"Rows"** is the size of the frame the variant is built on; the cross-validation itself runs on the 9,144 training rows of Session 5 (for the repeats run, on the training part of its own 80/20 split).
- **Thresholds** count listings per cleaned name on the 13,232 rows of Session 3, so threshold 10 reproduces the current frame exactly. **`area_type`** is reloaded from the raw CSV by row index and one-hot encoded next to `location`.

### The predict function

`model/pricing.py` holds everything the API needs, so the logic is not copied into the server:

```python
from pricing import predict_price
predict_price("Whitefield", 1200, 2, 2)
# {'price_lakh': 48.0, 'location': 'Whitefield', 'location_type': 'named'}
```

Run it from `model/` or put `model/` on `sys.path`.

- `normalize_location(name)` collapses whitespace and removes trailing commas and periods, keeping the capitalisation. The notebook (Sessions 3 and 4) imports this same function.
- `load_artifacts()` reads the three artifacts once and warns if the installed scikit-learn is not the one in `metadata.json`.
- `predict_price(location, total_sqft, bath, bhk)` returns the price in lakh (one decimal), the location used and whether it is `named` or `other`. A name is matched after `normalize_location` and `.casefold()`; a name that is not in the list is treated as `other` (so "Whitefield " is Whitefield and "Nowhere Layout" is `other`).
- **Validation.** It raises `ValueError` with a readable message for: fewer than 300 sqft per bedroom, more than `bhk + 2` bathrooms, `bhk` or `bath` below 1 or not whole, `total_sqft` outside 300 to 30,400 (the range of the training data), values that are not numbers, and an empty location. These are the Session 4 rules, applied to the input: the model only saw homes that passed them. Session 7 turns the errors into HTTP 422.

### Model export

The final configuration (Session 5, nothing changed by the checks above) is **refitted on all 11,430 rows** and written to `model/artifacts/`:

| File | Contents | Size |
|:--|:--|--:|
| `house_price_model.pkl` | the fitted Pipeline, `joblib.dump(..., compress=3)`; load with `joblib.load` | 16.1 MB (75.1 MB without compression) |
| `locations.json` | `display_names` (240 names plus `other`) and `key_to_name` (lowercase name to display name) | 13 KB |
| `metadata.json` | library versions, date, seed, rows fitted, feature names, validation limits, Session 5 metrics, notes | 1 KB |

The three files total 16.2 MB, under the 50 MB limit. Compression changes the file, not the model: a test reloads it and compares predictions.

- **The deployed model has no held-out score of its own.** It has seen the 20% that Session 5 held out. `metadata.json` labels its metrics as "from the model fit on 80% of the rows" (test MAE 25.92 lakh, median % error 14.9%, CV MAE 26.39 ± 1.22; typical error 12.7% for named locations and 26.9% for `other`).
- **Both models on the three sanity inputs:** Whitefield 48.0 and 48.0 lakh, Sarjapur Road 103.2 and 97.4, an unlisted place 71.9 and 73.0 (the Session 5 model and the refit).
- **Tests** (plain `assert`s, in the notebook): the reloaded model predicts identically to the in-memory one; the three sanity inputs fall inside the 10th to 90th percentile of similar listings; 500 sqft with 3 BHK and 1 BHK with 4 bathrooms are rejected; "Whitefield " becomes Whitefield and "Nowhere Layout" becomes `other`. A fresh Python process, with only `from pricing import predict_price`, returns a prediction.
- **Security and versions.** A pickle runs code when it is loaded: load `house_price_model.pkl` only from a source you trust. It loads reliably only with the scikit-learn version that wrote it (1.9.1, pinned in `requirements.txt` and recorded in `metadata.json`).
- **Predictions for `other` are about twice as uncertain** as for named locations; `metadata.json` says so, and the API returns it as `typical_error_percent` (Session 7).

## API server (Session 7)

> **Changed in Session 9** (see the last section of this log): the error sentences were reworded in the form's terms and a dedicated `InvalidListing` exception now separates input errors (422) from bugs (500); the API also serves the website; `starlette` and `pydantic` are pinned; there are 47 tests. The text below is the Session 7 text.

`server/main.py` is a thin layer between HTTP/JSON and `model/pricing.py`: the rules about prices and inputs stay in `pricing.py` (which this session did not change), and the server only maps its results and its `ValueError`s to HTTP.

### Run it

From the repo root:

```bash
python3 -m venv server-venv
source server-venv/bin/activate              # Windows: server-venv\Scripts\activate
pip install -r server/requirements.txt
uvicorn server.main:app --reload
```

The server listens on http://127.0.0.1:8000, and FastAPI's interactive page is at http://127.0.0.1:8000/docs. Run the tests, also from the repo root, with `pytest -v` (34 tests, about 2 seconds).

- **Import route.** `main.py` does `from model.pricing import ...`. That works from the repo root because `model/` has no `__init__.py` (Python treats it as a namespace package), and `uvicorn server.main:app` puts the root on the path. `server/` and `server/tests/` have empty `__init__.py` files so that `pytest` finds `server.main` the same way. The notebook still does `from pricing import ...` from inside `model/`.
- **Pins.** `server/requirements.txt` has exact versions of `fastapi` (0.162.2), `uvicorn` (0.54.0), `scikit-learn` (1.9.1), `joblib` (1.6.0), `numpy` (2.5.4) and `pandas` (3.1.0), and in a test section `pytest` (9.2.0) and `httpx` (0.28.1). `scikit-learn`, `pandas`, `numpy` and `joblib` equal the versions in `model/artifacts/metadata.json`. The versions pip resolved for the packages that FastAPI brings in are `starlette` 1.10.0 and `pydantic` 2.14.3; they are not pinned (Session 9 pins everything).
- **Starlette and httpx.** Starlette 1.10 prints a deprecation warning when `TestClient` runs on `httpx` ("install `httpx2` instead"). The tests pass with `httpx` as specified; moving to `httpx2` would be the fix if a later Starlette removes the old route.

### Endpoints

| Method and path | Request | Response |
|:--|:--|:--|
| `GET /health` | none | `{"status": "ok", "scikit_learn_version": "1.9.1", "model_created": "2026-11-06"}` |
| `GET /locations` | none | `{"locations": ["1st Block Jayanagar", "1st Phase JP Nagar", ..., "Yeshwanthpur", "other"]}`: 241 names, the 240 named places in alphabetical order, then `other` |
| `POST /predict` | `{"location": "Whitefield", "total_sqft": 1200, "bath": 2, "bhk": 2}` | `{"estimate_lakh": 48.0, "location_used": "Whitefield", "location_type": "named", "typical_error_percent": 12.7}` |

For `/predict`:

- **`estimate_lakh`** is the price in lakh INR (1 lakh = 100,000 INR), rounded to one decimal, as a number.
- **`location_used`** is the matched display name (`" whitefield , "` becomes `Whitefield`) or `other`, and **`location_type`** is `"named"` or `"other"`. A name that is not in `/locations` is not an error: it is estimated as `other`.
- **`typical_error_percent`** is a *median* error, taken from `metadata.json` by `location_type` (12.7 for named places, 26.9 for `other`): in testing, half the estimates were within that percentage of the real price. It comes from the model fitted on 80% of the rows (Session 5 test set), so it is a typical error, not a guarantee, and it is a median for the whole group, not for this home. The website must word it that way.
- **Inputs** must be JSON numbers: `total_sqft` positive and finite, `bath` and `bhk` whole numbers of at least 1 (`true`, `"2"` and `2.0` are refused), `location` 1 to 100 characters. The Pydantic model checks these types and bounds only. The domain rules (at least 300 sqft per bedroom, at most `bhk + 2` bathrooms, `total_sqft` from 300 to 30,400) are checked by `predict_price`.

### Errors

Every error has the same shape, one readable sentence:

```json
{"detail": "a 3 BHK needs at least 900 sqft (300 sqft per bedroom), got 500."}
```

| Status | When | Example `detail` |
|:--|:--|:--|
| 422 | a Pydantic check fails (a handler turns the first error into a sentence) | `bhk is required.` / `total_sqft must be a number.` / `location must be at most 100 characters.` / `The request body must be a JSON object with location, total_sqft, bath and bhk.` |
| 422 | `predict_price` raises `ValueError` | `a 3 BHK needs at least 900 sqft (300 sqft per bedroom), got 500.` / `bath can be at most bhk + 2, which is 4 for a 2 BHK, got 6.` / `total_sqft must be between 300 and 30,400 sqft, the range of the training data, got 40,000.` |
| 500 | anything unexpected | `Something went wrong on the server. Please try again later.` The details (with the stack trace) go to the server log only. |

No response contains a stack trace or a file path (the tests check this). Two limits to know about:

- **A 500 has no CORS headers.** Starlette builds it outside the CORS middleware, so a browser reports a network error instead of showing the sentence above. The website should treat "the request failed" and "the server is down" the same way.
- **Every `ValueError` from `predict_price` becomes a 422.** That is right for its own input checks, but a `ValueError` from deep inside scikit-learn would also be reported as a 422 with its text. Nothing in the tests or in the smoke tests triggers this; separating the two would need a dedicated exception class in `pricing.py`, which was left unchanged.

### CORS

A browser page can only call this API from another origin (for example `http://localhost:5500`) if the API says so. The allowed origins come from the environment variable `CORS_ORIGINS`, comma separated; the default is `http://localhost:5500,http://127.0.0.1:5500`. Methods are `GET`, `POST` and `OPTIONS`, the allowed request header is `Content-Type`, and there is no `*` (a `*` in the variable stops the start). A page opened from `file://` sends `Origin: null` and is not allowed: serve the website over http, for example with `python3 -m http.server 5500` in its folder. CORS protects the browser's user, not the server: curl and other programs are not stopped by it.

```bash
CORS_ORIGINS=https://example.com,http://localhost:3000 uvicorn server.main:app
```

### The version-pin rule

A pickle loads reliably only with the scikit-learn version that wrote it; with another version it can still load and return numbers after about 100 warnings (the Session 6 review saw exactly that). So the server compares `metadata.json` with the installed `scikit-learn` before it loads the model, and refuses to start on a mismatch. Run in an environment with scikit-learn 1.8.0 instead of 1.9.1 (the only pinned version changed):

```
$ uvicorn server.main:app
INFO:     Waiting for application startup.
CRITICAL: Refusing to start: the model was fitted with scikit-learn 1.9.1 but 1.8.0 is installed. Install the pinned versions with: pip install -r server/requirements.txt
ERROR:    Application startup failed. Exiting.
(exit code 3; nothing is listening on the port)
```

The traceback that uvicorn also prints is in the server console, not in any response. The model is loaded once, in FastAPI's `lifespan`, never per request, and the path to the pickle is fixed in `pricing.py`: the server never loads a file named by a client (a pickle runs code when loaded).

### Smoke test with curl

The server was started with `uvicorn server.main:app --reload` from the repo root. Three requests and their output:

```
$ curl -s http://127.0.0.1:8000/health
{"status":"ok","scikit_learn_version":"1.9.1","model_created":"2026-11-06"}

$ curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"location": "Sarjapur Road", "total_sqft": 1600, "bath": 3, "bhk": 3}'
{"estimate_lakh":97.4,"location_used":"Sarjapur Road","location_type":"named","typical_error_percent":12.7}

$ curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"location": "Whitefield", "total_sqft": 500, "bath": 2, "bhk": 3}'
{"detail":"a 3 BHK needs at least 900 sqft (300 sqft per bedroom), got 500."}
```

The same checks with `Whitefield` (1,200 sqft, 2 BHK, 2 bath) give 48.0 and with the unlisted `Nowhere Layout` (same size) give `{"estimate_lakh":73.0,"location_used":"other","location_type":"other","typical_error_percent":26.9}`; all three equal `predict_price` (a test compares them). `/docs` answers 200 and `/openapi.json` lists exactly the three operations. The Swagger UI page loads its scripts from a CDN, which the sandbox this was built in cannot reach, so the rendered page was not looked at there; open http://127.0.0.1:8000/docs on your machine.

### Timings

Measured in a 2-core Linux sandbox (Python 3.13.18, one uvicorn worker, no `--reload`), two runs of each:

| | Run 1 | Run 2 |
|:--|--:|--:|
| Startup, from launching `uvicorn` until `/health` answers (3 runs: 1.62, 1.66, 1.59 s) | 1.6 s | 1.6 s |
| Of which: importing FastAPI, scikit-learn and pandas / loading the 16 MB pickle | 1.1 s / 0.46 s | |
| First `/predict` after startup | 26.7 ms | 26.8 ms |
| `/predict` over HTTP, 200 calls on one connection: median | 11.8 ms | 12.2 ms |
| `/predict` over HTTP: 95th percentile | 16.7 ms | 17.2 ms |
| `predict_price` called directly, 200 calls: median / 95th percentile | 9.2 / 13.8 ms | 9.2 / 14.8 ms |

HTTP adds about 3 ms to the function's median. Each prediction runs 100 trees on one row, which is why it takes ~9 ms; endpoints are plain `def` so FastAPI runs them in a worker thread and a slow prediction does not block the event loop. Numbers on your machine will differ.

## Website (Session 8)

> **Changed in Session 9**: the page is now served by the API (relative paths, an optional `<meta name="api-base">` instead of the `API_BASE` constant), the typical range is shown in crore from 100 lakh up, and the 422 sentences are the reworded ones. The text below is the Session 8 text; the checklist was re-run in Session 9.

`client/` is one page in plain HTML, CSS and JavaScript: no framework, no build step, no CDN, no external fonts, no analytics. The page's job is to send clean data, show the server's own words and not overclaim; the server stays the authority on what is valid.

![The result for Sarjapur Road, 1,600 sqft, 3 bedrooms, 3 bathrooms](screenshot_result.png)

![A 422 from the server, shown verbatim](screenshot_error.png)

### Run it

Two terminals, both from the repo root:

```bash
# 1. the API (the server environment from "API server")
uvicorn server.main:app --reload

# 2. the website, on a plain static server
python3 -m http.server 5500 --directory client
```

Then open http://localhost:5500. The page and the API are on different origins (port 5500 and port 8000), so every call exercises CORS: the API allows `http://localhost:5500` and `http://127.0.0.1:5500` by default. Opening `client/index.html` straight from the disk (`file://`) does not work: the browser sends `Origin: null`, the API refuses it, and the page says the service could not be reached.

**Configuration.** `API_BASE` is one constant at the top of `client/app.js` (default `http://127.0.0.1:8000`). The other values are constants in the same place: `TIMEOUT_MS` (10 seconds), `FEW_HOMES_ABOVE` (6), `CAUTION_FROM_LAKH` (200). To serve the page from another port or host, add that origin to the API with `CORS_ORIGINS`, for example `CORS_ORIGINS=http://localhost:8080 uvicorn server.main:app`.

### What the page does

- **Form.** A location text box with a `<datalist>` of the 240 named places (fetched once, on load; the literal `other` is left out), and number boxes for area, bedrooms and bathrooms. Helper text: "Can’t find your area? Type its name anyway and we’ll use a general Bengaluru estimate." Above 6 bedrooms or bathrooms a gentle hint appears ("few homes in our data; estimates are less reliable"): 99.3% of the training homes have 6 or fewer of each.
- **No server rules in JavaScript.** The page only checks types before sending: `valueAsNumber` must be a finite number (an empty box is `NaN`; `Number("")` would be 0), and bedrooms and bathrooms must be whole numbers. The 300 sqft per bedroom rule, the bathroom limit, the area range and an empty location are all left to the server, and its sentence is shown verbatim.
- **Request.** `POST /predict` with real JSON numbers: `{"location": "Whitefield", "total_sqft": 1200, "bath": 2, "bhk": 2}`.
- **Result.** The price as "₹ 97.4 lakh" below 100 lakh (a trailing `.0` is trimmed) and "₹ 1.25 crore" from 100 lakh up (up to 2 decimals); numbers use `Intl.NumberFormat("en-IN")`. The typical range is `estimate / (1 + e)` to `estimate / (1 - e)` in whole lakh, with `e = typical_error_percent / 100`. That is the right formula because the error was measured relative to the real price. It is called a typical range, not a guarantee, and never a confidence interval. The page then says, word for word, "In testing, half of our estimates for named locations were within 12.7% of the real price." ("general locations" and 26.9% for `other`). If the typed name was not in the list, the page says so and names the general category that was used. From 200 lakh up it adds a caution that the model tended to under-estimate expensive homes (measured from 300 lakh, so the lower trigger is deliberate).
- **States.** Loading the location list (if it fails, a note says suggestions are missing and the form still works); a request in flight (button disabled, "Estimating…"); success; a 422 (the server's sentence, verbatim); any other failure, including a 500, a non-JSON answer, a refused connection and a timeout after 10 seconds (one message: "The estimate service could not be reached. Check that it is running and try again."). A newer request aborts the older one, and an answer that arrives for an older request is ignored.
- **Safety and accessibility.** All dynamic text is inserted with `textContent`, never as HTML, because the typed location is echoed back (a text search finds no `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write` or `eval` in `client/`). Every input has a label tied to it, results and errors go to an `aria-live` region and receive focus, a field that fails the type check is marked `aria-invalid`, the whole flow works from the keyboard, and the layout has no horizontal scroll at 360 px. The disclaimer is in the footer: "A learning project. Estimates come from a model trained on a public dataset of Bengaluru listings, and the data records no listing dates, so prices may be out of date. Not a valuation."
- **Small pure functions** hold the formatting, so they can be called in the browser console: `formatPrice(lakh)`, `typicalRange(estimateLakh, typicalErrorPercent)`, `formatRange(range)`.

### Checklist results

All 53 checks, grouped into the 26 cases below, were run in Chromium 153 (Playwright, scripted, not clicked by hand) against the live API, with the page served by `python3 -m http.server 5500`. The script is not part of the repo; the cases are listed so they can be repeated by hand.

| # | Case | Expected | Result |
|:--|:--|:--|:--|
| 1 | Whitefield, 1,200 sqft, 2 BHK, 2 bath | ₹ 48 lakh, range 43–55 lakh, named, 12.7% | pass |
| 2 | Sarjapur Road, 1,600 sqft, 3 BHK, 3 bath | ₹ 97.4 lakh, range 86–112 lakh, named | pass |
| 3 | Unlisted "Nowhere Layout", 1,200 sqft, 2 BHK, 2 bath | ₹ 73 lakh, range 58–100 lakh, "general", 26.9%, says it is not in the list and names the category | pass |
| 4 | `  whitefield ` (lower case, spaces) | matched to Whitefield | pass |
| 5 | 500 sqft, 3 BHK | 422, "a 3 BHK needs at least 900 sqft (300 sqft per bedroom), got 500." verbatim | pass |
| 6 | 2 BHK with 6 bathrooms | 422, "bath can be at most bhk + 2, which is 4 for a 2 BHK, got 6." | pass |
| 7 | 40,000 sqft | 422, the training-range sentence | pass |
| 8 | Empty location | the server's "location must not be empty." | pass |
| 9 | Negative area | the server's "total_sqft must be greater than 0." | pass |
| 10 | Empty area | asks for a number, no request sent | pass |
| 11 | 2.5 bedrooms | "Bedrooms must be a whole number.", no request sent | pass |
| 12 | 1.5 bathrooms | "Bathrooms must be a whole number.", no request sent | pass |
| 13 | Empty bedrooms | asks for a number, no request sent | pass |
| 14 | Area `1e999` (infinite) | asks for a number, no request sent | pass |
| 15 | Indira Nagar, 2,400 sqft, 4 BHK, 4 bath | "₹ 5.34 crore", range in lakh, under-estimate caution | pass |
| 16 | 7 bedrooms, or 7 bathrooms | the gentle hint shows; at 6 it hides | pass |
| 17 | Location `<img src=x onerror=...><b>bold</b>` | echoed as text; no element created, no script ran | pass |
| 18 | Keyboard only: Tab, type, Enter | order location, area, bedrooms, bathrooms, button; result is focused; visible focus outline | pass |
| 19 | Request in flight (1.5 s delay) | button disabled, "Estimating…", then back | pass |
| 20 | Two requests in a row, the older one slower | the older answer never overwrites the newer | pass |
| 21 | A 500, and a non-JSON 200 | the single "could not be reached" message | pass |
| 22 | A request that never answers | after 10.1 s the same message; the button is back | pass |
| 23 | API switched off, page loaded | note "Suggestions could not be loaded."; form usable; one "could not be reached" message after Estimate | pass |
| 24 | Page opened from `file://` | the API refuses `Origin: null`; the page shows the suggestions note and the "could not be reached" message | pass |
| 25 | Formatting in the console | 97.4 → ₹ 97.4 lakh, 48.0 → ₹ 48 lakh, 100 → ₹ 1 crore, 125.0 → ₹ 1.25 crore, 2,340 → ₹ 23.4 crore; ranges 86–112, 43–55, 58–100 lakh | pass |
| 26 | 360 px wide: empty form, expensive result, 100-character name, 422, hint | `scrollWidth` 360 = `clientWidth` 360 in every case | pass |

(The other checks behind these cases: `aria-live`, `aria-invalid`, focus moving to the result or error, the datalist holding 240 options without `other`, a single `/locations` request, the numbers in the POST body, and the CORS header.)

**Network tab.** The `POST /predict` body is `{"location":"Whitefield","total_sqft":1200,"bath":2,"bhk":2}`: the three numbers are JSON numbers, not strings. The response carries `access-control-allow-origin: http://localhost:5500`. The only requests in a session are `/`, `styles.css` and `app.js` on port 5500 and `/locations` and `/predict` on port 8000.

**Console.** Page load and a successful estimate log nothing. A 422 makes Chrome itself print one line, "Failed to load resource: the server responded with a status of 422", for any 4xx answer to a `fetch`; there is no JavaScript error. With the API off, Chrome prints "net::ERR_CONNECTION_REFUSED" for each refused call, again its own line.

**Lighthouse** (13.6.0, headless Chrome 153, page served on localhost; the same sandbox, so timings are idealised):

| | Performance | Accessibility | Best practices | SEO |
|:--|--:|--:|--:|--:|
| Mobile | 100 | 100 | 100 | 100 |
| Desktop | 100 | 100 | 100 | 100 |

### Limits of the page

- **The range is built from a group median.** `typical_error_percent` is the median relative error of the model fitted on 80% of the rows over a whole group (named or `other`), not an error for this home, and it was measured on one test split. Half of the estimates fall outside a range built from it.
- **`other` is a catch-all.** Its estimate is a general Bengaluru figure with about twice the typical error; the page says "general locations" and names the category, but cannot say anything about the place that was typed.
- **Not tested here:** Firefox, Safari, a real phone, and how each browser draws the `<datalist>` dropdown (the page was checked for the 240 options, not for the dropdown's look). Lighthouse ran in the same sandbox as the page.
- **Scripted, not manual.** The checklist ran as a script in one browser; a person clicking through it may find layout details the script cannot.

## Known limitations

- **`area_type` is excluded from the baseline.** "Super built-up Area" and "Carpet Area" change what `total_sqft` actually measures, so the column may carry real signal. It was dropped in Session 1 as a judgment call, not because it is unusable. Session 6 tested it (one-hot, same folds): CV MAE 25.96 against 26.39 and 5 of 5 folds won, but the gain of 0.43 lakh is under the 1 lakh rule, so it was not added. Adding it later would mean one more input in the API and on the website.
- **`availability`, `society` and `balcony` were dropped on data-quality grounds** (possession dates mixed with a label, a large share missing with very many distinct names, and a minor amenity count with missing values). Their predictive value was not tested.
- **The 74 rows dropped for a missing `location`, `size` or `bath` (0.56% of the data) are not a random sample.** Most have a ranged `total_sqft` and no `balcony` value, and 16 are plot listings with no bedroom count, so the baseline under-represents those listing types. Details are in section 4 of the notebook.
- **"RK" listings are counted as 1 BHK.** 13 rows (0.10%) are written "1 RK" (one room plus a kitchen, no separate bedroom). They got `bhk = 1`, so the model cannot tell them from 1 BHK flats. Their median price is lower (25.25 lakh against 32.00 lakh for 1 BHK).
- **`total_sqft` ranges are replaced by their midpoint.** This affects 144 rows. The midpoint hides how wide a range is: the median range is 160 sqft wide, the widest is "3067 - 8156" (5,089 sqft).
- **Unit-string handling removed 14 rows.** 32 rows quoted in square metres (17) or square yards (15) were converted to square feet (× 10.7639 and × 9). 14 rows quoted in acres (8), cents (2), guntha (2), perch (1) or grounds (1) were dropped (0.11% of the rows): these are land-parcel units, some defined differently from region to region, so the model never sees listings written in them.
- **The model under-predicts expensive homes.** A share of the top of the market was removed as outliers: 216 of the 779 listings priced 300 lakh or more (27.7%) are gone, against 13.6% of all rows (116 by the location fences, 63 by the pooled fence, 27 by the area rule, 7 by the bathroom rule, 3 as repeats). Some of them are errors and some are real homes, but the frame the model learns from holds fewer expensive homes than the market, so its estimates for them will probably be too low. The first version of the rules, on the raw values, removed 47.9% of them (373 of 779). Session 5 measured it: on the test set the 300+ lakh band (123 rows) is under-predicted by 63.35 lakh on average (MAE 143.80) and carries about 30% of all the absolute error. The forest's averaging of training prices and the grouping of the bands by actual price add to the effect, and the notebook does not separate the three.
- **Some extreme values are still in the data.** The area rule removed the impossible areas (seven rows of 1 to 60 sqft). No row below 1,000 INR per sqft is left (there were 17, among them two ordinary-size homes with prices that look too low: 1,798 sqft at 10 lakh and 2,400 sqft at 12 lakh) and the minimum is 1,666.7. Two rows above 30,000 INR per sqft stay (34,050 in Rajaji Nagar and 30,242 in Indira Nagar, both in locations with their own fences), and 8 rows have 10 or more bedrooms (the most is 16).
- **The pooled fence is still blunt.** One pair of limits (1,625 to 22,224 INR per sqft) is applied to 956 different places. The 80 rows it removes come from places with a median of 12,234 INR per sqft against 5,456 for the survivors (the median, over the rows, of the median price per sqft of each row's own location; the removed rows themselves have a median of 26,200 against 5,275), so it still takes mostly high-priced places. It takes 80 rows, not the 235 of the raw version.
- **The area and bathroom rules can remove real homes.** 600 of the 737 area-rule rows have 4 or more bedrooms, and 173 of the 737 (23%, against 6.4% of all rows) are exactly 1,200 sqft, the size of a 30 × 40 ft site. For these houses `total_sqft` is most likely the site size and not the floor area, which is why the area rule removes them (1,200 sqft for 5 or more bedrooms is under 300 sqft each). They are probably real homes, so the model sees fewer large houses. Most of the 9 bathroom-rule rows are large, expensive homes (median 775 lakh; 7 cost 300 lakh or more).
- **The repeat test cannot tell a repeat from an identical flat.** The data has no listing id, so one flat posted twice and two identical flats in one project at one price look the same. One copy of each always stays.
- **`price_per_sqft` is built from the target (`price`).** It was made to spot outliers, and the Session 4 fences use it, so it stays in the Session 4 frame. Session 5 drops it before any model (the notebook asserts it is gone), and it must never be a model input.
- **The grouping and the Session 4 rules use all rows.** Which locations stay named is decided from listing counts over all 13,232 rows, and the repeats, domain rules and fences are computed on all rows, all before the train/test split, so they use information from rows that will later be test data. Because the fences use `price_per_sqft`, a row is also kept or removed according to its own price, test rows included: a model is scored on listings that pass the rules, while the website can receive a listing the rules would have removed. The Session 5 scores describe listings that passed these rules. A stricter version would compute everything on the training rows only.
- **The location grouping was not redone after the removals.** `other` now holds 2,442 of the 11,430 rows (21.4%, against 21.7% before the rules), and 36 of the 240 named locations have 10 or fewer rows left (the smallest has 5).
- **`other` is a catch-all, not a place.** It mixes many rare locations: in Session 3 its median price per sqft was 5,908 INR against 5,333 for the named locations, and its middle half was much wider (4,444 to 10,000 against 4,221 to 6,978). Knowing that a listing is in `other` says little about its price. Session 5 measured about twice the error there (test MAE 49.53 lakh against 19.31 for the named locations, median % error 26.9% against 12.7%), and the forest's predictions for an `other` listing move a lot with small changes of area. Session 6 tested thresholds 5 and 20 and kept 10, and the website session decides how `other` is treated.
- **Names are merged only by whitespace, case and trailing punctuation.** Misspellings ("Whietfield"), other spellings of what looks like the same road ("Kanakapura Road" next to "Kanakpura Road") and compound names with an inner comma ("Judicial Layout, Kanakapura Road") stay separate. The rare ones fall into `other`.
- **The test numbers come from one random split with one seed.** The final model's fold MAEs range from 24.8 to 28.3 lakh, so another split would give somewhat different test numbers, and a difference of a lakh or so between two models should not be read as real. The 300+ lakh band has only 123 test rows and the 150 to 300 band 236, so their numbers are rough.
- **The final forest is large.** The plain pickle of the model fitted on all rows is 75.1 MB (100 trees with no depth limit and one row per leaf); `joblib.dump(..., compress=3)` brings the file to 16.1 MB with identical predictions, under GitHub's 50 MB warning. The forest itself was not made smaller.
- **Some ideas were left out on purpose.** A `log(total_sqft)` feature (the brief fixes four features), scaling for Lasso, more trees or `max_features` for the forest, and a split stratified on price band were not tried. The forest's best setting is at the edge of its grid (no depth limit, one row per leaf), so a wider grid might find a slightly better one; its lead over the next model is 3.6 lakh of MAE.
- **A location the encoder has not seen is encoded as zeros.** That is not the same as `other`; `predict_price` avoids it by mapping every name that is not in the list to `other` before the model sees it.
- **`predict_price` has no upper limit on `bhk` or `bath`.** A 40 BHK with enough area passes the checks, and the forest answers like the nearest homes it has seen.
- **The refit model is not scored.** The metrics in `metadata.json` come from the model fitted on 80% of the rows, so the deployed model's own error is expected to be similar, not measured.
- **The `other` swing is mostly data.** Many listings are at heaped areas (1,200 sqft and similar) and `other` mixes many places, so its predictions move a lot with small changes of area. This is documented, not fixed.

## Session 9: wrap-up and hardening

The model, the three files in `model/artifacts/` and every reported metric are unchanged (the reference predictions still give 48.0, 97.4 and 73.0 lakh). What changed is how errors are told apart, how the page is served, what is pinned, and how the project is documented.

### What changed

| Area | Before | After |
|:--|:--|:--|
| Input errors | `predict_price` raised plain `ValueError`; the API turned every `ValueError` into a 422, so a bug deep inside scikit-learn would have reached a person as a 422 | `class InvalidListing(ValueError)` in `pricing.py` for every input-rule failure. `main.py` catches only `InvalidListing` (422); any other exception, `ValueError` included, is a generic 500 and is logged |
| Error wording | `total_sqft must be between 300 and 30,400 sqft, the range of the training data, got 40000` | `Area must be between 300 and 30,400 sqft, the range of our data; you entered 40,000.` In the same style: `A 3-bedroom home needs at least 900 sqft (300 sqft per bedroom); you entered 500.`, `A 1-bedroom home can have at most 3 bathrooms; you entered 4.`, `Enter a value for Bedrooms.`, `Area must be a number.`. The labels are Area, Bedrooms, Bathrooms and Location; no field name (`total_sqft`, `bhk`, `bath`) appears in any message, and a test checks that |
| Range on the page | Always in lakh (`111–143 lakh`) | In crore from 100 lakh up, with the same two decimals as the headline: 125 lakh at 12.7% gives `1.11–1.43 crore`; 2,340 lakh gives `20.76–26.8 crore` |
| Serving the page | `client/` on a separate server, CORS needed, `API_BASE` constant in `app.js` | `client/` mounted at `/` with `StaticFiles` after all API routes, so one process and one origin; `app.js` uses relative paths. A separate frontend still works: set `<meta name="api-base" content="http://127.0.0.1:8000">` and `CORS_ORIGINS` (documented in the README). `GET /predict` now answers 404 instead of 405, because the mount handles unknown paths |
| Pins | `starlette` and `pydantic` not pinned; the notebook's imports only partly pinned | `server/requirements.txt` pins `fastapi`, `starlette`, `pydantic`, `uvicorn`, `scikit-learn`, `joblib`, `numpy`, `pandas`, `pytest`, `httpx`; the root `requirements.txt` pins everything the notebook imports, `scipy` and `joblib` included. Python 3.13 (3.13.18) is recorded in both |
| Tests | 34 | 47 (new: a stray `ValueError` gives 500; `InvalidListing` is a `ValueError`; the page is served at `/`; the API routes are not shadowed by the mount; 8 path-traversal forms give 404; an unknown path gives a JSON 404). The existing tests were updated to the new sentences, not loosened |
| Documents | One README of 471 lines | A short `README.md`, this log, `docs/summary.md` for the business manager (every figure checked against the README and `metadata.json` by a script), dated notebook copies in `docs/archive/` (snapshots of Sessions 4b and 5, not meant to be re-run from there), `data/README.md` |

### Checks and results

- **Tests:** 47 passed. One deprecation warning, from starlette 1.10.0: its test client now prefers `httpx2` to `httpx`. It touches the tests only and was left as it is.
- **Browser checklist** (Chromium, scripted, page served by the API): 48 of 48 checks. Run again with the page on another port and the `api-base` meta set (3 checks, through CORS), and with the API stopped (5 checks: the page says the service could not be reached). A 360 px viewport has no horizontal scroll (`scrollWidth` 360), and the hint for many rooms and the 422 sentence fit.

  ![The page at 360 px: the hint for many rooms and a 422 sentence](screenshot_360.png)
- **Lighthouse 13.6.0, `http://127.0.0.1:8000/`:** performance, accessibility, best practices and SEO 100 on both the mobile and the desktop setting (the report has a fifth category, "agentic browsing", also 100). Mobile: first and largest contentful paint 0.8 s, total blocking time 0 ms, layout shift 0. Desktop: 0.2 to 0.3 s, 0 ms, 0. The run was repeated on the final zip with the same scores.
- **Clean machine** (the zip unpacked into a new folder, fresh virtual environments, pip cache off; Linux, Python 3.13.18, packages from the sandbox's package mirror, so install times on another connection will differ):

| Step | Result | Time |
|:--|:--|--:|
| Environment for the server and tests from `server/requirements.txt` | the ten pins installed at exactly the pinned versions; `pip check` clean | 9.3 s |
| `pytest` from the repository root | 47 passed, 1 warning | 5.8 s |
| `uvicorn server.main:app` | ready after 1.75, 1.70 and 1.54 s | |
| One estimate in the browser (Sarjapur Road, 1,600 sqft, 3 bedrooms, 3 bathrooms) | ₹ 97.4 lakh, typical range 86–112 lakh | page open to suggestions 160 ms; click to price 141 ms |
| Environment for the notebook from `requirements.txt` | as pinned; `pip check` clean | 118.0 s |
| Notebook top to bottom with the CSV | all 81 code cells ran without an error; model and `locations.json` byte-identical to the shipped ones; `metadata.json` differs only in `created` | 7 min 0 s |

**Notebook re-run: what was compared and what differed.** The shipped notebook, the re-run in the clean folder and the Session 5 copy were compared cell by cell on their printed text.

- *Session 5 numbers* (model comparison, tuning, test-set tables, error by band): the re-run has 72 code cells whose source is the same as in the Session 5 copy, and their outputs are identical, 0 differences. Two other cells changed in Session 6 only in code (they call `normalize_location` from `pricing.py` instead of repeating its steps), and their outputs are identical too. Seven cells were added in Session 6 (the variants, the refit, the export, the checks).
- *Session 6 numbers* (the refit, the variants, the reference predictions): the re-run's outputs equal the shipped notebook's, cell for cell. The only difference is one blank line in cell 17, which comes from the notebook server sending that printed output in two pieces; the text is the same. The reference predictions from the re-run's pickle are 48.0, 97.4 and 73.0 lakh.
- *Artifacts:* `house_price_model.pkl` and `locations.json` are byte-identical after the re-run, so the model reproduces exactly on the same pinned versions. `metadata.json` differs only in `created`: the notebook writes the day it was run, so a re-run changes that date and nothing else. The shipped files keep 2026-11-06 because the re-runs were done in copies.
- *Against the Session 8 notebook* (the one shipped before this session): the outputs differ in the six rejected-input lines (the sentences were reworded on purpose) and in the printed source of `pricing.py` (the file changed), and in nothing else.
- *Limit of this check:* one machine type, one operating system and one Python version. The pins keep the libraries the same, but floating-point results can still differ in the last digits on another processor, which is why `scipy` is pinned as well.

### Not done, and not known

- **Screen readers.** The result box has `aria-live` and also takes focus, which may announce the result twice. No screen reader was available; test it with NVDA and VoiceOver and keep one mechanism.
- **Browsers and devices.** Only Chromium was used. Firefox, Safari, real phones and how each draws the location list (`<datalist>`) are not checked, and neither is a user other than the author.
- **The browser checklist and the screenshots come from scripts that are not part of the repository.** The checks in the Session 8 section and the results above can be repeated by hand from that list.
- **One message for every non-422 failure.** A 500 now has a readable body when the page is served by the API, but the page still shows its single "could not be reached" sentence for it, as specified in Session 8.
- **Other systems.** Windows, macOS, other Python versions and other scikit-learn versions were not tried; the server refuses to start with a scikit-learn version other than the pinned one.
- **Git.** Not used (see the README): the owner creates and pushes the repository. Suggested first commit and tag are in the hand-over message, not run here.

### Still open

- **Candidates not adopted in Session 6:** location threshold 5 and `area_type`, both under the 1 lakh rule. The dearest homes remain under-predicted, and places outside the 240 named ones carry about twice the error.
- **The deployed model has no held-out score of its own**, and the cleaning rules and the location grouping were computed on all rows before the split (see Known limitations).
