# Bengaluru home price estimator: summary for the business manager

**In one line:** it gives a rough price for a Bengaluru home from four facts (location, area, bedrooms, bathrooms), with a typical range, and it is wrong in known ways that are listed below. It is a learning project, not a valuation tool.

## What was built

- A model trained on a public Kaggle dataset of Bengaluru listings: 13,320 raw rows, 11,430 left after dropping rows with missing values or unusable area units (88 rows) and removing repeats and impossible or extreme rows (1,802 more; 1,890 rows, 14.2%, in all).
- A small server that answers price questions, and a web page on top of it: type a location, area, bedrooms and bathrooms and get a price in lakh or crore, a typical range, and a plain statement of how accurate such estimates were in testing.
- 240 named locations. Any other place name gets a general Bengaluru estimate, and the page says so.

## How accurate it is

Tested on 2,286 homes the model had not seen:

| | Typical error | Average miss |
|:--|--:|--:|
| All homes | 14.9% of the price | 25.92 lakh |
| Named locations | 12.7% | 19.31 lakh |
| Other locations | 26.9% | 49.53 lakh |

"Typical" means the median: half of the estimates were closer than this, and half were further. The range shown on the page is built from it, so the real price falls outside that range about half of the time. For comparison, always guessing the middle price is off by 38.2% (typical), and a simple price-per-square-foot rule by 22.9%.

The deployed model was refitted on all 11,430 rows, so it has no test score of its own; the figures above come from the version fitted on 80% of the rows.

## Where it fails

- **Locations outside the 240 named ones:** the error is about twice as large (26.9% against 12.7%), and the estimate says little about the place itself.
- **Expensive homes:** for homes of 300 lakh and above (123 of the test homes) the model was too low by 63.35 lakh on average. Part of that gap comes from how it is measured (grouping homes by their real price makes any model look low at the top), but the advice not to rely on it for expensive homes holds either way. The page adds a caution from 200 lakh. One reason: 216 of the 779 listings priced 300 lakh or more (27.7%) were removed by the cleaning rules (some were errors, some real homes), so the model saw fewer expensive homes than exist.
- **Unusual homes:** more than 6 bedrooms or bathrooms are rare in the data (the page warns), and the model refuses homes with under 300 sqft per bedroom.

## Data caveats

- The dataset has no listing dates, so prices may be out of date, and we have not established whether they are asking or sale prices.
- It is one public snapshot, split once into training and test homes, so the accuracy figures carry some luck. The same data was used to decide which locations count as named and which rows to remove.
- The `area_type` column (for example super built-up or carpet area) was not used, although it may matter.

## What a next version needs

1. Listing or sale dates, and the kind of price, so estimates can be tied to a time.
2. More listings for expensive homes and for rare locations, and a check that removed rows were really errors.
3. A decision on `area_type`: adding it improved the average miss by 0.43 lakh, less than the 1 lakh bar set in advance.
4. A fresh test on recent data that the model and the cleaning rules have never seen, for the deployed model itself.

## What it must not be used for

- Valuation for a loan, mortgage, insurance, tax or legal purpose, or as the only basis for setting or accepting a price.
- Homes of 300 lakh and above, where it is known to be too low, or places outside the 240 named locations, where it is least reliable.
- Anywhere other than Bengaluru, or for plots and land.
- Showing the range as a guarantee. It is a typical range, not a promise.

*Every figure here comes from `README.md` and `model/artifacts/metadata.json`; the full history and checks are in `docs/project-log.md`.*
