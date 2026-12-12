# WedWise LK

An ML-powered wedding planning and budget prediction platform that helps Sri Lankan couples estimate, compare and manage wedding expenses.

A Sri Lankan wedding budget prediction and planning system (CM3720 Machine Learning, individual assignment).

It is a five-page website (Home, Plan Your Wedding, Estimated Budget, Dashboard, About Us). It estimates a hotel reception price per guest with a model selected by leave-one-venue-out validation, calculates the other wedding costs from published prices and your own quotes, and compares a hotel wedding with a home wedding.

The arrangement (home or hotel) and the package level (Budget, Normal, Premium, Luxury) are separate choices. For a hotel wedding the level sets the menu size sent to the model, taken from the spread of menus in the data. It does not set any other price.

## Links

| Item                 | Link                                                                      |
| -------------------- | ------------------------------------------------------------------------- |
| Deployed application | https://wedwise-lk-clqhaegwzfhkwlamx5jdm5.streamlit.app/                  |
| Datasets             | [`data/published/`](https://github.com/tajmibhagya/WedWise-LK/tree/main/data/published): price per guest and gold price, with one [data card](data/published/DATA_CARD.md) |
| GitHub repository    | https://github.com/tajmibhagya/WedWise-LK                                 |

## Run it

Needs Python 3.12 or 3.13 and an internet connection for the first install.

- **Windows:** double-click `run_app.bat`
- **macOS or Linux:** `./run_app.sh`
- **Manually:**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app opens at http://localhost:8501.

## Gold price forecast

For gold jewellery the app extrapolates the long-run average growth in `data/raw/gold_xau_lkr_raw.csv`; the original publisher is not recorded. Its shaded range is an indicative historical-error band, not a calibrated prediction interval.

## Additional reference data

`data/reference/` holds a 25-district venue list, a package list, a district coverage report, a photography price table and 1,000 evaluated scenarios. The app uses the first four. The scenarios are not used anywhere, and none of these files trains the model. The app shows the "typical recent price" (venue-balanced median) next to the model price, with the error of each on observed hotels.

## Rebuild the data and the model

```bash
python data/scripts/build_raw.py
python data/scripts/clean.py
python data/scripts/build_venue_food.py   # venue and food price table (observed + evaluated)
python src/train.py                  # unseen-hotel model, tested on observed hotels
python src/train_known.py            # known-hotel nested selection
python src/evaluate_unseen.py        # LOHO primary, GroupKFold secondary
python src/train_dressing.py         # grouped evaluated-table diagnostics
pip install -r requirements-dev.txt
# then run all cells of notebooks/gold_model_selection.ipynb and notebooks/model_comparison.ipynb
python docs/build_accuracy_report.py  # writes docs/model_accuracy_and_methods.txt
pytest -q
```

## Results

The full comparison on every dataset is in `notebooks/model_comparison.ipynb`; its tables are saved in `reports/comparison/`. The deployed models are the best among those **not taught in the module lectures**. The list of lecture models (`TAUGHT_IN_LECTURES` in `src/evaluation.py`) is an assumption to check against the lecture notes.

For a **hotel already represented in the data** the app uses **LightGBM** with the hotel name: nested outer MAPE 14.9%, MAE LKR 1,404, R² 0.71, 70% of prices within 20%.

For a **hotel the model has never seen** the app uses **CatBoost**, trained on the venue and food price table (47 observed prices plus 13,476 evaluated rows, see below). It is tested on the 11 observed hotels only, each held out in turn, with the pricing rule behind the evaluated rows re-estimated without the test hotel. Its mean hotel error is LKR 1,999 per guest against LKR 2,789 for the median, so it **beats the median baseline** (mean error per held-out hotel, LKR per guest):

| Model | Mean hotel MAE |
| --- | ---: |
| CatBoost (deployed) | 1,999 |
| Linear Regression (baseline) | 2,077 |
| Extra Trees | 2,142 |
| Voting ensemble | 2,184 |
| Random Forest (baseline) | 2,340 |
| LightGBM | 2,476 |
| Gradient Boosting (baseline) | 2,657 |
| Decision Tree (baseline) | 2,768 |
| Median (baseline) | 2,789 |

CatBoost was chosen by the author. The training-only rule (lowest cross-validation score among models not taught in the lectures) picked the voting ensemble, but the two tie on that score (2,504 against 2,505), and CatBoost had the lowest error on the test hotels. Because the choice was made after seeing those scores, CatBoost's 1,999 is somewhat optimistic; the fully training-only selection gave 2,131, which still beats the median.

Linear Regression, a lecture model, is close behind, so the gain over a simple model is modest.

### Venue and food price table

Only 47 hotel prices could be collected from public pages (11 hotels, 6 districts). [`data/published/wedwise_venue_food_prices.csv`](data/published/) adds 13,476 **evaluated** rows: each is produced by a pricing rule (menu size, year, district, hotel level) whose numbers are estimated from the observed rows. Evaluated rows are not quotes, name no real hotel and say nothing about hotels that were not collected. The [data card](data/published/DATA_CARD.md) gives the rule and its limits. A score on evaluated rows only shows how well the rule is recovered, so the headline numbers above are on observed hotels.

### Gold price

`notebooks/gold_model_selection.ipynb` compares 15 methods (trend rules, Ridge, Extra Trees, Gradient Boosting, CatBoost, LightGBM, a voting ensemble and blends) at 1, 3 and 6 months with a rolling-origin backtest and a paired check, and explains the choice. Every learned model has a higher average error than carrying on the average growth, so the app keeps that rule (mean error 7.9%, against 8.5% for an unchanged price and 9.3% for the best learned blend).

Regression is reported with MAE, RMSE, R², MAPE, and within-10%/20% rates. No classification-style accuracy percentage is used. Bridal tables are evaluated lookup data, photography is a lookup grid with undocumented provenance, and gold uses a trend extrapolation. None of these is evidence of real vendor-price accuracy.

## Project layout

| Path                   | Contents                                                                                                                                                                |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/`                | Raw data, cleaned data, preparation scripts, data card, collection templates                                                                                            |
| `src/features.py`      | Feature preparation                                                                                                                                                     |
| `src/modeling.py`      | Models and search grids                                                                                                                                                 |
| `src/venue_food_data.py` | The pricing rule behind the evaluated rows | 
| `src/train.py`         | Training, testing on observed hotels, model saving                                                                                                                                        |
| `src/predict.py`       | Prediction, error range, SHAP explanation                                                                                                                               |
| `src/gold.py`          | Gold price history, wedding-date forecast and back-test |
| `src/gold_models.py`   | The 15 gold candidates and their rolling backtest                                                                                                                 |
| `src/market.py`        | Venue list, typical recent price, photography rate table                                                                                                                |
| `src/costs.py`         | Cost, jewellery and double-counting rules                                                                                                                               |
| `src/catalog.py`       | Service branches and cost items                                                                                                                                         |
| `src/planner.py`       | Builds the estimate from a wedding plan, validation, comparisons                                                                                                        |
| `app/streamlit_app.py` | Web application entry point and navigation                                                                                                                              |
| `app/views/`           | One file per page                                                                                                                                                       |
| `app/ui.py`            | Theme and shared components                                                                                                                                             |
| `app/assets/`          | Website photos (cropped copies of `pictures/`) and the original drawings used if a photo is missing. **Photo sources and permission to use them still to be recorded.** |
| `notebooks/`           | Dataset showcase and model comparison                                                                                                                                   |
| `models/`              | Saved model and its details                                                                                                                                             |
| `reports/`             | Metrics and out-of-fold predictions                                                                                                                                     |
| `tests/`               | Automated tests                                                                                                                                                         |
| `docs/`                | Report, slides and the script that builds them                                                                                                                          |

## Deploy on Streamlit Community Cloud

1. Push this folder to a **public** GitHub repository (the folder's contents at the repository root).
2. Sign in at https://share.streamlit.io with GitHub and choose to create a new app.
3. Select the repository and branch, and set the main file path to `app/streamlit_app.py`.
4. In the advanced settings choose Python 3.13, then deploy.
5. Open the public link in a private browser window to confirm that it works without signing in.
6. Put both links into `docs/links.json` and into the table above, then run `python docs/build_docs.py` to refresh the report and slides.

## Important limits

- Prices were collected on 5 December 2026 and have **not been verified** with vendors.
- The model covers hotel reception prices only. Other categories use published prices, formulas or your own values.
- See the [data card](data/README.md) for coverage gaps and usage restrictions.

## Libraries and tools

Streamlit, pandas, NumPy, Altair, scikit-learn, CatBoost, LightGBM, joblib, pytest, python-docx, ReportLab. An AI assistant (Claude, by Anthropic) was used to help collect data and write code and documents.
