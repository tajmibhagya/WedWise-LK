# WedWise LK

An ML-powered wedding planning and budget prediction platform that helps Sri Lankan couples estimate, compare and manage wedding expenses.

A Sri Lankan wedding budget prediction and planning system (CM3720 Machine Learning, individual assignment).

It is a five-page website (Home, Plan Your Wedding, Estimated Budget, Dashboard, About Us). It estimates a hotel reception price per guest with a model selected by leave-one-venue-out validation, calculates the other wedding costs from published prices and your own quotes, and compares a hotel wedding with a home wedding.

The arrangement (home or hotel) and the package level (Budget, Normal, Premium, Luxury) are separate choices. For a hotel wedding the level sets the menu size sent to the model, taken from the spread of menus in the data. It does not set any other price.

## Links

| Item                 | Link                                                                      |
| -------------------- | ------------------------------------------------------------------------- |
| Deployed application | _add after deployment_                                                    |
| Dataset              | [`data/`](data/) in this repository, with its [data card](data/README.md) |
| GitHub repository    | _add after creating the repository_                                       |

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

`data/reference/` holds a 25-district venue list, a package list, a district coverage report, a photography price table and 1,000 synthetic scenarios. The app uses the first four. The scenarios are not used anywhere, and none of these files trains the model. On recent prices the "typical recent price" (venue-balanced median) has a smaller leave-one-venue-out error than CatBoost, and the app shows both.

## Rebuild the data and the model

```bash
python data/scripts/build_raw.py
python data/scripts/clean.py
python src/train.py                  # unseen-hotel model and nested OOF evaluation
python src/train_known.py            # known-hotel nested selection
python src/evaluate_unseen.py        # LOHO primary, GroupKFold secondary
python src/train_dressing.py         # grouped synthetic-table diagnostics
pip install -r requirements-dev.txt
# then run all cells of notebooks/model_comparison.ipynb
python docs/build_accuracy_report.py  # writes docs/model_accuracy_and_methods.txt
pytest -q
```

## Results

The full comparison on every dataset is in `notebooks/model_comparison.ipynb`; its tables are saved in `reports/comparison/`. The deployed models are the best among those **not taught in the module lectures**. The list of lecture models (`TAUGHT_IN_LECTURES` in `src/evaluation.py`) is an assumption to check against the lecture notes.

For a **hotel already represented in the data** the app uses **Extra Trees** with the hotel name: nested outer MAPE 17.0%, MAE LKR 1,569, R² 0.68, 72.5% of prices within 20%. Gradient Boosting, a baseline, was slightly lower (MAE 1,499), a difference too small to mean much on 40 prices.

For a **hotel the model has never seen** the app uses **CatBoost**. It does **not** beat the median baseline, and the app says so. Leave-one-hotel-out, 40 prices from 8 hotels (LKR per guest):

| Model | Mean hotel MAE |
| --- | ---: |
| Median (baseline) | 3,241 |
| CatBoost (deployed) | 4,006 |
| Voting ensemble | 4,033 |
| Random Forest (baseline) | 4,169 |
| LightGBM | 4,198 |
| Gradient Boosting (baseline) | 4,256 |
| Extra Trees | 4,362 |
| Linear Regression (baseline) | 4,408 |
| Decision Tree (baseline) | 4,669 |

Regression is reported with MAE, RMSE, R², MAPE, and within-10%/20% rates. No classification-style accuracy percentage is used. Bridal tables are synthetic lookup data, photography is a lookup grid with undocumented provenance, and gold uses a trend extrapolation. None of these is evidence of real vendor-price accuracy.

## Project layout

| Path                   | Contents                                                                                                                                                                |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/`                | Raw data, cleaned data, preparation scripts, data card, collection templates                                                                                            |
| `src/features.py`      | Feature preparation                                                                                                                                                     |
| `src/modeling.py`      | Models and search grids                                                                                                                                                 |
| `src/train.py`         | Tuning, evaluation, model saving                                                                                                                                        |
| `src/predict.py`       | Prediction, error range, SHAP explanation                                                                                                                               |
| `src/gold.py`          | Gold price history, wedding-date forecast and back-test                                                                                                                 |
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
