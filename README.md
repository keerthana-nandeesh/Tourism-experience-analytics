# Tourism Experience Analytics

Classification, regression and recommendation on tourism data, delivered as a Streamlit app.

**What it does**
- Predicts the **rating** (1-5) a visitor will give an attraction (regression)
- Predicts the **visit mode** (Couples, Family, Friends, Solo, Business) (classification)
- **Recommends attractions** (hybrid recommender: popularity + item-based collaborative filtering + content + segment popularity)
- Shows an **interactive dashboard** of the tourism patterns

## Project structure
```
Tourism/
  data/                 raw Excel files (City, Continent, Country, Item, Mode, Region, Transaction, Type, User, Updated_Item)
  01_data_cleaning.py   merge + clean  ->  output/master_clean.csv, output/attraction_catalogue.csv
  notebooks/
    02_eda.ipynb              exploratory analysis and charts
    03_models.ipynb           rating regression + visit-mode classification  ->  models/*.joblib
    04_recommender.ipynb      recommender evaluation  ->  models/recommender.joblib
  app/
    app.py              Streamlit app
    recsys.py           recommender logic (used by the notebook and the app)
  models/               saved models (created by the notebooks)
  output/               cleaned data, result tables, figures
```

## How to run
1. Install: `python -m pip install -r requirements.txt`
2. Put the Excel files in `data/`, then run `python 01_data_cleaning.py`
3. Run the notebooks in order: `02_eda`, `03_models`, `04_recommender` (they create the files in `models/`)
4. Start the app from the project folder: `python -m streamlit run app/app.py`

## Key results (2013-2022 visits to 30 attractions in Indonesia)
| Task | Best model | Result | Baseline |
|---|---|---|---|
| Rating prediction | Gradient Boosting | RMSE 0.90 (0.91 cross-validated), R-squared 0.12 | RMSE 0.95 (overall average) |
| Visit-mode prediction | Random Forest (class-weighted) | Macro F1 0.28 (0.275 cross-validated) | Macro F1 0.12 (always "Couples") |
| Recommendation | Hybrid | Hit@5 0.80, 77% catalogue coverage | Popularity: Hit@5 0.78, 47% coverage |

Evaluation is split by user, so the same visitor never appears in both train and test.

## Data notes
- Only 30 attractions have ratings (Bali, Malang, Yogyakarta). `Updated_Item.xlsx` adds 1,668 unrated placeholder attractions, used only for "new places to explore".
- `City.xlsx` points the 30 rated attractions to unrelated cities, so their location was taken from the attraction addresses.
- User city is unreliable (6,048 users); country, region and continent are used instead.
- Business trips are only 1.2% of visits, so the classifier uses class weights and is judged by macro F1.

## Limitations
- Ratings depend mostly on the attraction; visitor details add little. Trip type is only partly predictable from origin, timing and attraction.
- The offline recommender test (hide one liked attraction) does not prove real-world acceptance.
