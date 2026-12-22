# Titanic Survival

Predicts which Titanic passengers survived, for the Kaggle competition [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic). A small practice project: one simple baseline, three models and a fair comparison.

**Stack:** Python, pandas, scikit-learn

## Results

Not run on the Kaggle data yet.

| Model | Cross-validation accuracy | Kaggle score |
|-------|---------------------------|--------------|
| Baseline (all women survive, all men do not) | – | – |
| Logistic regression | – | – |
| Random forest | – | – |
| Gradient boosting | – | – |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Download train.csv and test.csv from the competition's Data tab into data/raw/
python -m src.train           # compares the models and writes submission.csv
python -m pytest              # optional: tests on made-up data
```

Then upload `submission.csv` on the competition page with **Submit Predictions**. To submit a specific model, add for example `--model baseline`.

## How it works

- **Features** (`src/features.py`): class, sex, age, fare, port, title from the name, family size, number of people on the same ticket, and whether a cabin is recorded.
- **Models** (`src/models.py`): missing values are filled inside each pipeline, so validation data never influences training.
- **Comparison** (`src/train.py`): 5-fold cross-validation repeated 5 times, with the same folds for every model. If two models differ by much less than the spread, the difference may just be noise.

The Kaggle data files are not included in this repository.
