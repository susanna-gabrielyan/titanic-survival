# Titanic Survival

Predicts which Titanic passengers survived, for the Kaggle competition [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic). A small practice project: a simple baseline, a family rule, three models and a fair comparison.

**Stack:** Python, pandas, scikit-learn

## Results

| Model | Cross-validation accuracy | Spread between folds | Kaggle score |
|-------|---------------------------|----------------------|--------------|
| Baseline (all women survive, all men do not) | 78.7% | 2.6 | – |
| Logistic regression | 82.7% | 2.2 | – |
| Random forest | 83.0% | 1.8 | – |
| Gradient boosting (first submission) | 83.4% | 2.2 | 0.76315 |
| **Family rule** (second submission) | **84.2%** | 2.5 | **0.79904** |

- **The first submission scored about 7 points lower on Kaggle than in cross-validation** (76.3% vs 83.4%, or about 319 of 418 test passengers correct). The cross-validation estimate was too optimistic for this test set.
- **The family rule did better on Kaggle too:** 0.79904, or about 334 of 418 correct, 15 more than the first submission.
- **Families mostly lived or died together.** The family rule starts from the baseline and corrects it for women and boys whose known family members all died or all survived. That adds about 5 points to the baseline, and it was better in all 25 folds.
- **The simple rule does as well as the complex models.** Its 0.8-point cross-validation lead over gradient boosting is within the noise, so it was chosen for being simpler, not for being clearly more accurate.
- **Gradient boosting's hardest passengers** were third-class women (68% correct) and first-class men (70% correct).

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
