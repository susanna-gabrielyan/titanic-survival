"""Compare the models, then write submission.csv: python -m src.train

By default the model with the best cross-validation accuracy is used.
Pick one yourself with, for example: python -m src.train --model baseline
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from src.features import make_features
from src.models import RANDOM_SEED, get_models

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SUBMISSION_FILE = ROOT / "submission.csv"


def compare_models(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """5-fold cross-validation, repeated 5 times; every model gets the same folds."""
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_SEED)
    rows = []
    for name, model in get_models().items():
        scores = cross_val_score(model, X, y, cv=folds, scoring="accuracy", n_jobs=-1)
        rows.append({"model": name, "accuracy": scores.mean(), "spread": scores.std()})
    return pd.DataFrame(rows).set_index("model").sort_values("accuracy", ascending=False)


def make_submission(model, X, y, X_test, passenger_ids) -> pd.DataFrame:
    """Train on all labelled passengers and predict the test passengers."""
    model.fit(X, y)
    return pd.DataFrame({"PassengerId": passenger_ids, "Survived": model.predict(X_test)})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(get_models()), help="model to submit")
    args = parser.parse_args(argv)

    for name in ["train.csv", "test.csv"]:
        if not (RAW_DIR / name).exists():
            sys.exit(f"Missing {RAW_DIR / name}. Download it from "
                     "https://www.kaggle.com/competitions/titanic/data")
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")

    all_tickets = pd.concat([train["Ticket"], test["Ticket"]])
    X, y = make_features(train, all_tickets), train["Survived"]
    X_test = make_features(test, all_tickets)

    results = compare_models(X, y)
    print("Cross-validation accuracy (spread = how much it varies between folds):")
    print(results.round(3).to_string())

    chosen = args.model or results.index[0]
    submission = make_submission(get_models()[chosen], X, y, X_test, test["PassengerId"])
    submission.to_csv(SUBMISSION_FILE, index=False)
    print(f"\nSaved {len(submission)} predictions from {chosen} to {SUBMISSION_FILE}")


if __name__ == "__main__":
    main()
