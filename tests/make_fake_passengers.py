"""Made-up passengers with the same columns as the Kaggle files."""
import numpy as np
import pandas as pd


def make_fake_passengers(n: int, first_id: int = 1, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sex = rng.choice(["male", "female"], n)
    df = pd.DataFrame({
        "PassengerId": range(first_id, first_id + n),
        "Survived": np.where(rng.random(n) < 0.8, sex == "female", sex == "male").astype(int),
        "Pclass": rng.integers(1, 4, n),
        "Name": [f"Test{i}, {'Mr' if s == 'male' else 'Mrs'}. Sam" for i, s in enumerate(sex)],
        "Sex": sex,
        "Age": rng.uniform(1, 80, n),
        "SibSp": rng.integers(0, 3, n),
        "Parch": rng.integers(0, 3, n),
        "Ticket": [f"T{i}" for i in rng.integers(0, n, n)],
        "Fare": rng.uniform(5, 100, n),
        "Cabin": rng.choice(["C85", None], n),
        "Embarked": rng.choice(["S", "C", "Q"], n),
    })
    # the real files have gaps in these columns too
    df.loc[::5, "Age"] = np.nan
    df.loc[3, "Fare"] = np.nan
    df.loc[4, "Embarked"] = None
    return df
