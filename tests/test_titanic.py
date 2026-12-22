"""Run with: python -m pytest (fake data, no Kaggle download needed)"""
import pandas as pd
import pytest

from src import train as train_module
from src.features import get_title, make_features
from src.models import FamilyRule, get_models
from tests.make_fake_passengers import make_fake_passengers


def test_titles():
    names = pd.Series(["Smith, Mr. Sam", "Roy, Mlle. Eva", "Lee, Master. Tim",
                       "Bell, the Countess. of (Ann)"])
    assert get_title(names).tolist() == ["Mr", "Miss", "Master", "Rare"]


def test_family_ticket_and_cabin_features():
    df = make_fake_passengers(10).head(2)
    df["SibSp"], df["Parch"] = [1, 0], [2, 0]
    df["Ticket"], df["Cabin"] = ["A", "B"], ["C85", None]
    out = make_features(df, pd.Series(["A", "B", "A"]))     # second "A" is in the other file

    assert out["FamilySize"].tolist() == [4, 1]
    assert out["TicketGroupSize"].tolist() == [2, 1]
    assert out["HasCabin"].tolist() == [1, 0]
    assert "Survived" not in out


def test_family_rule():
    family = ["Lost", "Lost", "Saved", "Saved", "New", "Lost"]
    X = pd.DataFrame({"Sex": ["female", "female", "female", "male", "female", "male"],
                      "Title": ["Mrs", "Miss", "Mrs", "Master", "Miss", "Mr"],
                      "FamilyGroup": family})
    model = FamilyRule().fit(X.iloc[[0, 2]], [0, 1])
    # daughter follows her mother, boy follows his mother, a new woman survives, a man does not
    assert model.predict(X.iloc[[1, 3, 4, 5]]).tolist() == [0, 1, 1, 0]


@pytest.mark.parametrize("model", [None, *get_models()])
def test_submission_has_the_format_kaggle_expects(tmp_path, monkeypatch, model):
    make_fake_passengers(120).to_csv(tmp_path / "train.csv", index=False)
    test = make_fake_passengers(30, first_id=892, seed=1).drop(columns="Survived")
    test.to_csv(tmp_path / "test.csv", index=False)
    monkeypatch.setattr(train_module, "RAW_DIR", tmp_path)
    monkeypatch.setattr(train_module, "SUBMISSION_FILE", tmp_path / "submission.csv")
    # the full comparison is slow and the same for every model, so run it once
    if model:
        monkeypatch.setattr(train_module, "compare_models",
                            lambda X, y: pd.DataFrame({"accuracy": [1.0]}, index=["baseline"]))

    train_module.main(["--model", model] if model else [])

    out = pd.read_csv(tmp_path / "submission.csv")
    assert list(out.columns) == ["PassengerId", "Survived"]
    assert out["PassengerId"].tolist() == list(range(892, 922))
    assert out["Survived"].isin([0, 1]).all()
    if model == "baseline":
        assert (out["Survived"] == (test["Sex"] == "female")).all()
