"""Turn the raw Kaggle columns into features a model can use."""
import pandas as pd

NUMERIC = ["Age", "Fare", "FamilySize", "TicketGroupSize"]
CATEGORICAL = ["Pclass", "Sex", "Embarked", "Title", "HasCabin"]
FAMILY = "FamilyGroup"      # only used by the family rule, not by the other models

# Spellings that mean the same thing; any other unusual title becomes "Rare"
SAME_TITLE = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
COMMON_TITLES = ["Mr", "Mrs", "Miss", "Master"]


def get_title(names: pd.Series) -> pd.Series:
    """'Smith, Mrs. Anna' -> 'Mrs'"""
    title = names.str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    title = title.replace(SAME_TITLE)
    return title.where(title.isin(COMMON_TITLES), "Rare")


def make_features(df: pd.DataFrame, all_tickets: pd.Series) -> pd.DataFrame:
    """Build the feature table.

    all_tickets holds the tickets from train AND test, because people travelling
    together can be split between the two files. It contains no survival answers.
    """
    out = df[["Pclass", "Sex", "Age", "Fare"]].copy()
    out["Embarked"] = df["Embarked"].fillna("Unknown")
    out["Title"] = get_title(df["Name"])
    out["FamilySize"] = df["SibSp"] + df["Parch"] + 1      # +1 = the passenger
    out["TicketGroupSize"] = df["Ticket"].map(all_tickets.value_counts())
    out["HasCabin"] = df["Cabin"].notna().astype(int)
    # Same surname and nearly the same ticket number. The last digit is dropped
    # because families often held tickets with consecutive numbers.
    out[FAMILY] = df["Name"].str.split(",").str[0] + " | " + df["Ticket"].str[:-1]
    return out[NUMERIC + CATEGORICAL + [FAMILY]]
