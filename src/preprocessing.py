import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (CATEGORICAL, NUMERIC, FEATURES_CSV, RANDOM_STATE, TEST_SIZE)


def load_features():
    df = pd.read_csv(FEATURES_CSV)
    # ChargerCompany / ChargerType are codes, so treat them as categories
    for col in ["ChargerCompany", "ChargerType"]:
        df[col] = df[col].astype(str)
    return df


def make_preprocessor(scale=False):
    """One-hot encode categorical columns; optionally scale numeric ones."""
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", num, NUMERIC),
    ])


def split_data(df, stratify=None):
    X = df[CATEGORICAL + NUMERIC]
    return train_test_split(
        X, df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify)
