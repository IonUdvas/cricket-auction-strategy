"""
Numbers for the team names and the kinds of row.

Saved tables (prep.pkl) hold an EncoderManager, so its place and name must not change.
"""

import pandas as pd


class LabelEncoder:
    """Label -> number, in alphabetical order."""

    def fit(self, values):
        self.label_to_idx = {label: i for i, label in enumerate(sorted(pd.Series(values).dropna().unique()))}
        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}
        return self

    def transform(self, values):
        return pd.Series(values).map(self.label_to_idx).astype(int)

    @property
    def classes_(self):
        return list(self.label_to_idx)


class EncoderManager:
    """One LabelEncoder per column."""

    def __init__(self):
        self.encoders = {}

    def fit(self, df, columns):
        for column in columns:
            self.encoders[column] = LabelEncoder().fit(df[column])
        return self

    def transform(self, df):
        df = df.copy()
        for column, encoder in self.encoders.items():
            df[column] = encoder.transform(df[column])
        return df

    def get_encoder(self, column):
        return self.encoders[column]


def build_encoders(rows):
    return EncoderManager().fit(rows, ["team", "observation_type"])
