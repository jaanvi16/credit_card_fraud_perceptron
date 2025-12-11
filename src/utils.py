import pandas as pd
import numpy as np

def load_data(path):
    df = pd.read_csv(path)

    df["Amount"] = df["Amount"] / df["Amount"].max()  # normalize

    X = df[["Amount", "LateNight", "Foreign"]].values
    y = df["Fraud"].values

    return X, y
