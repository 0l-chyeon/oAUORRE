"""The five benchmark data sets of Section 6 (sources: README.md)."""
from pathlib import Path

import pandas as pd

from oauorre import fit_model

DATA = Path(__file__).resolve().parent / "data"

# name: (csv file, response)
SOURCES = {
    "Longley": ("longley", "Employed"),
    "Hald": ("cement", "y"),
    "Manpower": ("Manpower", "Hours"),
    "Pollution": ("mcdonald", "MORT"),
    "BodyFat": ("BODYFAT2", "BodyFat"),
}
# sign of the largest loading of each eigenvector, fixed so that the seeded results do not depend on LAPACK
SIGNS = {
    "Longley": [-1, -1, 1, -1, 1, -1],
    "Hald": [-1, 1, -1, 1],
    "Manpower": [-1, -1, -1, 1, 1],
    "Pollution": [1, -1, 1, 1, -1, -1, 1, 1, 1, -1, -1, -1, 1, -1, 1],
    "BodyFat": [-1, 1, -1],
}


def load(name):
    """Regressors (DataFrame) and response (array)."""
    file, response = SOURCES[name]
    df = pd.read_csv(DATA / f"{file}.csv").rename(columns={f"x{i}": f"X{i}" for i in range(1, 5)})
    return df, df.pop(response).to_numpy(float)


def fit(name):
    return fit_model(*load(name), signs=SIGNS[name])
