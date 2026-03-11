import pandas as pd
from src.preprocess import clean_data

# Test Clean Data Comment
def test_clean_data():

    sample = pd.DataFrame({
        "age":[25,30],
        "overall":[80,82],
        "potential":[85,84],
        "pace":[90,88],
        "shooting":[75,80],
        "passing":[70,78],
        "value_eur":[50000000,60000000]
    })

    cleaned = clean_data(sample)

    assert cleaned.isnull().sum().sum() == 0