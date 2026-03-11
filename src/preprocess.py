import pandas as pd

def load_data(path):
    data = pd.read_csv(path)
    return data


# Cleaning Data
def clean_data(df):
    df = df.dropna()

    columns = [
        'age',
        'overall',
        'potential',
        'pace',
        'shooting',
        'passing',
        'value_eur'
    ]

    df = df[columns]
    return df


def split_features(df):
    X = df.drop('value_eur', axis=1)
    y = df['value_eur']
    return X, y