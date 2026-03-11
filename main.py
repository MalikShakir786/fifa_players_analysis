from src.preprocess import load_data, clean_data, split_features
from src.train_model import train_model
from src.evaluate_model import evaluate

def main():

    data = load_data("data/fifa_players.csv")

    data = clean_data(data)

    X, y = split_features(data)

    model, X_test, y_test = train_model(X, y)

    evaluate(model, X_test, y_test)

# Main Function
if __name__ == "__main__":
    main()