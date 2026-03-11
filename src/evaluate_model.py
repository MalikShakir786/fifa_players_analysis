from sklearn.metrics import mean_squared_error, r2_score

# Evaluation of Data
def evaluate(model, X_test, y_test):

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("MSE:", mse)
    print("R2 Score:", r2)

    return mse, r2