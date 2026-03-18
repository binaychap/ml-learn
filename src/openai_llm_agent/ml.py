import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import ensemble
from sklearn.metrics import mean_absolute_error
import joblib


def main() -> None:
    """Run the Melbourne housing ML analysis."""
    # Read in data from CSV
    df = pd.read_csv('~/Downloads/archive/Melbourne_housing_FULL.csv')
   
    # Drop columns that are not needed for the analysis
    del df['Address']
    del df['Method']
    del df['SellerG']
    del df['Date']
    del df['Postcode']
    del df['Lattitude']
    del df['Longtitude']
    del df['Regionname']
    del df['Propertycount']
  

    # Remove rows with missing values. 
    df.dropna(axis=0, how='any', subset=None, inplace=True)

    # Convert non-numeric data using one-hot encoding
    df = pd.get_dummies(df, columns=['Suburb', 'CouncilArea', 'Type'])

    # Assign X and Y variables
    x = df.drop('Price', axis=1)
    y = df['Price']

    # Split data into test/train set(70/30 split) and suffle 
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, shuffle=True)

    # setup algorithm
    model = ensemble.GradientBoostingRegressor(n_estimators = 150, 
                                               learning_rate = 0.1,
                                                max_depth = 5,
                                                min_samples_split= 10,
                                                min_samples_leaf= 6, 
                                                max_features = 0.6,
                                                loss= 'huber')
    # run model on training data
    model.fit(x_train, y_train)

    # check model accuracy (up to two decimal places)
    mae_train = mean_absolute_error(y_train, model.predict(x_train))
    print("Training Set Mean Absolute Error: %.2f" % mae_train)

    mae_test = mean_absolute_error(y_test, model.predict(x_test))
    print("Test Set Mean Absolute Error: %.2f" % mae_test)

    # Save the trained model
    joblib.dump(model, 'melbourne_housing_model.pkl')
    print("Model saved as 'melbourne_housing_model.pkl'")


def predict_price(features: pd.DataFrame) -> float:
    """Predict house price using the trained model.

    Args:
        features: DataFrame with same columns as training data (except 'Price')

    Returns:
        Predicted price
    """
    # Load the model
    model = joblib.load('melbourne_housing_model.pkl')
    return model.predict(features)[0]


if __name__ == "__main__":
    main()
