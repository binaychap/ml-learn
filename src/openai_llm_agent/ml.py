import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import ensemble
from sklearn.metrics import mean_absolute_error


def main() -> None:
    """Run the Melbourne housing ML analysis."""

    df = pd.read_csv('~/Downloads/archive/Melbourne_housing_FULL.csv')
    df.dropna(axis=0, how='any', subset=None, inplace=True)
    df = pd.get_dummies(df, columns=['Suburb', 'CouncilArea', 'Type'])
    del df['Address']
    del df['Method']
    del df['SellerG']
    del df['Date']
    del df['Postcode']
    del df['Lattitude']
    del df['Longtitude']
    del df['Regionname']
    del df['Propertycount']
    x = df.drop('Price', axis=1)
    y = df['Price']

    print("First 10 rows of processed data:")
    print(df.head(10))


if __name__ == "__main__":
    main()
