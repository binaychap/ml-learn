from openai_llm_agent.ml import predict_price
import pandas as pd
import joblib


def main() -> None:
    """Run a sample house price prediction."""

    # Load model to get required features
    model = joblib.load('melbourne_housing_model.pkl')
    # 1. Get the exact feature names from the trained model
    features = model.feature_names_in_

    # 2. Create DataFrame with ALL required columns (initialized to 0)
    sample = pd.DataFrame(0, index=[0], columns=features)

   # 3. Set the specific values you want to predict
    sample['Rooms'] = 5
    sample['Distance'] = 5.0
        # ... other numeric features

    # 4. Set one-hot encoded categoricals (only one '1' per category)
    sample['Suburb_Abbotsford'] = 1  # This suburb
    sample['Type_h'] = 1             # House type

    # Call the function
    predicted_price = predict_price(sample)
    print(f"Predicted price: ${predicted_price:,.2f}")

if __name__ == "__main__":
    main()
