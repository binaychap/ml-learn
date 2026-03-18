import pandas as pd
import joblib

# Load the trained model
model = joblib.load('melbourne_housing_model.pkl')

# Example: Create a DataFrame with new house features
# (Must match the training data columns after preprocessing)
new_house = pd.DataFrame({
    'Rooms': [3],
    'Distance': [10.0],
    'Bedroom2': [3],
    'Bathroom': [2],
    'Car': [1],
    'Landsize': [500],
    'BuildingArea': [150],
    'YearBuilt': [2000],
    # Add one-hot encoded columns for Suburb, CouncilArea, Type
    # (You'll need to include all the dummy columns that were created)
    # For example:
    'Suburb_Abbotsford': [0],
    'Suburb_Airport West': [0],
    # ... include all Suburb dummies (set to 0 except the matching one)
    'CouncilArea_Banyule City Council': [0],
    # ... include all CouncilArea dummies
    'Type_h': [1],  # house
    'Type_t': [0],  # townhouse
    'Type_u': [0],  # unit
})

# Make prediction
predicted_price = model.predict(new_house)
print(f"Predicted price: ${predicted_price[0]:,.2f}")