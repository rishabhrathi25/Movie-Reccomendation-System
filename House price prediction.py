import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

# Load the dataset
data = pd.read_csv('C:/Users/risha/House Price Prediction/train.csv')

# Display basic information about the dataset
print("DataFrame Head:")
print(data.head())

print("\nDataFrame Shape:")
print(data.shape)

print("\nDataFrame Info:")
print(data.info())

# Display value counts for each column
for column in data.columns:
    print(f"\nValue Counts for {column}:")
    print(data[column].value_counts())
    print("*" * 20)

# Check for missing values
print("\nMissing Values in Each Column:")
print(data.isna().sum())

# Drop unnecessary columns
data.drop(columns=['lot_size', 'lot_size_units'], inplace=True)

# Display basic statistics of the dataset
print("\nDataFrame Description:")
print(data.describe())

# Display updated DataFrame info
print("\nUpdated DataFrame Info:")
print(data.info())

# Display value counts for the 'beds' column
print("\nValue Counts for 'beds':")
print(data['beds'].value_counts())

# Display the first few rows of the updated DataFrame
print("\nUpdated DataFrame Head:")
print(data.head())

# Calculate price per square foot
data['price_per_sqft'] = data['price'] * 100000 / data['size']
print("\nPrice per Square Foot:")
print(data['price_per_sqft'])

# Display updated DataFrame description
print("\nUpdated DataFrame Description:")
print(data.describe())

print("\nUpdated DataFrame Shape:")
print(data.shape)

# Drop the 'size_units' and 'price_per_sqft' columns
data.drop(columns=['size_units', 'price_per_sqft'], inplace=True)

# Display final DataFrame
print("\nFinal DataFrame:")
print(data.head())

# Saving modified dataset
data.to_csv("final_dataset.csv", index=False)

# Define features and target
X = data.drop(columns=['price'])
y = data['price']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
print("\nTraining Set Shape:")
print(X_train.shape)
print(y_train.shape)

# Create a column transformer with OneHotEncoder for 'beds' and passthrough for the rest
column_trans = make_column_transformer(
    (OneHotEncoder(sparse=False), ['beds']),
    remainder='passthrough'
)

# Create a pipeline with column transformer, scaler, and linear regression model
pipe = make_pipeline(column_trans, StandardScaler(), LinearRegression())

# Train the model
pipe.fit(X_train, y_train)

# Make predictions
y_pred_lr = pipe.predict(X_test)

# Evaluate the model
r2 = r2_score(y_test, y_pred_lr)
print(r2)

from sklearn.linear_model import Lasso, Ridge
lasso = Lasso()
scaler = StandardScaler()
pipe = make_pipeline(column_trans,scaler,lasso)
pipe.fit(X_train,y_train)

y_pred_lasso = pipe.predict(X_test)
r2_lasso=r2_score(y_test,y_pred_lasso)
print(r2_lasso)

ridge = Ridge()
pipe = make_pipeline(column_trans,scaler,ridge)
pipe.fit(X_train,y_train)

y_pred_ridge = pipe.predict(X_test)
r2_ridge=r2_score(y_test,y_pred_ridge)
print(r2_ridge)

print("No RegulariZation: ", r2_score(y_test, y_pred_lr))
print("Lasso: ", r2_score(y_test,y_pred_lasso))
print("Ridge: ", r2_score(y_test,y_pred_ridge))

import pickle
pickle.dump(pipe, open('Ridgemodel.pkl','wb'))