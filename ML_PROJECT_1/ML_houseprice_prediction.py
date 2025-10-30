import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv('D:\DataScience\Dataset\housing.csv')

# Handle missing values
df['total_bedrooms'].fillna(df['total_bedrooms'].median(), inplace=True)

# Create binary target
median_value = df['median_house_value'].median()
df['is_high_value'] = (df['median_house_value'] > median_value).astype(int)

# Feature engineering for better accuracy
df['rooms_per_household'] = df['total_rooms'] / df['households']
df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']

# Prepare features
x = df[['median_income','households','population','total_bedrooms','total_rooms',
        'rooms_per_household','bedrooms_per_room','housing_median_age']]
y = df['is_high_value']

# Split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Train optimized logistic regression
logistic_regression = LogisticRegression(
    random_state=42,
    C=0.1,  # Regularization
    class_weight='balanced'
)
logistic_regression.fit(x_train_scaled, y_train)

# Predictions
y_pred_train = logistic_regression.predict(x_train_scaled)
y_pred_test = logistic_regression.predict(x_test_scaled)

# Calculate accuracy
train_accuracy = accuracy_score(y_train, y_pred_train)
test_accuracy = accuracy_score(y_test, y_pred_test)

# Print only accuracy results
print("=" * 50)
print("OPTIMIZED LOGISTIC REGRESSION ACCURACY")
print("=" * 50)
print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Testing Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print("=" * 50)