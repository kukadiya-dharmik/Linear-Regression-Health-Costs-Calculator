import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------
# Load dataset
# ---------------------------------------------------
dataset_url = "https://cdn.freecodecamp.org/project-data/health-costs/insurance.csv"
df = pd.read_csv(dataset_url)

# ---------------------------------------------------
# Preprocess data
# ---------------------------------------------------
# One-hot encode categorical columns
df = pd.get_dummies(df, columns=['sex', 'smoker', 'region'])

# Separate features and labels
X = df.drop('expenses', axis=1)
y = df['expenses']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Normalize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------------------------------
# Build Linear Regression Model
# ---------------------------------------------------
model = Sequential([
    Dense(1, input_shape=(X_train.shape[1],))
])

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# ---------------------------------------------------
# Train Model
# ---------------------------------------------------
model.fit(
    X_train,
    y_train,
    epochs=100,
    verbose=0
)

# ---------------------------------------------------
# Evaluate Model
# ---------------------------------------------------
loss, mae = model.evaluate(X_test, y_test, verbose=0)

print("Mean Absolute Error (MAE):", mae)

# ---------------------------------------------------
# Prediction Function
# ---------------------------------------------------
def predict_expenses(data):
    """
    data: list or array of input values in correct feature order
    """
    data = np.array(data).reshape(1, -1)
    data = scaler.transform(data)
    return model.predict(data)[0][0]

# ---------------------------------------------------
# Example Prediction
# ---------------------------------------------------
example = X.iloc[0].values
prediction = predict_expenses(example)

print("\nExample prediction:")
print("Predicted cost:", prediction)
print("Actual cost:", y.iloc[0])
