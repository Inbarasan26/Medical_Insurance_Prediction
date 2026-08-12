import pandas as pd

# Load dataset
data = pd.read_csv("insurance.csv")

# Basic information
print("First 5 Records:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nDataset Information:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

print("\nAverage Insurance Charges:")
print(data["charges"].mean())

print("\nHighest Insurance Charges:")
print(data["charges"].max())

print("\nLowest Insurance Charges:")
print(data["charges"].min())
import matplotlib.pyplot as plt

# Age vs Insurance Charges
plt.scatter(data["age"], data["charges"])

plt.xlabel("Age")
plt.ylabel("Insurance Charges")
plt.title("Age vs Insurance Charges")

plt.show()
# Smoker vs Insurance Charges
data.boxplot(column="charges", by="smoker")

plt.xlabel("Smoker")
plt.ylabel("Insurance Charges")
plt.title("Smoker vs Insurance Charges")

plt.suptitle("")
plt.show()
# BMI vs Insurance Charges
plt.scatter(data["bmi"], data["charges"])

plt.xlabel("BMI")
plt.ylabel("Insurance Charges")
plt.title("BMI vs Insurance Charges")

plt.show()
# Display unique values in categorical columns

print("\nSex Values:")
print(data["sex"].unique())

print("\nSmoker Values:")
print(data["smoker"].unique())

print("\nRegion Values:")
print(data["region"].unique())
# Convert categorical values into numerical values

data["sex"] = data["sex"].map({
    "male": 1,
    "female": 0
})

data["smoker"] = data["smoker"].map({
    "yes": 1,
    "no": 0
})

data = pd.get_dummies(data, columns=["region"], dtype=int)

print("\nAfter Encoding:")
print(data.head())
# Separate input features and target variable

X = data.drop("charges", axis=1)
y = data["charges"]

print("\nInput Features (X):")
print(X.head())

print("\nTarget Variable (y):")
print(y.head())

from sklearn.model_selection import train_test_split

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTesting Data:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)
from sklearn.linear_model import LinearRegression

# Create the Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Make predictions
y_pred = model.predict(X_test)

# Calculate model performance
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)
# User Input for Insurance Cost Prediction

print("\n--- Medical Insurance Cost Prediction ---")

age = int(input("Enter Age: "))
sex = input("Enter Sex (male/female): ").lower()
weight = float(input("Enter Weight (kg): "))
height = float(input("Enter Height (cm): "))

# Calculate BMI
height_m = height / 100
bmi = weight / (height_m ** 2)

print("Calculated BMI:", round(bmi, 2))
children = int(input("Enter Number of Children: "))
smoker = input("Are you a smoker? (yes/no): ").lower()
region = input("Enter Region (northeast/northwest/southeast/southwest): ").lower()

# Convert input values into numerical values
sex_value = 1 if sex == "male" else 0
smoker_value = 1 if smoker == "yes" else 0
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# Train the model
rf_model.fit(X_train, y_train)

# Predict
rf_pred = rf_model.predict(X_test)

# Evaluate
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)

print("\nRandom Forest Model Performance:")
print("Mean Absolute Error:", rf_mae)
print("R2 Score:", rf_r2)
# Create input data
user_data = pd.DataFrame({
    "age": [age],
    "sex": [sex_value],
    "bmi": [bmi],
    "children": [children],
    "smoker": [smoker_value],
    "region_northeast": [1 if region == "northeast" else 0],
    "region_northwest": [1 if region == "northwest" else 0],
    "region_southeast": [1 if region == "southeast" else 0],
    "region_southwest": [1 if region == "southwest" else 0]
})

# Predict insurance cost
prediction = rf_model.predict(user_data)

print("\nPredicted Medical Insurance Cost: ₹", round(prediction[0], 2))
