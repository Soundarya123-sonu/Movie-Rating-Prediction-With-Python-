
#  Import required libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load Dataset (ENCODING FIXED)

df = pd.read_csv("Movie_data.csv", encoding="latin1")

print("Dataset loaded successfully!\n")
print(df.head())


#  Display Columns

print("\nColumns in dataset:")
print(df.columns)


# Data Cleaning 



if 'Genre' in df.columns:
    df['Genre'] = df['Genre'].fillna("Unknown")

if 'Director' in df.columns:
    df['Director'] = df['Director'].fillna("Unknown")


if 'Actor' in df.columns:
    df['Actor'] = df['Actor'].fillna("Unknown")
elif 'Star' in df.columns:
    df['Star'] = df['Star'].fillna("Unknown")


df = df.dropna(subset=['Rating'])


#  Encode Categorical Columns

le = LabelEncoder()

if 'Genre' in df.columns:
    df['Genre'] = le.fit_transform(df['Genre'])

if 'Director' in df.columns:
    df['Director'] = le.fit_transform(df['Director'])

if 'Actor' in df.columns:
    df['Actor'] = le.fit_transform(df['Actor'])
elif 'Star' in df.columns:
    df['Star'] = le.fit_transform(df['Star'])


#  Feature Selection 

features = []

if 'Genre' in df.columns:
    features.append('Genre')

if 'Director' in df.columns:
    features.append('Director')

if 'Actor' in df.columns:
    features.append('Actor')
elif 'Star' in df.columns:
    features.append('Star')

X = df[features]
y = df['Rating']

print("\nFeatures used for prediction:", features)


# Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Train Regression Model

model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel training completed!")




y_pred = model.predict(X_test)


# Model Evaluation

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# Predict Rating for New Movie 


example_movie = [1] * len(features)

example_movie_df = pd.DataFrame(
    [example_movie],
    columns=features
)

predicted_rating = model.predict(example_movie_df)

print("\nPredicted Movie Rating:", round(predicted_rating[0], 2))


