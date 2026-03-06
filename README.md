# House_prediction_ml_project

This project implements a machine learning regression model to predict product prices based on features from a dataset.
The model uses Gradient Boosting Regression, a powerful ensemble method that combines many decision trees to improve prediction accuracy.

Project Overview

The goal of this project is to build a model capable of predicting price values based on available dataset features.

The pipeline includes:

data loading

categorical feature encoding

train/test splitting

model training using Gradient Boosting

evaluation using regression metrics

visualization of prediction performance

Technologies Used

Python

pandas

numpy

scikit-learn

matplotlib

seaborn

Machine Learning Pipeline
1. Data Loading

The dataset is loaded from a CSV file provided as a command-line argument.

Example:

python script.py dataset.csv
2. Feature Encoding

Categorical variables are automatically converted using one-hot encoding:

pd.get_dummies(df, drop_first=True)

This converts categorical features into numeric variables suitable for machine learning models.

3. Train-Test Split

The dataset is divided into:

80% training data

20% testing data

train_test_split(test_size=0.2, random_state=42)
4. Model Training

The model used in this project is:

GradientBoostingRegressor

Key hyperparameters:

n_estimators = 550

learning_rate = 0.01

max_depth = 3

subsample = 0.6

max_features = "sqrt"

Early stopping is enabled using:

n_iter_no_change = 20

validation_fraction = 0.1

This allows the model to stop training when improvements stop occurring.

5. Model Evaluation

The model performance is evaluated using:

R² Score

Mean Absolute Error (MAE)

Metrics reported:

Train R²
Test R²
Mean Absolute Error

These metrics help assess both model accuracy and potential overfitting.

Visualizations

The script generates two plots:

1. Prediction vs Real Values

A scatter plot comparing:

True prices

Predicted prices

This helps visualize how well the model predictions align with real values.

2. Error Distribution

A histogram of prediction errors:

error = true_price - predicted_price

This helps understand:

bias in predictions

distribution of errors

presence of outliers
