
# Prediction of Critical Temperature in Superconducting Materials Using Machine Learning

## 1. Project Overview

This project uses Machine Learning algorithms to predict the critical temperature of superconducting materials based on their physical and chemical properties.

Superconductivity is a phenomenon in which a material exhibits zero electrical resistance below a particular temperature called the critical temperature.

## 2. Dataset

Dataset Name: Superconductors

Source: Kaggle

Link: https://www.kaggle.com/datasets/anlgrbz/super-conductors

Dataset Details:

- Total Records: 21,263
- Input Features: 81
- Target Variable: critical_temp
- Prediction Type: Regression

## 3. Machine Learning Algorithms

The following algorithms are implemented:

1. Linear Regression
2. Random Forest Regression

## 4. Data Preprocessing

- Checked missing values.
- Identified duplicate records.
- Removed exact duplicate records.
- Separated input features and target variable.
- Split data into 80% training and 20% testing sets.

## 5. Model Evaluation

The models are evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R2 Score

## 6. Model Results

| Metric   | Linear Regression | Random Forest |
| -------- | ----------------: | ------------: |
| MAE      |             13.27 |          5.18 |
| MSE      |            311.52 |         87.97 |
| RMSE     |             17.65 |          9.38 |
| R2 Score |            0.7354 |        0.9253 |

Random Forest Regression achieved better performance on the test dataset.

## 7. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab
- Visual Studio Code
- GitHub

## 8. Project Files

- 01_data_exploration.py
- 02_data_visualization.py
- 03_data_preprocessing.py
- 04_linear_regression.py
- 05_random_forest.py
- 06_model_evaluation.py
- train.csv
- unique_m.csv
- model_results.csv

## 9. Conclusion

The project demonstrates the application of machine learning regression algorithms for predicting the critical temperature of superconducting materials.

Among the two implemented algorithms, Random Forest Regression achieved a higher R2 score and lower prediction errors than Linear Regression.
