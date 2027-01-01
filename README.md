# Customer Churn Prediction and Retention System

### Machine Learning | Python | Flask | SQL | MySQL

## Project Overview

The Customer Churn Prediction and Retention System is an end-to-end Machine Learning project designed to predict whether a telecom customer is likely to leave a company and help businesses improve customer retention.

The system uses customer information, data preprocessing, Exploratory Data Analysis (EDA), and machine learning algorithms to predict customer churn.

Along with churn prediction, the project includes a customer retention module that identifies customer risk levels and generates suitable retention recommendations based on prediction results.

A Flask-based web application provides an interface for customer prediction, retention management, and analytics. MySQL is used to store and manage customer retention activities and their outcomes.

## Project Objectives

- Analyze telecom customer data and identify churn patterns.
- Perform data cleaning and preprocessing.
- Handle class imbalance using SMOTEENN.
- Train and evaluate machine learning models.
- Predict customer churn and calculate churn probability.
- Classify customers into different churn risk levels.
- Generate suitable customer retention recommendations.
- Manage customer retention activities.
- Store and retrieve information using SQL and MySQL.
- Track customer outreach and retention outcomes.
- Analyze retention activities through an analytics dashboard.

## Technologies Used

### Programming and Data Analysis
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

### Machine Learning
- Scikit-learn
- Imbalanced-learn (SMOTEENN)
- Decision Tree Classifier
- Random Forest Classifier

### Web Development
- Flask
- HTML
- CSS
- JavaScript
- Chart.js

### Database Management
- SQL
- MySQL
- MySQL Connector for Python

### Development Tools
- Jupyter Notebook
- VS Code
- Git and GitHub

## Machine Learning Models

The project uses the following supervised machine learning algorithms:

- Decision Tree Classifier
- Random Forest Classifier

SMOTEENN is used to handle class imbalance in the training data.

The trained machine learning model is saved as `model.sav` and loaded by the Flask application to generate customer churn predictions.

## Project Workflow

1. Load the original telecom customer dataset.
2. Perform data cleaning and preprocessing.
3. Conduct Exploratory Data Analysis (EDA).
4. Encode categorical variables.
5. Split the dataset into training and testing sets.
6. Handle class imbalance using SMOTEENN.
7. Train machine learning models.
8. Evaluate model performance.
9. Save the trained model.
10. Develop a Flask web application for customer churn prediction.
11. Calculate customer churn probability.
12. Classify customers into High, Medium, and Low risk categories.
13. Generate customer retention recommendations.
14. Store retention activities and outcomes in MySQL.
15. Track customer outreach and offer acceptance.
16. Display retention performance through an analytics dashboard.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── DATABASE.csv
├── tel_churn.csv
├── EDA.py
├── model_training.py
├── model.sav