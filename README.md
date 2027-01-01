# Customer Churn Prediction and Retention System

## Project Overview

The Customer Churn Prediction and Retention System is a Machine Learning project designed to predict whether a telecom customer is likely to leave the company and support customer retention through data-driven recommendations.

The system uses customer information, data preprocessing, exploratory data analysis, and machine learning algorithms to predict churn. Based on the prediction, the retention module identifies customer risk levels and recommends suitable retention actions.

The project also provides a web-based interface built using Flask to manage predictions, retention activities, and analytics.

## Objectives

- Analyze customer data and identify churn patterns.
- Perform data cleaning and preprocessing.
- Handle class imbalance using SMOTEENN.
- Train and evaluate machine learning models.
- Predict customer churn and calculate churn probability.
- Classify customers into different churn risk levels.
- Generate suitable customer retention recommendations.
- Track customer outreach and retention outcomes.
- Analyze retention activities through a dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTEENN)
- Flask
- HTML and CSS
- JavaScript and Chart.js
- MySQL

## Machine Learning Models

- Decision Tree Classifier
- Random Forest Classifier

The final trained model is saved as `model.sav` and used by the Flask application for churn prediction.

## Project Workflow

1. Load the original customer dataset.
2. Perform data cleaning and preprocessing.
3. Conduct Exploratory Data Analysis (EDA).
4. Encode categorical variables.
5. Split the dataset into training and testing sets.
6. Handle class imbalance using SMOTEENN.
7. Train and evaluate machine learning models.
8. Save the trained model.
9. Build a Flask web application for customer churn prediction.
10. Calculate customer churn risk levels.
11. Generate retention recommendations based on prediction results.
12. Store and manage retention activities using MySQL.
13. Track customer outreach and retention outcomes.
14. Display retention analytics through a dashboard.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── DATABASE.csv
├── tel_churn.csv
├── EDA.py
├── model_training.py
├── model.sav
├── app.py
├── db.py
├── retention.py
├── requirements.txt
├── .gitignore
├── README.md
│
└── templates/
    ├── home.html
    ├── queue.html
    └── analytics.html
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/pranaydonge-afk/customer-churn-prediction.git
```

### 2. Navigate to the project folder

```bash
cd customer-churn-prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment (Windows)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Set up the MySQL database

Create the database:

```sql
CREATE DATABASE telco_retention;
```

Configure your MySQL connection settings using environment variables:

- `MYSQL_HOST`
- `MYSQL_PORT`
- `MYSQL_USER`
- `MYSQL_PASSWORD`
- `MYSQL_DB`

Use the database name `telco_retention` for `MYSQL_DB`.

### 7. Run the Flask application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## Application Features

### 1. Customer Churn Prediction

- Customer information input form.
- Machine learning-based churn prediction.
- Churn probability display.
- Customer risk classification.

### 2. Customer Retention System

- High, Medium, and Low risk classification.
- Customer retention recommendations.
- Suggested retention actions and offers.
- Estimated retention cost and expected savings.
- Customer retention management queue.
- Customer outreach and outcome tracking.

### 3. Retention Analytics Dashboard

- Total customer predictions.
- Contacted customer statistics.
- Accepted offers tracking.
- Retained customer statistics.
- Monthly retention activity visualization.

## Dataset

The project uses a telecom customer churn dataset containing customer demographic information, subscribed services, account details, and churn status.

## Author

**Pranay Donge**

- GitHub: https://github.com/pranaydonge-afk
- LinkedIn: https://www.linkedin.com/in/pranay-donge-a8b13a31b

---

*This project was developed as part of my B.Tech Computer Science and Engineering academic work.*
