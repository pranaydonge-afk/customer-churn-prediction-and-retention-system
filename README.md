# Customer Churn Prediction and Retention System

## Project Overview

The Customer Churn Prediction and Retention System is a Machine Learning project that predicts whether a telecom customer is likely to leave the company (churn) or continue using its services.

The project uses customer information, data preprocessing, exploratory data analysis, and machine learning algorithms to predict customer churn.

Along with churn prediction, the project includes a Customer Retention System that identifies customers based on their churn risk and provides suitable retention recommendations.

A Flask web application allows users to perform churn predictions, manage customer retention activities, track outcomes, and analyze retention performance. MySQL is used to store and manage retention-related information.

## Objectives

- Analyze customer data and identify churn patterns.
- Perform data cleaning and preprocessing.
- Handle class imbalance using SMOTEENN.
- Train and evaluate machine learning models.
- Predict customer churn through a Flask web application.
- Calculate customer churn probability.
- Classify customers into different risk levels.
- Generate suitable customer retention recommendations.
- Manage customer retention activities.
- Store and retrieve retention information using SQL and MySQL.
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
- JavaScript
- Chart.js
- SQL
- MySQL
- MySQL Connector for Python

## Machine Learning Models

The project uses the following machine learning algorithms:

- Decision Tree Classifier
- Random Forest Classifier

SMOTEENN is used to handle class imbalance during model training.

The final trained model is saved as `model.sav` and loaded by the Flask application for customer churn prediction.

## Project Workflow

1. Load the original customer dataset.
2. Perform data cleaning and preprocessing.
3. Conduct Exploratory Data Analysis (EDA).
4. Encode categorical variables.
5. Split the dataset into training and testing sets.
6. Handle class imbalance using SMOTEENN.
7. Train and evaluate machine learning models.
8. Save the trained model.
9. Use Flask to build a web interface for customer churn prediction.
10. Calculate customer churn probability.
11. Classify customers into High, Medium, and Low risk levels.
12. Generate customer retention recommendations.
13. Store retention activities and outcomes using MySQL.
14. Track customer outreach and offer acceptance.
15. Display retention analytics through a dashboard.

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
├── test_db.py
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
git clone https://github.com/pranaydonge-afk/customer-churn-prediction-and-retention-system.git
```

### 2. Navigate to the project folder

```bash
cd customer-churn-prediction-and-retention-system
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

### 6. Run the EDA script

```bash
python EDA.py
```

### 7. Train the machine learning model

```bash
python model_training.py
```

### 8. Set up the MySQL database

Create the database in MySQL:

```sql
CREATE DATABASE telco_retention;
```

Configure the following database environment variables according to your MySQL installation:

- `MYSQL_HOST`
- `MYSQL_PORT`
- `MYSQL_USER`
- `MYSQL_PASSWORD`
- `MYSQL_DB`

Use `telco_retention` as the database name.

### 9. Run the Flask application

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
- Interactive web interface.

### 2. Customer Retention System

- Customer risk classification: High, Medium, and Low.
- Customer retention recommendations.
- Suggested retention actions and offers.
- Estimated retention cost.
- Expected monthly savings estimation.
- Customer retention management queue.
- Customer outreach tracking.
- Customer outcome recording.
- Offer acceptance tracking.

### 3. Retention Analytics Dashboard

- Total customer predictions.
- Contacted customer statistics.
- Accepted offers tracking.
- Retained customer statistics.
- Monthly retention activity visualization.
- Retention performance insights.

## SQL and Database Management

SQL and MySQL are used in the retention module to store, manage, and retrieve customer retention information.

Database functionality includes:

- Storing customer retention events.
- Managing customer retention records.
- Tracking customer outreach activities.
- Recording offer acceptance and retention outcomes.
- Retrieving retention information for the analytics dashboard.
- Generating dashboard statistics using SQL queries.

Python communicates with the MySQL database using MySQL Connector.

## Dataset

The project uses a telecom customer churn dataset containing customer demographic information, subscribed services, account details, and churn status.

The dataset is used for:

- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Machine learning model training.
- Customer churn prediction.

## Author

**Pranay Donge**

B.Tech Computer Science and Engineering | 2027

GitHub: [https://github.com/pranaydonge-afk](https://github.com/pranaydonge-afk)

LinkedIn: [https://www.linkedin.com/in/pranay-donge-a8b13a31b](https://www.linkedin.com/in/pranay-donge-a8b13a31b)

---

*This project was developed as part of my B.Tech Computer Science and Engineering academic work.*