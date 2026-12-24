# Customer Churn Prediction System

## Project Overview

The Customer Churn Prediction System is a Machine Learning project that predicts whether a telecom customer is likely to leave the company (churn) or continue using its services.

The project uses customer information, data preprocessing, exploratory data analysis, and machine learning algorithms to predict customer churn.

## Objectives

- Analyze customer data and identify churn patterns.
- Perform data cleaning and preprocessing.
- Handle class imbalance using SMOTEENN.
- Train and evaluate machine learning models.
- Predict customer churn through a Flask web application.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTEENN)
- Flask
- HTML and CSS

## Machine Learning Models

- Decision Tree Classifier
- Random Forest Classifier

The final trained model is saved as `model.sav`.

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
├── requirements.txt
├── .gitignore
├── README.md
│
└── templates/
    └── home.html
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

### 6. Run the EDA script

```bash
python EDA.py
```

### 7. Train the machine learning model

```bash
python model_training.py
```

### 8. Run the Flask application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

## Application Features

- Customer information input form.
- Machine learning-based churn prediction.
- Churn probability display.
- Interactive web interface.

## Dataset

The project uses a telecom customer churn dataset containing customer demographic information, subscribed services, account details, and churn status.

## Author

**Pranay Donge**

GitHub: [https://github.com/pranaydonge-afk](https://github.com/pranaydonge-afk)

---

*This project was developed as part of my B.Tech Computer Science and Engineering academic work.*
