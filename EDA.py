import os
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.ticker as mtick
import matplotlib.pyplot as plt


# 1. LOAD DATASET

# This is the dataset path you previously provided.
SCRIPT_DIR = Path(__file__).resolve().parent

file_path = SCRIPT_DIR / "DATABASE.csv"

if not file_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {file_path}\n"
        "Check the file name and location, or update file_path in this script."
    )

telco_base_data = pd.read_csv(file_path)

print("\n========== FIRST 5 ROWS ==========")
print(telco_base_data.head())

print("\n========== DATASET SHAPE ==========")
print(telco_base_data.shape)

print("\n========== COLUMN NAMES ==========")
print(telco_base_data.columns.values)

print("\n========== DATA TYPES ==========")
print(telco_base_data.dtypes)

print("\n========== DESCRIPTIVE STATISTICS ==========")
print(telco_base_data.describe(include="all"))

print("\n========== CHURN COUNTS ==========")
print(telco_base_data["Churn"].value_counts())

print("\n========== CHURN PERCENTAGES ==========")
print(100 * telco_base_data["Churn"].value_counts() / len(telco_base_data))

print("\n========== DATAFRAME INFORMATION ==========")
telco_base_data.info(verbose=True)


# 2. CHURN DISTRIBUTION

ax = telco_base_data["Churn"].value_counts().plot(
    kind="barh", figsize=(8, 6)
)
ax.set_xlabel("Count", labelpad=14)
ax.set_ylabel("Target Variable", labelpad=14)
ax.set_title("Count of TARGET Variable per category", y=1.02)
plt.tight_layout()
plt.show()



# 3. CHECK MISSING VALUES

missing = (
    pd.DataFrame(
        telco_base_data.isnull().sum() * 100 / telco_base_data.shape[0]
    )
    .reset_index()
)
missing.columns = ["column", "percentage"]

plt.figure(figsize=(16, 5))
sns.pointplot(data=missing, x="column", y="percentage")
plt.xticks(rotation=90, fontsize=7)
plt.title("Percentage of Missing Values")
plt.ylabel("PERCENTAGE")
plt.xlabel("Column")
plt.tight_layout()
plt.show()


# 4. DATA CLEANING

telco_data = telco_base_data.copy()

# Convert TotalCharges to numeric. Invalid/blank values become NaN.
telco_data["TotalCharges"] = pd.to_numeric(
    telco_data["TotalCharges"], errors="coerce"
)

print("\n========== MISSING VALUES AFTER CONVERSION ==========")
print(telco_data.isnull().sum())

print("\n========== ROWS WITH MISSING TOTALCHARGES ==========")
print(telco_data.loc[telco_data["TotalCharges"].isnull()])

# Remove rows containing missing values.
telco_data.dropna(how="any", inplace=True)

print("\n========== MISSING VALUES AFTER DROPNA ==========")
print(telco_data.isnull().sum())


# 5. TENURE GROUPING


print("\nMaximum tenure:", telco_data["tenure"].max())

labels = [f"{i} - {i + 11}" for i in range(1, 72, 12)]

telco_data["tenure_group"] = pd.cut(
    telco_data["tenure"],
    bins=range(1, 80, 12),
    right=False,
    labels=labels
)

print("\n========== TENURE GROUP COUNTS ==========")
print(telco_data["tenure_group"].value_counts())


# 6. DROP CUSTOMER ID AND TENURE


telco_data.drop(
    columns=["customerID", "tenure"],
    inplace=True
)

print("\n========== DATA AFTER DROPPING COLUMNS ==========")
print(telco_data.head())


# 7. CATEGORICAL VARIABLE DISTRIBUTIONS BY CHURN


columns_for_countplot = telco_data.drop(
    columns=["Churn", "TotalCharges", "MonthlyCharges"]
).columns

for i, predictor in enumerate(columns_for_countplot):
    plt.figure(figsize=(8, 5))
    sns.countplot(data=telco_data, x=predictor, hue="Churn")
    plt.title(f"{predictor} by Churn")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# 8. CONVERT CHURN TO NUMERIC

telco_data["Churn"] = np.where(telco_data["Churn"] == "Yes", 1, 0)

print("\n========== CHURN AS 0 AND 1 ==========")
print(telco_data.head())


# 9. CREATE DUMMY VARIABLES


telco_data_dummies = pd.get_dummies(telco_data)

print("\n========== DATA AFTER GET_DUMMIES ==========")
print(telco_data_dummies.head())


# 10. MONTHLY CHARGES VS TOTAL CHARGES


sns.lmplot(
    data=telco_data_dummies,
    x="MonthlyCharges",
    y="TotalCharges",
    fit_reg=False
)
plt.title("Monthly Charges vs Total Charges")
plt.show()


# 11. MONTHLY CHARGES BY CHURN


plt.figure(figsize=(9, 6))
sns.kdeplot(
    data=telco_data_dummies.loc[
        telco_data_dummies["Churn"] == 0, "MonthlyCharges"
    ],
    color="red",
    fill=True,
    label="No Ch" \
    "urn"
)
sns.kdeplot(
    data=telco_data_dummies.loc[
        telco_data_dummies["Churn"] == 1, "MonthlyCharges"
    ],
    color="blue",
    fill=True,
    label="Churn"
)
plt.legend(loc="upper right")
plt.ylabel("Density")
plt.xlabel("Monthly Charges")
plt.title("Monthly Charges by Churn")
plt.tight_layout()
plt.show()


# 12. TOTAL CHARGES BY CHURN


plt.figure(figsize=(9, 6))
sns.kdeplot(
    data=telco_data_dummies.loc[
        telco_data_dummies["Churn"] == 0, "TotalCharges"
    ],
    color="red",
    fill=True,
    label="No Churn"
)
sns.kdeplot(
    data=telco_data_dummies.loc[
        telco_data_dummies["Churn"] == 1, "TotalCharges"
    ],
    color="blue",
    fill=True,
    label="Churn"
)
plt.legend(loc="upper right")
plt.ylabel("Density")
plt.xlabel("Total Charges")
plt.title("Total Charges by Churn")
plt.tight_layout()
plt.show()


# 13. CORRELATION WITH CHURN


plt.figure(figsize=(20, 8))
telco_data_dummies.corr(numeric_only=True)["Churn"].sort_values(
    ascending=False
).plot(kind="bar")
plt.title("Correlation of Features with Churn")
plt.ylabel("Correlation")
plt.tight_layout()
plt.show()


# 14. CORRELATION HEATMAP

plt.figure(figsize=(12, 12))
sns.heatmap(
    telco_data_dummies.corr(numeric_only=True),
    cmap="Paired"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# 15. SPLIT DATA INTO CHURN AND NON-CHURN CUSTOMERS

new_df1_target0 = telco_data.loc[telco_data["Churn"] == 0]
new_df1_target1 = telco_data.loc[telco_data["Churn"] == 1]


# 16. UNIVARIATE COUNT PLOT FUNCTION

def uniplot(df, col, title, hue=None):
    sns.set_style("whitegrid")
    sns.set_context("talk")
    plt.rcParams["axes.labelsize"] = 20
    plt.rcParams["axes.titlesize"] = 22
    plt.rcParams["axes.titlepad"] = 30

    fig, ax = plt.subplots()
    number_of_categories = df[col].nunique()
    fig.set_size_inches(max(10, number_of_categories + 7), 8)

    plt.xticks(rotation=45)
    plt.yscale("log")
    plt.title(title)

    sns.countplot(
        data=df,
        x=col,
        order=df[col].value_counts().index,
        hue=hue,
        palette="bright",
        ax=ax
    )

    plt.tight_layout()
    plt.show()


# 17. DISTRIBUTIONS FOR CHURNED CUSTOMERS

uniplot(
    new_df1_target1,
    col="Partner",
    title="Distribution of Gender for Churned Customers",
    hue="gender"
)
# 18. DISTRIBUTIONS FOR NON-CHURNED CUSTOMERS

uniplot(
    new_df1_target0,
    col="Partner",
    title="Distribution of Gender for Non Churned Customers",
    hue="gender"
)

# 19. OTHER CHURNED CUSTOMER DISTRIBUTIONS

uniplot(
    new_df1_target1,
    col="PaymentMethod",
    title="Distribution of PaymentMethod for Churned Customers",
    hue="gender"
)

uniplot(
    new_df1_target1,
    col="Contract",
    title="Distribution of Contract for Churned Customers",
    hue="gender"
)

uniplot(
    new_df1_target1,
    col="TechSupport",
    title="Distribution of TechSupport for Churned Customers",
    hue="gender"
)

uniplot(
    new_df1_target1,
    col="SeniorCitizen",
    title="Distribution of SeniorCitizen for Churned Customers",
    hue="gender"
)


# 20. EXPORT CLEANED DATASET

output_path = SCRIPT_DIR / "tel_churn.csv"
telco_data_dummies.to_csv(output_path, index=False)

print("\n================================================")
print("EDA SCRIPT COMPLETED SUCCESSFULLY!")
print(f"Cleaned dataset saved to: {output_path.resolve()}")
print("================================================")
