from pathlib import Path
import pickle

import pandas as pd
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from imblearn.combine import SMOTEENN


# 1. Load the cleaned dataset

SCRIPT_DIR = Path(__file__).resolve().parent

# Looks first beside this script, then in a sibling EDA folder.
possible_paths = [
    SCRIPT_DIR / "tel_churn.csv",
    SCRIPT_DIR / "EDA" / "tel_churn.csv",
    SCRIPT_DIR.parent / "EDA" / "tel_churn.csv",
]

DATA_PATH = next((path for path in possible_paths if path.exists()), None)

if DATA_PATH is None:
    raise FileNotFoundError(
        "Could not find tel_churn.csv. Put it in the same folder as "
        "this script, or in a sibling EDA folder."
    )

print(f"Loading dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

# Remove the saved DataFrame index column if it exists.
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

if "Churn" not in df.columns:
    raise KeyError(
        "The dataset must contain a 'Churn' target column. "
        f"Columns found: {df.columns.tolist()}"
    )

print("\nDataset preview:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nTarget distribution:")
print(df["Churn"].value_counts(dropna=False))


# 2. Separate features and target

X = df.drop(columns=["Churn"])
y = df["Churn"]

# This notebook expects the EDA output to already be numeric/encoded.
non_numeric = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
if non_numeric:
    raise TypeError(
        "Some feature columns are not numeric. Encode these columns in "
        f"the EDA/preprocessing stage first: {non_numeric}"
    )

# Ensure features are numeric and finite for scikit-learn / SMOTEENN.
X = X.astype(float)
if X.isna().any().any():
    raise ValueError("Feature data contains missing values. Clean them before modelling.")
if y.isna().any():
    raise ValueError("The Churn target contains missing values.")

# Split BEFORE resampling to prevent information leakage from the test set.
x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=100,
    stratify=y,
)

print("\nTraining set shape:", x_train.shape)
print("Test set shape:", x_test.shape)


# 3. Decision Tree - original imbalanced training data

print("\n" + "=" * 65)
print("DECISION TREE CLASSIFIER - ORIGINAL TRAINING DATA")
print("=" * 65)

model_dt = DecisionTreeClassifier(
    criterion="gini",
    random_state=100,
    max_depth=6,
    min_samples_leaf=8,
)

model_dt.fit(x_train, y_train)
y_pred = model_dt.predict(x_test)

print("Accuracy:", model_dt.score(x_test, y_test))
print("\nClassification report:")
print(metrics.classification_report(y_test, y_pred, labels=[0, 1], zero_division=0))
print("Confusion matrix:")
print(metrics.confusion_matrix(y_test, y_pred, labels=[0, 1]))


# 4. SMOTEENN + Decision Tree
#    Resample only the training data; keep test data untouched.

print("\n" + "=" * 65)
print("DECISION TREE CLASSIFIER - SMOTEENN")
print("=" * 65)

smote_enn_dt = SMOTEENN(random_state=100)
X_resampled, y_resampled = smote_enn_dt.fit_resample(x_train, y_train)

print("Training shape after SMOTEENN:", X_resampled.shape)
print("Target distribution after SMOTEENN:")
print(pd.Series(y_resampled).value_counts())

model_dt_smote = DecisionTreeClassifier(
    criterion="gini",
    random_state=100,
    max_depth=6,
    min_samples_leaf=8,
)

model_dt_smote.fit(X_resampled, y_resampled)
yr_predict = model_dt_smote.predict(x_test)

print("Accuracy:", model_dt_smote.score(x_test, y_test))
print("\nClassification report:")
print(metrics.classification_report(y_test, yr_predict, labels=[0, 1], zero_division=0))
print("Confusion matrix:")
print(metrics.confusion_matrix(y_test, yr_predict, labels=[0, 1]))


# 5. Random Forest - original imbalanced training data
print("\n" + "=" * 65)
print("RANDOM FOREST CLASSIFIER - ORIGINAL TRAINING DATA")
print("=" * 65)

model_rf = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    random_state=100,
    max_depth=6,
    min_samples_leaf=8,
    n_jobs=-1,
)

model_rf.fit(x_train, y_train)
y_pred_rf = model_rf.predict(x_test)

print("Accuracy:", model_rf.score(x_test, y_test))
print("\nClassification report:")
print(metrics.classification_report(y_test, y_pred_rf, labels=[0, 1], zero_division=0))
print("Confusion matrix:")
print(metrics.confusion_matrix(y_test, y_pred_rf, labels=[0, 1]))


# 6. SMOTEENN + Random Forest
#    This is the final model selected in the supplied notebook.
print("\n" + "=" * 65)
print("RANDOM FOREST CLASSIFIER - SMOTEENN")
print("=" * 65)

smote_enn_rf = SMOTEENN(random_state=100)
X_resampled1, y_resampled1 = smote_enn_rf.fit_resample(x_train, y_train)

print("Training shape after SMOTEENN:", X_resampled1.shape)
print("Target distribution after SMOTEENN:")
print(pd.Series(y_resampled1).value_counts())

model_rf_smote = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    random_state=100,
    max_depth=6,
    min_samples_leaf=8,
    n_jobs=-1,
)

model_rf_smote.fit(X_resampled1, y_resampled1)
yr_predict1 = model_rf_smote.predict(x_test)

model_score_r1 = model_rf_smote.score(x_test, y_test)
print("Accuracy:", model_score_r1)
print("\nClassification report:")
print(metrics.classification_report(y_test, yr_predict1, labels=[0, 1], zero_division=0))
print("Confusion matrix:")
print(metrics.confusion_matrix(y_test, yr_predict1, labels=[0, 1]))


# 7. PCA + Random Forest (optional comparison)
#    Fit PCA only on the resampled training data.

print("\n" + "=" * 65)
print("PCA + RANDOM FOREST")
print("=" * 65)

pca = PCA(n_components=0.90, random_state=100)
xr_train_pca = pca.fit_transform(X_resampled1)
xr_test_pca = pca.transform(x_test)

print("Number of PCA components:", pca.n_components_)
print("Explained variance ratio total:", pca.explained_variance_ratio_.sum())

model_pca = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    random_state=100,
    max_depth=6,
    min_samples_leaf=8,
    n_jobs=-1,
)

model_pca.fit(xr_train_pca, y_resampled1)
yr_predict_pca = model_pca.predict(xr_test_pca)

print("Accuracy:", model_pca.score(xr_test_pca, y_test))
print("\nClassification report:")
print(metrics.classification_report(y_test, yr_predict_pca, labels=[0, 1], zero_division=0))
print("Confusion matrix:")
print(metrics.confusion_matrix(y_test, yr_predict_pca, labels=[0, 1]))


# 8. Save the final Random Forest + SMOTEENN model

MODEL_PATH = SCRIPT_DIR / "model.sav"

with MODEL_PATH.open("wb") as model_file:
    pickle.dump(model_rf_smote, model_file)

print("\nFinal model saved to:", MODEL_PATH)


# 9. Load the saved model and verify it

with MODEL_PATH.open("rb") as model_file:
    load_model = pickle.load(model_file)

loaded_model_score = load_model.score(x_test, y_test)
print("Loaded model test accuracy:", loaded_model_score)

print("\nMODEL BUILDING COMPLETED SUCCESSFULLY.")
