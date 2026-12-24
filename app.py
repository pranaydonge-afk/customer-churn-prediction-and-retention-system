
from pathlib import Path
import pickle
import traceback

import pandas as pd
from flask import Flask, render_template, request


# ---------------------------------------------------------------------
# 1. Paths and Flask configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.sav"
DATA_PATH = BASE_DIR / "tel_churn.csv"
TEMPLATE_DIR = BASE_DIR / "templates"

app = Flask(__name__, template_folder=str(TEMPLATE_DIR))


# ---------------------------------------------------------------------
# 2. Check required files
# ---------------------------------------------------------------------

for required_file in (MODEL_PATH, DATA_PATH):
    if not required_file.is_file():
        raise FileNotFoundError(
            f"Required file not found:\n{required_file}\n"
            "Keep app.py, model.sav and tel_churn.csv in the same project folder."
        )

if not (TEMPLATE_DIR / "home.html").is_file():
    raise FileNotFoundError(
        f"HTML template not found:\n{TEMPLATE_DIR / 'home.html'}\n"
        "Create a folder named 'templates' beside app.py and put home.html inside it."
    )


# ---------------------------------------------------------------------
# 3. Load training feature names and saved model
# ---------------------------------------------------------------------

training_data = pd.read_csv(DATA_PATH)

# Remove an accidental CSV index column, if present.
training_data = training_data.loc[
    :, ~training_data.columns.astype(str).str.startswith("Unnamed:")
]

if "Churn" not in training_data.columns:
    raise ValueError(
        "tel_churn.csv must contain the target column 'Churn'. "
        f"Columns found: {training_data.columns.tolist()}"
    )

# This is the same feature order used by:
# X = df.drop(columns=["Churn"]) in model_training.py
TRAINING_FEATURES = training_data.drop(columns=["Churn"]).columns.tolist()

with MODEL_PATH.open("rb") as model_file:
    model = pickle.load(model_file)

# If the model retained feature names, make sure they match the CSV schema.
model_feature_names = getattr(model, "feature_names_in_", None)

if model_feature_names is not None:
    if list(model_feature_names) != TRAINING_FEATURES:
        raise ValueError(
            "The feature columns saved in model.sav do not match tel_churn.csv.\n"
            "Run model_training.py again using this tel_churn.csv, then restart app.py."
        )

expected_count = getattr(model, "n_features_in_", None)
if expected_count is not None and expected_count != len(TRAINING_FEATURES):
    raise ValueError(
        f"Model expects {expected_count} features, but tel_churn.csv has "
        f"{len(TRAINING_FEATURES)} input features (excluding Churn). "
        "Retrain the model using the current tel_churn.csv."
    )

print("Training feature schema loaded.")
print("Machine learning model loaded successfully.")
print(f"Number of model features: {len(TRAINING_FEATURES)}")


# ---------------------------------------------------------------------
# 4. Input categories - must match the original EDA dataset values
# ---------------------------------------------------------------------

TENURE_LABELS = [f"{start} - {start + 11}" for start in range(1, 72, 12)]

CATEGORICAL_FIELDS = {
    "gender": {"Female", "Male"},
    "Partner": {"No", "Yes"},
    "Dependents": {"No", "Yes"},
    "PhoneService": {"No", "Yes"},
    "MultipleLines": {"No", "Yes", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"No", "Yes", "No internet service"},
    "OnlineBackup": {"No", "Yes", "No internet service"},
    "DeviceProtection": {"No", "Yes", "No internet service"},
    "TechSupport": {"No", "Yes", "No internet service"},
    "StreamingTV": {"No", "Yes", "No internet service"},
    "StreamingMovies": {"No", "Yes", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"No", "Yes"},
    "PaymentMethod": {
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    },
}


# ---------------------------------------------------------------------
# 5. Prepare one customer's data exactly like EDA.py
# ---------------------------------------------------------------------

def prepare_customer(form):
    """Build one row using the same columns and encoding as EDA.py."""

    required_fields = [
        "SeniorCitizen",
        "MonthlyCharges",
        "TotalCharges",
        "tenure",
        *CATEGORICAL_FIELDS.keys(),
    ]

    missing = [field for field in required_fields if not form.get(field)]
    if missing:
        raise ValueError("Please complete all fields: " + ", ".join(missing))

    try:
        senior_citizen = int(form["SeniorCitizen"])
        monthly_charges = float(form["MonthlyCharges"])
        total_charges = float(form["TotalCharges"])
        tenure = int(form["tenure"])
    except ValueError as exc:
        raise ValueError(
            "Senior Citizen and Tenure must be whole numbers. "
            "Monthly Charges and Total Charges must be valid numbers."
        ) from exc

    if senior_citizen not in (0, 1):
        raise ValueError("Senior Citizen must be 0 (No) or 1 (Yes).")

    if not 1 <= tenure <= 72:
        raise ValueError("Tenure must be between 1 and 72 months.")

    if monthly_charges < 0 or total_charges < 0:
        raise ValueError("Monthly Charges and Total Charges cannot be negative.")

    customer_values = {
        "SeniorCitizen": senior_citizen,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "tenure": tenure,
    }

    for field, allowed_values in CATEGORICAL_FIELDS.items():
        value = form[field].strip()
        if value not in allowed_values:
            raise ValueError(f"Invalid value selected for {field}: {value}")
        customer_values[field] = value

    customer = pd.DataFrame([customer_values])

    # Same tenure grouping as EDA.py:
    # bins = range(1, 80, 12), right=False
    customer["tenure_group"] = pd.cut(
        customer["tenure"],
        bins=range(1, 80, 12),
        right=False,
        labels=TENURE_LABELS,
    )

    # EDA.py drops customerID and tenure before pd.get_dummies().
    customer = customer.drop(columns=["tenure"])

    # Same one-hot encoding operation as EDA.py.
    customer_encoded = pd.get_dummies(customer)

    # Restore every feature in the exact order used for model training.
    # Missing categories become 0; unexpected categories cannot add columns.
    customer_encoded = customer_encoded.reindex(
        columns=TRAINING_FEATURES,
        fill_value=0,
    )

    # model_training.py converts X to float before fitting.
    customer_encoded = customer_encoded.astype(float)

    if customer_encoded.isna().any().any():
        raise ValueError("Prepared customer data contains missing values.")

    return customer_encoded


# ---------------------------------------------------------------------
# 6. Flask page and prediction
# ---------------------------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    probability = None
    error = None
    form_values = request.form if request.method == "POST" else {}

    if request.method == "POST":
        try:
            customer_features = prepare_customer(request.form)

            prediction = int(model.predict(customer_features)[0])

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(customer_features)[0]
                class_labels = list(model.classes_)

                if 1 in class_labels:
                    probability = round(
                        float(probabilities[class_labels.index(1)]) * 100, 2
                    )

            if prediction == 1:
                result = "This customer is likely to churn."
            else:
                result = "This customer is likely to continue using the service."

        except ValueError as exc:
            error = str(exc)
        except Exception as exc:
            traceback.print_exc()
            error = (
                "Prediction could not be completed. Check the VS Code terminal "
                f"for details. Error: {exc}"
            )

    return render_template(
        "home.html",
        result=result,
        probability=probability,
        error=error,
        form_values=form_values,
    )


# ---------------------------------------------------------------------
# 7. Run the Flask development server
# ---------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)
