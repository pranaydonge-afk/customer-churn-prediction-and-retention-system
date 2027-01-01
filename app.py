
from pathlib import Path
import pickle
import traceback

import pandas as pd
from flask import Flask, redirect, render_template, request, url_for

from db import (
    fetch_call_queue,
    log_retention_event,
    record_outcome,
    fetch_retention_analytics,
)

from retention import build_retention_plan


# ============================================================
# 1. Paths and Flask configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.sav"
DATA_PATH = BASE_DIR / "tel_churn.csv"
TEMPLATE_DIR = BASE_DIR / "templates"

app = Flask(__name__, template_folder=str(TEMPLATE_DIR))


# ============================================================
# 2. Check required files
# ============================================================

for required_file in (MODEL_PATH, DATA_PATH):

    if not required_file.is_file():
        raise FileNotFoundError(
            f"Required file not found:\n{required_file}\n"
            "Keep app.py, model.sav and tel_churn.csv in the same project folder."
        )


for template_name in ("home.html", "queue.html", "analytics.html"):

    if not (TEMPLATE_DIR / template_name).is_file():
        raise FileNotFoundError(
            f"HTML template not found:\n{TEMPLATE_DIR / template_name}\n"
            f"Create {template_name} inside the templates folder."
        )


# ============================================================
# 3. Load training features and saved model
# ============================================================

training_data = pd.read_csv(DATA_PATH)

training_data = training_data.loc[
    :,
    ~training_data.columns.astype(str).str.startswith("Unnamed:")
]

if "Churn" not in training_data.columns:

    raise ValueError(
        "tel_churn.csv must contain the target column 'Churn'. "
        f"Columns found: {training_data.columns.tolist()}"
    )


TRAINING_FEATURES = training_data.drop(
    columns=["Churn"]
).columns.tolist()


with MODEL_PATH.open("rb") as model_file:
    model = pickle.load(model_file)


model_feature_names = getattr(
    model,
    "feature_names_in_",
    None
)


if model_feature_names is not None:

    if list(model_feature_names) != TRAINING_FEATURES:

        raise ValueError(
            "The feature columns saved in model.sav do not match tel_churn.csv.\n"
            "Run model_training.py again using this tel_churn.csv."
        )


expected_count = getattr(
    model,
    "n_features_in_",
    None
)


if expected_count is not None:

    if expected_count != len(TRAINING_FEATURES):

        raise ValueError(
            f"Model expects {expected_count} features, but tel_churn.csv has "
            f"{len(TRAINING_FEATURES)} input features."
        )


print("Training feature schema loaded.")
print("Machine learning model loaded successfully.")
print(f"Number of model features: {len(TRAINING_FEATURES)}")


# ============================================================
# 4. Input categories
# ============================================================

TENURE_LABELS = [
    f"{start} - {start + 11}"
    for start in range(1, 72, 12)
]


CATEGORICAL_FIELDS = {

    "gender": {"Female", "Male"},

    "Partner": {"No", "Yes"},

    "Dependents": {"No", "Yes"},

    "PhoneService": {"No", "Yes"},

    "MultipleLines": {
        "No",
        "Yes",
        "No phone service"
    },

    "InternetService": {
        "DSL",
        "Fiber optic",
        "No"
    },

    "OnlineSecurity": {
        "No",
        "Yes",
        "No internet service"
    },

    "OnlineBackup": {
        "No",
        "Yes",
        "No internet service"
    },

    "DeviceProtection": {
        "No",
        "Yes",
        "No internet service"
    },

    "TechSupport": {
        "No",
        "Yes",
        "No internet service"
    },

    "StreamingTV": {
        "No",
        "Yes",
        "No internet service"
    },

    "StreamingMovies": {
        "No",
        "Yes",
        "No internet service"
    },

    "Contract": {
        "Month-to-month",
        "One year",
        "Two year"
    },

    "PaperlessBilling": {"No", "Yes"},

    "PaymentMethod": {
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    },
}


# ============================================================
# 5. Prepare customer data
# ============================================================

def prepare_customer(form):

    """Build one encoded row and return encoded and raw data."""

    required_fields = [
        "SeniorCitizen",
        "MonthlyCharges",
        "TotalCharges",
        "tenure",
        *CATEGORICAL_FIELDS.keys(),
    ]

    missing = [
        field
        for field in required_fields
        if not form.get(field)
    ]

    if missing:

        raise ValueError(
            "Please complete all fields: " + ", ".join(missing)
        )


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

        raise ValueError(
            "Senior Citizen must be 0 (No) or 1 (Yes)."
        )


    if not 1 <= tenure <= 72:

        raise ValueError(
            "Tenure must be between 1 and 72 months."
        )


    if monthly_charges < 0 or total_charges < 0:

        raise ValueError(
            "Monthly Charges and Total Charges cannot be negative."
        )


    customer_values = {

        "SeniorCitizen": senior_citizen,

        "MonthlyCharges": monthly_charges,

        "TotalCharges": total_charges,

        "tenure": tenure,

    }


    customer_id = (
        form.get("customer_id") or ""
    ).strip()


    if customer_id:

        customer_values["customer_id"] = customer_id


    for field, allowed_values in CATEGORICAL_FIELDS.items():

        value = form[field].strip()

        if value not in allowed_values:

            raise ValueError(
                f"Invalid value selected for {field}: {value}"
            )

        customer_values[field] = value


    customer = pd.DataFrame([customer_values])


    customer["tenure_group"] = pd.cut(

        customer["tenure"],

        bins=range(1, 80, 12),

        right=False,

        labels=TENURE_LABELS,

    )


    customer = customer.drop(

        columns=[
            column
            for column in ("tenure", "customer_id")
            if column in customer.columns
        ]

    )


    customer_encoded = pd.get_dummies(customer)


    customer_encoded = customer_encoded.reindex(

        columns=TRAINING_FEATURES,

        fill_value=0,

    )


    customer_encoded = customer_encoded.astype(float)


    if customer_encoded.isna().any().any():

        raise ValueError(
            "Prepared customer data contains missing values."
        )


    return customer_encoded, customer_values


# ============================================================
# 6. Home page and churn prediction
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    probability = None
    retention_plan = None
    event_id = None
    db_warning = None
    error = None

    form_values = (
        request.form
        if request.method == "POST"
        else {}
    )


    if request.method == "POST":

        try:

            customer_features, customer_values = prepare_customer(
                request.form
            )


            prediction = int(
                model.predict(customer_features)[0]
            )


            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    customer_features
                )[0]

                class_labels = list(model.classes_)


                if 1 in class_labels:

                    probability = round(

                        float(
                            probabilities[class_labels.index(1)]
                        ) * 100,

                        2

                    )

            else:

                probability = (
                    100.0 if prediction == 1 else 0.0
                )


            if prediction == 1:

                result = "This customer is likely to churn."

            else:

                result = (
                    "This customer is likely to continue "
                    "using the service."
                )


            retention_plan = build_retention_plan(

                customer_values,

                probability if probability is not None else 0.0,

            )


            try:

                event_id = log_retention_event(

                    customer_values,

                    probability if probability is not None else 0.0,

                    retention_plan,

                )


            except Exception as exc:

                traceback.print_exc()

                db_warning = (
                    "Prediction shown, but MySQL logging failed: "
                    f"{exc}"
                )


        except ValueError as exc:

            error = str(exc)


        except Exception as exc:

            traceback.print_exc()

            error = (
                "Prediction could not be completed. "
                "Check the VS Code terminal for details. "
                f"Error: {exc}"
            )


    return render_template(

        "home.html",

        result=result,

        probability=probability,

        retention_plan=retention_plan,

        event_id=event_id,

        db_warning=db_warning,

        error=error,

        form_values=form_values,

    )


# ============================================================
# 7. Retention dashboard and call queue
# ============================================================

@app.route("/queue", methods=["GET"])
def queue():

    rows = []
    db_error = None

    stats = {

        "total": 0,

        "high": 0,

        "medium": 0,

        "revenue_at_risk": 0.0,

        "high_revenue": 0.0,

        "medium_revenue": 0.0,

    }


    try:

        rows = fetch_call_queue(limit=50)

        stats["total"] = len(rows)


        for row in rows:

            risk_tier = row.get("risk_tier")

            if risk_tier == "High":

                stats["high"] += 1

            elif risk_tier == "Medium":

                stats["medium"] += 1


            monthly_charges = float(
                row.get("monthly_charges") or 0
            )

            churn_probability = float(
                row.get("churn_prob") or 0
            )


            revenue = (
                monthly_charges * churn_probability
            )


            stats["revenue_at_risk"] += revenue


            if risk_tier == "High":

                stats["high_revenue"] += revenue

            elif risk_tier == "Medium":

                stats["medium_revenue"] += revenue


        stats["revenue_at_risk"] = round(
            stats["revenue_at_risk"], 2
        )

        stats["high_revenue"] = round(
            stats["high_revenue"], 2
        )

        stats["medium_revenue"] = round(
            stats["medium_revenue"], 2
        )


    except Exception as exc:

        traceback.print_exc()

        db_error = (
            "Could not load call queue from MySQL: "
            f"{exc}"
        )


    return render_template(

        "queue.html",

        rows=rows,

        db_error=db_error,

        stats=stats,

    )


# ============================================================
# 8. Record customer retention outcome
# ============================================================

@app.route("/outcomes/<int:event_id>", methods=["POST"])
def log_outcome_route(event_id: int):

    channel = request.form.get(
        "channel",
        "Call"
    )


    agent_name = (
        request.form.get("agent_name") or ""
    ).strip() or None


    outcome_status = request.form.get(
        "outcome_status",
        "Pending"
    )


    offer_accepted = (
        request.form.get("offer_accepted") == "1"
    )


    actual_cost_raw = (
        request.form.get("actual_cost") or ""
    ).strip()


    retained_raw = (
        request.form.get("retained_90d", "")
    ).strip()


    try:

        actual_cost = (
            float(actual_cost_raw)
            if actual_cost_raw
            else None
        )


        retained_90d = (
            int(retained_raw)
            if retained_raw in ("0", "1")
            else None
        )


        record_outcome(

            event_id=event_id,

            channel=channel,

            agent_name=agent_name,

            outcome_status=outcome_status,

            offer_accepted=offer_accepted,

            actual_cost=actual_cost,

            retained_90d=retained_90d,

        )


    except Exception as exc:

        traceback.print_exc()

        rows = []

        try:

            rows = fetch_call_queue(limit=50)

        except Exception:

            pass


        stats = {

            "total": len(rows),

            "high": sum(
                1 for row in rows
                if row.get("risk_tier") == "High"
            ),

            "medium": sum(
                1 for row in rows
                if row.get("risk_tier") == "Medium"
            ),

            "revenue_at_risk": 0.0,

            "high_revenue": 0.0,

            "medium_revenue": 0.0,

        }


        for row in rows:

            revenue = (
                float(row.get("monthly_charges") or 0)
                * float(row.get("churn_prob") or 0)
            )

            stats["revenue_at_risk"] += revenue

            if row.get("risk_tier") == "High":

                stats["high_revenue"] += revenue

            elif row.get("risk_tier") == "Medium":

                stats["medium_revenue"] += revenue


        for key in (
            "revenue_at_risk",
            "high_revenue",
            "medium_revenue"
        ):

            stats[key] = round(stats[key], 2)


        return render_template(

            "queue.html",

            rows=rows,

            db_error=(
                f"Failed to save outcome for event "
                f"#{event_id}: {exc}"
            ),

            stats=stats,

        )


    return redirect(url_for("queue"))


# ============================================================
# 9. Historical Retention Analytics
# ============================================================

@app.route("/analytics", methods=["GET"])
def analytics():

    error = None

    stats = {

        "total_predictions": 0,

        "contacted_customers": 0,

        "accepted_offers": 0,

        "retained_customers": 0,

        "known_90d_outcomes": 0,

        "retention_rate": 0.0,

        "offer_acceptance_rate": 0.0,

    }

    monthly_data = []


    try:

        summary, monthly_data = fetch_retention_analytics()


        if summary:

            for key in (

                "total_predictions",

                "contacted_customers",

                "accepted_offers",

                "retained_customers",

                "known_90d_outcomes",

            ):

                stats[key] = int(
                    summary.get(key) or 0
                )


        # Retention rate among customers with known 90-day outcomes
        if stats["known_90d_outcomes"] > 0:

            stats["retention_rate"] = round(

                stats["retained_customers"]
                / stats["known_90d_outcomes"] * 100,

                2

            )


        # Offer acceptance rate among contacted customers
        if stats["contacted_customers"] > 0:

            stats["offer_acceptance_rate"] = round(

                stats["accepted_offers"]
                / stats["contacted_customers"] * 100,

                2

            )


    except Exception as exc:

        traceback.print_exc()

        error = (
            f"Could not load analytics: {exc}"
        )


    return render_template(

        "analytics.html",

        stats=stats,

        monthly_data=monthly_data,

        error=error,

    )


# ============================================================
# 10. Run Flask application
# ============================================================

if __name__ == "__main__":

    app.run(debug=True)
