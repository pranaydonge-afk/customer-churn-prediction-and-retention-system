from dataclasses import dataclass


@dataclass
class RetentionPlan:
    risk_tier: str              # "Low", "Medium", "High"
    priority_score: float       # Expected monthly revenue at risk
    primary_drivers: list[str]
    recommended_action: str
    offer_type: str
    estimated_monthly_cost: float
    expected_monthly_savings: float
    playbook_notes: str


def _drivers_from_inputs(customer: dict) -> list[str]:
    drivers = []
    if customer.get("Contract") == "Month-to-month":
        drivers.append("Month-to-month contract (no lock-in)")
    if int(customer.get("tenure", 0) or 0) <= 12:
        drivers.append("Early tenure (<= 12 months)")
    if customer.get("InternetService") == "Fiber optic":
        drivers.append("Fiber optic pricing/competition exposure")
    if customer.get("TechSupport") == "No":
        drivers.append("No TechSupport add-on")
    if customer.get("OnlineSecurity") == "No":
        drivers.append("No OnlineSecurity add-on")
    if customer.get("PaymentMethod") == "Electronic check":
        drivers.append("Electronic check (higher friction/churn)")
    if float(customer.get("MonthlyCharges", 0) or 0) >= 75:
        drivers.append("High monthly bill")
    return drivers[:3] or ["General behavioral / multi-factor risk"]


def build_retention_plan(
    customer: dict,
    churn_prob_pct: float,
    save_lift: float = 0.25,
) -> RetentionPlan:
    prob = max(0.0, min(1.0, float(churn_prob_pct) / 100.0))
    monthly = float(customer.get("MonthlyCharges", 0.0) or 0.0)
    contract = customer.get("Contract", "")

    if prob >= 0.65:
        risk_tier = "High"
    elif prob >= 0.35:
        risk_tier = "Medium"
    else:
        risk_tier = "Low"

    priority_score = round(prob * monthly, 2)
    drivers = _drivers_from_inputs(customer)

    if risk_tier == "Low":
        offer_type = "None (Organic)"
        action = "Standard check-in & loyalty accrual"
        cost = 0.0
        notes = "Keep in standard CRM cadence; avoid promotional discounting."
    elif contract == "Month-to-month" and monthly >= 70:
        offer_type = "Contract Migration Credit"
        action = "Offer 1-year contract with 10-15% bill credit or waived setup fee"
        cost = round(monthly * 0.12, 2)
        notes = "Lock term length before proposing base-price discounts."
    elif customer.get("TechSupport") == "No" or customer.get("OnlineSecurity") == "No":
        offer_type = "Bundle Trial"
        action = "60-day free trial of TechSupport / OnlineSecurity + proactive callback"
        cost = 8.0
        notes = "Address service support/value gaps first."
    elif customer.get("PaymentMethod") == "Electronic check":
        offer_type = "Auto-Pay Incentive"
        action = "One-time credit to switch to autopay (Bank/Credit card)"
        cost = 2.0
        notes = "Reduce billing friction and late-payment churn."
    else:
        offer_type = "Targeted Save Offer"
        action = "Retention specialist call + tailored loyalty perk"
        cost = round(monthly * 0.08, 2)
        notes = "Review usage and satisfaction on call."

    expected_savings = round(prob * save_lift * monthly, 2)

    return RetentionPlan(
        risk_tier=risk_tier,
        priority_score=priority_score,
        primary_drivers=drivers,
        recommended_action=action,
        offer_type=offer_type,
        estimated_monthly_cost=cost,
        expected_monthly_savings=expected_savings,
        playbook_notes=notes,
    )