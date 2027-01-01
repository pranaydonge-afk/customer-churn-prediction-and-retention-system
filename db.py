import os
import mysql.connector
from retention import RetentionPlan


def get_connection():
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", "280205"),
        database=os.getenv("MYSQL_DB", "telco_retention"),
    )


def log_retention_event(
    customer: dict,
    churn_prob_pct: float,
    plan: RetentionPlan,
    notes: str | None = None,
) -> int:
    prob_decimal = round(max(0.0, min(1.0, float(churn_prob_pct) / 100.0)), 4)
    monthly = float(customer.get("MonthlyCharges", 0.0) or 0.0)
    customer_id = customer.get("customerID") or customer.get("customer_id")
    drivers_str = ", ".join(plan.primary_drivers[:3])

    sql = """
        INSERT INTO retention_events (
            customer_id,
            churn_prob,
            risk_tier,
            monthly_charges,
            priority_score,
            primary_drivers,
            offer_type,
            estimated_cost,
            expected_savings,
            notes
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    params = (
        customer_id,
        prob_decimal,
        plan.risk_tier,
        monthly,
        plan.priority_score,
        drivers_str,
        plan.offer_type,
        plan.estimated_monthly_cost,
        plan.expected_monthly_savings,
        notes,
    )

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        conn.commit()
        return cur.lastrowid
    finally:
        cur.close()
        conn.close()


def fetch_call_queue(limit: int = 50):
    sql = """
        SELECT event_id, customer_id, churn_prob, risk_tier,
               monthly_charges, priority_score, primary_drivers, offer_type
        FROM retention_events
        WHERE risk_tier IN ('High', 'Medium')
          AND contacted = 0
        ORDER BY priority_score DESC
        LIMIT %s
    """
    conn = get_connection()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(sql, (limit,))
        return cur.fetchall()
    finally:
        cur.close()
        conn.close()


def record_outcome(
    event_id: int,
    channel: str,
    agent_name: str,
    outcome_status: str,
    offer_accepted: bool,
    actual_cost: float | None = None,
    retained_90d: int | None = None,
):
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO retention_outcomes
                (event_id, channel, agent_name, outcome_status, actual_cost)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (event_id, channel, agent_name, outcome_status, actual_cost),
        )
        cur.execute(
            """
            UPDATE retention_events
            SET contacted = 1,
                contacted_at = COALESCE(contacted_at, NOW()),
                offer_accepted = %s,
                retained_90d = COALESCE(%s, retained_90d)
            WHERE event_id = %s
            """,
            (1 if offer_accepted else 0, retained_90d, event_id),
        )
        conn.commit()
    finally:
        cur.close()
        conn.close()

def fetch_retention_analytics():
    conn = get_connection()

    try:
        cur = conn.cursor(dictionary=True)

        cur.execute("""
            SELECT
                COUNT(*) AS total_predictions,

                SUM(
                    CASE WHEN contacted = 1
                    THEN 1 ELSE 0 END
                ) AS contacted_customers,

                SUM(
                    CASE WHEN offer_accepted = 1
                    THEN 1 ELSE 0 END
                ) AS accepted_offers,

                SUM(
                    CASE WHEN retained_90d = 1
                    THEN 1 ELSE 0 END
                ) AS retained_customers,

                SUM(
                    CASE WHEN retained_90d IS NOT NULL
                    THEN 1 ELSE 0 END
                ) AS known_90d_outcomes

            FROM retention_events
        """)

        summary = cur.fetchone()

        cur.execute("""
            SELECT
                DATE_FORMAT(recorded_at, '%Y-%m') AS month,
                COUNT(*) AS total_contacts
            FROM retention_outcomes
            GROUP BY DATE_FORMAT(recorded_at, '%Y-%m')
            ORDER BY month
        """)

        monthly_data = cur.fetchall()

        return summary, monthly_data

    finally:
        cur.close()
        conn.close()