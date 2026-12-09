"""Transparent early-warning score (0-100). Uses only what was knowable on the scoring date.

Rules were fixed before looking at outcomes. With ~50 loans, tuning them to the data would overfit.
"""
import pandas as pd

GRACE_DAYS = 3
BANDS = [(50, "High"), (25, "Watch"), (0, "Low")]


def band(score):
    return next(name for cut, name in BANDS if score >= cut)


def score_loan(inst, as_of):
    """inst: installments of one loan. Returns (score, band, reasons)."""
    as_of = pd.Timestamp(as_of)
    due = inst[inst.due_date <= as_of]
    if due.empty:
        return 0, "Low", ["No installment due yet"]

    paid_by_then = due.status.eq("Paid") & (due.payment_date <= as_of)
    unpaid = due[~paid_by_then]
    overdue_days = (as_of - unpaid.due_date).dt.days
    missed = overdue_days[overdue_days >= GRACE_DAYS]

    score, reasons = 0, []
    worst = int(overdue_days.max()) if len(overdue_days) else 0
    for cut, pts in [(30, 60), (14, 40), (7, 25), (GRACE_DAYS, 10)]:
        if worst >= cut:
            score += pts
            reasons.append(f"Oldest unpaid installment is {worst} days overdue (+{pts})")
            break
    if len(missed) > 1:
        pts = min(10 * (len(missed) - 1), 30)
        score += pts
        reasons.append(f"{len(missed)} installments unpaid past grace (+{pts})")

    history = due[paid_by_then]
    if len(history):
        late_share = ((history.payment_date - history.due_date).dt.days >= GRACE_DAYS).mean()
        pts = round(20 * late_share)
        if pts:
            score += pts
            reasons.append(f"{late_share:.0%} of paid installments came in late (+{pts})")

    score = min(score, 100)
    return score, band(score), reasons or ["Paying on time"]
