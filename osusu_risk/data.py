"""Load the de-identified export and build per-installment timelines and outcome labels."""
from pathlib import Path
import pandas as pd

DEFAULT_DAYS = 30          # an installment 30+ days overdue = default
EXCLUDE_STATUSES = {"Deleted", "Deactivated"}  # data-entry mistakes, not real loans


def load(data_dir, as_of):
    data_dir = Path(data_dir)
    as_of = pd.Timestamp(as_of)
    loans = pd.read_csv(data_dir / "loans.csv", parse_dates=["loan_start_date", "loan_end_date"])
    inst = pd.read_csv(data_dir / "payments.csv", parse_dates=["due_date", "payment_date"])

    loans = loans[~loans.status.isin(EXCLUDE_STATUSES)].copy()
    inst = inst[inst.loan_key.isin(loans.loan_key)].copy()
    inst = inst.sort_values(["loan_key", "installment_number"]).reset_index(drop=True)

    # Days overdue reached by each installment, as far as we can see on `as_of`.
    paid = inst.status.eq("Paid")
    end = inst.payment_date.where(paid, as_of)
    inst["days_overdue"] = (end - inst.due_date).dt.days.clip(lower=0)
    inst.loc[inst.due_date > as_of, "days_overdue"] = 0
    inst["default_date"] = inst.due_date + pd.Timedelta(days=DEFAULT_DAYS)
    inst.loc[inst.days_overdue < DEFAULT_DAYS, "default_date"] = pd.NaT

    out = inst.groupby("loan_key").agg(defaulted=("days_overdue", lambda s: (s >= DEFAULT_DAYS).any()),
                                       default_date=("default_date", "min"))
    loans = loans.merge(out, left_on="loan_key", right_index=True, how="left")
    loans["defaulted"] = loans.defaulted.fillna(False).astype(bool)
    # Outcome is known if the loan defaulted or was fully repaid; active loans in good standing are still open.
    loans["outcome_known"] = loans.defaulted | loans.status.eq("Completed")
    return loans.reset_index(drop=True), inst
