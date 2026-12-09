"""Machine-learning classifier for loan default, ready for when Osusu has enough history.

It refuses to train until there are enough finished loans, because a model fitted on a
handful of defaults memorises them and reports accuracy that means nothing.

Usage: python train_classifier.py <data_dir> <as_of YYYY-MM-DD>
"""
import sys
import pandas as pd
from osusu_risk.data import load

MIN_DEFAULTS = 30
MIN_KNOWN_OUTCOMES = 150
CHECK_DAY = 21


def features(loans, inst):
    """One row per loan, using only what was knowable CHECK_DAY days after the loan started."""
    rows = []
    for _, L in loans.iterrows():
        t = L.loan_start_date + pd.Timedelta(days=CHECK_DAY)
        li = inst[(inst.loan_key == L.loan_key) & (inst.due_date <= t)]
        paid = li.status.eq("Paid") & (li.payment_date <= t)
        late = (li.payment_date - li.due_date).dt.days.where(paid)
        unpaid_days = (t - li.due_date).dt.days.where(~paid)
        rows.append({
            "loan_amount": L.loan_amount,
            "term_weeks": L.term_weeks,
            "repay_ratio": L.total_repayment / L.loan_amount,
            "fee_ratio": L.processing_fee / L.loan_amount,
            "weekly_share": L.weekly_repayment / L.loan_amount,
            "installments_due": len(li),
            "installments_missed": int((unpaid_days >= 3).sum()),
            "max_days_unpaid": float(unpaid_days.max()) if unpaid_days.notna().any() else 0.0,
            "mean_days_late_paid": float(late.mean()) if late.notna().any() else 0.0,
            "group": L.group_key,
        })
    return pd.DataFrame(rows)


def main(data_dir, as_of):
    loans, inst = load(data_dir, as_of)
    known = loans[loans.outcome_known]
    n_def, n_known = int(known.defaulted.sum()), len(known)
    print(f"Finished loans: {n_known} (need {MIN_KNOWN_OUTCOMES}); defaults: {n_def} (need {MIN_DEFAULTS})")
    if n_def < MIN_DEFAULTS or n_known < MIN_KNOWN_OUTCOMES:
        print("Not enough history to train a trustworthy model yet. Use the early-warning score (evaluate.py).")
        return

    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    X, y = features(known, inst), known.defaulted.astype(int).values
    num = [c for c in X.columns if c != "group"]
    model = Pipeline([
        ("prep", ColumnTransformer([("num", StandardScaler(), num),
                                    ("grp", OneHotEncoder(handle_unknown="ignore"), ["group"])])),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    p = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    print(f"5-fold ROC AUC: {roc_auc_score(y, p):.3f}   PR AUC: {average_precision_score(y, p):.3f} (base rate {y.mean():.2f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
