"""Check the score against what actually happened.

Usage: python evaluate.py [data_dir] [as_of YYYY-MM-DD] [--exclude-batch]
Defaults: data_dir=data, as_of=today.
--exclude-batch drops the June 2026 cohort (12 loans settled late in one payment) as a sensitivity check.
"""
import sys, json
import pandas as pd
from osusu_risk.data import load
from osusu_risk.score import score_loan

CHECK_DAYS = (14, 21)   # score each loan 2 and 3 weeks after it starts


def june_batch(loans, inst):
    """The 12 June 2026 loans whose last 3+ installments were all recorded as paid on 8 Aug 2026.
    Their lateness may be real, or the payments may have been entered in one batch."""
    on_aug8 = inst[inst.payment_date.eq(pd.Timestamp("2026-08-08"))].groupby("loan_key").size()
    return set(on_aug8[on_aug8 >= 3].index)


def first_high_date(li, start, until):
    for d in pd.date_range(start, until):
        if score_loan(li, d)[0] >= 50:
            return d
    return pd.NaT


def run(data_dir, as_of, exclude_batch=False):
    as_of = pd.Timestamp(as_of)
    loans, inst = load(data_dir, as_of)
    batch = june_batch(loans, inst)
    if exclude_batch:
        loans = loans[~loans.loan_key.isin(batch)]
    known = loans[loans.outcome_known]

    rows = []
    for _, L in known.iterrows():
        li = inst[inst.loan_key == L.loan_key]
        row = dict(defaulted=L.defaulted)
        for day in CHECK_DAYS:
            row[f"band_{day}"] = score_loan(li, L.loan_start_date + pd.Timedelta(days=day))[1]
        row["lead_days"] = None
        if L.defaulted:
            fh = first_high_date(li, L.loan_start_date, L.default_date)
            row["lead_days"] = (L.default_date - fh).days if pd.notna(fh) else None
        rows.append(row)
    r = pd.DataFrame(rows)

    def rate(mask, of):
        return f"{int(mask.sum())}/{int(of.sum())}"
    d, g = r.defaulted, ~r.defaulted
    leads = r.lead_days.dropna()
    res = {
        "scenario": "June batch excluded" if exclude_batch else "June batch counted as real",
        "loans_in_data": int(len(loans)), "outcome_known": int(len(known)),
        "defaults": int(d.sum()), "repaid": int(g.sum()),
    }
    for day in CHECK_DAYS:
        b = r[f"band_{day}"]
        high, flagged = b.eq("High"), b.isin(["High", "Watch"])
        res[f"day{day}"] = {
            "defaults_high": rate(high & d, d), "defaults_watch_or_high": rate(flagged & d, d),
            "repaid_high": rate(high & g, g), "repaid_watch_or_high": rate(flagged & g, g),
        }
    res["defaults_reaching_high_before_default"] = f"{int((leads > 0).sum())}/{int(d.sum())}"
    res["warning_days_before_default"] = sorted(int(x) for x in leads)

    watch = []
    for _, L in loans[loans.status.eq("Active")].iterrows():
        s, b, why = score_loan(inst[inst.loan_key == L.loan_key], as_of)
        watch.append(dict(loan=L.loan_key[:8], amount=int(L.loan_amount), score=s, band=b, why="; ".join(why)))
    res["active_watchlist"] = sorted(watch, key=lambda x: -x["score"])
    return res


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_dir = args[0] if args else "data"
    as_of = args[1] if len(args) > 1 else pd.Timestamp.today().strftime("%Y-%m-%d")
    print(json.dumps(run(data_dir, as_of, "--exclude-batch" in sys.argv), indent=2, default=str))
