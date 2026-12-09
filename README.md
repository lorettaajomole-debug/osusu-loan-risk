# Auriora Osusu: early-warning loan risk score

A risk score for Auriora Osusu's group loans, built and tested on the platform's own repayment records. It flags borrowers who are heading toward default early enough for a group leader to step in.

## Why a rule-based score and not a classifier (yet)

Osusu's loan book is young: 51 real loans issued between April and December 2026, with 42 now finished (repaid or defaulted). A machine-learning classifier trained on 16 defaults would memorise those loans, and any accuracy figure would mean little.

So this project has two parts:

1. **An early-warning score (in use now).** A 0–100 score built from repayment behaviour, with every point explained. The rules were fixed before checking them against outcomes, so the results below are not tuned to this data.
2. **A classifier pipeline (ready for later).** `train_classifier.py` builds the features and cross-validates a logistic regression. It refuses to train until there are at least 150 finished loans and 30 defaults.

## Data

- Source: Auriora Osusu's PostgreSQL database, exported by `export/export_for_ml.sh`. The Osusu app itself is private; this repository holds only the risk score.
- **De-identified:** no names, phone numbers, guarantor details or free-text notes are exported. Borrower and group IDs are replaced with hashes. The data files stay in a git-ignored `data/` folder and never leave the machine.
- 6 records marked Deleted or Deactivated were data-entry mistakes and are dropped.
- **Default** = any installment paid 30+ days after its due date, or still unpaid 30+ days after it (the standard "30 days past due" measure). This includes 12 borrowers from June 2026 who fell behind, cleared their balance in a single payment weeks late, and were then disqualified from borrowing again.

## How the score works

Scored on any date using only what was known that day:

| Signal | Points |
|---|---|
| Oldest unpaid installment overdue 3–6 / 7–13 / 14–29 / 30+ days | 10 / 25 / 40 / 60 |
| Each extra installment unpaid past the 3-day grace period | +10 (max 30) |
| Share of paid installments that came in 3+ days late | up to +20 |

Bands: **Low** below 25, **Watch** 25–49, **High** 50+.

## Results

Each finished loan was scored 14 and 21 days after it started. "Warning days" counts how long before a loan defaulted the score first reached High.

| 42 finished loans: 16 defaults, 26 repaid | Day 14 | Day 21 |
|---|---|---|
| Defaults flagged Watch or High | 5 of 16 | 15 of 16 |
| Defaults flagged High | 0 of 16 | 5 of 16 |
| Repaid loans wrongly flagged (Watch or High) | 0 of 26 | 0 of 26 |

- **15 of 16 defaults reached High before they defaulted**, typically 20 days before.
- **No false alarms:** none of the 26 repaid loans was flagged by day 21.
- **The one miss:** a borrower who paid four installments on time, then paid the last one 31 days late. Nothing earlier in the record pointed to trouble.

**Sensitivity check:** 12 of the 16 defaults come from one cohort of June 2026 loans. With that cohort removed (`--exclude-batch`), the score still flags 3 of 4 defaults by day 21, with no false alarms among the 26 repaid loans.

**Limits:** the counts are small, so treat them as a first check rather than a measured accuracy. In the June cohort, the first two installments were each paid exactly 7 days after the due date, which could mean their schedule started a week early. That would make those loans look riskier at days 14 and 21 than they were.

## Run it

```
pip install -r requirements.txt
python evaluate.py                     # uses data/ and today's date
python evaluate.py --exclude-batch     # sensitivity check without the June 2026 cohort
python train_classifier.py data 2026-12-09
```

`evaluate.py` also prints a watchlist of active loans with their current score and the reasons behind it.

## Next

- Show each active loan's score and reasons in the Osusu lending dashboard.
- Retrain with `train_classifier.py` once the loan book passes 150 finished loans and 30 defaults, and compare it with the rule-based score.
