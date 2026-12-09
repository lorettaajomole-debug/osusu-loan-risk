#!/bin/bash
# Exports de-identified loan data for the loan default model.
# No names, phone numbers, guarantor details or free-text notes leave the database.
# Run from inside the Auriora Osusu app folder (it reads backend/.env for the database login):
#   bash ml-data/export_for_ml.sh
# Then copy loans.csv, schedule.csv and payments.csv into this repo's data/ folder.
set -e
cd "$(dirname "$0")"
set -a; source ../backend/.env; set +a
export PGPASSWORD="$DB_PASSWORD"
PSQL="psql -h ${DB_HOST:-localhost} -p ${DB_PORT:-5432} -U $DB_USER -d $DB_NAME -v ON_ERROR_STOP=1"

$PSQL -c "\copy (
  SELECT md5(borrower_id) AS loan_key,
         loan_amount, total_repayment, weekly_repayment, processing_fee, term_weeks,
         loan_start_date, loan_end_date, next_payment_due, status,
         amount_paid, outstanding_balance,
         md5(COALESCE(group_name,'')) AS group_key,
         (guarantor_name IS NOT NULL AND guarantor_name <> '') AS has_guarantor,
         (deactivated_at IS NOT NULL OR deleted_at IS NOT NULL) AS deactivated,
         created_at
  FROM borrowers
) TO 'loans.csv' WITH CSV HEADER"

$PSQL -c "\copy (
  SELECT md5(borrower_id) AS loan_key, due_date, amount_due, amount_paid, status, paid_date
  FROM repayment_schedule
) TO 'schedule.csv' WITH CSV HEADER"

$PSQL -c "\copy (
  SELECT md5(borrower_id) AS loan_key, installment_number, due_date, amount_due,
         amount_paid, payment_date, payment_method, status
  FROM payments
) TO 'payments.csv' WITH CSV HEADER"

echo; echo "Done. Summary:"
$PSQL -c "SELECT status, COUNT(*) FROM borrowers GROUP BY status ORDER BY 2 DESC"
wc -l *.csv
