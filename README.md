# airtel-care-capstone
## How to run

Python 3.12 or newer. Run every command from the repository root, in this order:

```
pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python build_db.py
python run_queries.py
python -c "import shutil; shutil.copy('outputs/sql_q09_features.csv','outputs/subscriber_features.csv')"
python part_b_reconcile.py
python part_c_stats.py
python -m pytest -q tests/test_charts.py > outputs/pytest_charts.txt
python part_d_model.py
python part_e_extract.py
python rag.py
python guards.py
python -m pytest -q tests/test_app.py > outputs/pytest_app.txt
python part_e_queue.py
```

### A-1
### A-1

The three audit findings that would distort a churn model the most are:
1. the duplicate rows, 
2. the impossible values
3. the missing values. 
-> The 30 exact duplicates and 20 stale key duplicates (`exact_duplicate_rows` and `key_duplicate_rows_after_exact` in `audit_report.csv`) would count the same subscriber more than once, and the stale copies carry old monthly charges, so the model would learn from wrong feature values and repeated labels, and copies of one subscriber could land in both the training and test sets and inflate the scores. 
-> The 8 non-positive charges and 6 out-of-range tenures (including values such as 999 and 480 months) are impossible, and extreme numbers like these would drag the learned effect of charges and tenure away from the truth. 
-> The 90 missing tenure values and 60 missing charges matter because these are two of the strongest churn drivers (coefficients of -0.43 and +0.90 in `lr_coefficients.csv`), so dropping those rows or filling them carelessly would hide the real pattern. 
-> Cleaning all three first leaves one honest row per subscriber with believable values, which is what the model needs.

### A-2
### A-2

a)I imputed `monthly_charges_inr` with the median of the same `plan_id`. In `imputation_experiment.csv` the mean absolute error over the 200 hidden charges was INR 50.25 for `plan_median`, INR 187.15 for `global_median` and INR 194.38 for `global_mean`. 
b)Choosing a global value instead of the plan median would have cost about INR 137 to INR 144 more error for every imputed subscriber, because the plans range in price from INR 299 to INR 1,199 and one overall figure is wrong for almost every plan. A wrong charge also matters beyond the single column, since monthly charges is one of the strongest churn predictors. 
c)The choice I rejected would be better when the plan field is unreliable, or when some plans have only a handful of subscribers, because a median from so few rows is unstable and the global median would be the safer guess.
