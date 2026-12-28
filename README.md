# EduRiskDSS – Student Academic Risk Early-Warning DSS

Decision Support Systems group project, MSc Data Science, University of Europe for Applied Sciences.

**Team:** Abhinav Reddy Tirumala (Team Lead, Contact Person), Yash David Bedekar, Anshu Kumar Gatla, Pankaj Kailas Kumawat

EduRiskDSS helps academic advisors decide which students to contact first and with which intervention. It predicts the risk of failing early in the year, explains the main reasons, and recommends an action. The advisor makes the final decision.

## Structure

```
data/raw/          UCI Student Performance files
data/processed/    prepared data
notebooks/         analysis notebooks, run in order
src/               shared Python code (data loading, models, rules, evaluation)
app/               Streamlit advisor dashboard
reports/figures/   charts for the report and slides
reports/tables/    evaluation results
docs/              design diagrams and dashboard screenshots
tests/             automated checks
models/            trained models, created by run_all.py (not committed)
run_all.py         prepares data, trains, recommends and evaluates
```

## Setup

```bash
pip install -r requirements.txt
```

1. The two data files are already in `data/raw/`.
2. Build everything: `python run_all.py` (a few minutes), or `python run_all.py --fast` for only what the dashboard needs.
3. Start the dashboard: `python -m streamlit run app/dashboard.py`
4. Optional: run the checks with `python -m pytest -q`, or open the notebooks in order.

Shortcut: `start_windows.bat` (Windows) or `bash start_mac.command` (Mac) installs everything and opens the dashboard.

## Data source

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Licence: CC BY 4.0. The files are unchanged.

## Key decisions

- **Target:** fail = final grade G3 < 10 (out of 20).
- **No G2:** the second-period grade is almost the final grade, so using it gives no real early warning. Two versions are built: with G1 only, and with no grades at all.
- **Rows are enrolments, not students:** some students appear in both course files.

## Progress

- [x] Repo structure, data loading, target definition
- [x] 01 EDA run on real data
- [x] 02 Early-warning models
- [x] 03 SHAP reasons and intervention rules
- [x] 04 Evaluation
- [x] Advisor dashboard
- [x] Design diagrams
- [ ] Team decision: keep the 53 enrolments with G3 = 0 as fails?
- [ ] Final report
- [ ] Presentation slides
- [ ] AI Usage Declaration
