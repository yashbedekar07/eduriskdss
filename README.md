# EduRiskDSS – Student Academic Risk Early-Warning DSS

Decision Support Systems group project, MSc Data Science, University of Europe for Applied Sciences.

**Team:** Abhinav Reddy Tirumala (Team Lead, Contact Person), Yash David Bedekar, Anshu Kumar Gatla, Pankaj Kailas Kumawat

EduRiskDSS helps academic advisors decide which students to contact first and with which intervention. It predicts the risk of failing early in the year, explains the main reasons, and recommends an action. The advisor makes the final decision.

## Structure

```
data/raw/          UCI files go here (not committed)
data/processed/    prepared data
notebooks/         analysis notebooks, run in order
src/               shared Python code (data loading, models, rules)
app/               Streamlit advisor dashboard
reports/figures/   charts for the report and slides
```

## Setup

```bash
pip install -r requirements.txt
```

1. Download the dataset: https://archive.ics.uci.edu/dataset/320/student+performance
2. Unzip it and copy `student-mat.csv` and `student-por.csv` into `data/raw/`.
3. Open `notebooks/01_data_setup_and_eda.ipynb` and run all cells.

## Key decisions

- **Target:** fail = final grade G3 < 10 (out of 20).
- **No G2:** the second-period grade is almost the final grade, so using it gives no real early warning. Two versions are built: with G1 only, and with no grades at all.
- **Rows are enrolments, not students:** some students appear in both course files.

## Progress

- [x] Repo structure, data loading, target definition
- [x] 01 EDA run on real data
- [ ] 02 Early-warning models
- [ ] 03 SHAP reasons and intervention rules
- [ ] Dashboard hand-off
