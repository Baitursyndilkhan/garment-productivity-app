import json

import joblib
import pandas as pd
import streamlit as st

import features  # noqa: F401  (the saved models call features.prepare)

st.set_page_config(page_title="Garment Productivity Predictor", page_icon="🧵", layout="wide")


@st.cache_resource
def load_models():
    return joblib.load("knn_model.joblib"), joblib.load("tree_model.joblib")


@st.cache_data
def load_data():
    df = pd.read_csv("garments_worker_productivity.csv")
    df["department"] = df["department"].str.strip().replace({"sweing": "sewing"})
    return df


@st.cache_data
def load_metrics():
    with open("metrics.json", encoding="utf-8") as f:
        return json.load(f)


knn_model, tree_model = load_models()
data = load_data()
metrics = load_metrics()
KNN_NAME, TREE_NAME, LR_NAME = ("KNN (k=7, distance)", "Decision Tree (depth 6, leaf 10)",
                                "Linear Regression (baseline)")

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Saturday", "Sunday"]
MONTHS = {"January": 1, "February": 2, "March": 3}

PRESETS = {
    "Example 1: normal sewing day": dict(
        department="sewing", day="Wednesday", quarter="Quarter2", team=3, month="February",
        targeted_productivity=0.80, smv=22.52, wip=1039, over_time=6840, incentive=90,
        idle_time=0.0, idle_men=0, no_of_style_change=0, no_of_workers=57),
    "Example 2: bad sewing day (style change + stoppage)": dict(
        department="sewing", day="Sunday", quarter="Quarter3", team=7, month="March",
        targeted_productivity=0.65, smv=30.10, wip=700, over_time=6000, incentive=0,
        idle_time=90.0, idle_men=25, no_of_style_change=1, no_of_workers=58),
    "Example 3: finishing team": dict(
        department="finishing", day="Monday", quarter="Quarter1", team=4, month="January",
        targeted_productivity=0.75, smv=3.94, wip=0, over_time=1440, incentive=0,
        idle_time=0.0, idle_men=0, no_of_style_change=0, no_of_workers=8),
}
DEFAULT = PRESETS["Example 1: normal sewing day"]
for key, value in DEFAULT.items():
    st.session_state.setdefault(key, value)


def apply_preset(name):
    for key, value in PRESETS[name].items():
        st.session_state[key] = value
    st.session_state.pop("result", None)


# ---------------------------------------------------------------- header
st.title("🧵 Garment Worker Productivity Predictor")
st.write(
    "This app predicts the **actual productivity** of a garment-factory team for one working day "
    "(0.80 = the team produced 80% of its expected output). Enter the day's details and press "
    "**Predict**: two models trained on the UCI garment dataset give their estimate."
)
st.caption("Team 27 · Introduction to Machine Learning · Sabitov Alifat, Baitursyn Adilkhan, Yelyubay Aruna")

tab_pred, tab1, tab2, tab3, tab4 = st.tabs(
    ["🔮 Predict", "Week 1 · Problem", "Week 2 · EDA & cleaning", "Week 3 · Models", "Week 4 · Conclusions"])

# ---------------------------------------------------------------- predict
with tab_pred:
    st.write("**Quick examples** (fill in all the inputs):")
    cols = st.columns(len(PRESETS))
    for col, name in zip(cols, PRESETS):
        col.button(name, on_click=apply_preset, args=(name,), width="stretch")

    st.subheader("Team and day")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.selectbox("Department", ["sewing", "finishing"], key="department")
    c2.selectbox("Day of week", DAYS, key="day", help="No Friday: it is the weekend in Bangladesh.")
    c3.selectbox("Week of month", [f"Quarter{i}" for i in range(1, 6)], key="quarter",
                 help="'quarter' in the dataset is the week of the month, not a year quarter.")
    c4.selectbox("Team number", list(range(1, 13)), key="team")
    c5.selectbox("Month (2015)", list(MONTHS), key="month")

    st.subheader("Work details")
    c1, c2, c3 = st.columns(3)
    c1.slider("Targeted productivity (set by management)", 0.05, 0.80, step=0.05,
              key="targeted_productivity")
    c1.number_input("SMV – standard minute value (task complexity)", 2.0, 60.0, step=0.5, key="smv")
    c1.number_input("Number of workers in the team", 2, 90, step=1, key="no_of_workers")
    c2.number_input("WIP – unfinished items waiting (0 for finishing)", 0, 25000, step=50, key="wip")
    c2.number_input("Overtime (minutes)", 0, 26000, step=60, key="over_time")
    c2.number_input("Incentive / bonus (BDT)", 0, 3600, step=5, key="incentive")
    c3.number_input("Idle time (minutes lost to stoppages)", 0.0, 300.0, step=5.0, key="idle_time")
    c3.number_input("Idle workers (during stoppages)", 0, 45, step=1, key="idle_men")
    c3.selectbox("Number of style changes", [0, 1, 2], key="no_of_style_change")

    if st.button("🔮 Predict", type="primary", width="stretch"):
        s = st.session_state
        row = pd.DataFrame([{
            "quarter": s.quarter, "department": s.department, "day": s.day, "team": s.team,
            "targeted_productivity": s.targeted_productivity, "smv": s.smv, "wip": s.wip,
            "over_time": s.over_time, "incentive": s.incentive, "idle_time": s.idle_time,
            "idle_men": s.idle_men, "no_of_style_change": s.no_of_style_change,
            "no_of_workers": s.no_of_workers, "month": MONTHS[s.month],
        }])
        st.session_state.result = (float(knn_model.predict(row)[0]),
                                   float(tree_model.predict(row)[0]),
                                   s.targeted_productivity)

    if "result" in st.session_state:
        knn_pred, tree_pred, target = st.session_state.result
        st.success(f"### Predicted productivity: {knn_pred:.2f}  ({knn_pred:.0%} of expected output)")
        r1, r2 = st.columns(2)
        with r1, st.container(border=True):
            st.metric("KNN (k=7) – main model", f"{knn_pred:.3f}",
                      delta=f"{knn_pred - target:+.2f} vs target {target:.2f}")
            st.caption("Best on our test set (R² 0.41). Best for days **similar to the ones "
                       "in the data** (same teams, same period).")
        with r2, st.container(border=True):
            st.metric("Decision Tree (depth 6)", f"{tree_pred:.3f}",
                      delta=f"{tree_pred - target:+.2f} vs target {target:.2f}")
            st.caption("Most stable model. Better for **forecasting future days**: on the "
                       "March-only test it kept R² 0.34 while KNN fell to 0.09.")
        gap = abs(knn_pred - tree_pred)
        if gap < 0.05:
            st.info(f"The two models agree (difference {gap:.2f}), so this prediction is more reliable.")
        else:
            st.warning(f"The models differ by {gap:.2f}. KNN copies similar past days; the tree "
                       "follows general rules, so this day is less typical.")
        verdict = "meet" if knn_pred >= target else "miss"
        st.write(f"The team is expected to **{verdict}** its target of {target:.2f}. "
                 "A typical prediction is off by about ±0.13 (test RMSE).")

# ---------------------------------------------------------------- week 1
with tab1:
    st.header("Week 1 · The problem")
    st.markdown("""
**Goal:** predict how productive a garment-factory team will be on a given day, so managers can
spot teams that are likely to miss their target and plan overtime, bonuses and staffing.

- **Task type:** regression – the target `actual_productivity` is a continuous number (0.23 – 1.12).
- **Dataset:** UCI ML Repository #597, *Productivity Prediction of Garment Employees* – a garment
  factory in Bangladesh, January – March 2015.
- **Size:** 1,197 rows × 15 columns. **One row = one team on one day.**
- **Hypothesis:** the management target, incentives and stoppages (idle time, style changes)
  drive productivity.

| Role | Team member |
|---|---|
| EDA Lead | Sabitov Alifat |
| Modelling Lead | Baitursyn Adilkhan |
| Report & Presentation Lead | Yelyubay Aruna |
""")
    st.subheader("Features")
    st.markdown("""
| Feature | Meaning |
|---|---|
| quarter | week of the month (Quarter1–5) |
| department | sewing or finishing |
| day | day of the week (no Friday) |
| team | team number 1–12 |
| targeted_productivity | target set by management |
| smv | standard minute value = task complexity |
| wip | work in progress = unfinished items in the line |
| over_time | overtime in minutes |
| incentive | bonus in BDT |
| idle_time / idle_men | time and workers lost to stoppages |
| no_of_style_change | product style changes (0–2) |
| no_of_workers | team size |
""")

# ---------------------------------------------------------------- week 2
with tab2:
    st.header("Week 2 · EDA and preprocessing")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(data):,}")
    c2.metric("Mean productivity", f"{data['actual_productivity'].mean():.3f}")
    c3.metric("Missing wip", "506 (42%)")
    st.markdown("""
**Cleaning**
1. **Department labels:** 3 labels for 2 departments (`sweing` typo, `finishing` with a trailing
   space) → fixed to `sewing` (691) and `finishing` (506).
2. **Missing `wip`:** all 506 missing values are in **finishing**, which has no queue of
   unfinished items → filled with **0** (structurally missing, a mean would invent fake data).
3. **Outliers (IQR):** kept – they are real events (stoppages, big bonuses). Their effect is
   reduced with `log1p` and scaling.
4. **Date** → new feature `month`, then dropped.

**Feature engineering:** `month`, `incentive_per_worker = incentive / no_of_workers`;
`log1p` on incentive, incentive_per_worker, wip, idle_time; one-hot encoding of department,
day, quarter, team; StandardScaler inside a Pipeline (no data leakage).

**Key findings:** `targeted_productivity` has the strongest correlation (+0.42);
style changes (−0.21) and idle workers (−0.18) are negative; `smv` and `no_of_workers` are
highly correlated (0.91, multicollinearity).
""")
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Average productivity by department**")
        st.bar_chart(data.groupby("department")["actual_productivity"].mean())
    with c2:
        st.write("**Incentive is non-linear** (average productivity by bonus size)")
        bins = pd.cut(data["incentive"], [-1, 0, 30, 100, 10_000],
                      labels=["0", "1–30", "31–100", ">100"])
        st.bar_chart(data.groupby(bins, observed=True)["actual_productivity"].mean())
    st.caption("Small bonuses go with *lower* productivity and big bonuses with much higher – "
               "a straight line can't follow this, a tree can.")

# ---------------------------------------------------------------- week 3
with tab3:
    st.header("Week 3 · Modelling")
    m = metrics["models"]
    table = pd.DataFrame({
        name: {
            "Test RMSE": round(r["test_rmse"], 4), "Test MAE": round(r["test_mae"], 4),
            "Test R²": round(r["test_r2"], 3),
            "5-fold CV R²": f"{r['cv_r2_mean']:.3f} ± {r['cv_r2_std']:.3f}",
            "Train R²": round(r["train_r2"], 3),
            "Time split R² (train Jan–Feb, test Mar)": round(r["time_split_r2"], 3),
        } for name, r in m.items()
    }).T
    st.dataframe(table, width="stretch")
    st.caption(f"80/20 split with random_state=42 ({metrics['n_train']} train / "
               f"{metrics['n_test']} test rows). Tuned with GridSearchCV + 5-fold CV.")
    st.markdown("""
**Why two models in the app?**
- **KNN (k=7, distance-weighted)** has the best test R² (0.41) and RMSE (0.125, about 10% lower
  than the baseline). The same 12 teams repeat similar work every day, so averaging the 7 most
  similar past days works well.
- **Decision Tree (max_depth=6, min_samples_leaf=10)** is close behind, has the lowest MAE, the
  most stable CV (std 0.030) and is easy to explain. When we trained on Jan–Feb and tested on
  March, the **tree kept R² 0.34 while KNN fell to 0.09** – so for future days the tree is safer.
- **Linear Regression** (baseline, R² 0.26) can't follow non-linear effects and breaks on the
  time split (it never saw month = 3).
""")
    st.write("**Decision Tree – feature importance**")
    st.bar_chart(pd.Series(metrics["tree_importance"]).head(8), horizontal=True)

# ---------------------------------------------------------------- week 4
with tab4:
    st.header("Week 4 · Conclusions")
    st.markdown("""
**What the model does well**
- Explains about **41%** of the variation in daily productivity with RMSE ≈ 0.125, clearly
  better than the baseline (0.26).
- Accurate on normal sewing days (MAE ≈ 0.05) and captures non-linear effects such as incentives.

**Limitations**
- Very bad days (< 0.5) are badly over-predicted (MAE ≈ 0.21): their causes – breakdowns,
  absences, missing materials – are **not in the data**.
- Finishing is harder to predict (MAE 0.137 vs 0.053 for sewing).
- Only 3 months from one factory; a random split lets KNN find a "twin" day of the same team,
  which is why it drops on the time-based test.
- CV scores are slightly optimistic (tuned and scored on the same folds → nested CV would fix it).

**Future work:** lag features (yesterday's productivity, 7-day average), more months of data,
try SVR / ensembles, nested cross-validation.

**Answer to the hypothesis:** partly correct – the management target is the strongest predictor
and incentives matter, but their effect is non-linear, not "more bonus = more productivity".
""")
