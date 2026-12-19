import json

import altair as alt
import joblib
import pandas as pd
import streamlit as st

import features  # noqa: F401  (the saved models call features.prepare)

st.set_page_config(page_title="Line forecast · Garment productivity", page_icon="🧵",
                   layout="wide")

INDIGO, INK, THREAD, PAPER, MUTED = "#1F3A5F", "#1B2A41", "#F2B705", "#F5F7FA", "#5B6B82"
GOOD, BAD = "#2E7D4F", "#B23A3A"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="st-"], .stMarkdown, button, input, select, textarea {{
  font-family: 'IBM Plex Sans', system-ui, sans-serif; }}
h1, h2, h3, .cond {{ font-family: 'Barlow Condensed', sans-serif !important;
  letter-spacing: .2px; color: {INK}; }}
h1 {{ font-size: 2.9rem !important; font-weight: 700 !important; line-height: 1.02 !important;
  margin-bottom: .2rem !important; }}
h2 {{ font-size: 1.7rem !important; font-weight: 600 !important; }}
h3 {{ font-size: 1.25rem !important; font-weight: 600 !important; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
.lede {{ color: {MUTED}; font-size: 1.02rem; max-width: 62ch; margin: 0 0 1.2rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid #D5DCE6; }}
.stTabs [data-baseweb="tab"] {{ padding: 0 0 .4rem; }}
[data-testid="stTab"] p, .stTabs [data-baseweb="tab"] p {{ font-family: 'Barlow Condensed', sans-serif !important;
  font-size: 1.35rem !important; font-weight: 600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {THREAD}; height: 3px; }}
div.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {{ background: {INDIGO}; border: 0; border-radius: 4px;
  font-family: 'Barlow Condensed', sans-serif; font-size: 1.25rem; font-weight: 600;
  letter-spacing: .3px; padding: .45rem 0; }}
[data-testid="stBaseButton-primary"] p {{ font-family: 'Barlow Condensed', sans-serif !important;
  font-size: 1.3rem !important; font-weight: 600; }}
div.stButton > button[kind="primary"]:hover {{ background: #16304F; }}
div.stButton > button[kind="secondary"] {{ border-radius: 4px; border: 1px solid #C9D2DE;
  background: white; color: {INK}; text-align: left; justify-content: flex-start; }}
.group {{ font-family: 'Barlow Condensed', sans-serif; font-weight: 600; font-size: 1.15rem;
  color: {INDIGO}; border-bottom: 2px dashed #C9D2DE; padding-bottom: .15rem; margin: .6rem 0 .5rem; }}

/* the bundle ticket */
.ticket {{ background: white; border-radius: 6px; padding: 10px; position: relative;
  box-shadow: 0 1px 0 #D5DCE6, 0 10px 24px -14px rgba(31,58,95,.35); }}
.ticket .stitch {{ border: 2px dashed {INDIGO}; border-radius: 3px; padding: 16px 18px 14px; }}
.ticket .hole {{ position: absolute; top: 26px; right: 30px; width: 14px; height: 14px;
  border-radius: 50%; background: {PAPER}; box-shadow: inset 0 1px 2px rgba(0,0,0,.18); }}
.t-head {{ display: flex; gap: 18px; flex-wrap: wrap; color: {MUTED}; font-size: .82rem;
  margin-bottom: 10px; }}
.t-head b {{ display: block; color: {INK}; font-size: 1rem; font-weight: 600; }}
.t-label {{ color: {MUTED}; font-size: .9rem; }}
.t-big {{ font-family: 'Barlow Condensed', sans-serif; font-weight: 700; font-size: 5.6rem;
  line-height: .9; color: {INK}; }}
.t-pct {{ font-family: 'Barlow Condensed', sans-serif; font-size: 1.5rem; color: {MUTED};
  margin-left: 8px; }}
.gauge {{ position: relative; height: 12px; background: #E8EDF4; border-radius: 2px; margin: 16px 0 6px; }}
.gauge .fill {{ position: absolute; left: 0; top: 0; bottom: 0; background: {INDIGO}; border-radius: 2px; }}
.gauge .tgt {{ position: absolute; top: -6px; bottom: -6px; width: 3px; background: {THREAD}; }}
.g-scale {{ display: flex; justify-content: space-between; font-size: .75rem; color: {MUTED}; }}
.stamp {{ display: inline-block; margin-top: 14px; padding: 4px 12px; border: 2px solid;
  border-radius: 3px; font-family: 'Barlow Condensed', sans-serif; font-weight: 700;
  font-size: 1.15rem; transform: rotate(-2deg); }}
.rows {{ margin-top: 14px; border-top: 1px dashed #C9D2DE; }}
.row {{ display: flex; justify-content: space-between; align-items: baseline; padding: 8px 0;
  border-bottom: 1px dashed #C9D2DE; }}
.row .n {{ font-family: 'Barlow Condensed', sans-serif; font-size: 1.6rem; font-weight: 600; color: {INK}; }}
.row small {{ display: block; color: {MUTED}; font-size: .8rem; }}
.note {{ font-size: .88rem; color: {MUTED}; margin-top: 10px; }}
.empty {{ text-align: center; color: {MUTED}; padding: 48px 12px; }}
.empty .cond {{ font-size: 1.6rem; color: {INDIGO}; }}
.card {{ background: white; border: 1px solid #DCE2EA; border-radius: 6px; padding: 14px 16px; height: 100%; }}
.card h3 {{ margin-top: 0 !important; }}
.card p {{ color: #34445C; font-size: .93rem; margin-bottom: .4rem; }}
</style>
""", unsafe_allow_html=True)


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

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Saturday", "Sunday"]
MONTHS = {"January": 1, "February": 2, "March": 3}
PRESETS = {
    "Normal day": dict(
        department="sewing", day="Wednesday", quarter="Quarter2", team=3, month="February",
        targeted_productivity=0.80, smv=22.52, wip=1039, over_time=6840, incentive=90,
        idle_time=0.0, idle_men=0, no_of_style_change=0, no_of_workers=57),
    "Bad day": dict(
        department="sewing", day="Sunday", quarter="Quarter3", team=7, month="March",
        targeted_productivity=0.65, smv=30.10, wip=700, over_time=6000, incentive=0,
        idle_time=90.0, idle_men=25, no_of_style_change=1, no_of_workers=58),
    "Finishing": dict(
        department="finishing", day="Monday", quarter="Quarter1", team=4, month="January",
        targeted_productivity=0.75, smv=3.94, wip=0, over_time=1440, incentive=0,
        idle_time=0.0, idle_men=0, no_of_style_change=0, no_of_workers=8),
}
for key, value in PRESETS["Normal day"].items():
    st.session_state.setdefault(key, value)


def apply_preset(name):
    for key, value in PRESETS[name].items():
        st.session_state[key] = value
    st.session_state.pop("result", None)


# ------------------------------------------------------------------ header
st.markdown("# Will this team hit its target today?")
st.markdown(
    '<p class="lede">Enter one working day of a garment-factory team and press Predict. '
    "Two models trained on 1,197 real team-days from a factory in Bangladesh estimate the "
    "team's productivity: 0.80 means it makes 80% of its planned output.</p>",
    unsafe_allow_html=True)

tab_predict, tab_how = st.tabs(["Predict", "How it works"])

# ------------------------------------------------------------------ predict
with tab_predict:
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        st.markdown('<div class="group">Start from an example</div>', unsafe_allow_html=True)
        pc = st.columns(3)
        for col, name in zip(pc, PRESETS):
            col.button(name, on_click=apply_preset, args=(name,), width="stretch")

        st.markdown('<div class="group">Team and day</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.selectbox("Department", ["sewing", "finishing"], key="department")
        b.selectbox("Team", list(range(1, 13)), key="team")
        c.selectbox("Day", DAYS, key="day", help="No Friday: it's the weekend in Bangladesh.")
        a, b, c = st.columns(3)
        a.selectbox("Week of month", [f"Quarter{i}" for i in range(1, 6)], key="quarter",
                    format_func=lambda q: f"Week {q[-1]}")
        b.selectbox("Month (2015)", list(MONTHS), key="month")
        c.selectbox("Style changes", [0, 1, 2], key="no_of_style_change")

        st.markdown('<div class="group">Plan and workload</div>', unsafe_allow_html=True)
        st.slider("Target set by management", 0.05, 0.80, step=0.05, key="targeted_productivity")
        a, b = st.columns(2)
        a.number_input("Workers in the team", 2, 90, step=1, key="no_of_workers")
        b.number_input("Task complexity (SMV, minutes)", 2.0, 60.0, step=0.5, key="smv")
        a.number_input("Unfinished items in line (WIP)", 0, 25000, step=50, key="wip",
                       help="Finishing has no queue, so use 0.")
        b.number_input("Overtime (minutes)", 0, 26000, step=60, key="over_time")
        a.number_input("Bonus for the team (BDT)", 0, 3600, step=5, key="incentive")

        st.markdown('<div class="group">Stoppages</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        a.number_input("Minutes lost", 0.0, 300.0, step=5.0, key="idle_time")
        b.number_input("Workers standing idle", 0, 45, step=1, key="idle_men")

    with right:
        if st.button("Predict", type="primary", width="stretch"):
            s = st.session_state
            row = pd.DataFrame([{
                "quarter": s.quarter, "department": s.department, "day": s.day, "team": s.team,
                "targeted_productivity": s.targeted_productivity, "smv": s.smv, "wip": s.wip,
                "over_time": s.over_time, "incentive": s.incentive, "idle_time": s.idle_time,
                "idle_men": s.idle_men, "no_of_style_change": s.no_of_style_change,
                "no_of_workers": s.no_of_workers, "month": MONTHS[s.month],
            }])
            st.session_state.result = dict(
                knn=float(knn_model.predict(row)[0]), tree=float(tree_model.predict(row)[0]),
                target=s.targeted_productivity, team=s.team, dept=s.department,
                day=s.day, month=s.month, week=s.quarter[-1])

        r = st.session_state.get("result")
        if not r:
            st.markdown(f"""
<div class="ticket"><div class="stitch"><div class="empty">
<div class="cond">No ticket yet</div>
Fill in the day on the left, or pick an example, then press Predict.
</div></div></div>""", unsafe_allow_html=True)
        else:
            knn, tree, target = r["knn"], r["tree"], r["target"]
            on_target = knn >= target
            colour = GOOD if on_target else BAD
            stamp = "On target" if on_target else "Below target"
            scale = 1.15
            gap = abs(knn - tree)
            agree = ("Both models agree, so this forecast is solid." if gap < 0.05 else
                     f"The models are {gap:.2f} apart: this day is unusual. KNN copies similar "
                     "past days, the tree applies general rules.")
            st.markdown(f"""
<div class="ticket"><span class="hole"></span><div class="stitch">
<div class="t-head">
  <span>Team<b>{r['team']:02d}</b></span><span>Department<b>{r['dept'].title()}</b></span>
  <span>Day<b>{r['day'][:3]}, week {r['week']}</b></span><span>Month<b>{r['month'][:3]} 2015</b></span>
</div>
<div class="t-label">Forecast productivity</div>
<div><span class="t-big">{knn:.2f}</span><span class="t-pct">{knn:.0%} of plan</span></div>
<div class="gauge"><div class="fill" style="width:{min(knn / scale, 1) * 100:.1f}%"></div>
  <div class="tgt" style="left:{target / scale * 100:.1f}%"></div></div>
<div class="g-scale"><span>0</span><span>target {target:.2f} (yellow line)</span><span>1.15</span></div>
<span class="stamp" style="color:{colour};border-color:{colour}">{stamp}</span>
<div class="rows">
  <div class="row"><span>KNN, 7 neighbours<small>Main model. Best for days like the ones in the data.</small></span>
    <span class="n">{knn:.3f}</span></div>
  <div class="row"><span>Decision tree, depth 6<small>Safer for forecasting future months.</small></span>
    <span class="n">{tree:.3f}</span></div>
</div>
<div class="note">{agree} Typical error is about ±0.13.</div>
</div></div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ how it works
with tab_how:
    m = metrics["models"]
    KNN, TREE, LR = "KNN (k=7, distance)", "Decision Tree (depth 6, leaf 10)", "Linear Regression (baseline)"

    st.markdown("## What moves the forecast")
    st.markdown(
        '<p class="lede">How much each input drives the decision tree\'s splits. '
        "The management target matters most, then the bonus and how complex the task is.</p>",
        unsafe_allow_html=True)
    nice = {"targeted_productivity": "Target set by management", "incentive": "Bonus (BDT)",
            "smv": "Task complexity (SMV)", "no_of_workers": "Workers in team",
            "department": "Department", "quarter": "Week of month", "team": "Team",
            "wip": "Unfinished items (WIP)", "idle_men": "Workers idle", "over_time": "Overtime",
            "day": "Day", "idle_time": "Minutes lost", "month": "Month",
            "incentive_per_worker": "Bonus per worker", "no_of_style_change": "Style changes"}
    imp = (pd.Series(metrics["tree_importance"]).rename(index=nice).reset_index()
           .set_axis(["feature", "importance"], axis=1).head(8))
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        st.altair_chart(
            alt.Chart(imp).mark_bar(color=INDIGO, cornerRadiusEnd=2).encode(
                x=alt.X("importance:Q", title="Share of the tree's decisions", axis=alt.Axis(format="%")),
                y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220, labelFontSize=12)),
                tooltip=["feature", alt.Tooltip("importance:Q", format=".1%")],
            ).properties(height=280), width="stretch")
    with c2:
        bins = pd.cut(data["incentive"], [-1, 0, 30, 100, 10_000],
                      labels=["No bonus", "1–30", "31–100", "Over 100"])
        inc = data.groupby(bins, observed=True)["actual_productivity"].mean().reset_index()
        inc.columns = ["bonus", "productivity"]
        st.altair_chart(
            alt.Chart(inc).mark_bar(color=THREAD, cornerRadiusEnd=2).encode(
                x=alt.X("bonus:N", sort=None, title="Bonus for the team (BDT)"),
                y=alt.Y("productivity:Q", title="Average productivity", scale=alt.Scale(domain=[0, 1])),
                tooltip=["bonus", alt.Tooltip("productivity:Q", format=".2f")],
            ).properties(height=250), width="stretch")
        st.caption("The bonus effect isn't a straight line: small bonuses go with lower "
                   "productivity and big ones with much higher. A tree or KNN can follow that, "
                   "linear regression can't.")

    st.markdown("## Two models, two jobs")
    a, b, c = st.columns(3, gap="medium")
    a.markdown(f"""<div class="card"><h3>KNN, 7 neighbours</h3>
<p>Finds the 7 most similar past team-days and averages them, giving closer days more weight.
The same 12 teams repeat similar work, so this works well.</p>
<p><b>Test R² {m[KNN]['test_r2']:.2f}</b> · error ±{m[KNN]['test_rmse']:.3f}. Used as the main forecast.</p></div>""",
               unsafe_allow_html=True)
    b.markdown(f"""<div class="card"><h3>Decision tree, depth 6</h3>
<p>Learns if-then rules such as "target ≥ 0.75 and bonus over 70". Depth is limited to 6 and
each leaf needs 10 days, so it doesn't memorise the data.</p>
<p><b>Test R² {m[TREE]['test_r2']:.2f}</b>, the most stable in cross-validation and the best on
future months.</p></div>""", unsafe_allow_html=True)
    c.markdown(f"""<div class="card"><h3>Linear regression</h3>
<p>Our baseline: one straight-line weight per input. It can't follow the bonus curve or the
differences between departments.</p>
<p><b>Test R² {m[LR]['test_r2']:.2f}</b>. Not used in the app.</p></div>""", unsafe_allow_html=True)

    st.markdown("## How good is it")
    st.markdown(
        '<p class="lede">R² is the share of day-to-day variation the model explains (1 is '
        "perfect). RMSE and MAE are the typical error in productivity points. "
        "\"Future months\" trains on January–February and tests on March.</p>",
        unsafe_allow_html=True)
    chart_rows = []
    for name, short in [(LR, "Linear regression"), (TREE, "Decision tree"), (KNN, "KNN")]:
        chart_rows.append({"model": short, "test": "Random 20% test set", "r2": m[name]["test_r2"]})
        chart_rows.append({"model": short, "test": "Future months (March)",
                           "r2": max(m[name]["time_split_r2"], 0)})
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.altair_chart(
            alt.Chart(pd.DataFrame(chart_rows)).mark_bar(cornerRadiusEnd=2).encode(
                x=alt.X("r2:Q", title="R²", scale=alt.Scale(domain=[0, 0.5])),
                y=alt.Y("model:N", title=None, sort=["KNN", "Decision tree", "Linear regression"],
                        axis=alt.Axis(labelLimit=200, labelFontSize=12)),
                yOffset="test:N",
                color=alt.Color("test:N", title=None,
                                scale=alt.Scale(range=[INDIGO, THREAD]),
                                legend=alt.Legend(orient="bottom", direction="vertical", labelLimit=260, labelFontSize=12)),
                tooltip=["model", "test", alt.Tooltip("r2:Q", format=".3f")],
            ).properties(height=260), width="stretch")
        st.caption("Linear regression drops below zero on future months (−7.4), shown as 0.")
    with c2:
        st.markdown(
            f"KNN wins on the random test set: RMSE is about 10% lower than the baseline "
            f"(0.140 → 0.125). The tree is close behind, and when we test on a month it has "
            f"never seen it keeps R² 0.34 while KNN falls to 0.09. That's why the app shows both.")
    if True:
        table = pd.DataFrame({
            short: {"Test R²": f"{m[n]['test_r2']:.3f}", "Test RMSE": f"{m[n]['test_rmse']:.3f}",
                    "Test MAE": f"{m[n]['test_mae']:.3f}",
                    "5-fold CV R²": f"{m[n]['cv_r2_mean']:.3f} ± {m[n]['cv_r2_std']:.3f}",
                    "Future months R²": f"{m[n]['time_split_r2']:.3f}"}
            for n, short in [(KNN, "KNN"), (TREE, "Decision tree"), (LR, "Linear regression")]
        }).T
        st.dataframe(table, width="stretch")

    st.markdown("## The data behind it")
    st.markdown(f"""
UCI *Productivity Prediction of Garment Employees*: {len(data):,} rows, one team on one day,
January–March 2015. Before training we fixed the department labels (`sweing` and `finishing `
with a trailing space), filled the 506 missing WIP values with 0 (all in finishing, which has
no queue), kept real outliers, log-transformed skewed inputs, one-hot encoded the categories
and scaled the numbers inside a pipeline. Split 80/20 with `random_state=42`; models tuned
with 5-fold grid search.

**Limits:** very bad days (below 0.5) are over-predicted, because their causes (breakdowns,
absences, missing fabric) aren't in the data. Finishing is harder to predict than sewing.
Only three months from one factory.
""")
    st.caption("Team 27, Introduction to Machine Learning: Sabitov Alifat, Baitursyn Adilkhan, Yelyubay Aruna")
