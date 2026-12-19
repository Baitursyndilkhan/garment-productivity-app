"""Automated checks for the Streamlit app: every button, the predictions and the tabs.

Run from this folder:  python -m pytest test_app.py -v
(pytest is only needed for testing; it is not in requirements.txt)
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import features  # noqa: F401

KNN = joblib.load("knn_model.joblib")
TREE = joblib.load("tree_model.joblib")
MONTHS = {"January": 1, "February": 2, "March": 3}
INPUT_KEYS = ["department", "day", "quarter", "team", "month", "targeted_productivity", "smv",
              "wip", "over_time", "incentive", "idle_time", "idle_men", "no_of_style_change",
              "no_of_workers"]

# preset -> (expected KNN, expected tree, expected stamp)
EXPECTED = {
    "Normal day": (0.915, 0.893, "On target"),
    "Bad day": (0.417, 0.593, "Below target"),
    "Finishing": (0.851, 0.852, "On target"),
}


def fresh_app():
    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def click(at, label):
    [b for b in at.button if b.label == label][0].click().run()
    assert not at.exception, at.exception


def ticket_html(at):
    return " ".join(m.value for m in at.markdown if "ticket" in m.value)


def direct_prediction(state):
    row = pd.DataFrame([{k: state[k] for k in INPUT_KEYS}])
    row["month"] = MONTHS[state["month"]]
    return float(KNN.predict(row)[0]), float(TREE.predict(row)[0])


@pytest.fixture(scope="module")
def app():
    return fresh_app()


# ---------------------------------------------------------------- page loads
def test_page_loads_with_title_tabs_and_empty_ticket(app):
    assert "Will this team hit its target today?" in " ".join(m.value for m in app.markdown)
    assert [t.label for t in app.tabs] == ["Predict", "How it works"]
    assert "No ticket yet" in ticket_html(app)
    labels = [b.label for b in app.button]
    for name in ["Normal day", "Bad day", "Finishing", "Predict"]:
        assert name in labels


def test_all_inputs_exist():
    at = fresh_app()
    keys = {w.key for w in list(at.selectbox) + list(at.slider) + list(at.number_input)}
    assert set(INPUT_KEYS) <= keys


# ---------------------------------------------------------------- presets + predict
@pytest.mark.parametrize("preset", list(EXPECTED))
def test_preset_then_predict(preset):
    at = fresh_app()
    click(at, preset)
    click(at, "Predict")
    knn, tree, target = (at.session_state["result"][k] for k in ("knn", "tree", "target"))
    exp_knn, exp_tree, exp_stamp = EXPECTED[preset]
    assert knn == pytest.approx(exp_knn, abs=0.001)
    assert tree == pytest.approx(exp_tree, abs=0.001)
    html = ticket_html(at)
    assert f"{knn:.2f}" in html and f"{knn:.3f}" in html and f"{tree:.3f}" in html
    assert exp_stamp in html
    assert "No ticket yet" not in html


@pytest.mark.parametrize("preset", list(EXPECTED))
def test_app_matches_model_called_directly(preset):
    at = fresh_app()
    click(at, preset)
    click(at, "Predict")
    knn, tree = direct_prediction(at.session_state)
    assert at.session_state["result"]["knn"] == pytest.approx(knn)
    assert at.session_state["result"]["tree"] == pytest.approx(tree)


def test_preset_fills_every_input():
    at = fresh_app()
    click(at, "Finishing")
    assert at.selectbox(key="department").value == "finishing"
    assert at.number_input(key="wip").value == 0
    assert at.number_input(key="no_of_workers").value == 8
    assert at.selectbox(key="month").value == "January"


def test_new_preset_clears_old_ticket():
    at = fresh_app()
    click(at, "Normal day")
    click(at, "Predict")
    assert "result" in at.session_state
    click(at, "Bad day")
    assert "No ticket yet" in ticket_html(at)


def test_predict_with_default_values_without_preset():
    at = fresh_app()
    click(at, "Predict")
    assert at.session_state["result"]["knn"] == pytest.approx(EXPECTED["Normal day"][0], abs=0.001)


# ---------------------------------------------------------------- typing values by hand
def test_removing_bonus_lowers_prediction():
    """Demo claim: Normal day with bonus 90 -> 0 predicts lower productivity."""
    at = fresh_app()
    click(at, "Normal day")
    click(at, "Predict")
    before = at.session_state["result"]["knn"]
    at.number_input(key="incentive").set_value(0).run()
    click(at, "Predict")
    after = at.session_state["result"]["knn"]
    assert after < before


def test_manual_inputs_reach_the_model():
    at = fresh_app()
    at.selectbox(key="department").select("finishing")
    at.selectbox(key="team").select(11)
    at.selectbox(key="day").select("Saturday")
    at.selectbox(key="quarter").select("Quarter4")
    at.selectbox(key="month").select("March")
    at.slider(key="targeted_productivity").set_value(0.5)
    at.number_input(key="smv").set_value(4.5)
    at.number_input(key="wip").set_value(0)
    at.number_input(key="no_of_workers").set_value(10)
    at.number_input(key="incentive").set_value(0)
    at.run()
    click(at, "Predict")
    r = at.session_state["result"]
    assert (r["dept"], r["team"], r["day"], r["month"], r["week"], r["target"]) == (
        "finishing", 11, "Saturday", "March", "4", 0.5)
    knn, tree = direct_prediction(at.session_state)
    assert r["knn"] == pytest.approx(knn) and r["tree"] == pytest.approx(tree)


@pytest.mark.parametrize("extreme", ["min", "max"])
def test_extreme_inputs_do_not_crash(extreme):
    at = fresh_app()
    for w in at.number_input:
        w.set_value(w.min if extreme == "min" else w.max)
    s = at.slider(key="targeted_productivity")
    s.set_value(s.min if extreme == "min" else s.max)
    at.run()
    click(at, "Predict")
    r = at.session_state["result"]
    assert np.isfinite(r["knn"]) and np.isfinite(r["tree"])
    assert 0.0 < r["knn"] < 1.3 and 0.0 < r["tree"] < 1.3


def test_random_inputs_always_give_sensible_numbers():
    rng = np.random.default_rng(0)
    n = 300
    rows = pd.DataFrame({
        "department": rng.choice(["sewing", "finishing"], n),
        "day": rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Saturday", "Sunday"], n),
        "quarter": rng.choice([f"Quarter{i}" for i in range(1, 6)], n),
        "team": rng.integers(1, 13, n), "month": rng.integers(1, 4, n),
        "targeted_productivity": rng.choice(np.arange(0.05, 0.85, 0.05), n),
        "smv": rng.uniform(2, 60, n), "wip": rng.integers(0, 25000, n),
        "over_time": rng.integers(0, 26000, n), "incentive": rng.integers(0, 3600, n),
        "idle_time": rng.uniform(0, 300, n), "idle_men": rng.integers(0, 46, n),
        "no_of_style_change": rng.integers(0, 3, n), "no_of_workers": rng.integers(2, 91, n),
    })
    for model in (KNN, TREE):
        pred = model.predict(rows)
        assert np.isfinite(pred).all()
        assert pred.min() > 0.0 and pred.max() < 1.3


# ---------------------------------------------------------------- how it works tab
def test_how_it_works_tab_shows_real_metrics(app):
    metrics = json.load(open("metrics.json", encoding="utf-8"))["models"]
    table = app.dataframe[0].value
    assert list(table.index) == ["KNN", "Decision tree", "Linear regression"]
    assert table.loc["KNN", "Test R²"] == f"{metrics['KNN (k=7, distance)']['test_r2']:.3f}"
    assert table.loc["Decision tree", "Future months R²"] == "0.338"
    text = " ".join(m.value for m in app.markdown)
    for heading in ["What moves the forecast", "Two models, two jobs", "How good is it",
                    "The data behind it"]:
        assert heading in text


def test_charts_render(app):
    charts = app.get("vega_lite_chart")
    assert len(charts) == 3  # feature importance, bonus curve, R² comparison
