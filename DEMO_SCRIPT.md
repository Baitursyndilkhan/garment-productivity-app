# Team 27: 3-minute live demo script

**Before the demo (16:30 at the latest):** open the app link so the free server wakes up, and press
Predict once. Have the laptop backup ready (see the end of this file).

## 0:00–0:30 · The problem (Aruna)
> "Our app predicts the daily productivity of a garment-factory team: 0.8 means the team made
> 80% of its expected output. We trained on the UCI garment dataset: 1,197 days of 12 teams in a
> factory in Bangladesh, January to March 2015."

## 0:30–1:00 · The model (Adilkhan)
> "We compared Linear Regression, a Decision Tree and KNN. KNN with k=7 was best: R² 0.41 and
> RMSE 0.125, about 10% better than the baseline. The app also shows the Decision Tree, because
> when we trained on January–February and tested on March, the tree kept R² 0.34 while KNN fell
> to 0.09. So KNN is best for days like the ones we have seen, and the tree is safer for future days.
> Both are saved .joblib pipelines. The app only loads them and never retrains."

## 1:00–2:00 · Live demo (Alifat)
1. Click **Normal day** → **Predict**.
   KNN ≈ **0.92**, tree ≈ **0.89**: both above the 0.80 target, and the models agree.
   > "A sewing team with a 90 BDT bonus and no stoppages is expected to beat its target."
2. Click **Bad day** → **Predict**.
   KNN ≈ **0.42**, tree ≈ **0.59**: well below the target.
   > "No bonus, a style change and 90 minutes of stoppage pull productivity down. The models
   > disagree here because this day is unusual: KNN copies similar bad days, the tree uses general rules."
3. (If time) **Finishing** → ≈ 0.85 from both models.

Typing an example by hand, if asked: change **Bonus for the team** from 90 to 0 in the Normal day example and press Predict.
The prediction drops, which shows that the bonus matters.

## 2:00–3:00 · Wrap-up (Aruna, then Adilkhan)
- **Does well:** clearly beats the baseline, accurate on normal sewing days (error ≈ 0.05), and
  captures the non-linear effect of incentives.
- **Limitation:** very bad days are over-predicted, because their causes (machine breakdowns,
  absences) are not in the data. Only 3 months of one factory.
- Open the **How it works** tab if the examiner asks about features, models or metrics.

## Likely questions (short answers)
- **Why regression?** The target is a continuous number (0.23–1.12).
- **Why two predictions?** KNN wins on the random test split; the tree generalises better to future months.
- **How does the app use the model?** `joblib.load` on a saved Pipeline (cleaning → log1p →
  scaling + one-hot → model). Raw inputs go in and a prediction comes out. Nothing is retrained.
- **Why fill wip with 0?** All 506 missing values are in finishing, which has no queue.
- **Why scale for KNN?** Distances: overtime (thousands) would dominate everything otherwise.
- **What does R² 0.41 mean?** The model explains about 41% of the variation in productivity.
- **RMSE 0.125?** A typical prediction is off by about 12.5 percentage points.
- **Most important feature?** targeted_productivity, then incentive (How it works tab).

## Backup if the internet fails
The app runs fully on the laptop, with no internet needed. Predictions are identical; only the fonts fall back to system fonts.

- **Easiest:** double-click `Start_Backup_App.bat` in the `Project\app` folder. The browser opens http://localhost:8501 after a few seconds. Keep the black window open.
- **Or in PowerShell:**

```
cd "C:\Users\bAd1sh0k\Desktop\KBTU\Intro to MC\Project\app"
python -m streamlit run app.py
```

Test it once before the exam with Wi-Fi turned off.
