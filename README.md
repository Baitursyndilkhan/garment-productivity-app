# Garment Worker Productivity Predictor (Team 27)

Streamlit app for the Introduction to Machine Learning final exam. It predicts the daily
`actual_productivity` of a garment-factory team with two saved models:

- **KNN (k=7, distance)**: main model, test R² 0.41, RMSE 0.125
- **Decision Tree (depth 6, leaf 10)**: more stable, better for future days (time-split R² 0.34)

Data: UCI "Productivity Prediction of Garment Employees" (1,197 rows).

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

`train_and_save.py` re-creates `knn_model.joblib`, `tree_model.joblib` and `metrics.json`
(the app only loads them, it never retrains).
