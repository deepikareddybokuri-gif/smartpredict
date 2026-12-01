# SmartPredict 🛠️

![tests](https://github.com/deepikareddybokuri-gif/smartpredict/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**Predictive maintenance for manufacturing machines.** SmartPredict reads machine sensor data (temperatures, rotational speed, torque, tool wear) and predicts whether a machine is about to fail, so maintenance can be planned *before* a breakdown stops the production line.

---

## Results

Test set: 2,000 machine readings never seen during training (failure rate ≈ 4%).

| Model | Recall | Precision | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.56 | 0.13 | 0.21 | 0.33 | 0.81 |
| Gradient Boosting | 0.73 | 0.69 | 0.71 | 0.72 | 0.975 |
| **Random Forest (selected)** | **0.88** | 0.47 | 0.61 | **0.75** | **0.974** |

The selected model **catches 88% of machine failures**. The trade-off: about half of its alarms are false, which is far cheaper than an unplanned stop.

**Confusion matrix (Random Forest, test set):**

| | Predicted OK | Predicted failure |
|---|---|---|
| **Actually OK** | 1,832 | 84 (false alarms) |
| **Actually failed** | 10 (missed) | **74 (caught)** |

<img src="reports/feature_importance.svg" width="60%" alt="Feature importance chart">

**Key insight:** the three engineered features (temperature difference, power and strain) are among the strongest predictors. They encode the physics of how machines actually fail.

---

## How it works

```
Sensor data ──► Feature engineering ──► Model comparison ──► Threshold tuning ──► Saved model
                (temp_diff, power,       (LogReg, RF,         (maximise F2 on       │
                 strain)                  Gradient Boosting)   validation split)     ▼
                                                                    Streamlit dashboard / predict API
```

| File | What it does |
|---|---|
| `src/data.py` | Loads the AI4I 2020 dataset, or generates a synthetic version with the same failure rules |
| `src/features.py` | Adds physics-based features: temperature difference, power (W), strain |
| `src/train.py` | Stratified split, compares 3 models, tunes the decision threshold, saves the model, metrics and a feature-importance chart |
| `src/predict.py` | Scores one reading → failure probability + risk level (LOW / MEDIUM / HIGH) |
| `app.py` | Streamlit dashboard: sliders for live readings and batch scoring of a CSV file |
| `tests/` | Data, feature, training-quality and prediction tests (run automatically on every push) |

### Design decisions
- **Imbalanced data:** only ~4% of readings are failures. Accuracy would be misleading (always predicting "OK" scores 96%), so models are compared on recall, F2 and ROC-AUC, with class weighting during training.
- **Threshold tuning:** the default 0.5 cut-off missed too many failures. The threshold is chosen on a separate validation split by maximising **F2**, which weights recall twice as much as precision.
- **No data leakage:** the test set is untouched until the final evaluation; the failure-mode columns (TWF, HDF, …) are never used as inputs.

---

## Dataset

The schema follows the public [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI). Put `ai4i2020.csv` in `data/` to train on the real data. Without it, SmartPredict generates 10,000 synthetic readings using the five failure modes described in the AI4I paper: tool wear, heat dissipation, power, overstrain and random failures. The results above come from the synthetic data.

---

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python -m src.train            # train models, write reports/metrics.json + chart
streamlit run app.py           # open the dashboard at http://localhost:8501
python -m pytest               # run the tests
```

Use it from Python:

```python
from src.predict import predict_failure

predict_failure({"Type": "L", "Air temperature [K]": 302.0, "Process temperature [K]": 310.0,
                 "Rotational speed [rpm]": 1250, "Torque [Nm]": 70.0, "Tool wear [min]": 230})
# {'failure_probability': 0.82, 'risk': 'HIGH - schedule maintenance now'}
```

## Tech stack
Python · pandas · NumPy · scikit-learn (Random Forest, Gradient Boosting, Logistic Regression) · Matplotlib · Streamlit · pytest · GitHub Actions

## Next steps
- Predict the failure *type* (multi-class) and remaining useful life
- Explain individual predictions with SHAP values
- Serve the model as a FastAPI service in a Docker container

## Author
**Deepika Bokuri**, M.Sc. Data Science, KU Eichstätt-Ingolstadt · [GitHub](https://github.com/deepikareddybokuri-gif) · [LinkedIn](https://www.linkedin.com/in/deepika-bokuri-221523453)
