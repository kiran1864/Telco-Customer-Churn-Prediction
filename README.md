# Telco Customer Churn Prediction

End-to-end machine learning project that predicts whether a telecom customer will churn.

- **Training:** 7 algorithms tuned with Optuna, each tracked in MLflow
- **Selection:** best model chosen by cross-validated ROC-AUC (not by the test set)
- **App:** a Streamlit web app for single-customer and batch predictions, with a built-in accuracy check

---

## 1. Project structure

```
project folder/
├── Telco-Customer-Churn.csv        # dataset (you add this)
├── chunk_pipeline_tracking.py      # training script (Optuna + MLflow)
├── app.py                          # Streamlit app
├── test_holdout.csv                # 1,405 held-out customers with real answers
├── quick_test_20.csv               # 20-customer quick test
├── requirements.txt                # pinned versions (optional, see section 3)
├── README.md
├── myenv/                          # virtual environment (created below)
├── mlruns/                         # created by MLflow
└── mlflow.db                       # created by MLflow (may be present)
```

> The training script is referred to as `chunk_pipeline_tracking.py` throughout this README.
> If your file has a different name, use that name in the commands.

---

## 2. Prerequisites

- Windows with **Python 3.11** (check with `py -3.11 --version`)
- The Telco dataset saved as `Telco-Customer-Churn.csv` in the project folder
  (Kaggle: "Telco Customer Churn"; the file may be named `WA_Fn-UseC_-Telco-Customer-Churn.csv`, and the script will also find that)

---

## 3. Setup (one time)

Open a terminal in the project folder.

### 3.1 Create the virtual environment

```
py -3.11 -m venv myenv
```

### 3.2 Activate it

Command Prompt:

```
myenv\Scripts\activate
```

PowerShell (if you get a "running scripts is disabled" error, run the second line once, then activate again):

```
myenv\Scripts\Activate.ps1
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

You should see `(myenv)` at the start of the prompt.

### 3.3 Install the packages

```
pip install numpy pandas streamlit scikit-learn optuna mlflow cloudpickle
```

Or install the exact versions used to build the model (recommended if you load a model downloaded from MLflow):

```
pip install -r requirements.txt
```

`requirements.txt` pins: mlflow 3.18.0, cloudpickle 3.1.3, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.17.1.
Use the same scikit-learn version for training and for the app, otherwise a saved model may fail to load.

> `optuna-integration` is **not** needed. The script logs Optuna trials to MLflow with its own small callback.

---

## 4. Train the models

```
python chunk_pipeline_tracking.py
```

What it does:

1. Finds and loads the dataset, cleans it (removes `customerID`, duplicates, fixes blank `TotalCharges`, treats `SeniorCitizen` as Yes/No).
2. Splits the data 80% train / 20% test (stratified, `random_state=42`).
3. For each of 7 algorithms, runs 30 Optuna trials scored by 5-fold cross-validated **ROC-AUC**:
   Logistic Regression, KNN, Decision Tree, SVM, Gaussian Naive Bayes, Random Forest, Gradient Boosting.
4. Refits the best settings, evaluates on the test set, and logs everything to MLflow.
5. Prints a summary table and the best model by CV ROC-AUC.

**No model file is written to disk.** All models are stored in MLflow. Training can take a while (SVM, Random Forest and Gradient Boosting are the slowest).

Where results go: MLflow experiment **`TELCO_CHURN_RUNS`**, one parent run per algorithm named `<ModelName>_final`, with a nested `trial_N` run for every Optuna trial.

---

## 5. Compare models in MLflow

Run this in the project folder (a second terminal, with `myenv` activated):

```
mlflow ui
```

Open <http://127.0.0.1:5000> in your browser, then:

1. Click the experiment **`TELCO_CHURN_RUNS`**.
2. Compare the `<ModelName>_final` runs. Useful columns: `best_cv_roc_auc`, `test_roc_auc`, `test_recall`, `test_f1`, `test_accuracy`, `overfit_gap`, `model_size`, `train_time`.
3. Pick the model you want (the script prints the best by CV ROC-AUC).

If the experiment doesn't appear, MLflow is reading a different store. Try:

```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

If port 5000 is busy:

```
mlflow ui --port 5001
```

### Download the chosen model

1. Open the chosen run and go to the **Artifacts** tab.
2. Open the folder `<ModelName>_telco_model`.
3. Download **`model.pkl`** (the full scikit-learn pipeline: preprocessing + feature selection + model).

---

## 6. Run the app

```
streamlit run app.py
```

It opens at <http://localhost:8501>.

1. In the sidebar, click **Upload** and select the `model.pkl` you downloaded.
   (Alternatively, put a `.pkl` or `.joblib` file in the project folder and pick it from the **Model file** dropdown.)
2. The sidebar shows the algorithm. For models with probabilities, use the **Churn threshold** slider (lower = catches more churners, more false alarms). Models without probabilities, such as SVM, use "decision score > 0".

### Single customer tab

Fill in the form and click **Predict churn**. You get a stay/churn verdict and (where available) the churn probability.

### Batch (CSV) tab

Upload a CSV with the Telco columns. `customerID` and `Churn` are optional. You get predictions for every row and a download button for the results.

---

## 7. Test that the model predicts correctly

Use the files included with this project. They contain the real `Churn` answers, so the app can grade the model.

1. Start the app and upload your `model.pkl`.
2. Open the **Batch (CSV)** tab.
3. Upload `quick_test_20.csv` for a quick look, then `test_holdout.csv` for the real test (1,405 customers from the training script's test split).
4. Read the **Model check** section: accuracy, precision, recall, F1, ROC-AUC and the confusion matrix. The results table also gets `actual_churn` and `correct` columns.

How to read the numbers:

| Metric | What it tells you |
|---|---|
| Accuracy | Share of correct predictions. Always predicting "stay" already gets about 73%, so don't rely on this alone. |
| Recall | Of customers who really churned, how many the model caught. The most important number for churn. |
| Precision | Of customers flagged as churn, how many really churned. |
| ROC-AUC | How well the model ranks churners above non-churners. 0.5 = random, 1.0 = perfect. About 0.83 to 0.86 is typical here. |

Note: if the model was trained by an older script, some of these rows may have been in its training data, so scores can look a little optimistic.

---

## 8. Quick command reference

First time only:

```
py -3.11 -m venv myenv
myenv\Scripts\activate
pip install numpy pandas streamlit scikit-learn optuna mlflow cloudpickle
```

Every time you work on the project:

```
myenv\Scripts\activate
python chunk_pipeline_tracking.py
mlflow ui
streamlit run app.py
```

(`mlflow ui` and `streamlit run app.py` each keep a terminal busy, so run them in separate terminals. Stop either with `Ctrl+C`.)

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: ... Telco-Customer-Churn.csv` | Put the CSV in the same folder as the script (not the copy inside `.ipynb_checkpoints`), or set `CSV_OVERRIDE` at the top of the script to the full path. |
| App says "No model loaded" | Upload `model.pkl` in the sidebar, or place a `.pkl` / `.joblib` file in the project folder. |
| `Cannot use median strategy with non-numeric data: ... 'No'` | The loaded model was trained with `SeniorCitizen` as a number. Use the latest `app.py` (sidebar shows version v5), which converts it automatically, and restart Streamlit. |
| "This model file can't score the raw Telco columns" | The file isn't the full pipeline. Download `model.pkl` from the MLflow run's `<ModelName>_telco_model` artifact folder. |
| Model fails to load / version warnings | Install the pinned versions: `pip install -r requirements.txt`. |
| `mlflow ui` shows no experiments | Run it from the project folder, or use `--backend-store-uri sqlite:///mlflow.db`. |
| `TypeError` on `log_model` | MLflow 2.x vs 3.x argument difference. The script already handles both. |
| Training is slow | Lower `N_TRIALS` near the top of the script (default 30). |
| `activate` is blocked in PowerShell | Use the `Set-ExecutionPolicy` line from section 3.2, or use Command Prompt. |

---

## 10. How it works (short version)

- **Pipeline:** impute and scale numeric columns, impute and one-hot encode categorical columns, `SelectKBest` feature selection (number of features is tuned), then the model. Everything is one scikit-learn `Pipeline`, so the app can pass raw columns straight in.
- **Scaling:** only KNN, SVM, GaussianNB and Logistic Regression tune a scaler. Tree models don't need one.
- **Class imbalance:** about 26% of customers churn. Models that support it tune `class_weight`, and tuning uses ROC-AUC instead of accuracy.
- **Honest evaluation:** tuning uses cross-validation on the training data only. The test set is used once, to report the final scores.
- **Known limitation:** Gaussian Naive Bayes assumes continuous Gaussian features, which fits one-hot data poorly, so expect it to rank low.
