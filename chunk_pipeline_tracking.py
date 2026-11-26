import os

# Must be set before sklearn / joblib spin up workers
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import tempfile
import time
import warnings

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Narrow warning filtering (don't hide everything)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_STATE = 42
N_TRIALS = 30
CSV_PATH = "Telco-Customer-Churn.csv"
CV_SCORING = "roc_auc"          # churn is imbalanced -> don't optimise accuracy
MAX_K = 30                      # upper bound for SelectKBest (one-hot gives ~46 features)

# Only these models are sensitive to feature scale
SCALED_MODELS = {"KNN", "SVM", "GaussianNB", "LogisticRegression"}

# --------------------------------------------------------------------------
# Load dataset
# --------------------------------------------------------------------------

data = pd.read_csv(CSV_PATH)

print("Dataset Shape:", data.shape)
print(data.head())

# --------------------------------------------------------------------------
# Data cleaning
# --------------------------------------------------------------------------

# Drop the ID first, otherwise drop_duplicates() can never remove anything
data = data.drop(columns=["customerID"])
n_before = len(data)
data = data.drop_duplicates().reset_index(drop=True)
print(f"Removed {n_before - len(data)} duplicate rows")

# Blank TotalCharges belong to customers with tenure == 0 (never billed) -> 0
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)

# SeniorCitizen is a 0/1 flag -> treat as categorical
data["SeniorCitizen"] = data["SeniorCitizen"].map({0: "No", 1: "Yes"})

# Features / target (Churn: Yes/No -> 1/0)
X = data.drop(columns=["Churn"])
y = (data["Churn"] == "Yes").astype(int)

numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

print("\nNumerical Columns:", numeric_cols)
print("\nCategorical Columns:", categorical_cols)
print(f"\nChurn rate: {y.mean():.3f}")

# --------------------------------------------------------------------------
# Train / test split
# --------------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# --------------------------------------------------------------------------
# Pipeline builder
# --------------------------------------------------------------------------

def build_pipeline(scaler_type, k, model):
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = "passthrough"

    num_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ])

    cat_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_transformer, numeric_cols),
        ("cat", cat_transformer, categorical_cols),
    ])

    return Pipeline([
        ("Preprocessor", preprocessor),
        ("FeatureSelection", SelectKBest(score_func=f_classif, k=k)),
        ("Model", model),
    ])


# --------------------------------------------------------------------------
# Cross validation score (on the training set only)
# --------------------------------------------------------------------------

def cv_score(pipeline, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_score(
        pipeline,
        X_train,
        y_train,
        scoring=CV_SCORING,
        cv=skf,
        n_jobs=-1,          # parallelism happens here only (models use n_jobs=1)
    ).mean()


# --------------------------------------------------------------------------
# Model factories
# --------------------------------------------------------------------------

def make_lr(p):
    return LogisticRegression(
        C=p["C"],
        penalty=p["penalty"],
        solver="liblinear",     # supports both l1 and l2
        class_weight=p["class_weight"],
        max_iter=2000,
        random_state=RANDOM_STATE,
    )


def make_knn(p):
    return KNeighborsClassifier(
        n_neighbors=p["n_neighbors"],
        weights=p["weights"],
        p=p["p"],
    )


def make_dt(p):
    return DecisionTreeClassifier(
        criterion=p["criterion"],
        max_depth=p["max_depth"],
        min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"],
        class_weight=p["class_weight"],
        random_state=RANDOM_STATE,
    )


def make_svm(p):
    params = {
        "C": p["C"],
        "kernel": p["kernel"],
        "class_weight": p["class_weight"],
    }
    if p["kernel"] in ["rbf", "poly", "sigmoid"]:
        params["gamma"] = p["gamma"]
    if p["kernel"] == "poly":
        params["degree"] = p["degree"]

    return SVC(**params, max_iter=200_000, cache_size=500, random_state=RANDOM_STATE)


def make_gnb(p):
    return GaussianNB(var_smoothing=p["var_smoothing"])


def make_rf(p):
    return RandomForestClassifier(
        n_estimators=p["n_estimators"],
        criterion=p["criterion"],
        max_depth=p["max_depth"],
        min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"],
        bootstrap=p["bootstrap"],
        class_weight=p["class_weight"],
        random_state=RANDOM_STATE,
        n_jobs=1,           # avoid nested parallelism with cross_val_score(n_jobs=-1)
    )


def make_gb(p):
    return GradientBoostingClassifier(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        max_depth=p["max_depth"],
        min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"],
        subsample=p["subsample"],
        random_state=RANDOM_STATE,
    )


MODEL_FACTORIES = {
    "LogisticRegression": make_lr,
    "KNN": make_knn,
    "DecisionTree": make_dt,
    "SVM": make_svm,
    "GaussianNB": make_gnb,
    "RandomForest": make_rf,
    "GradientBoosting": make_gb,
}


# --------------------------------------------------------------------------
# Objectives
# --------------------------------------------------------------------------

def suggest_common(trial, model_name):
    """Scaler (only for scale-sensitive models) and number of selected features."""
    if model_name in SCALED_MODELS:
        scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    else:
        scaler_type = "none"
    k = trial.suggest_int("k", 5, MAX_K)
    return scaler_type, k


def objective_lr(trial):
    scaler_type, k = suggest_common(trial, "LogisticRegression")
    p = {
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }
    return cv_score(build_pipeline(scaler_type, k, make_lr(p)))


def objective_knn(trial):
    scaler_type, k = suggest_common(trial, "KNN")
    p = {
        "n_neighbors": trial.suggest_int("n_neighbors", 3, 21, step=2),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "p": trial.suggest_int("p", 1, 3),
    }
    return cv_score(build_pipeline(scaler_type, k, make_knn(p)))


def objective_dt(trial):
    scaler_type, k = suggest_common(trial, "DecisionTree")
    p = {
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
        "max_depth": trial.suggest_int("max_depth", 2, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }
    return cv_score(build_pipeline(scaler_type, k, make_dt(p)))


def objective_svm(trial):
    scaler_type, k = suggest_common(trial, "SVM")
    kernel = trial.suggest_categorical("kernel", ["linear", "rbf", "poly", "sigmoid"])
    p = {
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "kernel": kernel,
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }
    if kernel in ["rbf", "poly", "sigmoid"]:
        p["gamma"] = trial.suggest_float("gamma", 1e-4, 1e-1, log=True)
    if kernel == "poly":
        p["degree"] = trial.suggest_int("degree", 2, 4)

    return cv_score(build_pipeline(scaler_type, k, make_svm(p)), n_splits=3)


def objective_gnb(trial):
    scaler_type, k = suggest_common(trial, "GaussianNB")
    p = {
        "var_smoothing": trial.suggest_float("var_smoothing", 1e-11, 1e-7, log=True),
    }
    return cv_score(build_pipeline(scaler_type, k, make_gnb(p)))


def objective_rf(trial):
    scaler_type, k = suggest_common(trial, "RandomForest")
    p = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
        "max_depth": trial.suggest_int("max_depth", 5, 40),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }
    return cv_score(build_pipeline(scaler_type, k, make_rf(p)))


def objective_gb(trial):
    scaler_type, k = suggest_common(trial, "GradientBoosting")
    p = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
    }
    return cv_score(build_pipeline(scaler_type, k, make_gb(p)))


objectives = {
    "LogisticRegression": objective_lr,
    "KNN": objective_knn,
    "DecisionTree": objective_dt,
    "SVM": objective_svm,
    "GaussianNB": objective_gnb,
    "RandomForest": objective_rf,
    "GradientBoosting": objective_gb,
}

algo_index = {name: i for i, name in enumerate(objectives)}
scaler_index = {"standard": 0, "minmax": 1, "none": 2}


# --------------------------------------------------------------------------
# MLflow helpers
# --------------------------------------------------------------------------

def mlflow_trial_callback(study, trial):
    """Log every Optuna trial as a nested child run of the active parent run."""
    if trial.value is None:
        return
    with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
        mlflow.log_params(trial.params)
        mlflow.log_metric(f"cv_{CV_SCORING}", trial.value)


def log_sklearn_model(model, model_name):
    """MLflow 3.x uses name=, MLflow 2.x uses artifact_path=."""
    artifact = f"{model_name}_telco_model"
    try:
        mlflow.sklearn.log_model(model, name=artifact, serialization_format="cloudpickle")
    except TypeError:
        mlflow.sklearn.log_model(
            model, artifact_path=artifact, serialization_format="cloudpickle"
        )


# --------------------------------------------------------------------------
# Run optimization for every algorithm
# --------------------------------------------------------------------------

mlflow.set_experiment("TELCO_CHURN_RUNS")

results = {}
fitted_pipelines = {}

for model_name, obj_fn in objectives.items():

    print(f"\n--- Optimizing {model_name} ---")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )

    with mlflow.start_run(run_name=f"{model_name}_final"):

        start_opt = time.time()
        study.optimize(obj_fn, n_trials=N_TRIALS, callbacks=[mlflow_trial_callback])
        opt_time = time.time() - start_opt

        best_params = study.best_params
        best_scaler = best_params.get("scaler_type", "none")
        best_k = best_params["k"]

        print(f"Best CV {CV_SCORING} for {model_name}: {study.best_value:.4f}")
        print("Best params:", best_params)

        # Rebuild pipeline with best parameters
        pipeline = build_pipeline(
            best_scaler, best_k, MODEL_FACTORIES[model_name](best_params)
        )

        start_fit = time.time()
        pipeline.fit(X_train, y_train)
        fit_time = time.time() - start_fit

        # Features selected by SelectKBest
        feature_names = pipeline.named_steps["Preprocessor"].get_feature_names_out()
        selector = pipeline.named_steps["FeatureSelection"]
        selected_columns = feature_names[selector.get_support()]

        print(f"\nSelected {best_k} Features:")
        print(selected_columns.tolist())

        # Prediction
        start_test = time.time()
        y_pred = pipeline.predict(X_test)
        test_time = time.time() - start_test

        # Evaluation
        train_acc = pipeline.score(X_train, y_train)
        test_acc = accuracy_score(y_test, y_pred)
        test_precision = precision_score(y_test, y_pred, zero_division=0)
        test_recall = recall_score(y_test, y_pred, zero_division=0)
        test_f1 = f1_score(y_test, y_pred, zero_division=0)

        # Scores for AUC / PR-AUC (check the final estimator, not the pipeline)
        final_estimator = pipeline.named_steps["Model"]
        if hasattr(final_estimator, "predict_proba"):
            y_score = pipeline.predict_proba(X_test)[:, 1]
        else:
            y_score = pipeline.decision_function(X_test)

        test_auc = roc_auc_score(y_test, y_score)
        test_ap = average_precision_score(y_test, y_score)

        overfit_gap = train_acc - test_acc

        print(
            f"\n{model_name} Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}, "
            f"Precision: {test_precision:.4f}, Recall: {test_recall:.4f}, "
            f"F1: {test_f1:.4f}, AUC: {test_auc:.4f}, AP: {test_ap:.4f}"
        )
        if overfit_gap > 0.10:
            print(f"WARNING: possible overfitting (train-test accuracy gap = {overfit_gap:.3f})")

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        print(
            f"{model_name} Opt Time: {opt_time:.2f}s, "
            f"Fit Time: {fit_time:.2f}s, Test Time: {test_time:.4f}s"
        )

        # Measure model size using a temp file (no stray .pkl files left behind)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = os.path.join(tmp, f"{model_name}.pkl")
            joblib.dump(pipeline, tmp_path)
            model_size = os.path.getsize(tmp_path)

        # ---------------- Log to MLflow ----------------
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})

        mlflow.log_metrics({
            "algo_index": algo_index[model_name],
            "scaler_index": scaler_index[best_scaler],
            f"best_cv_{CV_SCORING}": study.best_value,
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "test_precision": test_precision,
            "test_recall": test_recall,
            "test_f1": test_f1,
            "test_roc_auc": test_auc,
            "test_avg_precision": test_ap,
            "overfit_gap": overfit_gap,
            "opt_time": opt_time,
            "train_time": fit_time,
            "test_time": test_time,
            "model_size": model_size,
        })

        log_sklearn_model(pipeline, model_name)

    fitted_pipelines[model_name] = pipeline
    results[model_name] = {
        "best_params": best_params,
        "best_cv_score": study.best_value,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_f1": test_f1,
        "test_roc_auc": test_auc,
        "test_avg_precision": test_ap,
        "overfit_gap": overfit_gap,
        "opt_time": opt_time,
        "fit_time": fit_time,
        "test_time": test_time,
        "model_size_bytes": model_size,
        "selected_features": selected_columns.tolist(),
    }


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

print("\n--- Summary ---")

summary = pd.DataFrame(results).T.drop(columns=["best_params", "selected_features"])
summary = summary.astype(float).sort_values("best_cv_score", ascending=False)

with pd.option_context("display.width", 200, "display.max_columns", None):
    print(summary.round(4))


# --------------------------------------------------------------------------
# Best model: selected by CROSS-VALIDATION score (not by the test set),
# so the test score stays an unbiased estimate for the winner.
# --------------------------------------------------------------------------

best = max(results, key=lambda m: results[m]["best_cv_score"])

print(
    f"\nBest model by CV {CV_SCORING}: {best} "
    f"(CV={results[best]['best_cv_score']:.4f})"
)
print(
    f"Its held-out test results -> AUC={results[best]['test_roc_auc']:.4f}, "
    f"Accuracy={results[best]['test_accuracy']:.4f}, "
    f"F1={results[best]['test_f1']:.4f}"
)

print("\nBest Model Selected Features:")
print(results[best]["selected_features"])

print(
    f"\nNo model files were written to disk. All models are logged in MLflow "
    f"(experiment 'TELCO_CHURN_RUNS'). Open the '{best}_final' run -> Artifacts to "
    f"download the model."
)
