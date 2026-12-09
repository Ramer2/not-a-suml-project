"""
Task 5 - Train four classifiers, track them with MLflow, keep and register the best.

Start the tracking server first (project root, separate terminal):
    mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
Then:
    python train_model.py

One execution = four runs in the "iris-model-zoo" experiment. All metrics logged for
comparison come from the same 20% VALIDATION split; the winner is the highest f1_macro.
"""
import json
import tempfile
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # write images to files, no window needed
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT = "iris-model-zoo"
REGISTERED_MODEL = "IrisModel"
VERSION = "v1.0.0"  # project version tag, NOT the MLflow registry version
SEED = 67
APP_DIR = Path(__file__).resolve().parent / "app"

# --- Data: one reproducible split shared by all four models ---
iris = load_iris()
X_train, X_val, y_train, y_val = train_test_split(
    iris.data, iris.target, test_size=0.20, random_state=SEED  # same split as Task 1
)

# Each entry: (classifier, its own meaningful parameters).
# LR, SVM and KNN depend on feature scale, so they get a StandardScaler inside a Pipeline:
# the scaler is fitted on training data only and is saved together with the model.
# SVC keeps its default (no predict_proba): probability=True is deprecated in sklearn 1.9,
# so SVM's ROC-AUC is recorded as "not calculated" instead of a made-up number.
CANDIDATES = {
    "Random Forest": (RandomForestClassifier, {"n_estimators": 100, "max_depth": 4, "random_state": SEED}),
    "Logistic Regression": (LogisticRegression, {"C": 1.0, "max_iter": 1000}),
    "SVM": (SVC, {"C": 1.0, "kernel": "rbf", "gamma": "scale"}),
    "KNN": (KNeighborsClassifier, {"n_neighbors": 5, "weights": "uniform"}),
}
SCALED = {"Logistic Regression", "SVM", "KNN"}

# MLflow saves sklearn models with skops, which refuses Random Forest's tree and KNN's
# KD-tree types unless we mark them trusted. Safe: we trained these models ourselves.
SKOPS_TRUSTED = [
    "sklearn.tree._tree.Tree",
    "sklearn.neighbors._kd_tree.KDTree",
    "sklearn.metrics._dist_metrics.EuclideanDistance64",
]

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT)

results = []
for name, (cls, params) in CANDIDATES.items():
    clf = cls(**params)
    model = make_pipeline(StandardScaler(), clf) if name in SCALED else clf

    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)  # validation data never goes into fit()
        y_pred = model.predict(X_val)
        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "f1_macro": f1_score(y_val, y_pred, average="macro"),
            "precision_macro": precision_score(y_val, y_pred, average="macro"),
            "recall_macro": recall_score(y_val, y_pred, average="macro"),
        }
        # Multiclass ROC-AUC needs a probability per class; only log it when the model has them.
        if hasattr(model, "predict_proba"):
            metrics["roc_auc_ovr_macro"] = roc_auc_score(
                y_val, model.predict_proba(X_val), multi_class="ovr", average="macro"
            )
        else:
            mlflow.set_tag("roc_auc_ovr_macro", "not calculated (no predict_proba)")

        mlflow.log_params(params)
        mlflow.log_param("scaler", "StandardScaler" if name in SCALED else "none")
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"version": VERSION, "model_name": name, "eval_split": "validation"})

        # Artifacts go into a fresh temp dir per run, so runs never overwrite each other's files.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            disp = ConfusionMatrixDisplay.from_predictions(
                y_val, y_pred, display_labels=iris.target_names
            )
            disp.ax_.set_title(f"{name} - validation confusion matrix")
            disp.figure_.savefig(tmp / "confusion_matrix.png", bbox_inches="tight")
            plt.close(disp.figure_)

            (tmp / "classification_report.txt").write_text(
                classification_report(y_val, y_pred, target_names=iris.target_names, digits=4)
            )
            joblib.dump(model, tmp / "model.joblib")
            mlflow.log_artifacts(tmp)

        # MLflow-format model: this is what gets registered (only for the winner, below).
        model_info = mlflow.sklearn.log_model(
            model, name="model", input_example=X_train[:2], skops_trusted_types=SKOPS_TRUSTED
        )

    results.append(
        {"name": name, "model": model, "metrics": metrics,
         "run_id": run.info.run_id, "model_uri": model_info.model_uri}
    )
    print(f"{name:<20} f1_macro={metrics['f1_macro']:.4f}  accuracy={metrics['accuracy']:.4f}  run={run.info.run_id}")

# --- Pick the winner by validation F1-macro (on a tie, the earlier model in CANDIDATES wins) ---
best = max(results, key=lambda r: r["metrics"]["f1_macro"])

# --- Save winner for the Streamlit app: model and metadata from the SAME run ---
joblib.dump(best["model"], APP_DIR / "model.joblib")

# --- Register only the winner; each call adds a new version of IrisModel ---
registered = mlflow.register_model(best["model_uri"], REGISTERED_MODEL)

meta = {
    "best_model": best["name"],
    "metrics": {k: round(v, 4) for k, v in best["metrics"].items()},
    "eval_split": "validation (20%, random_state=67)",
    "mlflow_run_id": best["run_id"],
    "version": VERSION,
    "registered_model": REGISTERED_MODEL,
    "registry_version": int(registered.version),
}
(APP_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

# --- Sanity check: the saved file loads and predicts before we open Streamlit ---
loaded = joblib.load(APP_DIR / "model.joblib")
assert (loaded.predict(X_val) == best["model"].predict(X_val)).all()
print(f"Check: app/model.joblib predicts {iris.target_names[loaded.predict([[5.1, 3.5, 1.4, 0.2]])[0]]} for a setosa flower")

print(f"\nBest model: {best['name']} (f1_macro={best['metrics']['f1_macro']:.4f})")
print(f"Registered {REGISTERED_MODEL} version {registered.version}, run {best['run_id']}")
