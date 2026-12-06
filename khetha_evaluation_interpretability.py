import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC, SVR
from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor
)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from khetha_data_pipeline import KhethaDataPipeline
from khetha_ensemble_optimizer import KhethaEnsembleOptimizer


class KhethaEvaluator:
    """Handles model evaluation, explainability and drift."""

    def __init__(
        self,
        model,
        X_train,
        y_train,
        X_test,
        y_test
    ):

        self.model = model
        self.X_train = X_train.copy()
        self.y_train = y_train.copy()
        self.X_test = X_test.copy()
        self.y_test = y_test.copy()

        self.y_proba = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else None
        )

        self.output_dir = Path(__file__).resolve().parent
        self.random_state = 42

        self.false_positive_cost = 500.0
        self.false_negative_cost = 10000.0

        self.temporal_results = []
        self.drift_results = {}
        self.advanced_results = {}
        self.regression_data = None

    def get_preprocessor(self):
        """Returns an unfitted copy of the preprocessing pipeline."""

        if isinstance(self.model, Pipeline):

            return clone(
                self.model.named_steps["preprocessor"]
            )

        return "passthrough"

    @staticmethod
    def to_dense(data):

        if hasattr(data, "toarray"):
            return data.toarray()

        return np.asarray(data)

    def run_advanced_models(self, model_type):
        """Trains SVM, SVR or optimised KNN models."""

        model_type = model_type.lower()

        regression = model_type in [
            "svr",
            "knn_regressor",
            "knn_regression"
        ]

        if regression:

            if self.regression_data is None:

                raise ValueError(
                    "Regression data must be configured first."
                )

            X_train, X_test, y_train, y_test = (
                self.regression_data
            )

        else:

            X_train = self.X_train
            X_test = self.X_test
            y_train = self.y_train
            y_test = self.y_test

        preprocessor = self.get_preprocessor()

        if preprocessor == "passthrough":

            X_train_processed = X_train
            X_test_processed = X_test

        else:

            X_train_processed = preprocessor.fit_transform(
                X_train
            )

            X_test_processed = preprocessor.transform(
                X_test
            )

        X_train_processed = self.to_dense(
            X_train_processed
        )

        X_test_processed = self.to_dense(
            X_test_processed
        )

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(
            X_train_processed
        )

        X_test_scaled = scaler.transform(
            X_test_processed
        )

        pca = None

        if model_type in ["svc", "svm", "svc_rbf"]:

            estimator = SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=self.random_state
            )

        elif model_type == "svc_poly":

            estimator = SVC(
                kernel="poly",
                degree=3,
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=self.random_state
            )

        elif model_type == "svr":

            estimator = SVR(
                kernel="rbf",
                C=1000.0,
                epsilon=100.0,
                gamma="scale"
            )

        elif model_type in [
            "knn",
            "knn_classifier",
            "knn_regressor",
            "knn_regression"
        ]:

            n_components = min(
                15,
                X_train_scaled.shape[0],
                X_train_scaled.shape[1]
            )

            pca = PCA(
                n_components=n_components,
                random_state=self.random_state
            )

            X_train_scaled = pca.fit_transform(
                X_train_scaled
            )

            X_test_scaled = pca.transform(
                X_test_scaled
            )

            print(
                f"PCA components: {n_components}"
            )

            print(
                "Explained variance:",
                round(
                    float(
                        pca.explained_variance_ratio_.sum()
                    ),
                    4
                )
            )

            if regression:

                estimator = KNeighborsRegressor(
                    n_neighbors=5,
                    algorithm="ball_tree",
                    metric="manhattan",
                    weights="distance"
                )

            else:

                estimator = KNeighborsClassifier(
                    n_neighbors=5,
                    algorithm="ball_tree",
                    metric="manhattan",
                    weights="distance"
                )

        else:

            raise ValueError(
                f"Unsupported model type: {model_type}"
            )

        estimator.fit(X_train_scaled, y_train)

        predictions = estimator.predict(X_test_scaled)

        if regression:

            results = {
                "mae": float(
                    mean_absolute_error(
                        y_test, predictions
                    )
                ),
                "rmse": float(
                    np.sqrt(
                        mean_squared_error(
                            y_test, predictions
                        )
                    )
                ),
                "r2": float(
                    r2_score(y_test, predictions)
                )
            }

        else:

            results = {
                "balanced_accuracy": float(
                    balanced_accuracy_score(
                        y_test, predictions
                    )
                ),
                "precision": float(
                    precision_score(
                        y_test,
                        predictions,
                        zero_division=0
                    )
                ),
                "recall": float(
                    recall_score(
                        y_test,
                        predictions,
                        zero_division=0
                    )
                ),
                "f1": float(
                    f1_score(
                        y_test,
                        predictions,
                        zero_division=0
                    )
                )
            }

        self.advanced_results[model_type] = results

        print(f"\nAdvanced model: {model_type}")

        for name, value in results.items():

            print(f"{name}: {value:.4f}")

        return {
            "model": estimator,
            "preprocessor": preprocessor,
            "scaler": scaler,
            "pca": pca,
            "metrics": results
        }

    def generate_classification_report(self):
        """Generates classification and business cost metrics."""

        predictions = self.model.predict(
            self.X_test
        )

        if self.y_proba is None:

            raise ValueError(
                "Probability predictions are required."
            )

        matrix = confusion_matrix(
            self.y_test,
            predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = matrix.ravel()

        precision = precision_score(
            self.y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            self.y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            self.y_test,
            predictions,
            zero_division=0
        )

        roc_auc = roc_auc_score(
            self.y_test,
            self.y_proba
        )

        pr_auc = average_precision_score(
            self.y_test,
            self.y_proba
        )

        fp_cost = float(
            fp * self.false_positive_cost
        )

        fn_cost = float(
            fn * self.false_negative_cost
        )

        report = {
            "confusion_matrix": matrix.tolist(),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    self.y_test,
                    predictions
                )
            ),
            "business_costs": {
                "currency": "ZAR",
                "cost_per_fp": self.false_positive_cost,
                "cost_per_fn": self.false_negative_cost,
                "false_positive_cost": fp_cost,
                "false_negative_cost": fn_cost,
                "total_cost": fp_cost + fn_cost
            },
            "classification_report": classification_report(
                self.y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )
        }

        print("\nCLASSIFICATION REPORT")

        print(
            classification_report(
                self.y_test,
                predictions,
                zero_division=0
            )
        )

        print("Confusion Matrix:")
        print(matrix)

        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-score: {f1:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"PR-AUC: {pr_auc:.4f}")

        print(
            f"False positive cost: R{fp_cost:,.2f}"
        )

        print(
            f"False negative cost: R{fn_cost:,.2f}"
        )

        print(
            f"Total estimated cost: "
            f"R{fp_cost + fn_cost:,.2f}"
        )

        # Confusion matrix visualisation.

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.imshow(matrix, cmap="Blues")

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center"
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Non-fraud", "Fraud"])
        ax.set_yticklabels(["Non-fraud", "Fraud"])

        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_title("Fraud Detection Confusion Matrix")

        fig.tight_layout()

        fig.savefig(
            self.output_dir / "confusion_matrix.png",
            dpi=150
        )

        plt.close(fig)

        # ROC curve.

        fpr, tpr, _ = roc_curve(
            self.y_test,
            self.y_proba
        )

        plt.figure(figsize=(7, 5))

        plt.plot(
            fpr,
            tpr,
            label=f"ROC-AUC = {roc_auc:.4f}"
        )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--"
        )

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            self.output_dir / "roc_curve.png",
            dpi=150
        )

        plt.close()

        # Precision-recall curve.

        pr_precision, pr_recall, _ = (
            precision_recall_curve(
                self.y_test,
                self.y_proba
            )
        )

        plt.figure(figsize=(7, 5))

        plt.plot(
            pr_recall,
            pr_precision,
            label=f"Average Precision = {pr_auc:.4f}"
        )

        plt.axhline(
            float(np.mean(self.y_test)),
            linestyle="--",
            label="Fraud prevalence"
        )

        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            self.output_dir / "precision_recall_curve.png",
            dpi=150
        )

        plt.close()

        return report

    def apply_shap_explanations(self, n_samples=50):
        """Generates global and local SHAP explanations."""

        print("\nSHAP EXPLAINABILITY")

        sample = self.X_test.sample(
            n=min(n_samples, len(self.X_test)),
            random_state=self.random_state
        )

        if isinstance(self.model, Pipeline):

            preprocessor = self.model.named_steps[
                "preprocessor"
            ]

            tree_model = self.model.named_steps[
                "model"
            ]

            processed = preprocessor.transform(
                sample
            )

            feature_names = (
                preprocessor.get_feature_names_out()
            )

        else:

            tree_model = self.model
            processed = sample
            feature_names = sample.columns.tolist()

        processed = self.to_dense(processed)

        processed_df = pd.DataFrame(
            processed,
            columns=feature_names,
            index=sample.index
        )

        explainer = shap.TreeExplainer(tree_model)

        shap_values = explainer.shap_values(
            processed_df
        )

        expected_value = explainer.expected_value

        # Handle different SHAP output formats.

        if isinstance(shap_values, list):

            fraud_shap = np.asarray(shap_values[1])

        else:

            shap_values = np.asarray(shap_values)

            if shap_values.ndim == 3:

                fraud_shap = shap_values[:, :, 1]

            else:

                fraud_shap = shap_values

        expected_array = np.asarray(
            expected_value
        ).reshape(-1)

        base_value = float(
            expected_array[1]
            if len(expected_array) > 1
            else expected_array[0]
        )

        # Global summary plot.

        shap.summary_plot(
            fraud_shap,
            processed_df,
            show=False
        )

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "shap_summary.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close("all")

        # Global feature importance.

        importance = pd.DataFrame({
            "feature": feature_names,
            "mean_absolute_shap": np.abs(
                fraud_shap
            ).mean(axis=0)
        }).sort_values(
            "mean_absolute_shap",
            ascending=False
        )

        importance.to_csv(
            self.output_dir / "shap_feature_importance.csv",
            index=False
        )

        print("\nTop SHAP features:")

        print(
            importance.head(10).to_string(
                index=False
            )
        )

        # Local force plots for three claim instances.

        local_plots = []

        for i in range(min(3, len(sample))):

            force_plot = shap.force_plot(
                base_value,
                fraud_shap[i],
                processed_df.iloc[i],
                matplotlib=False
            )

            filename = (
                f"shap_force_claim_{i + 1}.html"
            )

            shap.save_html(
                str(self.output_dir / filename),
                force_plot
            )

            local_plots.append({
                "claim_row": str(sample.index[i]),
                "file": filename,
                "base_value": base_value,
                "shap_values": fraud_shap[i].tolist()
            })

            print(f"Saved: {filename}")

        return {
            "feature_importance": importance.to_dict(
                orient="records"
            ),
            "shap_values": fraud_shap.tolist(),
            "feature_names": list(feature_names),
            "global_plot": "shap_summary.png",
            "local_force_plots": local_plots
        }

    def temporal_validation(
        self,
        X_historical,
        y_historical,
        current_date_col
    ):
        """Evaluates chronological stability across quarters."""

        print("\nTEMPORAL VALIDATION")

        historical = X_historical.copy()

        historical["_target"] = np.asarray(
            y_historical
        )

        if isinstance(current_date_col, str):

            historical["_date"] = pd.to_datetime(
                historical[current_date_col],
                errors="coerce"
            )

            historical = historical.drop(
                columns=[current_date_col]
            )

        else:

            historical["_date"] = pd.to_datetime(
                np.asarray(current_date_col),
                errors="coerce"
            )

        historical = historical.dropna(
            subset=["_date", "_target"]
        ).sort_values("_date")

        historical["_quarter"] = (
            historical["_date"].dt.to_period("Q")
        )

        quarters = sorted(
            historical["_quarter"].unique()
        )

        if len(quarters) < 5:

            raise ValueError(
                "At least five chronological quarters "
                "are required for four temporal splits."
            )

        splitter = TimeSeriesSplit(n_splits=4)

        results = []

        for fold, (train_idx, val_idx) in enumerate(
            splitter.split(quarters),
            start=1
        ):

            train_quarters = [
                quarters[i] for i in train_idx
            ]

            val_quarters = [
                quarters[i] for i in val_idx
            ]

            train_rows = historical[
                historical["_quarter"].isin(
                    train_quarters
                )
            ]

            X_fold_train = train_rows.drop(
                columns=[
                    "_target",
                    "_date",
                    "_quarter"
                ]
            )

            y_fold_train = train_rows["_target"]

            if y_fold_train.nunique() < 2:

                print(
                    f"Fold {fold} skipped: "
                    "training data has one class."
                )

                continue

            fold_model = clone(self.model)

            fold_model.fit(
                X_fold_train,
                y_fold_train
            )

            for quarter in val_quarters:

                val_rows = historical[
                    historical["_quarter"] == quarter
                ]

                X_fold_val = val_rows.drop(
                    columns=[
                        "_target",
                        "_date",
                        "_quarter"
                    ]
                )

                y_fold_val = val_rows["_target"]

                predictions = fold_model.predict(
                    X_fold_val
                )

                recall = recall_score(
                    y_fold_val,
                    predictions,
                    zero_division=0
                )

                f1 = f1_score(
                    y_fold_val,
                    predictions,
                    zero_division=0
                )

                results.append({
                    "fold": fold,
                    "quarter": str(quarter),
                    "recall": float(recall),
                    "f1": float(f1),
                    "records": len(val_rows)
                })

                print(
                    f"{quarter} | "
                    f"Recall: {recall:.4f} | "
                    f"F1: {f1:.4f}"
                )

        results_df = pd.DataFrame(results)

        if len(results_df) < 2:

            raise ValueError(
                "Insufficient temporal evaluation results."
            )

        results_df["rolling_f1"] = (
            results_df["f1"]
            .rolling(window=3, min_periods=1)
            .mean()
        )

        results_df["rolling_recall"] = (
            results_df["recall"]
            .rolling(window=3, min_periods=1)
            .mean()
        )

        previous_f1 = float(
            results_df["f1"].iloc[:-1].tail(3).mean()
        )

        latest_f1 = float(
            results_df["f1"].iloc[-1]
        )

        f1_decay = (
            (previous_f1 - latest_f1) / previous_f1
            if previous_f1 > 0
            else 0.0
        )

        previous_recall = float(
            results_df["recall"].iloc[:-1].tail(3).mean()
        )

        latest_recall = float(
            results_df["recall"].iloc[-1]
        )

        recall_decay = (
            (previous_recall - latest_recall)
            / previous_recall
            if previous_recall > 0
            else 0.0
        )

        performance_flag = bool(
            f1_decay > 0.10
            or recall_decay > 0.10
        )

        self.temporal_results = (
            results_df.to_dict(orient="records")
        )

        results_df.to_csv(
            self.output_dir / "temporal_validation.csv",
            index=False
        )

        plt.figure(figsize=(10, 5))

        plt.plot(
            results_df["quarter"],
            results_df["rolling_f1"],
            marker="o",
            label="Rolling F1"
        )

        plt.plot(
            results_df["quarter"],
            results_df["rolling_recall"],
            marker="s",
            label="Rolling Recall"
        )

        plt.xticks(rotation=45)
        plt.ylabel("Score")
        plt.title("Temporal Model Performance")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            self.output_dir / "temporal_performance.png",
            dpi=150
        )

        plt.close()

        print(f"F1 decay: {f1_decay:.2%}")
        print(f"Recall decay: {recall_decay:.2%}")

        print(
            "Performance degradation:",
            performance_flag
        )

        return {
            "quarterly_results": self.temporal_results,
            "f1_decay": float(f1_decay),
            "recall_decay": float(recall_decay),
            "performance_flag": performance_flag
        }

    def calculate_psi_drift(
        self,
        feature_name,
        expected_dist,
        actual_dist
    ):
        """Calculates Population Stability Index."""

        expected = pd.Series(expected_dist)
        actual = pd.Series(actual_dist)

        if expected.empty or actual.empty:

            raise ValueError(
                "PSI requires non-empty distributions."
            )

        numeric = (
            pd.api.types.is_numeric_dtype(expected)
            and not pd.api.types.is_bool_dtype(expected)
        )

        if numeric:

            expected_numeric = pd.to_numeric(
                expected,
                errors="coerce"
            ).replace(
                [np.inf, -np.inf],
                np.nan
            )

            actual_numeric = pd.to_numeric(
                actual,
                errors="coerce"
            ).replace(
                [np.inf, -np.inf],
                np.nan
            )

            valid = expected_numeric.dropna()

            if valid.empty:

                expected_bins = expected.astype(
                    "string"
                ).fillna("__MISSING__")

                actual_bins = actual.astype(
                    "string"
                ).fillna("__MISSING__")

            else:

                if valid.nunique() == 1:

                    value = float(valid.iloc[0])

                    edges = np.array([
                        -np.inf,
                        value,
                        np.nextafter(value, np.inf),
                        np.inf
                    ])

                    edges = np.unique(edges)

                    expected_bins = pd.cut(
                        expected_numeric,
                        bins=edges,
                        include_lowest=True,
                        right=False
                    )

                    actual_bins = pd.cut(
                        actual_numeric,
                        bins=edges,
                        include_lowest=True,
                        right=False
                    )

                else:

                    quantiles = np.unique(
                        np.quantile(
                            valid,
                            np.linspace(0, 1, 11)
                        )
                    )

                    edges = np.concatenate((
                        [-np.inf],
                        quantiles[1:-1],
                        [np.inf]
                    ))

                    expected_bins = pd.cut(
                        expected_numeric,
                        bins=edges,
                        include_lowest=True
                    )

                    actual_bins = pd.cut(
                        actual_numeric,
                        bins=edges,
                        include_lowest=True
                    )

                expected_bins = (
                    expected_bins.astype("string")
                    .fillna("__MISSING__")
                )

                actual_bins = (
                    actual_bins.astype("string")
                    .fillna("__MISSING__")
                )

        else:

            expected_bins = expected.astype(
                "string"
            ).fillna("__MISSING__")

            actual_bins = actual.astype(
                "string"
            ).fillna("__MISSING__")

        categories = sorted(
            set(expected_bins.unique())
            | set(actual_bins.unique())
        )

        expected_pct = (
            expected_bins.value_counts(
                normalize=True
            ).reindex(
                categories,
                fill_value=0
            ).to_numpy(dtype=float)
        )

        actual_pct = (
            actual_bins.value_counts(
                normalize=True
            ).reindex(
                categories,
                fill_value=0
            ).to_numpy(dtype=float)
        )

        epsilon = 1e-6

        expected_pct = np.maximum(
            expected_pct,
            epsilon
        )

        actual_pct = np.maximum(
            actual_pct,
            epsilon
        )

        expected_pct /= expected_pct.sum()
        actual_pct /= actual_pct.sum()

        psi = float(
            np.sum(
                (actual_pct - expected_pct)
                * np.log(
                    actual_pct / expected_pct
                )
            )
        )

        if psi < 0.10:

            drift_level = "stable"

        elif psi < 0.25:

            drift_level = "monitor"

        else:

            drift_level = "retrain"

        result = {
            "feature": feature_name,
            "psi": psi,
            "drift_level": drift_level,
            "bins": categories,
            "expected_percentages": (
                expected_pct * 100
            ).tolist(),
            "actual_percentages": (
                actual_pct * 100
            ).tolist()
        }

        self.drift_results[feature_name] = result

        print(
            f"{feature_name}: "
            f"PSI = {psi:.4f} | "
            f"{drift_level.upper()}"
        )

        return result

    def check_retraining_triggers(
        self,
        drift_results,
        temporal_results
    ):
        """Triggers retraining review based on monitoring."""

        reasons = []

        for feature, result in drift_results.items():

            if result["psi"] >= 0.25:

                reasons.append(
                    f"Significant drift in {feature}"
                )

        if temporal_results["f1_decay"] > 0.10:

            reasons.append(
                "F1 performance declined by more than 10%"
            )

        if temporal_results["recall_decay"] > 0.10:

            reasons.append(
                "Recall declined by more than 10%"
            )

        monitor_features = [
            feature
            for feature, result in drift_results.items()
            if result["drift_level"] == "monitor"
        ]

        retrain = bool(reasons)

        if retrain:

            status = "retrain"

        elif monitor_features:

            status = "monitor"

        else:

            status = "stable"

        result = {
            "retraining_required": retrain,
            "status": status,
            "reasons": reasons,
            "monitor_features": monitor_features
        }

        print("\nRETRAINING TRIGGERS")

        print(f"Status: {status.upper()}")
        print(f"Retraining required: {retrain}")

        for reason in reasons:

            print(f"- {reason}")

        if monitor_features:

            print(
                "Features requiring monitoring:",
                monitor_features
            )

        return result


if __name__ == "__main__":

    print("=" * 60)
    print("KHETHA MUTUAL - MILESTONE 4")
    print("=" * 60)

    base_dir = Path(__file__).resolve().parent

    claims = pd.read_csv(
        base_dir / "claims_data.csv"
    )

    key_features = [
        "province",
        "claim_type",
        "submission_channel",
        "vehicle_age_years",
        "policyholder_tenure_months",
        "prior_claims_count",
        "tracking_device_installed"
    ]

    # Milestone 1 integration.

    pipeline = KhethaDataPipeline(claims)

    X_train, X_test, y_train, y_test = pipeline.run(
        "fraud_label",
        key_features
    )

    # Milestone 3 integration.
    # Reuse the best Bayesian optimisation parameters.

    optimizer = KhethaEnsembleOptimizer(
        X_train,
        y_train,
        X_test,
        y_test
    )

    estimator = RandomForestClassifier(
        n_estimators=41,
        max_depth=4,
        min_samples_split=2,
        ccp_alpha=0.0002915443189153752,
        max_features="sqrt",
        oob_score=True,
        bootstrap=True,
        class_weight="balanced",
        random_state=42,
        n_jobs=1
    )

    optimized_model = optimizer.create_pipeline(
        estimator
    )

    optimized_model.fit(X_train, y_train)

    optimizer.tuned_model = optimized_model

    print("\nMilestone 3 optimised model loaded and refitted.")

    evaluator = KhethaEvaluator(
        optimized_model,
        X_train,
        y_train,
        X_test,
        y_test
    )

    # Read business cost configuration if provided.

    config_path = base_dir / "config.json"

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    business_costs = config.get(
        "business_costs",
        {}
    )

    evaluator.false_positive_cost = float(
        business_costs.get(
            "false_positive_cost",
            500
        )
    )

    evaluator.false_negative_cost = float(
        business_costs.get(
            "false_negative_cost",
            10000
        )
    )

    print("\nBusiness cost assumptions:")

    print(
        "Cost per false positive:",
        evaluator.false_positive_cost
    )

    print(
        "Cost per false negative:",
        evaluator.false_negative_cost
    )

    # Classification evaluation.

    classification_results = (
        evaluator.generate_classification_report()
    )

    # Advanced classification models.

    evaluator.run_advanced_models("svc_rbf")
    evaluator.run_advanced_models("svc_poly")
    evaluator.run_advanced_models("knn_classifier")

    # Prepare regression data using Milestone 1.

    regression_pipeline = KhethaDataPipeline(
        claims
    )

    evaluator.regression_data = (
        regression_pipeline.run(
            "claim_amount",
            key_features
        )
    )

    # Advanced regression models.

    evaluator.run_advanced_models("svr")
    evaluator.run_advanced_models("knn_regressor")

    # SHAP global and local explanations.

    shap_results = evaluator.apply_shap_explanations(
        n_samples=50
    )

    # Chronological validation.

    historical = claims[
        key_features + ["claim_date"]
    ].copy()

    temporal_results = evaluator.temporal_validation(
        historical,
        claims["fraud_label"],
        "claim_date"
    )

    # Compare the latest quarter with earlier quarters.

    drift_data = claims.copy()

    drift_data["claim_date"] = pd.to_datetime(
        drift_data["claim_date"],
        errors="coerce"
    )

    drift_data = drift_data.dropna(
        subset=["claim_date"]
    )

    drift_data["quarter"] = (
        drift_data["claim_date"].dt.to_period("Q")
    )

    latest_quarter = drift_data["quarter"].max()

    expected_data = drift_data[
        drift_data["quarter"] < latest_quarter
    ]

    actual_data = drift_data[
        drift_data["quarter"] == latest_quarter
    ]

    print("\nPOPULATION STABILITY INDEX")

    print(
        f"Reference records: {len(expected_data)}"
    )

    print(
        f"Current quarter: {latest_quarter}"
    )

    print(
        f"Current records: {len(actual_data)}"
    )

    for feature in key_features:

        evaluator.calculate_psi_drift(
            feature,
            expected_data[feature],
            actual_data[feature]
        )

    retraining_results = (
        evaluator.check_retraining_triggers(
            evaluator.drift_results,
            temporal_results
        )
    )

    # Save complete evaluation results.

    final_results = {
        "classification": classification_results,
        "advanced_models": evaluator.advanced_results,
        "shap": shap_results,
        "temporal_validation": temporal_results,
        "feature_drift": evaluator.drift_results,
        "retraining": retraining_results
    }

    with open(
        base_dir / "evaluation_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 60)

    for metric in [
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc"
    ]:

        print(
            f"{metric}: "
            f"{classification_results[metric]:.4f}"
        )

    print(
        "Estimated business cost: "
        f"R{classification_results['business_costs']['total_cost']:,.2f}"
    )

    print(
        "Retraining required:",
        retraining_results["retraining_required"]
    )

    print(
        "Monitoring status:",
        retraining_results["status"]
    )

    print(
        "Evaluation results saved to evaluation_results.json"
    )

    print("\n" + "=" * 60)
    print("MILESTONE 4 EVALUATION COMPLETE")
    print("=" * 60)
