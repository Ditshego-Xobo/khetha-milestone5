import inspect
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    plot_tree
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_validate
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from khetha_data_pipeline import KhethaDataPipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


class KhethaBaselineEngine:
    """Builds and validates baseline supervised learning models."""

    def __init__(self, X_train, y_train, X_test, y_test, task_type):
        self.X_train = X_train.copy()
        self.y_train = y_train.copy()
        self.X_test = X_test.copy()
        self.y_test = y_test.copy()
        self.task_type = task_type
        self.best_model = None
        self.best_ccp_alpha = None
        self.complexity_results = []

    def create_preprocessor(self, scale_numeric=False):
        """Prepares numeric and categorical features."""

        numeric_cols = self.X_train.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_cols = [
            col for col in self.X_train.columns
            if col not in numeric_cols
        ]

        numeric_steps = [
            ("imputer", SimpleImputer(strategy="median"))
        ]

        if scale_numeric:
            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        numeric_pipeline = Pipeline(numeric_steps)

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ])

        return ColumnTransformer([
            ("numeric", numeric_pipeline, numeric_cols),
            (
                "categorical",
                categorical_pipeline,
                categorical_cols
            )
        ])

    def build_tree_baseline(
        self,
        task_type,
        max_depth=None,
        ccp_alpha=0.0,
        min_samples_split=2
    ):
        """Trains a decision tree with complexity controls."""

        parameters = {
            "max_depth": max_depth,
            "ccp_alpha": ccp_alpha,
            "min_samples_split": min_samples_split,
            "random_state": 42
        }

        if task_type == "classification":
            estimator = DecisionTreeClassifier(**parameters)

        elif task_type == "regression":
            estimator = DecisionTreeRegressor(**parameters)

        else:
            raise ValueError("Unsupported task type")

        model = Pipeline([
            ("preprocessor", self.create_preprocessor()),
            ("model", estimator)
        ])

        model.fit(self.X_train, self.y_train)

        logger.info(
            "Decision tree trained | Task: %s | Depth: %s | Alpha: %s",
            task_type,
            max_depth,
            ccp_alpha
        )

        return model

    def build_logistic_baseline(self, multi_class=False):
        """Trains binary or multinomial logistic regression."""

        parameters = {
            "solver": "lbfgs",
            "max_iter": 1000,
            "class_weight": "balanced",
            "random_state": 42
        }

        # Compatibility with older sklearn versions.
        supported_parameters = inspect.signature(
            LogisticRegression
        ).parameters

        if multi_class and "multi_class" in supported_parameters:
            parameters["multi_class"] = "multinomial"

        estimator = LogisticRegression(**parameters)

        model = Pipeline([
            (
                "preprocessor",
                self.create_preprocessor(scale_numeric=True)
            ),
            ("model", estimator)
        ])

        model.fit(self.X_train, self.y_train)

        logger.info(
            "Logistic regression trained | Multiclass: %s",
            multi_class
        )

        return model

    def diagnose_model(self, train_score, val_score):
        """Detects overfitting and underfitting."""

        gap = train_score - val_score

        if gap > 0.15:
            status = "OVERFITTING"

        elif train_score < 0.7 and val_score < 0.7:
            status = "UNDERFITTING"

        else:
            status = "ACCEPTABLE FIT"

        logger.info(
            "%s | Train: %.4f | Validation: %.4f | Gap: %.4f",
            status,
            train_score,
            val_score,
            gap
        )

        return status

    def run_cross_validation(self, model, cv_folds=5):
        """Executes cross-validation and aggregates scores."""

        if self.task_type == "classification":

            cv = StratifiedKFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=42
            )

            scoring = "balanced_accuracy"

        else:

            cv = KFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=42
            )

            scoring = "r2"

        results = cross_validate(
            model,
            self.X_train,
            self.y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            error_score="raise"
        )

        scores = results["test_score"]

        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        train_score = float(np.mean(results["train_score"]))

        print(f"Scoring metric: {scoring}")
        print(f"Validation scores: {scores}")
        print(f"Mean +/- Std: {mean_score:.4f} +/- {std_score:.4f}")

        self.diagnose_model(train_score, mean_score)

        return {
            "mean": mean_score,
            "std": std_score,
            "scores": scores
        }

    def control_tree_complexity(self, max_candidates=10):
        """Tunes depth, minimum samples and pruning alpha."""

        preprocessor = self.create_preprocessor()

        X_processed = preprocessor.fit_transform(
            self.X_train
        )

        if self.task_type == "classification":
            tree = DecisionTreeClassifier(random_state=42)

        else:
            tree = DecisionTreeRegressor(random_state=42)

        pruning_path = tree.cost_complexity_pruning_path(
            X_processed,
            self.y_train
        )

        alphas = np.unique(pruning_path.ccp_alphas)
        alphas = alphas[alphas >= 0]

        if len(alphas) > 1:
            alphas = alphas[:-1]

        if len(alphas) > max_candidates:

            indexes = np.linspace(
                0,
                len(alphas) - 1,
                max_candidates,
                dtype=int
            )

            alphas = alphas[indexes]

        best_score = -np.inf
        best_alpha = 0.0

        self.complexity_results = []

        print("\nTree complexity tuning:")

        for depth in [3, 5, 10]:

            for min_split in [2, 10]:

                for alpha in alphas:

                    model = self.build_tree_baseline(
                        self.task_type,
                        max_depth=depth,
                        ccp_alpha=float(alpha),
                        min_samples_split=min_split
                    )

                    result = self.run_cross_validation(model)

                    self.complexity_results.append({
                        "max_depth": depth,
                        "min_samples_split": min_split,
                        "ccp_alpha": float(alpha),
                        "validation_score": result["mean"]
                    })

                    if result["mean"] > best_score:

                        best_score = result["mean"]
                        best_alpha = float(alpha)
                        self.best_model = model

        self.best_ccp_alpha = best_alpha

        print("\nBest tree parameters:")

        print(
            self.best_model.named_steps["model"].get_params()
        )

        print(f"Optimal ccp_alpha: {best_alpha:.6f}")
        print(f"Best validation score: {best_score:.4f}")

        return best_alpha, self.best_model

    def visualize_top_splits(self, model, max_depth=3):
        """Saves a visualisation of the first tree levels."""

        estimator = model.named_steps["model"]

        feature_names = (
            model.named_steps["preprocessor"]
            .get_feature_names_out()
        )

        fig, ax = plt.subplots(figsize=(20, 10))

        plot_tree(
            estimator,
            feature_names=feature_names.tolist(),
            filled=True,
            rounded=True,
            max_depth=max_depth,
            fontsize=8,
            ax=ax
        )

        ax.set_title(
            f"Khetha Mutual - {self.task_type.title()} Tree"
        )

        output_dir = Path(__file__).resolve().parent

        filename = output_dir / (
            f"{self.task_type}_tree_top_splits.png"
        )

        fig.savefig(
            filename,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Tree visualisation saved: {filename.name}")

        return fig

    def compare_regression_baselines(self):
        """Compares linear regression and decision trees."""

        if self.task_type != "regression":
            raise ValueError("Regression task required")

        linear_model = Pipeline([
            (
                "preprocessor",
                self.create_preprocessor(scale_numeric=True)
            ),
            ("model", LinearRegression())
        ])

        linear_model.fit(self.X_train, self.y_train)

        tree_model = self.build_tree_baseline(
            "regression",
            max_depth=5
        )

        print("\nLinear regression baseline:")

        linear_results = self.run_cross_validation(
            linear_model
        )

        print("\nDecision tree regression baseline:")

        tree_results = self.run_cross_validation(
            tree_model
        )

        print("\nRegression baseline comparison:")
        print(f"Linear R2: {linear_results['mean']:.4f}")
        print(f"Tree R2: {tree_results['mean']:.4f}")

        return {
            "linear_regression": linear_results,
            "decision_tree": tree_results
        }

    def compare_claim_subsets(self):
        """Compares regression models across claim types."""

        if "claim_type" not in self.X_train.columns:
            return {}

        results = {}

        for claim_type in self.X_train["claim_type"].unique():

            mask = self.X_train["claim_type"] == claim_type

            X_subset = self.X_train.loc[mask]
            y_subset = self.y_train.loc[mask]

            if len(X_subset) < 25:
                continue

            test_mask = (
                self.X_test["claim_type"] == claim_type
            )

            subset_engine = KhethaBaselineEngine(
                X_subset,
                y_subset,
                self.X_test.loc[test_mask],
                self.y_test.loc[test_mask],
                "regression"
            )

            print(f"\nClaim subset: {claim_type}")

            results[str(claim_type)] = (
                subset_engine.compare_regression_baselines()
            )

        return results


if __name__ == "__main__":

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

    print("=" * 60)
    print("KHETHA MUTUAL - MILESTONE 2")
    print("=" * 60)

    # FRAUD CLASSIFICATION

    print("\n--- FRAUD CLASSIFICATION ---")

    fraud_pipeline = KhethaDataPipeline(claims)

    X_train, X_test, y_train, y_test = fraud_pipeline.run(
        "fraud_label",
        key_features
    )

    fraud_engine = KhethaBaselineEngine(
        X_train,
        y_train,
        X_test,
        y_test,
        "classification"
    )

    fraud_tree = fraud_engine.build_tree_baseline(
        "classification"
    )

    fraud_engine.run_cross_validation(fraud_tree)

    fraud_engine.visualize_top_splits(fraud_tree)

    logistic_model = fraud_engine.build_logistic_baseline()

    fraud_engine.run_cross_validation(logistic_model)

    fraud_alpha, best_fraud_tree = (
        fraud_engine.control_tree_complexity()
    )

    # CLAIM COST REGRESSION

    print("\n--- CLAIM COST REGRESSION ---")

    cost_pipeline = KhethaDataPipeline(claims)

    X_train, X_test, y_train, y_test = cost_pipeline.run(
        "claim_amount",
        key_features
    )

    cost_engine = KhethaBaselineEngine(
        X_train,
        y_train,
        X_test,
        y_test,
        "regression"
    )

    cost_tree = cost_engine.build_tree_baseline(
        "regression"
    )

    cost_engine.run_cross_validation(cost_tree)

    cost_engine.visualize_top_splits(cost_tree)

    cost_engine.compare_regression_baselines()

    cost_alpha, best_cost_tree = (
        cost_engine.control_tree_complexity()
    )

    cost_engine.compare_claim_subsets()

    print("\n" + "=" * 60)
    print("MILESTONE 2 BASELINE MODELLING COMPLETE")
    print("=" * 60)
