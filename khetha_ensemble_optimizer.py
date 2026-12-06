import inspect
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import optuna

from scipy.stats import loguniform, randint, t

from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split
)
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline

from khetha_data_pipeline import KhethaDataPipeline
from khetha_baseline_models import KhethaBaselineEngine


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


class KhethaEnsembleOptimizer:
    """Manages ensemble training, tuning and nested validation."""

    def __init__(self, X_train, y_train, X_test, y_test):

        self.X_train = X_train.copy()
        self.y_train = y_train.copy()
        self.X_test = X_test.copy()
        self.y_test = y_test.copy()

        self.tuned_model = None
        self.current_model = None
        self.random_state = 42

        self.oob_score = None
        self.oob_balanced_accuracy = None
        self.early_stopping_history = []
        self.weight_trajectory = []
        self.convergence_trajectory = []
        self.bayesian_trajectory = []
        self.nested_scores = []

        self.baseline_engine = KhethaBaselineEngine(
            X_train,
            y_train,
            X_test,
            y_test,
            "classification"
        )

    def create_pipeline(self, estimator):
        """Creates a leakage-safe preprocessing pipeline."""

        return Pipeline([
            (
                "preprocessor",
                self.baseline_engine.create_preprocessor()
            ),
            ("model", estimator)
        ])

    def create_cv(self, folds=5):
        """Creates stratified cross-validation folds."""

        return StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=self.random_state
        )

    def diagnose_bias_variance(
        self,
        train_score,
        validation_score,
        noise_level=0.0
    ):
        """Selects bagging or boosting based on diagnostics."""

        gap = train_score - validation_score

        if noise_level >= 0.2:

            strategy = "random_forest"
            reason = "High noise: prefer bagging"

        elif gap > 0.15:

            strategy = "random_forest"
            reason = "High variance: prefer bagging"

        elif train_score < 0.7 and validation_score < 0.7:

            strategy = "gradient_boosting"
            reason = "High bias: prefer boosting"

        else:

            strategy = "random_forest"
            reason = "Stable general-purpose ensemble"

        logger.info(
            "Bias-variance diagnosis: %s",
            reason
        )

        return strategy

    def build_ensembles(self, strategy="random_forest"):
        """Builds and trains the selected ensemble."""

        if strategy == "random_forest":

            estimator = RandomForestClassifier(
                n_estimators=100,
                max_features="sqrt",
                oob_score=True,
                bootstrap=True,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=-1
            )

            model = self.create_pipeline(estimator)

            model.fit(self.X_train, self.y_train)

            fitted = model.named_steps["model"]

            self.oob_score = float(fitted.oob_score_)

            oob_probabilities = fitted.oob_decision_function_

            valid = (
                np.isfinite(oob_probabilities).all(axis=1)
                & (oob_probabilities.sum(axis=1) > 0)
            )

            if valid.any():

                oob_predictions = fitted.classes_[
                    np.argmax(
                        oob_probabilities[valid],
                        axis=1
                    )
                ]

                self.oob_balanced_accuracy = float(
                    balanced_accuracy_score(
                        np.asarray(self.y_train)[valid],
                        oob_predictions
                    )
                )

            print("\nRandom Forest trained")
            print(f"OOB accuracy: {self.oob_score:.4f}")

            if self.oob_balanced_accuracy is not None:
                print(
                    "OOB balanced accuracy:",
                    round(self.oob_balanced_accuracy, 4)
                )

        elif strategy == "gradient_boosting":

            estimator = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.05,
                subsample=0.8,
                max_depth=3,
                random_state=self.random_state
            )

            X_fit, X_val, y_fit, y_val = train_test_split(
                self.X_train,
                self.y_train,
                test_size=0.2,
                stratify=self.y_train,
                random_state=self.random_state
            )

            candidate = self.create_pipeline(estimator)

            candidate.fit(X_fit, y_fit)

            preprocessor = candidate.named_steps[
                "preprocessor"
            ]

            fitted = candidate.named_steps["model"]

            X_val_processed = preprocessor.transform(X_val)

            best_score = -np.inf
            best_iteration = 1
            patience = 10
            no_improvement = 0

            self.early_stopping_history = []

            for iteration, predictions in enumerate(
                fitted.staged_predict(X_val_processed),
                start=1
            ):

                score = balanced_accuracy_score(
                    y_val,
                    predictions
                )

                self.early_stopping_history.append({
                    "iteration": iteration,
                    "validation_score": float(score)
                })

                if score > best_score + 0.0001:

                    best_score = score
                    best_iteration = iteration
                    no_improvement = 0

                else:

                    no_improvement += 1

                if no_improvement >= patience:
                    break

            final_estimator = clone(estimator)

            final_estimator.set_params(
                n_estimators=best_iteration
            )

            model = self.create_pipeline(final_estimator)

            model.fit(self.X_train, self.y_train)

            print("\nGradient Boosting trained")

            print(
                f"Early stopping selected iteration: "
                f"{best_iteration}"
            )

            print(
                f"Validation balanced accuracy: "
                f"{best_score:.4f}"
            )

        elif strategy == "adaboost":

            stump = DecisionTreeClassifier(
                max_depth=1,
                random_state=self.random_state
            )

            parameters = {
                "n_estimators": 50,
                "learning_rate": 0.5,
                "random_state": self.random_state
            }

            supported = inspect.signature(
                AdaBoostClassifier
            ).parameters

            if "estimator" in supported:

                parameters["estimator"] = stump

            else:

                parameters["base_estimator"] = stump

            estimator = AdaBoostClassifier(**parameters)

            model = self.create_pipeline(estimator)

            model.fit(self.X_train, self.y_train)

            fitted = model.named_steps["model"]

            self.weight_trajectory = []

            for index in range(len(fitted.estimators_)):

                self.weight_trajectory.append({
                    "iteration": index + 1,
                    "weight": float(
                        fitted.estimator_weights_[index]
                    ),
                    "error": float(
                        fitted.estimator_errors_[index]
                    )
                })

            print("\nAdaBoost trained")

            print(
                "Weight trajectory recorded:",
                len(self.weight_trajectory),
                "iterations"
            )

            print(
                "First five iterations:",
                self.weight_trajectory[:5]
            )

        else:

            raise ValueError(
                f"Unsupported ensemble strategy: {strategy}"
            )

        self.current_model = model

        return model

    def prepare_parameters(self, parameters):
        """Adds pipeline prefixes to estimator parameters."""

        return {
            (
                key if "__" in key
                else f"model__{key}"
            ): value

            for key, value in parameters.items()
        }

    def get_search_model(self):
        """Returns the current model or default Random Forest."""

        if self.current_model is not None:
            return clone(self.current_model)

        return self.create_pipeline(
            RandomForestClassifier(
                n_estimators=100,
                max_features="sqrt",
                oob_score=True,
                bootstrap=True,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=1
            )
        )

    def run_grid_search(self, param_grid, cv=5):
        """Exhaustively searches hyperparameter combinations."""

        search = GridSearchCV(
            estimator=self.get_search_model(),
            param_grid=self.prepare_parameters(param_grid),
            scoring="balanced_accuracy",
            cv=self.create_cv(cv),
            n_jobs=1,
            refit=True,
            error_score="raise"
        )

        search.fit(self.X_train, self.y_train)

        self.tuned_model = search.best_estimator_

        print("\nGrid Search completed")
        print("Best parameters:", search.best_params_)
        print(f"Best score: {search.best_score_:.4f}")

        return {
            "best_params": search.best_params_,
            "best_score": float(search.best_score_),
            "cv_results": search.cv_results_
        }

    def run_randomized_search(
        self,
        param_distributions=None,
        n_iter=50,
        cv=5
    ):
        """Samples hyperparameters and tracks convergence."""

        if param_distributions is None:

            param_distributions = {
                "n_estimators": randint(30, 100),
                "max_depth": randint(3, 12),
                "min_samples_split": randint(2, 15),
                "ccp_alpha": loguniform(1e-7, 1e-3)
            }

        estimator = self.create_pipeline(
            RandomForestClassifier(
                oob_score=True,
                bootstrap=True,
                max_features="sqrt",
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=1
            )
        )

        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=self.prepare_parameters(
                param_distributions
            ),
            n_iter=n_iter,
            scoring="balanced_accuracy",
            cv=self.create_cv(cv),
            random_state=self.random_state,
            n_jobs=1,
            refit=True,
            error_score="raise"
        )

        search.fit(self.X_train, self.y_train)

        self.tuned_model = search.best_estimator_

        scores = search.cv_results_["mean_test_score"]

        self.convergence_trajectory = (
            np.maximum.accumulate(scores).tolist()
        )

        print("\nRandomized Search completed")
        print("Best parameters:", search.best_params_)
        print(f"Best score: {search.best_score_:.4f}")

        print(
            "Convergence trajectory:",
            self.convergence_trajectory
        )

        return {
            "best_params": search.best_params_,
            "best_score": float(search.best_score_),
            "cv_results": search.cv_results_,
            "convergence": self.convergence_trajectory
        }

    def run_bayesian_optimization(self, n_trials=40):
        """Optimises Random Forest using Optuna TPE."""

        def objective(trial):

            parameters = {
                "n_estimators": trial.suggest_int(
                    "n_estimators", 30, 100
                ),
                "max_depth": trial.suggest_int(
                    "max_depth", 3, 12
                ),
                "min_samples_split": trial.suggest_int(
                    "min_samples_split", 2, 15
                ),
                "ccp_alpha": trial.suggest_float(
                    "ccp_alpha",
                    1e-7,
                    1e-3,
                    log=True
                )
            }

            estimator = RandomForestClassifier(
                **parameters,
                max_features="sqrt",
                oob_score=True,
                bootstrap=True,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=1
            )

            model = self.create_pipeline(estimator)

            scores = cross_val_score(
                model,
                self.X_train,
                self.y_train,
                cv=self.create_cv(3),
                scoring="balanced_accuracy",
                n_jobs=1,
                error_score="raise"
            )

            return float(np.mean(scores))

        sampler = optuna.samplers.TPESampler(
            seed=self.random_state
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=sampler
        )

        study.optimize(
            objective,
            n_trials=n_trials
        )

        self.bayesian_trajectory = (
            np.maximum.accumulate([
                trial.value
                for trial in study.trials
                if trial.value is not None
            ]).tolist()
        )

        estimator = RandomForestClassifier(
            **study.best_params,
            max_features="sqrt",
            oob_score=True,
            bootstrap=True,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=1
        )

        self.tuned_model = self.create_pipeline(estimator)

        self.tuned_model.fit(
            self.X_train,
            self.y_train
        )

        print("\nBayesian Optimization completed")
        print("Best parameters:", study.best_params)
        print(f"Best score: {study.best_value:.4f}")

        return {
            "best_params": study.best_params,
            "best_score": float(study.best_value),
            "study": study,
            "convergence": self.bayesian_trajectory
        }

    def calculate_confidence_interval(self, scores):
        """Calculates an approximate 95% t confidence interval."""

        scores = np.asarray(scores, dtype=float)

        mean_score = float(np.mean(scores))

        if len(scores) < 2:

            raise ValueError(
                "At least two scores are required"
            )

        standard_error = (
            np.std(scores, ddof=1)
            / np.sqrt(len(scores))
        )

        margin = (
            t.ppf(0.975, df=len(scores) - 1)
            * standard_error
        )

        return (
            float(mean_score - margin),
            float(mean_score + margin)
        )

    def nested_cross_validation(
        self,
        outer_cv=5,
        inner_cv=3
    ):
        """Separates hyperparameter tuning from evaluation."""

        outer_splitter = self.create_cv(outer_cv)

        param_grid = {
            "model__n_estimators": [40, 80],
            "model__max_depth": [5, 10]
        }

        self.nested_scores = []

        print("\nNested Cross-Validation")

        for fold, (train_index, val_index) in enumerate(
            outer_splitter.split(
                self.X_train,
                self.y_train
            ),
            start=1
        ):

            X_outer_train = self.X_train.iloc[train_index]
            y_outer_train = self.y_train.iloc[train_index]

            X_outer_val = self.X_train.iloc[val_index]
            y_outer_val = self.y_train.iloc[val_index]

            estimator = RandomForestClassifier(
                oob_score=True,
                bootstrap=True,
                max_features="sqrt",
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=1
            )

            model = self.create_pipeline(estimator)

            inner_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=self.create_cv(inner_cv),
                scoring="balanced_accuracy",
                n_jobs=1,
                refit=True,
                error_score="raise"
            )

            # Tune only on the outer training fold.

            inner_search.fit(
                X_outer_train,
                y_outer_train
            )

            # Evaluate on the unseen outer validation fold.

            predictions = inner_search.predict(
                X_outer_val
            )

            score = balanced_accuracy_score(
                y_outer_val,
                predictions
            )

            self.nested_scores.append(float(score))

            print(
                f"Outer fold {fold}: "
                f"{score:.4f}"
            )

            print(
                "Selected parameters:",
                inner_search.best_params_
            )

        mean_score = float(np.mean(self.nested_scores))

        confidence_interval = (
            self.calculate_confidence_interval(
                self.nested_scores
            )
        )

        print(f"\nNested CV mean: {mean_score:.4f}")

        print(
            f"95% Confidence Interval: "
            f"({confidence_interval[0]:.4f}, "
            f"{confidence_interval[1]:.4f})"
        )

        return {
            "mean_score": mean_score,
            "ci_95": confidence_interval
        }

    def compare_baselines(self):
        """Compares Milestone 2 models and ensemble models."""

        print("\nBaseline and Ensemble Comparison")

        tree = self.baseline_engine.build_tree_baseline(
            "classification"
        )

        logistic = (
            self.baseline_engine.build_logistic_baseline()
        )

        models = {
            "Decision Tree": tree,
            "Logistic Regression": logistic
        }

        results = {}

        for name, model in models.items():

            scores = cross_val_score(
                model,
                self.X_train,
                self.y_train,
                cv=self.create_cv(5),
                scoring="balanced_accuracy",
                error_score="raise"
            )

            results[name] = float(np.mean(scores))

            print(
                f"{name}: {results[name]:.4f}"
            )

        for strategy in [
            "random_forest",
            "gradient_boosting",
            "adaboost"
        ]:

            model = self.build_ensembles(strategy)

            if strategy == "gradient_boosting":

                # Built-in early stopping runs independently
                # within each cross-validation training fold.

                model = clone(model)

                model.set_params(
                    model__n_estimators=100,
                    model__n_iter_no_change=10,
                    model__validation_fraction=0.2,
                    model__tol=0.0001
                )

            scores = cross_val_score(
                model,
                self.X_train,
                self.y_train,
                cv=self.create_cv(5),
                scoring="balanced_accuracy",
                error_score="raise"
            )

            results[strategy] = float(np.mean(scores))

            print(
                f"{strategy}: "
                f"{results[strategy]:.4f}"
            )

        if self.oob_balanced_accuracy is not None:

            print(
                "\nSingle Tree CV balanced accuracy:",
                round(results["Decision Tree"], 4)
            )

            print(
                "Random Forest OOB balanced accuracy:",
                round(self.oob_balanced_accuracy, 4)
            )

        best_name = max(results, key=results.get)

        print(f"\nBest baseline model: {best_name}")

        return results


if __name__ == "__main__":

    print("=" * 60)
    print("KHETHA MUTUAL - MILESTONE 3")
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

    optimizer = KhethaEnsembleOptimizer(
        X_train,
        y_train,
        X_test,
        y_test
    )

    # Milestone 2 integration and bias-variance diagnosis.

    baseline_tree = (
        optimizer.baseline_engine.build_tree_baseline(
            "classification"
        )
    )

    baseline_results = (
        optimizer.baseline_engine.run_cross_validation(
            baseline_tree
        )
    )

    train_predictions = baseline_tree.predict(X_train)

    train_score = balanced_accuracy_score(
        y_train,
        train_predictions
    )

    recommended_strategy = (
        optimizer.diagnose_bias_variance(
            train_score,
            baseline_results["mean"]
        )
    )

    print(
        "\nRecommended ensemble:",
        recommended_strategy
    )

    # Compare baseline and ensemble models.

    comparison = optimizer.compare_baselines()

    # Grid Search.

    optimizer.build_ensembles("random_forest")

    grid_results = optimizer.run_grid_search(
        param_grid={
            "n_estimators": [40, 80],
            "max_depth": [5, 10],
            "min_samples_split": [2, 10]
        },
        cv=3
    )

    # Randomized Search.

    random_results = optimizer.run_randomized_search(
        n_iter=8,
        cv=3
    )

    # Bayesian Optimization.

    bayesian_results = (
        optimizer.run_bayesian_optimization(
            n_trials=12
        )
    )

    # Nested Cross-Validation.

    nested_results = optimizer.nested_cross_validation(
        outer_cv=5,
        inner_cv=3
    )

    # Final evaluation on the untouched test set.
    # Select using tuning CV scores, not test scores.

    search_results = {
        "Grid Search": grid_results,
        "Randomized Search": random_results,
        "Bayesian Optimization": bayesian_results
    }

    best_search = max(
        search_results,
        key=lambda name: search_results[name]["best_score"]
    )

    best_parameters = {
        key.removeprefix("model__"): value
        for key, value in
        search_results[best_search]["best_params"].items()
    }

    final_parameters = {
        "max_features": "sqrt",
        "oob_score": True,
        "bootstrap": True,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": 1
    }

    final_parameters.update(best_parameters)

    final_model = optimizer.create_pipeline(
        RandomForestClassifier(**final_parameters)
    )

    final_model.fit(X_train, y_train)

    optimizer.tuned_model = final_model

    test_predictions = final_model.predict(X_test)

    test_score = balanced_accuracy_score(
        y_test,
        test_predictions
    )

    print("\n" + "=" * 60)
    print("FINAL PERFORMANCE SUMMARY")
    print("=" * 60)

    for name, score in comparison.items():

        print(f"{name}: {score:.4f}")

    print(
        f"Grid Search: "
        f"{grid_results['best_score']:.4f}"
    )

    print(
        f"Randomized Search: "
        f"{random_results['best_score']:.4f}"
    )

    print(
        f"Bayesian Optimization: "
        f"{bayesian_results['best_score']:.4f}"
    )

    print(
        f"Nested CV Mean: "
        f"{nested_results['mean_score']:.4f}"
    )

    print(
        "95% Confidence Interval:",
        nested_results["ci_95"]
    )

    print(f"Selected search: {best_search}")

    print(
        f"Final Test Balanced Accuracy: "
        f"{test_score:.4f}"
    )

    print("\n" + "=" * 60)
    print("MILESTONE 3 ENSEMBLE OPTIMISATION COMPLETE")
    print("=" * 60)
