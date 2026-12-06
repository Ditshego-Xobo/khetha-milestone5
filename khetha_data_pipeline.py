import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path


class KhethaDataPipeline:
    """Handles data loading, leakage removal and stratified splitting."""

    def __init__(self, raw_df, task_type=None, leakage_cols=None):
        self.raw_df = raw_df.copy()
        self.task_type = task_type
        self.leakage_cols = leakage_cols or []
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.representativeness_report = {}
        self.imbalance_report = {}

    def detect_task_type(self, target_col):
        """Distinguishes classification from regression."""

        target = self.raw_df[target_col]

        assert not target.isnull().any(), "Target contains missing values"

        unique_count = target.nunique()
        description = target.describe()

        print(f"\nTarget: {target_col}")
        print(f"Unique values: {unique_count}")
        print(description)

        if not pd.api.types.is_numeric_dtype(target):
            return "classification"

        if unique_count <= 2:
            return "classification"

        return "regression"

    def isolate_features(self, target_col):
        """Separates features and target while preventing leakage."""

        self.y = self.raw_df[target_col].copy()

        default_leakage = [
            "claim_id",
            "policyholder_id",
            "vehicle_id",
            "investigator_id",
            "claim_date",
            "claim_settlement_date",
            "settlement_date",
            "investigation_date",
            "investigation_outcome",
            "investigation_notes",
            "fraud_confirmed",
            "fraud_type",
            "recovered_amount_zar",
            "fraud_label",
            "claim_amount"
        ]

        columns_to_drop = set(
            default_leakage + self.leakage_cols + [target_col]
        )

        columns_to_drop.update(
            col for col in self.raw_df.columns
            if col.lower().endswith("_id")
        )

        self.X = self.raw_df.drop(
            columns=list(columns_to_drop),
            errors="ignore"
        ).copy()

        self.validate_data()

        print("\nLeakage prevention: PASSED")
        print(f"Remaining features: {self.X.columns.tolist()}")

        return self.X, self.y

    def validate_data(self):
        """Validates target, feature types and index alignment."""

        assert self.X.shape[0] == len(self.y), "Row count mismatch"
        assert self.X.index.equals(self.y.index), "Index mismatch"
        assert self.X.index.is_unique, "Duplicate indexes found"
        assert not self.y.isnull().any(), "Missing target values"
        assert self.X.shape[1] > 0, "No features remaining"

        if self.task_type == "regression":
            assert pd.api.types.is_numeric_dtype(self.y), (
                "Regression target must be numeric"
            )

        if self.task_type == "classification":
            assert self.y.nunique() >= 2, (
                "Classification requires at least two classes"
            )

        if pd.api.types.is_numeric_dtype(self.y):
            assert np.isfinite(self.y.to_numpy(dtype=float)).all(), (
                "Target contains infinite values"
            )

        for col in self.X.columns:
            dtype = self.X[col].dtype

            assert (
                pd.api.types.is_numeric_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or pd.api.types.is_bool_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)
            ), f"Unsupported data type: {col}"

        print("Data validation: PASSED")

    def split_with_stratification(
        self, test_size=0.2, random_state=42
    ):
        """Splits data into training and testing sets."""

        stratify_target = (
            self.y if self.task_type == "classification" else None
        )

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        ) = train_test_split(
            self.X,
            self.y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_target
        )

        assert len(
            self.X_train.index.intersection(self.X_test.index)
        ) == 0, "Train/test index overlap detected"

        assert self.X_train.index.equals(self.y_train.index)
        assert self.X_test.index.equals(self.y_test.index)

        assert len(self.X_train) + len(self.X_test) == len(self.X)

        print("\nData splitting: PASSED")
        print(f"Training rows: {len(self.X_train)}")
        print(f"Testing rows: {len(self.X_test)}")

        if self.task_type == "classification":
            print("Stratification: APPLIED")

        return (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        )

    def check_representativeness(self, key_features):
        """Checks distribution differences using a 5% threshold."""

        report = {}
        threshold = 0.05

        print("\nRepresentativeness checks:")

        for feature in key_features:

            if feature not in self.X.columns:
                print(f"Skipped unavailable feature: {feature}")
                continue

            train = self.X_train[feature]
            test = self.X_test[feature]
            original = self.X[feature]

            if (
                pd.api.types.is_numeric_dtype(train)
                and not pd.api.types.is_bool_dtype(train)
            ):
                train_mean = train.mean()
                test_mean = test.mean()
                original_mean = original.mean()

                train_std = train.std()
                test_std = test.std()
                original_std = original.std()

                mean_diff = abs(train_mean - test_mean) / max(
                    abs(original_mean), 1e-10
                )

                std_diff = abs(train_std - test_std) / max(
                    abs(original_std), 1e-10
                )

                deviation = max(mean_diff, std_diff)

                report[feature] = {
                    "train_mean": float(train_mean),
                    "test_mean": float(test_mean),
                    "original_mean": float(original_mean),
                    "train_std": float(train_std),
                    "test_std": float(test_std),
                    "original_std": float(original_std),
                    "mean_difference": float(mean_diff),
                    "std_difference": float(std_diff),
                    "flagged": bool(deviation > threshold)
                }

            else:
                train_props = train.value_counts(
                    normalize=True, dropna=False
                )

                test_props = test.value_counts(
                    normalize=True, dropna=False
                )

                original_props = original.value_counts(
                    normalize=True, dropna=False
                )

                train_props, test_props = train_props.align(
                    test_props, fill_value=0
                )

                differences = abs(train_props - test_props)
                deviation = differences.max()

                report[feature] = {
                    "train_proportions": train_props.to_dict(),
                    "test_proportions": test_props.to_dict(),
                    "original_proportions": original_props.to_dict(),
                    "max_difference": float(deviation),
                    "flagged": bool(deviation > threshold)
                }

            status = "WARNING" if deviation > threshold else "PASSED"

            print(f"{feature}: {status} | Deviation: {deviation:.2%}")

        self.representativeness_report = report

        return report

    def check_class_imbalance(self):
        """Calculates imbalance ratio and minority class percentage."""

        if self.task_type != "classification":
            print("\nClass imbalance: Not applicable to regression")
            return None

        counts = self.y.value_counts()
        proportions = self.y.value_counts(normalize=True)

        minority_proportion = proportions.min()
        imbalance_ratio = counts.max() / counts.min()

        flagged = minority_proportion < 0.05

        self.imbalance_report = {
            "class_counts": counts.to_dict(),
            "class_proportions": proportions.to_dict(),
            "imbalance_ratio": float(imbalance_ratio),
            "minority_percentage": float(minority_proportion * 100),
            "flagged": bool(flagged)
        }

        print("\nClass imbalance diagnostics:")
        print(counts)
        print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")
        print(f"Minority class: {minority_proportion:.2%}")

        if flagged:
            print("WARNING: Minority class is below 5%")
        else:
            print("Class imbalance check: PASSED")

        return self.imbalance_report

    def run(self, target_col, key_features):
        """Executes the complete data preparation pipeline."""

        self.task_type = self.detect_task_type(target_col)
        self.isolate_features(target_col)
        self.split_with_stratification()
        self.check_representativeness(key_features)
        self.check_class_imbalance()

        print(
            f"\nPipeline Complete | Task: {self.task_type} | "
            f"Train: {len(self.X_train)}, "
            f"Test: {len(self.X_test)}"
        )

        return (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        )


if __name__ == "__main__":

    base_dir = Path(__file__).resolve().parent

    claims = pd.read_csv(base_dir / "claims_data.csv")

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
    print("KHETHA MUTUAL - MILESTONE 1")
    print("=" * 60)
    print(f"Dataset shape: {claims.shape}")

    print("\n--- FRAUD DETECTION: CLASSIFICATION ---")

    fraud_pipeline = KhethaDataPipeline(claims)

    fraud_pipeline.run(
        target_col="fraud_label",
        key_features=key_features
    )

    print("\n--- CLAIM COST ESTIMATION: REGRESSION ---")

    regression_pipeline = KhethaDataPipeline(claims)

    regression_pipeline.run(
        target_col="claim_amount",
        key_features=key_features
    )

    print("\nBoth pipelines completed successfully.")