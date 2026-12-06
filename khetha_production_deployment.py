import os
import re
import sys
import json
import html
import time
import hashlib
import platform
import datetime
import subprocess
import importlib.metadata

from pathlib import Path
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score

from khetha_data_pipeline import KhethaDataPipeline
from khetha_ensemble_optimizer import KhethaEnsembleOptimizer
from khetha_evaluation_interpretability import KhethaEvaluator


class KhethaProductionDeployer:
    """Handles serialization, inference and production monitoring."""

    def __init__(
        self,
        pipeline,
        metadata,
        drift_thresholds=None
    ):

        self.pipeline = pipeline
        self.metadata = dict(metadata)

        self.drift_thresholds = {
            "psi": 0.15,
            "f1_drop": 0.05
        }

        if drift_thresholds:
            self.drift_thresholds.update(drift_thresholds)

        self.artifact_dir = "khetha_artifacts"

        os.makedirs(
            self.artifact_dir,
            exist_ok=True
        )

        self.cached_pipeline = None
        self.active_version = self.metadata.get("version")
        self.active_artifact = None

        self.monitoring_log = self.read_json(
            "monitoring_log.json", []
        )

        self.inference_log = self.read_json(
            "inference_log.json", []
        )

        self.version_history = self.read_json(
            "version_history.json", []
        )

        self.monitoring_schedule = {
            "psi": "Daily",
            "performance": "Weekly when labels are available",
            "latency": "Every inference request",
            "audit_review": "Monthly"
        }

    @staticmethod
    def timestamp():

        return datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat()

    def read_json(self, filename, default):

        path = Path(self.artifact_dir) / filename

        if not path.exists():
            return default

        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def json_default(value):

        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, Path):
            return str(value)

        raise TypeError(
            f"Unsupported JSON type: {type(value)}"
        )

    def write_json(self, filename, data):

        path = Path(self.artifact_dir) / filename
        temporary_path = path.with_suffix(
            path.suffix + ".tmp"
        )

        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                default=self.json_default,
                allow_nan=False
            )

        os.replace(temporary_path, path)

        return str(path)

    @staticmethod
    def validate_version(version):

        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]*",
            str(version)
        ):

            raise ValueError("Invalid model version.")

    @staticmethod
    def calculate_checksum(path):

        checksum = hashlib.sha256()

        with open(path, "rb") as file:

            for chunk in iter(
                lambda: file.read(65536),
                b""
            ):

                checksum.update(chunk)

        return checksum.hexdigest()

    def serialize_pipeline(self, version: str) -> str:
        """Saves the complete pipeline and versioned metadata."""

        version = str(version)

        self.validate_version(version)

        artifact_path = (
            Path(self.artifact_dir)
            / f"pipeline_v{version}.joblib"
        )

        metadata_path = (
            Path(self.artifact_dir)
            / f"metadata_v{version}.json"
        )

        if artifact_path.exists() or metadata_path.exists():

            raise FileExistsError(
                f"Version {version} already exists. "
                "Use a new version number."
            )

        features = self.metadata.get(
            "features_expected"
        )

        if not features:

            raise ValueError(
                "Expected feature columns are required."
            )

        if len(features) != len(set(features)):

            raise ValueError(
                "Expected feature names must be unique."
            )

        self.metadata["version"] = version

        self.metadata.setdefault(
            "training_date",
            self.timestamp()
        )

        self.metadata.setdefault(
            "metrics",
            {}
        )

        self.metadata["deployment_date"] = (
            self.timestamp()
        )

        self.metadata["expected_columns"] = list(
            features
        )

        self.metadata["artifact"] = str(
            artifact_path
        )

        self.metadata["drift_thresholds"] = dict(
            self.drift_thresholds
        )

        temporary_path = artifact_path.with_suffix(
            ".joblib.tmp"
        )

        joblib.dump(
            self.pipeline,
            temporary_path,
            compress=3
        )

        os.replace(
            temporary_path,
            artifact_path
        )

        self.metadata["sha256"] = (
            self.calculate_checksum(
                artifact_path
            )
        )

        self.write_json(
            metadata_path.name,
            self.metadata
        )

        # Load the serialized pipeline once and cache it.

        self.cached_pipeline = joblib.load(
            artifact_path
        )

        self.active_version = version
        self.active_artifact = str(artifact_path)

        self.version_history.append({
            "version": version,
            "timestamp": self.timestamp(),
            "event": "serialized",
            "artifact": str(artifact_path),
            "sha256": self.metadata["sha256"]
        })

        self.write_json(
            "version_history.json",
            self.version_history
        )

        print(
            f"Pipeline serialized: {artifact_path}"
        )

        print(
            f"Metadata saved: {metadata_path}"
        )

        return str(artifact_path)

    def load_cached_pipeline(self):
        """Loads a trusted local artifact when needed."""

        if self.cached_pipeline is not None:

            return self.cached_pipeline

        if self.active_artifact is None:

            if self.active_version is None:

                raise RuntimeError(
                    "No serialized model is active."
                )

            self.active_artifact = str(
                Path(self.artifact_dir)
                / f"pipeline_v{self.active_version}.joblib"
            )

        expected_checksum = self.metadata.get(
            "sha256"
        )

        if expected_checksum:

            actual_checksum = (
                self.calculate_checksum(
                    self.active_artifact
                )
            )

            if actual_checksum != expected_checksum:

                raise RuntimeError(
                    "Pipeline checksum verification failed."
                )

        self.cached_pipeline = joblib.load(
            self.active_artifact
        )

        return self.cached_pipeline

    def validate_payload(self, raw_payload):
        """Validates incoming JSON keys and feature values."""

        if isinstance(raw_payload, str):

            raw_payload = json.loads(raw_payload)

        if not isinstance(raw_payload, dict):

            raise ValueError(
                "Payload must be a JSON object."
            )

        expected = list(
            self.metadata["features_expected"]
        )

        missing = sorted(
            set(expected) - set(raw_payload)
        )

        unexpected = sorted(
            set(raw_payload) - set(expected)
        )

        if missing:

            raise ValueError(
                f"Missing required features: {missing}"
            )

        if unexpected:

            raise ValueError(
                f"Unexpected features: {unexpected}"
            )

        schema = self.metadata.get(
            "feature_schema",
            {}
        )

        validated = {}

        for feature in expected:

            value = raw_payload[feature]

            specification = schema.get(
                feature,
                {}
            )

            feature_type = specification.get(
                "type"
            )

            if value is None:

                raise ValueError(
                    f"{feature} cannot be null."
                )

            if isinstance(value, (dict, list, tuple)):

                raise ValueError(
                    f"{feature} must contain a scalar value."
                )

            if feature_type == "numeric":

                if isinstance(value, (bool, np.bool_)):

                    raise ValueError(
                        f"{feature} must be numeric."
                    )

                try:

                    value = float(value)

                except (TypeError, ValueError):

                    raise ValueError(
                        f"{feature} must be numeric."
                    )

                if not np.isfinite(value):

                    raise ValueError(
                        f"{feature} must be finite."
                    )

                minimum = specification.get(
                    "minimum"
                )

                if minimum is not None and value < minimum:

                    raise ValueError(
                        f"{feature} must be at least {minimum}."
                    )

            elif feature_type == "boolean":

                if not isinstance(
                    value,
                    (bool, np.bool_)
                ):

                    raise ValueError(
                        f"{feature} must be true or false."
                    )

                value = bool(value)

            elif feature_type == "categorical":

                if not isinstance(value, str):

                    raise ValueError(
                        f"{feature} must be a string."
                    )

                if not value.strip():

                    raise ValueError(
                        f"{feature} cannot be empty."
                    )

            elif isinstance(
                value,
                (float, np.floating)
            ) and not np.isfinite(value):

                raise ValueError(
                    f"{feature} must be finite."
                )

            validated[feature] = value

        return validated

    def create_inference_wrapper(
        self,
        raw_payload: Dict[str, Any]
    ) -> Dict:
        """Validates a claim and returns a JSON-ready prediction."""

        start_time = time.perf_counter()

        try:

            validated = self.validate_payload(
                raw_payload
            )

            expected = self.metadata[
                "features_expected"
            ]

            input_df = pd.DataFrame(
                [validated],
                columns=expected
            )

            pipeline = self.load_cached_pipeline()

            classes = list(pipeline.classes_)

            positive_index = classes.index(1)

            probability = float(
                pipeline.predict_proba(
                    input_df
                )[0, positive_index]
            )

            flag = int(
                pipeline.predict(input_df)[0]
            )

            latency = (
                time.perf_counter() - start_time
            ) * 1000

            result = {
                "flag": flag,
                "prob": round(probability, 6),
                "version": str(self.active_version)
            }

            self.inference_log.append({
                "timestamp": self.timestamp(),
                "version": self.active_version,
                "latency_ms": float(latency),
                "status": "success"
            })

            self.write_json(
                "inference_log.json",
                self.inference_log
            )

            return result

        except Exception as error:

            latency = (
                time.perf_counter() - start_time
            ) * 1000

            self.inference_log.append({
                "timestamp": self.timestamp(),
                "version": self.active_version,
                "latency_ms": float(latency),
                "status": "rejected",
                "error_type": type(error).__name__
            })

            self.write_json(
                "inference_log.json",
                self.inference_log
            )

            raise

    def monitor_drift_and_trigger_retrain(
        self,
        current_batch_X: pd.DataFrame,
        historical_X: pd.DataFrame,
        current_batch_y=None,
        current_f1=None
    ) -> bool:
        """Calculates feature PSI and checks performance decay."""

        expected_features = self.metadata[
            "features_expected"
        ]

        if current_batch_X.empty or historical_X.empty:

            raise ValueError(
                "Monitoring datasets cannot be empty."
            )

        for feature in expected_features:

            if feature not in current_batch_X.columns:

                raise ValueError(
                    f"Current batch missing {feature}"
                )

            if feature not in historical_X.columns:

                raise ValueError(
                    f"Historical baseline missing {feature}"
                )

        # Reuse the PSI implementation from Milestone 4.

        evaluator = KhethaEvaluator.__new__(
            KhethaEvaluator
        )

        evaluator.drift_results = {}

        feature_results = {}
        drift_flags = []

        print("\nPRODUCTION DRIFT MONITORING")

        for feature in expected_features:

            result = evaluator.calculate_psi_drift(
                feature,
                historical_X[feature],
                current_batch_X[feature]
            )

            psi = float(result["psi"])

            triggered = bool(
                psi >= self.drift_thresholds["psi"]
            )

            feature_results[feature] = {
                "psi": psi,
                "drift_level": result["drift_level"],
                "threshold_exceeded": triggered
            }

            if triggered:

                drift_flags.append(feature)

        baseline_f1 = self.metadata.get(
            "metrics",
            {}
        ).get("f1")

        baseline_accuracy = self.metadata.get(
            "metrics",
            {}
        ).get("balanced_accuracy")

        current_accuracy = None
        accuracy_decay = None

        if current_batch_y is not None:

            model = self.load_cached_pipeline()

            predictions = model.predict(
                current_batch_X[expected_features]
            )

            current_f1 = float(
                f1_score(
                    current_batch_y,
                    predictions,
                    zero_division=0
                )
            )

            current_accuracy = float(
                balanced_accuracy_score(
                    current_batch_y,
                    predictions
                )
            )

        f1_drop = None

        if current_f1 is not None:

            current_f1 = float(current_f1)

            if not 0 <= current_f1 <= 1:

                raise ValueError(
                    "F1 must be between zero and one."
                )

        if (
            current_f1 is not None
            and baseline_f1 is not None
        ):

            f1_drop = float(
                baseline_f1 - current_f1
            )

        if (
            current_accuracy is not None
            and baseline_accuracy is not None
        ):

            accuracy_decay = float(
                baseline_accuracy - current_accuracy
            )

        performance_trigger = bool(
            f1_drop is not None
            and f1_drop >= self.drift_thresholds[
                "f1_drop"
            ]
        )

        retraining_required = bool(
            drift_flags or performance_trigger
        )

        event = {
            "timestamp": self.timestamp(),
            "version": self.active_version,
            "reference_records": len(historical_X),
            "current_records": len(current_batch_X),
            "feature_results": feature_results,
            "active_drift_flags": drift_flags,
            "baseline_f1": baseline_f1,
            "current_f1": current_f1,
            "f1_drop": f1_drop,
            "baseline_balanced_accuracy": baseline_accuracy,
            "current_balanced_accuracy": current_accuracy,
            "accuracy_decay": accuracy_decay,
            "performance_trigger": performance_trigger,
            "retraining_required": retraining_required,
            "thresholds": dict(self.drift_thresholds)
        }

        self.monitoring_log.append(event)

        self.write_json(
            "monitoring_log.json",
            self.monitoring_log
        )

        if retraining_required:

            retraining_log = self.read_json(
                "retraining_log.json",
                []
            )

            retraining_log.append({
                "timestamp": self.timestamp(),
                "version": self.active_version,
                "status": "review_required",
                "drift_flags": drift_flags,
                "f1_drop": f1_drop
            })

            self.write_json(
                "retraining_log.json",
                retraining_log
            )

        print(
            "Active drift flags:",
            drift_flags
        )

        print(
            "F1 drop:",
            f1_drop
        )

        print(
            "Retraining required:",
            retraining_required
        )

        return retraining_required

    def lock_environment(self):
        """Records exact dependency and runtime versions."""

        dependencies = [
            "pandas",
            "numpy",
            "scikit-learn",
            "matplotlib",
            "scipy",
            "optuna",
            "shap",
            "joblib"
        ]

        versions = {
            package: importlib.metadata.version(
                package
            )
            for package in dependencies
        }

        lock_path = (
            Path(self.artifact_dir)
            / "requirements_lock.txt"
        )

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "freeze"
            ],
            capture_output=True,
            text=True,
            check=True
        )

        lock_path.write_text(
            result.stdout,
            encoding="utf-8"
        )

        environment = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "dependencies": versions,
            "lock_file": str(lock_path),
            "lock_sha256": self.calculate_checksum(
                lock_path
            ),
            "generated_at": self.timestamp()
        }

        self.write_json(
            "environment.json",
            environment
        )

        print("Environment version lock generated.")

        return environment

    def generate_deployment_manifest(self):
        """Creates a versioned deployment manifest."""

        environment = self.lock_environment()

        manifest = {
            "model_name": "Khetha Mutual Fraud Detection",
            "version": self.active_version,
            "artifact": self.active_artifact,
            "artifact_sha256": self.metadata.get(
                "sha256"
            ),
            "metadata": (
                f"metadata_v{self.active_version}.json"
            ),
            "deployment_date": self.timestamp(),
            "runtime": environment,
            "expected_features": self.metadata[
                "features_expected"
            ],
            "feature_schema": self.metadata.get(
                "feature_schema",
                {}
            ),
            "monitoring_schedule": self.monitoring_schedule,
            "drift_thresholds": self.drift_thresholds,
            "prediction_schema": {
                "flag": "integer: 0 or 1",
                "prob": "number: 0 to 1",
                "version": "string"
            },
            "deployment_mode": "local_staging",
            "approval_status": "pending_production_review"
        }

        self.write_json(
            "deployment_manifest.json",
            manifest
        )

        self.write_json(
            f"deployment_manifest_v{self.active_version}.json",
            manifest
        )

        print("Deployment manifest generated.")

        return manifest

    def generate_deployment_report(
        self,
        performance_ci: Tuple[float, float],
        shap_summary: Dict
    ) -> str:
        """Generates FSCA-oriented model audit documentation."""

        lower, upper = performance_ci

        metrics = self.metadata.get(
            "metrics",
            {}
        )

        top_features = sorted(
            shap_summary.items(),
            key=lambda item: abs(float(item[1])),
            reverse=True
        )[:10]

        feature_lines = "\n".join(
            f"| {feature} | {float(value):.6f} |"
            for feature, value in top_features
        )

        metric_lines = "\n".join(
            f"| {name} | {float(value):.4f} |"
            for name, value in metrics.items()
            if isinstance(value, (int, float))
        )

        latest_monitoring = (
            self.monitoring_log[-1]
            if self.monitoring_log
            else {}
        )

        retraining_log = self.read_json(
            "retraining_log.json",
            []
        )

        retraining_lines = "\n".join(
            f"- {event['timestamp']}: "
            f"Version {event['version']} - "
            f"{event['status']}"
            for event in retraining_log
        )

        if not retraining_lines:

            retraining_lines = (
                "No retraining alerts recorded."
            )

        report = f"""# Khetha Mutual Deployment Report

## 1. Model Registration

- Model: Insurance Fraud Detection
- Version: {self.active_version}
- Model type: Optimised Random Forest
- Training date: {self.metadata.get('training_date')}
- Report generated: {self.timestamp()}
- Artifact: {self.active_artifact}
- SHA-256: {self.metadata.get('sha256')}
- Status: Local staging, pending production approval

## 2. Validated Performance

| Metric | Value |
|---|---:|
{metric_lines}

Nested cross-validation 95% confidence interval:
{lower:.4f} to {upper:.4f}
({lower:.2%} to {upper:.2%}).

Source: Milestone 3 Random Forest nested grid-search
evaluation. This is an approximate confidence interval
for the tuning procedure, not a direct confidence interval
for the final Bayesian-selected model.

## 3. SHAP Explainability and Audit Trail

| Feature | Mean Absolute SHAP Value |
|---|---:|
{feature_lines}

Source: Milestone 4 SHAP evaluation of 50 samples.

SHAP audit records are retained in evaluation_results.json
and shap_feature_importance.csv. Individual force plots
are retained in the Milestone 4 project.

Feature contributions explain predictions but do not
establish causation.

## 4. Monitoring Schedule

- PSI monitoring: Daily
- Performance monitoring: Weekly when verified labels arrive
- Inference latency: Every request
- Compliance and model risk review: Monthly

PSI retraining threshold: {self.drift_thresholds['psi']}
Absolute F1 drop threshold: {self.drift_thresholds['f1_drop']}

Latest monitoring event:
{latest_monitoring.get('timestamp', 'Not yet recorded')}

Retraining required:
{latest_monitoring.get('retraining_required', 'Not evaluated')}

## 5. Retraining Protocol

1. Record the monitoring alert and timestamp.
2. Notify the responsible model risk owner.
3. Investigate feature drift and data quality.
4. Obtain verified fraud labels.
5. Prepare and validate an updated training dataset.
6. Retrain candidate models without data leakage.
7. Evaluate using cross-validation and held-out data.
8. Review precision, recall, F1 and business costs.
9. Generate updated SHAP explanations.
10. Obtain approval before activating a new model version.

## 6. Retraining Log

{retraining_lines}

## 7. Rollback Procedure

1. Identify the last approved model version.
2. Verify its artifact checksum and metadata.
3. Recreate its locked dependency environment.
4. Load the previous trusted joblib artifact.
5. Validate the expected feature schema.
6. Perform inference smoke tests.
7. Activate the previous version after approval.
8. Record the rollback event and timestamp.
9. Continue monitoring the restored model.

## 8. Governance and Audit Controls

- Maintain versioned model artifacts and metadata.
- Retain evaluation and explainability evidence.
- Maintain deployment and retraining records.
- Restrict access to model artifacts and claim data.
- Do not load untrusted joblib files.
- Require human review of fraud alerts.
- Do not automatically reject insurance claims solely
  because of a model prediction.
- Review fairness, privacy and operational risks.
- Apply appropriate retention and access policies.

## 9. Model Limitations

The dataset is highly imbalanced. Fraud precision and
recall remain limited, creating false alerts and missed
fraud cases.

Business cost estimates use illustrative assumptions.

Historical monitoring results do not demonstrate live
production performance.

## 10. Compliance Status

This report addresses the audit elements requested by
the project brief and supports FSCA-oriented governance
review. It does not constitute regulatory certification
or confirmation of legal compliance.

Production approval remains pending.
"""

        report_path = (
            Path(self.artifact_dir)
            / "deployment_report.md"
        )

        report_path.write_text(
            report,
            encoding="utf-8"
        )

        versioned_path = (
            Path(self.artifact_dir)
            / f"deployment_report_v{self.active_version}.md"
        )

        versioned_path.write_text(
            report,
            encoding="utf-8"
        )

        print("Deployment report generated.")

        return report

    def generate_health_dashboard(self):
        """Generates a production monitoring HTML dashboard."""

        current_logs = [
            event
            for event in self.inference_log
            if event.get("version") == self.active_version
        ]

        successful = [
            event["latency_ms"]
            for event in current_logs
            if event["status"] == "success"
        ]

        average_latency = (
            float(np.mean(successful))
            if successful else None
        )

        p95_latency = (
            float(np.percentile(successful, 95))
            if successful else None
        )

        rejected = sum(
            event["status"] == "rejected"
            for event in current_logs
        )

        version_monitoring = [
            event
            for event in self.monitoring_log
            if event.get("version") == self.active_version
        ]

        latest = (
            version_monitoring[-1]
            if version_monitoring
            else {}
        )

        health = {
            "generated_at": self.timestamp(),
            "active_version": self.active_version,
            "successful_predictions": len(successful),
            "rejected_requests": rejected,
            "average_latency_ms": average_latency,
            "p95_latency_ms": p95_latency,
            "baseline_f1": latest.get("baseline_f1"),
            "current_f1": latest.get("current_f1"),
            "f1_drop": latest.get("f1_drop"),
            "accuracy_decay": latest.get("accuracy_decay"),
            "active_drift_flags": latest.get(
                "active_drift_flags",
                []
            ),
            "retraining_required": latest.get(
                "retraining_required"
            ),
            "version_history": self.version_history
        }

        self.write_json(
            "production_health.json",
            health
        )

        def format_number(value):

            if value is None:
                return "Not measured"

            return f"{value:.4f}"

        def escape(value):

            return html.escape(str(value))

        drift_rows = ""

        for feature, result in latest.get(
            "feature_results",
            {}
        ).items():

            status = (
                "ALERT"
                if result["threshold_exceeded"]
                else "OK"
            )

            drift_rows += (
                f"<tr><td>{escape(feature)}</td>"
                f"<td>{result['psi']:.4f}</td>"
                f"<td>{status}</td></tr>"
            )

        version_rows = ""

        for event in self.version_history:

            version_rows += (
                f"<tr><td>{escape(event['version'])}</td>"
                f"<td>{escape(event['timestamp'])}</td>"
                f"<td>{escape(event['event'])}</td></tr>"
            )

        retraining = health["retraining_required"]

        if retraining is None:

            status = "NOT EVALUATED"

        elif retraining:

            status = "RETRAINING REVIEW REQUIRED"

        else:

            status = "NO ACTIVE RETRAINING TRIGGER"

        dashboard = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Khetha Mutual Production Health</title>
<style>
body {{
    font-family: Arial, sans-serif;
    background: #f4f6f8;
    color: #203040;
    max-width: 1100px;
    margin: 30px auto;
    padding: 20px;
}}
header {{
    background: #17354d;
    color: white;
    padding: 25px;
    border-radius: 10px;
}}
section {{
    background: white;
    padding: 20px;
    margin-top: 20px;
    border-radius: 8px;
}}
.grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 15px;
}}
.metric {{
    background: #edf3f7;
    padding: 18px;
    border-radius: 8px;
}}
table {{
    width: 100%;
    border-collapse: collapse;
}}
th, td {{
    padding: 12px;
    text-align: left;
    border-bottom: 1px solid #dddddd;
}}
th {{
    background: #17354d;
    color: white;
}}
</style>
</head>
<body>
<header>
<h1>Khetha Mutual</h1>
<h2>Production Health Dashboard</h2>
<p>Local staging monitoring</p>
<p>Active version: {escape(self.active_version)}</p>
<p>{escape(status)}</p>
</header>

<section>
<h2>Inference and Performance</h2>
<div class="grid">

<div class="metric">
Successful predictions
<h2>{len(successful)}</h2>
</div>

<div class="metric">
Rejected requests
<h2>{rejected}</h2>
</div>

<div class="metric">
Average latency (ms)
<h2>{format_number(average_latency)}</h2>
</div>

<div class="metric">
P95 latency (ms)
<h2>{format_number(p95_latency)}</h2>
</div>

<div class="metric">
Current F1
<h2>{format_number(health['current_f1'])}</h2>
</div>

<div class="metric">
Absolute F1 drop
<h2>{format_number(health['f1_drop'])}</h2>
</div>

<div class="metric">
Balanced accuracy decay
<h2>{format_number(health['accuracy_decay'])}</h2>
</div>

<div class="metric">
Active drift flags
<h2>{len(health['active_drift_flags'])}</h2>
</div>

</div>
</section>

<section>
<h2>Feature Drift Monitoring</h2>
<table>
<tr>
<th>Feature</th>
<th>PSI</th>
<th>Status</th>
</tr>
{drift_rows}
</table>
</section>

<section>
<h2>Model Version History</h2>
<table>
<tr>
<th>Version</th>
<th>Timestamp</th>
<th>Event</th>
</tr>
{version_rows}
</table>
</section>

<section>
<h2>Monitoring Schedule</h2>
<p>PSI: Daily</p>
<p>Performance: Weekly when labels are available</p>
<p>Latency: Every inference request</p>
<p>Audit review: Monthly</p>
<p>Generated: {escape(self.timestamp())}</p>
<p>This dashboard reports local staging measurements,
not live production traffic.</p>
</section>

</body>
</html>
"""

        path = (
            Path(self.artifact_dir)
            / "production_health_dashboard.html"
        )

        path.write_text(
            dashboard,
            encoding="utf-8"
        )

        print(
            f"Production dashboard generated: {path}"
        )

        return str(path)

    def rollback_pipeline(self, version):
        """Restores a previous trusted model version."""

        version = str(version)

        self.validate_version(version)

        artifact_path = (
            Path(self.artifact_dir)
            / f"pipeline_v{version}.joblib"
        )

        metadata_path = (
            Path(self.artifact_dir)
            / f"metadata_v{version}.json"
        )

        if not artifact_path.exists():

            raise FileNotFoundError(
                f"Version {version} does not exist."
            )

        if not metadata_path.exists():

            raise FileNotFoundError(
                "Version metadata is missing."
            )

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            restored_metadata = json.load(file)

        if self.calculate_checksum(
            artifact_path
        ) != restored_metadata["sha256"]:

            raise RuntimeError(
                "Rollback checksum verification failed."
            )

        restored_pipeline = joblib.load(
            artifact_path
        )

        if not hasattr(
            restored_pipeline,
            "predict_proba"
        ):

            raise RuntimeError(
                "Restored pipeline is not inference-ready."
            )

        expected = restored_metadata[
            "features_expected"
        ]

        model_features = list(
            getattr(
                restored_pipeline,
                "feature_names_in_",
                expected
            )
        )

        if model_features != expected:

            raise RuntimeError(
                "Rollback feature schema mismatch."
            )

        previous_version = self.active_version

        self.pipeline = restored_pipeline
        self.cached_pipeline = restored_pipeline
        self.metadata = restored_metadata

        self.active_version = version
        self.active_artifact = str(artifact_path)

        self.drift_thresholds = restored_metadata.get(
            "drift_thresholds",
            self.drift_thresholds
        )

        self.version_history.append({
            "version": version,
            "previous_version": previous_version,
            "timestamp": self.timestamp(),
            "event": "rollback"
        })

        self.write_json(
            "version_history.json",
            self.version_history
        )

        self.write_json(
            "active_version.json",
            {
                "version": version,
                "artifact": str(artifact_path),
                "timestamp": self.timestamp()
            }
        )

        self.generate_deployment_manifest()
        self.generate_health_dashboard()

        print(
            f"Rollback completed to version {version}"
        )

        return {
            "status": "restored",
            "version": version,
            "artifact": str(artifact_path)
        }

    def deploy(self, version: str) -> Dict:
        """Orchestrates local deployment preparation."""

        artifact = self.serialize_pipeline(
            version
        )

        manifest = self.generate_deployment_manifest()

        performance_ci = tuple(
            self.metadata["performance_ci"]
        )

        shap_summary = self.metadata[
            "shap_summary"
        ]

        report = self.generate_deployment_report(
            performance_ci,
            shap_summary
        )

        self.version_history.append({
            "version": version,
            "timestamp": self.timestamp(),
            "event": "activated_in_staging"
        })

        self.write_json(
            "version_history.json",
            self.version_history
        )

        self.write_json(
            "active_version.json",
            {
                "version": version,
                "artifact": artifact,
                "timestamp": self.timestamp()
            }
        )

        dashboard = self.generate_health_dashboard()

        print(
            f"Khetha Model v{version} "
            "deployed to local staging."
        )

        return {
            "status": "active",
            "environment": "local_staging",
            "artifact": artifact,
            "manifest": manifest,
            "report": report,
            "dashboard": dashboard
        }


def main():

    print("=" * 60)
    print("KHETHA MUTUAL - MILESTONE 5")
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

    data_pipeline = KhethaDataPipeline(claims)

    X_train, X_test, y_train, y_test = (
        data_pipeline.run(
            "fraud_label",
            key_features
        )
    )

    # Milestones 2 and 3 integration.
    # Reconstruct the validated Bayesian-selected model.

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
        bootstrap=True,
        oob_score=True,
        class_weight="balanced",
        random_state=42,
        n_jobs=1
    )

    production_pipeline = optimizer.create_pipeline(
        estimator
    )

    production_pipeline.fit(
        X_train,
        y_train
    )

    training_date = (
        KhethaProductionDeployer.timestamp()
    )

    print("\nProduction pipeline trained successfully.")

    # Milestone 4 integration.

    evaluator = KhethaEvaluator(
        production_pipeline,
        X_train,
        y_train,
        X_test,
        y_test
    )

    evaluation_path = (
        base_dir / "evaluation_results.json"
    )

    if evaluation_path.exists():

        with open(
            evaluation_path,
            "r",
            encoding="utf-8"
        ) as file:

            evaluation_results = json.load(file)

        print(
            "Milestone 4 evaluation results loaded."
        )

        classification_results = (
            evaluation_results["classification"]
        )

    else:

        classification_results = (
            evaluator.generate_classification_report()
        )

    metrics = {
        metric: float(classification_results[metric])
        for metric in [
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc"
        ]
    }

    # Verify that the reconstructed pipeline matches
    # the previously validated model.

    test_predictions = production_pipeline.predict(
        X_test
    )

    actual_accuracy = float(
        balanced_accuracy_score(
            y_test,
            test_predictions
        )
    )

    actual_f1 = float(
        f1_score(
            y_test,
            test_predictions,
            zero_division=0
        )
    )

    if not np.isclose(
        actual_accuracy,
        metrics["balanced_accuracy"],
        atol=0.0001
    ):

        raise RuntimeError(
            "Reconstructed model does not match "
            "the validated balanced accuracy."
        )

    if not np.isclose(
        actual_f1,
        metrics["f1"],
        atol=0.0001
    ):

        raise RuntimeError(
            "Reconstructed model does not match "
            "the validated F1 score."
        )

    print("Previous model performance verified.")

    shap_path = (
        base_dir / "shap_feature_importance.csv"
    )

    if shap_path.exists():

        shap_data = pd.read_csv(shap_path)

    else:

        evaluator.apply_shap_explanations(
            n_samples=50
        )

        shap_data = pd.read_csv(shap_path)

    shap_summary = {
        str(row["feature"]): float(
            row["mean_absolute_shap"]
        )
        for _, row in shap_data.iterrows()
    }

    feature_schema = {}

    for feature in key_features:

        if pd.api.types.is_bool_dtype(
            X_train[feature]
        ):

            feature_schema[feature] = {
                "type": "boolean"
            }

        elif pd.api.types.is_numeric_dtype(
            X_train[feature]
        ):

            feature_schema[feature] = {
                "type": "numeric",
                "minimum": 0
            }

        else:

            feature_schema[feature] = {
                "type": "categorical"
            }

    metadata = {
        "model_name": "Khetha Mutual Fraud Detection",
        "training_date": training_date,
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "features_expected": key_features,
        "feature_schema": feature_schema,
        "metrics": metrics,
        "performance_ci": [
            0.5926006184679093,
            0.6938221083217897
        ],
        "performance_ci_source": (
            "Milestone 3 nested Random Forest grid search"
        ),
        "nested_cv_mean": 0.6432,
        "shap_summary": shap_summary,
        "model_parameters": estimator.get_params(),
        "random_state": 42,
        "data_sha256": (
            KhethaProductionDeployer.calculate_checksum(
                base_dir / "claims_data.csv"
            )
        )
    }

    deployer = KhethaProductionDeployer(
        production_pipeline,
        metadata,
        drift_thresholds={
            "psi": 0.15,
            "f1_drop": 0.05
        }
    )

    # Select a new version if the script is run again.

    revision = 0

    while (
        Path(deployer.artifact_dir)
        / f"pipeline_v1.0.{revision}.joblib"
    ).exists():

        revision += 1

    version = f"1.0.{revision}"

    deployment = deployer.deploy(version)

    # Verify serialization integrity.

    original_probabilities = (
        production_pipeline.predict_proba(
            X_test.iloc[:10]
        )
    )

    loaded_probabilities = (
        deployer.load_cached_pipeline().predict_proba(
            X_test.iloc[:10]
        )
    )

    if not np.allclose(
        original_probabilities,
        loaded_probabilities
    ):

        raise RuntimeError(
            "Serialization integrity check failed."
        )

    print("\nSerialization integrity: PASSED")

    # API-ready inference demonstration.

    print("\nINFERENCE DEMONSTRATION")

    for index in range(5):

        payload = json.loads(
            X_test.iloc[index].to_json()
        )

        prediction = (
            deployer.create_inference_wrapper(
                payload
            )
        )

        print(
            json.dumps(
                prediction,
                indent=4
            )
        )

    # Strict schema validation checks.

    valid_payload = json.loads(
        X_test.iloc[0].to_json()
    )

    invalid_payloads = []

    missing_payload = dict(valid_payload)

    missing_payload.pop(
        key_features[0]
    )

    invalid_payloads.append(
        ("Missing feature rejection", missing_payload)
    )

    unexpected_payload = dict(valid_payload)

    unexpected_payload["unknown_feature"] = 100

    invalid_payloads.append(
        ("Unexpected feature rejection", unexpected_payload)
    )

    invalid_numeric = dict(valid_payload)

    invalid_numeric["vehicle_age_years"] = "invalid"

    invalid_payloads.append(
        ("Invalid numeric rejection", invalid_numeric)
    )

    print("\nSCHEMA VALIDATION")

    for name, payload in invalid_payloads:

        try:

            deployer.create_inference_wrapper(
                payload
            )

        except ValueError:

            print(f"{name}: PASSED")

        else:

            raise RuntimeError(
                f"{name}: FAILED"
            )

    reversed_payload = dict(
        reversed(
            list(valid_payload.items())
        )
    )

    original_prediction = (
        deployer.create_inference_wrapper(
            valid_payload
        )
    )

    reordered_prediction = (
        deployer.create_inference_wrapper(
            reversed_payload
        )
    )

    if original_prediction != reordered_prediction:

        raise RuntimeError(
            "Feature ordering validation failed."
        )

    print("Feature ordering validation: PASSED")

    # Historical monitoring demonstration.
    # Use chronological periods instead of random samples.

    monitoring_data = claims.copy()

    monitoring_data["claim_date"] = pd.to_datetime(
        monitoring_data["claim_date"],
        errors="coerce"
    )

    monitoring_data = monitoring_data.dropna(
        subset=["claim_date"]
    )

    monitoring_data["quarter"] = (
        monitoring_data["claim_date"].dt.to_period("Q")
    )

    latest_quarter = monitoring_data[
        "quarter"
    ].max()

    historical = monitoring_data[
        monitoring_data["quarter"] < latest_quarter
    ]

    current_batch = monitoring_data[
        monitoring_data["quarter"] == latest_quarter
    ]

    print(
        f"\nHistorical records: {len(historical)}"
    )

    print(
        f"Current quarter: {latest_quarter}"
    )

    print(
        f"Current batch records: {len(current_batch)}"
    )

    # Use the chronological F1 result from Milestone 4
    # instead of scoring overlapping training records.

    if evaluation_path.exists():

        quarterly_results = evaluation_results.get(
            "temporal_validation",
            {}
        ).get(
            "quarterly_results",
            []
        )

    else:

        temporal_results = evaluator.temporal_validation(
            claims[key_features + ["claim_date"]],
            claims["fraud_label"],
            "claim_date"
        )

        quarterly_results = temporal_results[
            "quarterly_results"
        ]

    latest_f1 = (
        quarterly_results[-1]["f1"]
        if quarterly_results
        else None
    )

    retraining_required = (
        deployer.monitor_drift_and_trigger_retrain(
            current_batch[key_features],
            historical[key_features],
            current_f1=latest_f1
        )
    )

    # Ensure the retraining log exists even without alerts.

    if not (
        Path(deployer.artifact_dir)
        / "retraining_log.json"
    ).exists():

        deployer.write_json(
            "retraining_log.json",
            []
        )

    # Refresh the report and dashboard with monitoring data.

    deployer.generate_deployment_report(
        tuple(metadata["performance_ci"]),
        shap_summary
    )

    deployer.generate_health_dashboard()

    print("\n" + "=" * 60)
    print("FINAL DEPLOYMENT SUMMARY")
    print("=" * 60)

    print(
        "Deployment status:",
        deployment["status"]
    )

    print(
        "Environment:",
        deployment["environment"]
    )

    print(
        "Model version:",
        version
    )

    print(
        "Balanced accuracy:",
        round(metrics["balanced_accuracy"], 4)
    )

    print(
        "F1-score:",
        round(metrics["f1"], 4)
    )

    print(
        "Retraining required:",
        retraining_required
    )

    print(
        "Pipeline artifact:",
        deployment["artifact"]
    )

    print(
        "Deployment report: "
        "khetha_artifacts/deployment_report.md"
    )

    print(
        "Health dashboard: "
        "khetha_artifacts/production_health_dashboard.html"
    )

    print("\n" + "=" * 60)
    print("MILESTONE 5 PRODUCTION DEPLOYMENT COMPLETE")
    print("=" * 60)


if __name__ == "__main__":

    main()
