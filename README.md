# Khetha Mutual – Milestone 5

## Project Overview

This project focuses on production deployment and monitoring of a supervised machine learning system for insurance fraud detection.

It integrates all four previous milestones into a complete machine learning pipeline that supports model serialization, JSON inference, version management, drift monitoring, retraining alerts and audit documentation.

## Project Objectives

- Serialize the complete preprocessing and machine learning pipeline using Joblib.
- Implement versioned model artifacts and metadata.
- Validate incoming JSON payloads.
- Generate structured fraud predictions and probability scores.
- Monitor feature drift using Population Stability Index (PSI).
- Detect model performance degradation.
- Implement automated retraining alerts.
- Lock environment dependency versions.
- Generate a deployment manifest.
- Generate a production health dashboard.
- Produce FSCA-oriented audit documentation.
- Implement model rollback functionality.

## Repository Structure

| File | Description |
|---|---|
| khetha_production_deployment.py | Main production deployment engine |
| khetha_evaluation_interpretability.py | Milestone 4 evaluation and monitoring |
| khetha_ensemble_optimizer.py | Milestone 3 ensemble optimisation |
| khetha_baseline_models.py | Milestone 2 baseline modelling |
| khetha_data_pipeline.py | Milestone 1 data preparation |
| claims_data.csv | Insurance claims dataset |
| fraud_labels.csv | Fraud labels dataset |
| vehicles.csv | Vehicle information |
| policyholders.csv | Policyholder information |
| geographic_risks.csv | Geographic risk information |
| config.json | Project configuration |
| evaluation_results.json | Previous model evaluation results |
| shap_feature_importance.csv | SHAP feature importance results |
| requirements.txt | Locked project dependencies |
| khetha_artifacts/ | Generated deployment artifacts |
| .gitignore | Excludes unnecessary files |

## Installation

Install the required dependencies:

`pip install -r requirements.txt`

## How to Run

Execute the main deployment script:

`python khetha_production_deployment.py`

The script automatically trains the validated pipeline, serializes the model, generates deployment documentation, performs inference checks and executes historical drift monitoring.

## Dataset Summary

| Description | Value |
|---|---:|
| Total records | 10,000 |
| Training records | 8,000 |
| Testing records | 2,000 |
| Fraud cases | 463 |
| Non-fraud cases | 9,537 |
| Minority class percentage | 4.63% |
| Class imbalance ratio | 20.60:1 |

## Deployment Configuration

| Setting | Value |
|---|---|
| Model | Optimised Random Forest |
| Initial version | 1.0.0 |
| Deployment status | Active |
| Environment | Local staging |
| Serialization method | Joblib |
| Random state | 42 |
| Number of estimators | 41 |
| Maximum depth | 4 |
| Minimum samples split | 2 |
| Cost-complexity alpha | 0.0002915443 |

## Validated Model Performance

| Metric | Result |
|---|---:|
| Balanced accuracy | 66.21% |
| Precision | 10.94% |
| Recall | 53.76% |
| F1-score | 18.18% |
| ROC-AUC | 68.97% |
| PR-AUC (Average Precision) | 15.49% |
| Nested CV mean | 64.32% |
| Approximate 95% CI lower bound | 59.26% |
| Approximate 95% CI upper bound | 69.38% |

The confidence interval originates from the Milestone 3 nested Random Forest grid-search evaluation.

## Production Inference

The inference wrapper validates incoming JSON payloads, converts them into a single-row DataFrame and generates predictions using the cached serialized pipeline.

### Expected Input Features

- province
- claim_type
- submission_channel
- vehicle_age_years
- policyholder_tenure_months
- prior_claims_count
- tracking_device_installed

### Example JSON Input

```json
{
    "province": "Gauteng",
    "claim_type": "collision",
    "submission_channel": "branch",
    "vehicle_age_years": 5,
    "policyholder_tenure_months": 36,
    "prior_claims_count": 0,
    "tracking_device_installed": true
}
```

### Example JSON Output

An example output recorded during local execution:

```json
{
    "flag": 1,
    "prob": 0.630208,
    "version": "1.0.0"
}
```

The example output is from a test record and does not necessarily correspond to the illustrative input above.

A flag of 1 indicates suspected fraud, while a flag of 0 indicates a non-fraud prediction. Predictions require human review and do not represent confirmed fraud outcomes.

## Serialization and Schema Validation

| Validation Check | Status |
|---|---|
| Data validation | Passed |
| Leakage prevention | Passed |
| Previous model performance verification | Passed |
| Pipeline serialization | Passed |
| Serialization integrity | Passed |
| JSON inference | Passed |
| Missing feature rejection | Passed |
| Unexpected feature rejection | Passed |
| Invalid numeric rejection | Passed |
| Feature ordering validation | Passed |

## Production Drift Monitoring

Historical records were compared with the latest chronological quarter, 2024 Q4.

| Description | Value |
|---|---:|
| Historical records | 8,723 |
| Current batch records | 1,277 |
| PSI retraining threshold | 0.15 |
| Absolute F1 drop threshold | 0.05 |
| Observed F1 drop | 0.007905 |
| Active drift flags | 0 |
| Retraining required | False |

### Feature Drift Results

| Feature | PSI | Status |
|---|---:|---|
| Province | 0.0085 | Stable |
| Claim type | 0.0055 | Stable |
| Submission channel | 0.0050 | Stable |
| Vehicle age | 0.0027 | Stable |
| Policyholder tenure | 0.0091 | Stable |
| Prior claims count | 0.0013 | Stable |
| Tracking device installed | 0.0001 | Stable |

All monitored features remained below the production retraining threshold.

## Automated Retraining Triggers

Retraining review is triggered when:

- A predictive feature reaches a PSI of 0.15 or higher.
- The absolute F1-score decline reaches 0.05 or higher.

Retraining alerts are recorded with timestamps and model version information.

Final monitoring status: **Stable**

Retraining required: **False**

## Monitoring Schedule

| Monitoring Activity | Frequency |
|---|---|
| PSI drift monitoring | Daily |
| Model performance monitoring | Weekly when verified labels are available |
| Inference latency | Every request |
| Compliance and audit review | Monthly |

These frequencies define the proposed production monitoring schedule.

## Production Health Dashboard

The generated HTML dashboard tracks:

- Active model version.
- Successful predictions.
- Rejected inference requests.
- Average inference latency.
- P95 inference latency.
- F1-score decay.
- Balanced accuracy decay when verified labels are available.
- Active drift flags.
- Retraining status.
- Model version history.

Open `khetha_artifacts/production_health_dashboard.html` in a web browser to view the dashboard.

## SHAP Explainability

The deployment report incorporates the SHAP feature importance results from Milestone 4.

| Feature | Mean Absolute SHAP Value |
|---|---:|
| Claim type – Hijacking | 0.064050 |
| Claim type – Collision | 0.024842 |
| Claim type – Windscreen | 0.020192 |
| Claim type – Theft | 0.015699 |
| Province – Gauteng | 0.008763 |

SHAP explanations support model transparency and stakeholder review.

## Business Cost Evaluation

| Description | Estimated Cost |
|---|---:|
| False positive cost | R203,500.00 |
| False negative cost | R430,000.00 |
| Total estimated business cost | R633,500.00 |

These estimates are based on illustrative business cost assumptions from Milestone 4.

## Generated Deployment Artifacts

The following files are generated inside the `khetha_artifacts` directory:

- pipeline_v1.0.0.joblib
- metadata_v1.0.0.json
- deployment_manifest.json
- deployment_manifest_v1.0.0.json
- requirements_lock.txt
- environment.json
- deployment_report.md
- deployment_report_v1.0.0.md
- production_health_dashboard.html
- production_health.json
- monitoring_log.json
- retraining_log.json
- inference_log.json
- version_history.json
- active_version.json

## Model Versioning and Rollback

Each deployment creates a versioned model artifact with associated metadata and SHA-256 checksum.

The rollback functionality supports restoring previous trusted model versions, verifying artifact integrity, validating feature schemas and recording rollback events.

## FSCA-Oriented Audit Documentation

The generated deployment report includes:

- Model registration and version information.
- Validated performance metrics.
- Nested cross-validation confidence intervals.
- SHAP explainability summaries.
- Drift monitoring schedules.
- Retraining protocols and timestamps.
- Model rollback procedures.
- Governance and audit controls.
- Model limitations.

The report supports regulatory audit preparation but does not constitute official FSCA certification.

## Environment and Technologies

| Technology | Version |
|---|---|
| Python | 3.14 |
| Pandas | 2.3.3 |
| NumPy | 2.3.5 |
| Scikit-learn | 1.8.0 |
| Matplotlib | 3.10.8 |
| SciPy | 1.16.3 |
| Optuna | 5.1.0 |
| SHAP | 0.52.0 |
| Joblib | 1.5.3 |

Additional tools include Visual Studio Code, Git, GitHub, HTML and JSON.

## Capstone Milestones

| Milestone | Description | Status |
|---|---|---|
| 1 | Data Structure and Problem Framing | Completed locally |
| 2 | Baseline Modelling and Cross-Validation | Completed locally |
| 3 | Ensemble Optimisation | Completed locally |
| 4 | Evaluation, Interpretability and Drift | Completed locally |
| 5 | Production Deployment and Monitoring | Completed locally |

## Validation Status and Limitations

The main deployment script executed successfully without errors. Serialization integrity, inference and schema validation checks passed.

The system operates in a local staging environment rather than a live hosted production service. Monitoring schedules require an external scheduler for continuous execution.

Rollback functionality has been implemented but has not been independently tested.

Historical monitoring results do not represent live production traffic. The model's low fraud precision and recall require further improvement before real-world deployment.

The environment lock records the development environment. Compatibility with a separate production server remains unverified.

Official autograder assessment is pending.

## Conclusion

Milestone 5 completes the supervised learning capstone project by integrating data preparation, baseline modelling, ensemble optimisation, model evaluation, explainability, deployment and monitoring into a complete machine learning workflow.

The implemented system demonstrates versioned model management, structured inference, drift monitoring, automated retraining alerts and audit-oriented documentation.
