# Khetha Mutual Deployment Report

## 1. Model Registration

- Model: Insurance Fraud Detection
- Version: 1.0.0
- Model type: Optimised Random Forest
- Training date: 2026-12-06T13:21:51.112167+00:00
- Report generated: 2026-12-06T13:21:52.883047+00:00
- Artifact: khetha_artifacts\pipeline_v1.0.0.joblib
- SHA-256: 1facee847a62d00f3de3159f832721a7283da8df80cc449fb63d3f65ac73b911
- Status: Local staging, pending production approval

## 2. Validated Performance

| Metric | Value |
|---|---:|
| balanced_accuracy | 0.6621 |
| precision | 0.1094 |
| recall | 0.5376 |
| f1 | 0.1818 |
| roc_auc | 0.6897 |
| pr_auc | 0.1549 |

Nested cross-validation 95% confidence interval:
0.5926 to 0.6938
(59.26% to 69.38%).

Source: Milestone 3 Random Forest nested grid-search
evaluation. This is an approximate confidence interval
for the tuning procedure, not a direct confidence interval
for the final Bayesian-selected model.

## 3. SHAP Explainability and Audit Trail

| Feature | Mean Absolute SHAP Value |
|---|---:|
| categorical__claim_type_hijacking | 0.064050 |
| categorical__claim_type_collision | 0.024842 |
| categorical__claim_type_windscreen | 0.020192 |
| categorical__claim_type_theft | 0.015699 |
| categorical__province_Gauteng | 0.008763 |
| categorical__province_Western Cape | 0.006413 |
| numeric__policyholder_tenure_months | 0.006318 |
| categorical__claim_type_vandalism | 0.005780 |
| categorical__province_KwaZulu-Natal | 0.005647 |
| numeric__vehicle_age_years | 0.004714 |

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

PSI retraining threshold: 0.15
Absolute F1 drop threshold: 0.05

Latest monitoring event:
2026-12-06T13:21:52.875349+00:00

Retraining required:
False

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

No retraining alerts recorded.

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
