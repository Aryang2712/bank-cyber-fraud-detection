# Bank Cyber Fraud Detection
An end-to-end machine learning system for financial fraud detection, integrating risk-based transaction prioritisation and Explainable AI (XAI) to support actionable fraud investigation.
The system combines XGBoost-based fraud classification, Expected Loss modelling, SHAP-based model interpretation, a FastAPI backend and an interactive Streamlit interface.

## Overview

Conventional fraud detection systems primarily focus on identifying fraudulent transactions. However, transactions with similar fraud probabilities may have significantly different financial consequences.

This project combines predictive machine learning with financial risk analytics to support both fraud identification and the prioritisation of high-risk transactions.

## Key Features

- **Fraud Detection:** XGBoost-based machine learning for identifying potentially fraudulent financial transactions.
- **Financial Risk Prioritisation:** Expected Loss modelling to prioritise transactions according to their potential financial impact.
- **Explainable AI:** SHAP-based feature attribution to interpret model predictions and identify contributing risk factors.
- **Backend API:** FastAPI-based integration for serving machine learning predictions.
- **Interactive Dashboard:** Streamlit-based interface for fraud analysis and risk assessment.
- **End-to-End Architecture:** Integration of machine learning, financial analytics, model explainability and application development.

## System Architecture

```mermaid
flowchart TD
    A[Financial Transaction Data] --> B[Data Preprocessing]
    B --> C[XGBoost Fraud Detection]
    C --> D[Fraud Probability]
    D --> E[Expected Loss Modelling]
    C --> F[SHAP Explainability]
    E --> G[FastAPI Backend]
    F --> G
    G --> H[Streamlit Dashboard]
```

## Financial Risk Modelling

The system extends conventional binary fraud classification by incorporating an Expected Loss approach.

Expected Loss = Probability of Fraud × Potential Financial Loss

This enables risk-based prioritisation rather than relying solely on classification probabilities, supporting more informed fraud investigation and potential loss mitigation.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to interpret machine learning predictions and identify the features contributing to transaction-level fraud risk.

This improves model transparency and supports human-led investigation of suspicious financial activity.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | XGBoost |
| Explainable AI | SHAP |
| Backend | FastAPI |
| Frontend | Streamlit |
| Risk Analytics | Expected Loss Modelling |

## Applications

- Financial transaction fraud detection
- Risk-based fraud investigation
- Explainable machine learning in financial services
- Financial risk assessment and decision support
- Intelligent fraud monitoring systems

## Future Scope

- Real-time transaction stream processing
- Adaptive learning for evolving fraud patterns
- Graph-based fraud detection
- Adversarial robustness assessment
- Integration with financial security monitoring systems

## Disclaimer

This project is a research and educational prototype intended to explore machine learning applications in financial fraud detection and risk analytics. It is not intended for production-level financial decision-making without further validation and security assessment.
