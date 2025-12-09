# 🛍️ AI-Driven Retail Demand Forecasting with Explainable AI

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)
![SHAP](https://img.shields.io/badge/XAI-SHAP-orange)

An end-to-end Machine Learning application that forecasts retail product sales with high accuracy using **LightGBM**, optimized with **Optuna**, and explained using **SHAP**. The project features a deployed **Streamlit** web application with a modern, dark-mode dashboard.

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Tech Stack](#-%EF%B8%8F-tech-stack)
- [Project Architecture](#-project-architecture)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Model Performance](#-model-performance)
- [Screenshots](#-screenshots)
- [Future Scope](#-future-scope)

---

## 📖 Project Overview

Traditional retail forecasting often fails because it relies solely on historical sales data. This project solves that problem by integrating **external factors**—such as price changes, promotions, weather conditions, and competitor pricing—to predict future demand.

The system moves beyond "Black Box" predictions by integrating **Explainable AI (XAI)**. Using SHAP values, the application tells the user *why* a specific forecast was made (e.g., "Sales are predicted to be high because of an active promotion").

---

## ✨ Key Features

* **Advanced Feature Engineering:** Includes time-series lags (3 months, 1 year), date-based features, and interaction features (Relative Price).
* **High-Performance Model:** Built on **LightGBM**, optimized via 50 trials of **Optuna** hyperparameter tuning.
* **Explainable AI (XAI):** Integrated **SHAP** analysis to visualize the key drivers (positive/negative) for every prediction.
* **Interactive Dashboard:** A "Superb" UI built with **Streamlit** featuring:
    * Visual product selection (loading local assets).
    * Interactive Gauge Charts (**Plotly**).
    * Forecast history tracking within the session.
    * Custom CSS styling for a modern "AI" aesthetic.

---

## 🛠️ Tech Stack

* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-learn, LightGBM
* **Optimization:** Optuna
* **Explainability:** SHAP (SHapley Additive exPlanations)
* **Web Framework:** Streamlit
* **Visualization:** Plotly, Matplotlib
* **Model Persistence:** Joblib

---

## 🏗 Project Architecture

```mermaid
graph LR
A[Raw Data] --> B[Feature Engineering]
B --> C[Train/Test Split]
C --> D[LightGBM Model]
D --> E[Optuna Tuning]
E --> F[Final Model .joblib]
F --> G[Streamlit App]
G --> H[User Dashboard + SHAP]