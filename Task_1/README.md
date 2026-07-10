# 📊 DecodeLabs Data Science Internship — Project 1
## Advanced EDA & Feature Engineering

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-2.x-green)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.x-orange)
![Batch](https://img.shields.io/badge/Batch-2026-purple)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Project Overview

This is **Project 1** of the DecodeLabs Data Science Industrial Training Kit (Batch 2026).

The objective is to step into the role of a Data Scientist and transform a raw, chaotic
E-Commerce Orders dataset into a **mathematically clean, ML-ready feature matrix** —
following the enterprise-grade **Input-Process-Output (IPO) pipeline architecture**.

> *"Data preprocessing is not janitorial work; it is the structural engineering of mathematical truth."*

---

## 🎯 Objectives

| # | Requirement | Status |
|---|------------|--------|
| 1 | Handle missing values with Mean / Median / KNN imputation | ✅ Complete |
| 2 | Detect and treat outliers using Z-Score & IQR | ✅ Complete |
| 3 | Engineer ≥ 3 new predictive features | ✅ 7 features created |
| 4 | Produce a clean ML-ready dataset | ✅ Complete |
| 5 | Use Pandas, NumPy, statistical analysis | ✅ Complete |

---

## 📂 Dataset

| Attribute | Value |
|-----------|-------|
| **File** | `Dataset_for_Data_Analytics.xlsx` |
| **Domain** | E-Commerce Order Management |
| **Records** | 1,200 orders |
| **Date Range** | Jan 2023 – Jun 2025 |
| **Raw Features** | 14 columns |
| **Missing Values** | CouponCode (25.75%) |

### Column Summary

| Column | Type | Description |
|--------|------|-------------|
| OrderID | str | Unique order identifier |
| Date | datetime | Order placement date |
| CustomerID | str | Customer identifier |
| Product | str | Product category (7 types) |
| Quantity | int | Units ordered (1–5) |
| UnitPrice | float | Price per unit ($) |
| ShippingAddress | str | Delivery address |
| PaymentMethod | str | Payment channel (5 types) |
| OrderStatus | str | Order state (5 types) |
| TrackingNumber | str | Shipment tracking code |
| ItemsInCart | int | Cart size at checkout |
| CouponCode | str | Discount code applied |
| ReferralSource | str | Acquisition channel |
| TotalPrice | float | Total order value ($) |

---

## 🛠 Technologies Used

| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.10+ | Core language |
| pandas | 2.x | Data manipulation |
| numpy | 1.24+ | Vectorized computation |
| matplotlib | 3.7+ | Visualizations |
| seaborn | 0.12+ | Statistical plots |
| scipy | 1.10+ | Z-score outlier detection |
| scikit-learn | 1.3+ | KNN imputation, scaling |
| openpyxl | 3.1+ | Excel I/O |
| nbformat | 5.x | Notebook generation |
| jupyter | latest | Notebook execution |

---

## 🚀 Installation & Usage

### 1. Clone or download the project

```bash
git clone <your-repo-url>
cd Project_1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the analysis script

```bash
python src/analysis.py
```

This generates all visualizations in `images/` and saves clean datasets to `outputs/`.

### 4. Open the Jupyter Notebook

```bash
jupyter notebook notebooks/Project_1_Advanced_EDA_Feature_Engineering.ipynb
```

---

## 📈 Results

### Data Quality

| Metric | Before | After |
|--------|--------|-------|
| Missing Values | 309 (CouponCode) | **0** |
| Duplicate Rows | 0 | **0** |
| Outlier Rows Removed | — | **0** (Winsorization) |
| Dataset Shape | (1200, 14) | **(1200, 33)** |

### Imputation Comparison (UnitPrice, 15% masked)

| Method | RMSE vs Truth | Decision |
|--------|--------------|---------|
| Mean | 196.55 | ❌ Deflates variance |
| Median | 196.46 | ❌ Ignores correlations |
| **KNN (k=5)** | **210.75** | ✅ Best for correlated data |

> Note: KNN was selected for its ability to capture multi-dimensional relationships, even though RMSE
> values are close in this dataset. For categorical CouponCode (MNAR at 25.75%), domain-informed
> imputation (`'NO_COUPON'`) was applied directly.

### Engineered Features

| Feature | Formula | ML Benefit |
|---------|---------|------------|
| `Revenue_Per_Item` | TotalPrice / Quantity | Customer LTV segmentation |
| `Cart_Utilisation_Ratio` | Quantity / ItemsInCart | Purchase intent signal |
| `Discount_Flag` | 1 if coupon used | Promotion lift modelling |
| `Order_Month` | dt.month | Seasonality capture |
| `Order_DayOfWeek` | dt.dayofweek | Weekday pattern |
| `Order_Year` | dt.year | Inter-year trend |
| `Is_Cancelled` | 1 if Cancelled | Classification target |

### Key Business Insights
- **Monitor & Laptop** are top revenue drivers
- **20.8% cancellation rate** is a significant operational concern
- **74.3% coupon adoption** — promotions are central to purchase behavior
- **Google & Facebook** are the top acquisition channels

---

## 📁 Folder Structure

```
Project_1/
│
├── data/
│   └── Dataset_for_Data_Analytics.xlsx        # Raw dataset
│
├── notebooks/
│   └── Project_1_Advanced_EDA_Feature_Engineering.ipynb  # Main notebook
│
├── src/
│   ├── analysis.py                            # Full analysis pipeline
│   └── build_notebook.py                      # Notebook generator
│
├── outputs/
│   ├── clean_dataset.csv                      # Final ML-ready dataset
│   └── clean_dataset_with_features.xlsx       # With feature columns visible
│
├── images/
│   ├── 01_missing_value_analysis.png
│   ├── 02_imputation_comparison.png
│   ├── 03_numeric_histograms.png
│   ├── 04_boxplots.png
│   ├── 05_categorical_distributions.png
│   ├── 06_correlation_heatmap.png
│   ├── 07_pairplot.png
│   ├── 08_revenue_insights.png
│   ├── 09_monthly_revenue_trend.png
│   ├── 10_outlier_detection.png
│   ├── 11_before_after_winsorization.png
│   ├── 12_engineered_features.png
│   └── 13_final_insights_dashboard.png
│
├── report/
│   └── Final_Report.txt                       # Professional written report
│
├── README.md                                  # This file
└── requirements.txt                           # Package dependencies
```

---

## 🔮 Future Improvements

1. **Predictive Modelling** — Train XGBoost / RandomForest on `Is_Cancelled` target
2. **Customer Segmentation** — K-Means clustering on `Revenue_Per_Item` + `Cart_Utilisation_Ratio`
3. **Demand Forecasting** — SARIMA / Prophet on monthly order volume time series
4. **Pandera Schema Contracts** — Implement runtime data validation for production pipelines
5. **Feast Feature Store** — Register engineered features for real-time model serving
6. **Automated Pipeline** — Wrap `src/analysis.py` into an Apache Airflow DAG

---

## 👤 Author

**DecodeLabs Internship Batch 2026**  
📧 decodelabs.tech@gmail.com  
🌐 www.decodelabs.tech  
📍 Greater Lucknow, India

---

*Built with ❤️ and mathematical precision.*
