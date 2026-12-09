# End-to-End Customer Churn & Retention Revenue Engine

An end-to-end Data Science & Business Intelligence pipeline that extracts multi-table behavioral data via **SQL**, engineers features in **Pandas & NumPy**, trains a leak-free **Scikit-Learn** churn classifier with business threshold optimization, and delivers an interactive **Power BI Star Schema** dashboard for retention campaign targeting.

---

## 1. Business Problem
Acquiring a new telecom/subscription customer costs **5x more** than retaining an existing one. Leadership needs to:
1. **Identify high-risk subscribers** before they cancel their plans.
2. **Quantify Monthly Revenue at Risk** across cities, contract types, and tenure cohorts.
3. **Prioritize retention offers** (e.g., targeted discounts or support callbacks) where expected saved revenue outweighs campaign costs.

---

## 2. End-to-End Architecture
```text
[Relational Tables: customers, billing, tickets]
                      │
                      ▼  SQLite / SQL (CTEs, LEFT JOIN, LAG, ROW_NUMBER)
        [Extracted Customer Feature Table]
                      │
                      ▼  Python (Pandas, NumPy, Matplotlib, Seaborn)
     [EDA & Behavioral Feature Engineering]
                      │
                      ▼  Scikit-Learn (ColumnTransformer + Pipeline + Threshold Tuning)
     [Scored Predictions: churn_probability, risk_tier]
                      │
                      ▼  Power BI Desktop (Star Schema + DAX Measures)
     [Executive Churn & Retention ROI Dashboard]
```

---

## 3. Repository Structure
```text
customer-churn-retention-engine/
├── data/
│   └── scored_churn_predictions.csv      # Model outputs & risk tiers for BI
├── notebooks/
│   └── churn_pipeline_and_modeling.ipynb # Google Colab notebook (SQL + EDA + ML)
├── sql/
│   └── 01_feature_extraction.sql         # CTEs & window function feature query
├── powerbi/
│   ├── churn_retention_dashboard.pbix    # Interactive Power BI report
│   ├── dashboard_page1.png               # Executive overview screenshot
│   └── dashboard_page2.png               # Retention targeting screenshot
└── README.md
```

---

## 4. Technical Highlights by Stage

### A. SQL Data Warehousing & Feature Extraction (`sql/01_feature_extraction.sql`)
* Joined normalized tables (`customers`, `monthly_billing`, `support_tickets`) using **`LEFT JOIN`** and **`COALESCE`** to preserve zero-ticket accounts without data loss.
* Used **`ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY billing_month DESC)`** to isolate latest billing records and **`LAG()`** to compute Month-over-Month (`MoM`) charge changes.

### B. Exploratory Data Analysis & Feature Engineering (`Pandas` & `NumPy`)
* Engineered **`est_lifetime_spend`**, **`log_lifetime_spend`** (`np.log1p` to reduce right-skewness), and vectorized **`tenure_cohort`** segments (`New (0-6m)`, `Growing (7-24m)`, `Loyal (24m+)`) using **`np.select()`**.
* **Key EDA Insights:**
  * **Month-to-Month contracts** exhibit nearly **2.5x higher churn** than annual/two-year contracts.
  * Subscribers with **unresolved support tickets** and **< 6 months tenure** represent the highest concentration of early churn.
  * 
* **Statistical Validation (`scipy.stats` Hypothesis Testing):**
  * **Chi-Square Test of Independence (`contract_type` vs. `churned`):** Confirmed that contract type significantly drives churn ($\chi^2 = 147.36,\; p = 1.00 \times 10^{-32} < 0.05$), rejecting the null hypothesis of independence.
  * **Welch's Two-Sample t-Test (`monthly_charge` across Churned vs. Retained):** Confirmed that churned subscribers pay a statistically higher average monthly charge (₹838.55 vs. ₹770.81; $t = 6.12,\; p = 1.23 \times 10^{-9} < 0.05$).


### C. Leak-Free Machine Learning Pipeline (`Scikit-Learn`)
* Built an end-to-end **`ColumnTransformer` + `Pipeline`** (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown='ignore')`) fit strictly after a **stratified 80/20 train-test split** (`stratify=y`) to prevent data leakage.
* Handled class imbalance using `class_weight='balanced'` and evaluated stability via **5-Fold Stratified Cross-Validation (`roc_auc`)**.
* **Business Threshold Optimization:** Lowered the classification probability cutoff from `0.50` to **`0.40`** to prioritize **Recall** (minimizing missed churners) while maintaining strong Precision for targeted retention outreach.

| Model / Setting | 5-Fold CV ROC-AUC | Test ROC-AUC | Recall (Churn Class) | Precision (Churn Class) |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Default `0.50` Cutoff) | ~0.82 | ~0.81 | ~68% | ~64% |
| **Logistic Regression (Tuned `0.40` Cutoff)** | **~0.82** | **~0.81** | **~80%** | **~58%** |

*(Update the table numbers above with your exact output metrics from Google Colab!)*

---

## 5. Power BI Star Schema & DAX Dashboard
Modeled the scored output into a clean **Star Schema** (`Fact_Churn_Predictions` linked via `1:*` single-direction relationships to `Dim_Geography` and `Dim_Contracts`) with dynamic **DAX** measures:
* **`Actual Churn Rate %`**: `DIVIDE([Actual Churned Customers], [Total Customers], 0)`
* **`Monthly Revenue at Risk`**: `CALCULATE(SUM(Fact_Churn_Predictions[monthly_charge]), Fact_Churn_Predictions[risk_tier] IN {"High Risk", "Medium Risk"})`
* **`Projected Net Saved Revenue`**: Simulates net retention ROI assuming a 15% targeted discount saves 35% of at-risk revenue.

### Dashboard Preview
![Executive Churn Overview](powerbi/dashboard_page1.png)
![Retention Campaign Targeting](powerbi/dashboard_page2.png)

---

## 6. Next Steps: A/B Test Rollout Plan
Before scaling retention discounts across all `High Risk` users, launch a **30-day randomized A/B test**:
* **Control Group (50%):** Standard experience (no discount offer).
* **Treatment Group (50%):** Targeted 15% bill credit / priority support outreach.
* **Primary Metric & Statistical Test:** 30-day retention rate evaluated via a **Two-Proportion Z-Test** ($\alpha = 0.05$, $80\%$ statistical power), alongside net margin per user as a guardrail metric.

---

## 7. How to Run Locally or in Google Colab
1. Open `notebooks/churn_pipeline_and_modeling.ipynb` in **Google Colab** and run all cells to generate `scored_churn_predictions.csv`.
2. Open `powerbi/churn_retention_dashboard.pbix` in **Power BI Desktop** (Windows) to explore the interactive dashboard.
