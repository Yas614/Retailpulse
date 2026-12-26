# RetailPulse

Retail sales analysis, customer segmentation and daily demand forecasting for the UCI Online Retail II dataset. The project includes a Python cleaning pipeline, exploratory notebooks and a deployed Streamlit dashboard.

**Live dashboard:** [retailpulse.streamlit.app](https://retailpulse-8ojqi7scg7bzmm8oqnqsgm.streamlit.app/)

If the app has been idle it may need a minute to wake up.

<!-- TODO: save a screenshot as reports/figures/dashboard_overview.png, then add this line under the link: ![Dashboard overview](reports/figures/dashboard_overview.png) -->

## Findings

The analysis covers 1 December 2010 to 9 December 2011.

- Completed gross purchases total **£9.84 million**. Unmatched cancellation lines account for **£336,487** in negative revenue.
- The UK accounts for roughly **85%** of revenue. Some international markets depend heavily on a few identified customers.
- **780 Champions** represent about **18%** of the 4,320 customers in the RFM analysis and contribute about **63%** of their net sales.
- November 2011 has the highest monthly net sales in the observed period, at about **£1.41 million**. December ends on the 9th.
- In the October to December holdout, the recent sales level adjusted by weekday achieved **24.16% daily WAPE** for revenue. Linear regression with a ratio target achieved **24.29%**. The small gap does not establish a reliable advantage.

## Data and cleaning

Source [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), using the **Year 2010-2011** sheet.

The ledger includes service charges, cancellations, free items and stock adjustments. The cleaning pipeline flags these cases and removes accounting entries and exact duplicates. It matches cancellation lines to earlier purchases using customer, stock code and quantity. Matched rows are excluded from completed purchases. Unmatched cancellation lines are treated as returns. This rule can misclassify ambiguous transactions, especially when customer IDs are missing.

Customer analysis excludes rows with missing customer IDs. Sales analysis retains eligible purchases without IDs. Net sales subtract the value of unmatched cancellations from completed gross purchases.

## Analysis

RFM measures recency, frequency and monetary value for identified customers. Recency and monetary value use quintile scores. Frequency uses fixed order count bands of 1, 2, 3 to 4, 5 to 9 and 10 or more. Rules combine the scores into customer segments.

The forecasting experiment uses trading days and compares simple baselines, linear regression, random forest and Holt-Winters. Lag features use earlier observations. The holdout evaluates one day ahead predictions with previous test days' actual values available as history. The saved scores compare models on the same period, which also informed model choice.

## Dashboard

The dashboard is deployed on Streamlit Community Cloud from `app/dashboard.py` and has three tabs:

- **Overview:** gross sales, returns, net sales, orders and average order value, with date and country filters, monthly net sales (partial months flagged), sales by weekday and top countries.
- **Products and customers:** top products by revenue or units, and RFM segments by share of customers and share of net sales.
- **Forecast:** actual against forecast for the test period and the full model comparison.

The app never reads the raw data. It reads only the small files in `dashboard_data/`, which `src/build_dashboard_data.py` builds from the cleaned data and checks against the figures in this README. The deployed app installs its own lean dependencies from `app/requirements.txt`.

## Project layout

```text
app/dashboard.py              Streamlit dashboard
app/requirements.txt          Lean dependencies used by the deployed app
src/clean.py                  Raw data cleaning and cancellation matching
src/data_loader.py            Shared loading and aggregation functions
src/rfm.py                    Customer scoring and segmentation
src/forecasting.py            Features, models and forecast evaluation
src/build_dashboard_data.py   Builds dashboard CSV and metadata files
notebooks/                    Exploration, cleaning, EDA and forecasting
dashboard_data/               Small files consumed by the dashboard
reports/figures/              Saved analysis figures
data/raw/                     Downloaded workbook
data/processed/               Generated cleaned CSV
requirements.txt              Full dependencies for the notebooks and scripts
```

Data flow:

```text
data/raw -> src/clean.py -> data/processed/cleaned_data.csv
         -> src/build_dashboard_data.py -> dashboard_data/*.csv -> app/dashboard.py
```

## Run locally

<!-- TODO: add a line here: Tested with Python <version>. -->

1. Create a virtual environment and install dependencies.

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. Download the workbook from UCI and save it as `data/raw/online_retail_II.xlsx`.
3. Clean the data and build the dashboard files from the project root.

   ```powershell
   python src/clean.py
   python -m src.build_dashboard_data
   ```

4. Start the dashboard.

   ```powershell
   python -m streamlit run app/dashboard.py
   ```

For the analysis, open the notebooks in numerical order. On macOS or Linux, activate the environment with `source venv/bin/activate`.

## Figures

![Monthly net sales](reports/figures/Monthly_net_Sale.png)
![Products by revenue](reports/figures/Products_by_revenue.png)

## Limitations

- One annual cycle provides limited evidence of repeatable seasonality.
- December 2011 is incomplete.
- Cancellation matching uses heuristics and can be ambiguous.
- Missing IDs limit customer and cohort analysis.
- Large wholesale orders can dominate daily revenue errors.
- Dashboard product figures use whole months and customer segments cover the full dataset. The country filter applies to the overview.

## Data credit

Chen, D. (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).