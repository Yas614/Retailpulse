# RetailPulse: Retail Sales & Demand Intelligence

Exploratory analysis and customer segmentation of a UK online retailer's transactions (UCI *Online Retail II*), built as the foundation for demand forecasting.

The goal was not only to chart the data but to decide, with evidence, what counts as a real sale. The raw ledger mixes sales with fees, accounting write-offs, stock losses, free giveaways and cancelled orders. Most of the work went into separating those, because they change the answers.

## Key results

Data window: 1 Dec 2010 to 9 Dec 2011.

- **Strong late-year uplift.** Net sales rose from a February low of about £489K to a November peak of about £1.413M. December 2011 (about £411K) is a partial month, since the data stops on 9 December. One year of data cannot prove a repeatable seasonal pattern.
- **A few customers carry the revenue.** 780 "Champions" (18.1% of customers) generate 63.4% of net sales. The top 10 customers contribute 16.7%, and no single customer exceeds 3.4%.
- **Two kinds of bestseller.** The Regency Cake Stand 3 Tier leads on revenue (about £170.2K from 13,517 units, roughly £12.59 per unit). Volume leaders such as the Jumbo Bag Red Retrospot (47,494 units at about £1.95) sell far more units for less money.
- **Geography is concentrated.** The UK is 84.7% of revenue. The largest Netherlands customer accounts for about 98% of that country's sales, and EIRE (3 customers) has its largest customer at about 52%.
- **Returns are measurable.** Unmatched return lines total about £336.5K, or 3.42% of £9.838M in completed gross purchases.

## Dataset

**Source:** [UCI Machine Learning Repository, Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Transactions of a UK-based online retailer that mainly sells gift-ware, with many wholesale customers. The full file has 1,067,371 rows over two years; this project uses the `Year 2010-2011` sheet (541,910 rows, 8 columns).

| Column | Meaning |
|---|---|
| `Invoice` | Invoice number. A leading `C` marks a cancellation |
| `StockCode` | Product code (some non-product codes such as `POST`) |
| `Description` | Product name |
| `Quantity` | Units on the line (negative for cancellations and write-offs) |
| `InvoiceDate` | Timestamp of the transaction |
| `Price` | Unit price in GBP |
| `Customer ID` | Customer number (missing on about 25% of rows) |
| `Country` | Customer's country |

## Data problems found and how they were handled

| Problem | Size | Decision |
|---|---|---|
| Bad-debt accounting entries (`StockCode B`, negative price) | 3 rows | Dropped |
| Exact duplicate rows | 5,268 rows | Dropped |
| Non-product codes (`POST`, `DOT`, `M`, `C2`, `D`, `BANK CHARGES`) | 2,791 rows | Flagged `is_product = False`, excluded from product and customer analysis |
| Orders cancelled in full | 2,805 cancellation lines | The cancellation is matched to the nearest earlier purchase by the same customer, product and quantity. Both rows are flagged `is_cancelled_pair` and excluded |
| Unmatched cancellations (partial returns) | 5,971 lines | Kept as negative revenue (valued returns) |
| Zero-price negative quantities (damaged, lost, written-off stock) | 1,336 rows, 206,957 units | Flagged `is_stock_adjustment`; counted as neither sales nor returns |
| Free items (zero price, positive quantity) | 1,160 rows, 68,089 units | Flagged `is_free_item` |
| Missing `Customer ID` | 135,034 rows (25.2%) | Kept for sales analysis, excluded from RFM, cohorts and concentration |
| Missing `Description` | 1,454 rows | Filled with `No Description` |

**Two giant orders (74,215 and 80,995 units) were cancelled shortly after being placed.** Left in, they made a storage jar and "Paper Craft, Little Birdie" look like top-10 products, because one cancelled order made up nearly all of their revenue. Matching cancellations to their original purchases fixed the product rankings and the monthly trend.

## Method

**Net sales.** Completed purchases (product rows that are not cancelled and not part of a cancelled pair, with positive quantity and price) minus valued returns. The cleaning rules live in [`src/clean.py`](src/clean.py), so every notebook uses the same definition of a sale.

**RFM customer segmentation.** Each known customer gets three measures:

- **Recency:** days since the last completed purchase, scored 1 to 5 in quintiles (fewer days is better)
- **Frequency:** number of orders, scored 1 to 5 with fixed bins (1, 2, 3-4, 5-9, 10+), because over half of customers have only 1 or 2 orders
- **Monetary:** net spend (purchases minus returns), scored 1 to 5 in quintiles

Segments are rule-based on those scores: Champions, Loyal, Potential Loyalists, New, At Risk, Lost, and Needs Attention for everyone else. Customers whose purchases and returns cancel out are removed.

The notebook also covers order-level metrics, monthly cohort retention, country and product return rates, and customer and product concentration.

## Figures

![Monthly net sales](reports/figures/monthly_net_sales.png)
![Top 10 products by revenue](reports/figures/top_products.png)
![RFM segments](reports/figures/rfm_segments.png)

## Project structure

```
Retailpulse/
├── data/
│   ├── raw/                 # online_retail_II.xlsx (not committed, see below)
│   └── processed/           # cleaned_data.csv, created by src/clean.py
├── notebooks/
│   └── 03_eda.ipynb         # full analysis and findings
├── reports/
│   └── figures/             # saved charts used in this README
├── src/
│   └── clean.py             # cleaning pipeline (one function per decision)
├── requirements.txt
└── README.md
```

## How to run

1. Create and activate a virtual environment, then install the dependencies:
   ```bash
   python -m venv venv
   venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Download `online_retail_II.xlsx` from the [UCI page](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and save it as `data/raw/online_retail_II.xlsx` (create the folder if it doesn't exist).
3. Build the cleaned dataset:
   ```bash
   python src/clean.py
   ```
   This prints how many rows each cleaning step affected and writes `data/processed/cleaned_data.csv`.
4. Open `notebooks/03_eda.ipynb` and run all cells.

## Limitations

- **One year of data.** It covers a single, incomplete annual cycle, so seasonal patterns are suggestive, not proven.
- **Partial December.** The data stops on 9 December 2011, so December cannot be compared with full months.
- **Imperfect return matching.** A cancellation is matched only when customer, product and quantity agree. Ambiguous cases may be misclassified, and partial returns cannot be tied to their original sale.
- **Missing customer IDs.** About a quarter of rows have no customer, which limits all customer-level conclusions.
- **Descriptive only.** The results describe this dataset and period. They are not evidence of causes or of future performance.

## Next steps: demand forecasting

The next phase builds a daily sales table from completed purchases and forecasts demand a few days ahead, comparing approaches of increasing complexity:

1. Baselines: naive, same weekday last week, 7-day moving average
2. Statistical models: Holt-Winters and SARIMA with weekly seasonality
3. Machine learning: lag and calendar features with linear and tree-based models
4. Deep learning (LSTM), to test whether it adds anything on roughly 300 trading days

Models are evaluated with a time-based split and rolling-origin validation using MAE, RMSE and MASE against a seasonal-naive baseline.

## Data credit

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Built by [your name] with Python, pandas, matplotlib, seaborn and Jupyter.