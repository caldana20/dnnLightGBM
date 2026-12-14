# Ranking data

Both folders contain ready-to-use CSV files with a header. Each `query_id` is a date. All rows from a date stay in one split. The first three columns are `query_id`, `label` and `label2`. All remaining columns are features. The examples use fixed grade thresholds and chronological splits.

| Dataset | Split | First day | Last day | Queries | Rows |
|---|---|---|---|---:|---:|
| Bike Sharing | Train | 2011-01-01 | 2012-04-30 | 486 | 11,539 |
| Bike Sharing | Validation | 2012-05-01 | 2012-08-31 | 123 | 2,952 |
| Bike Sharing | Test | 2012-09-01 | 2012-12-31 | 122 | 2,888 |
| Online Retail | Train | 2011-01-04 | 2011-07-31 | 173 | 10,380 |
| Online Retail | Validation | 2011-08-01 | 2011-09-30 | 52 | 3,120 |
| Online Retail | Test | 2011-10-02 | 2011-12-08 | 59 | 3,540 |

## Bike Sharing

Adapted from Hadi Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This derived dataset retains the same license.

Each candidate is one observed hour of a day in the Capital Bikeshare data. We use the hourly observations, keep partial days and add cyclic encodings for month and hour. Features include calendar indicators, hour and observed weather. Rental counts only determine grades.

| Grade | Registered rentals (primary) | Casual rentals (secondary) |
|---:|---:|---:|
| 0 | 0–9 | 0–2 |
| 1 | 10–49 | 3–9 |
| 2 | 50–99 | 10–24 |
| 3 | 100–199 | 25–59 |
| 4 | 200+ | 60+ |

## Online Retail

Adapted from Daqing Chen (2015), [Online Retail](https://doi.org/10.24432/C5BW33), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This derived dataset retains the same license.

We aggregate UK transactions with positive quantities and prices, numeric invoice IDs and five-digit stock codes with optional letter suffixes. This removes cancellations and many non-product entries. We omit the last partial date and use the first 28 calendar days for history. No customer identifiers are included.

Each selling day has 60 products chosen by distinct order counts in the preceding 28 days, breaking ties by stock code. Candidate rows are in stock-code order. Inputs summarize earlier orders, sale frequency, recency, log-transformed historical prices and revenue per order, plus the weekday. Missing calendar days contribute zero orders. Earlier validation or test transactions can inform later features as they become observable. Neither candidate selection nor any feature uses the current day's outcomes.

| Grade | Distinct invoices (primary) | Gross sales in GBP (secondary) |
|---:|---:|---:|
| 0 | 0 | Below 5 |
| 1 | 1 | 5 to below 15 |
| 2 | 2 | 15 to below 35 |
| 3 | 3 | 35 to below 75 |
| 4 | 4+ | 75+ |

## Rebuild

The notebooks read the six committed CSVs offline. To regenerate them from UCI, run these commands at the project root with network access. The script verifies SHA-256 checksums before reading the archives and replaces the six CSVs.

```sh
python -m pip install -e '.[data]'
python examples/datasets/prepare.py
```
