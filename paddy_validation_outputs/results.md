# Paddy outcomes and season drought indices: results

All results are **associations** between season index values and DCS paddy outcomes. They do not show that drought caused a change in production, yield or harvested share.

## Data and sample sizes

* District rows: 1025 (district x season x year), 25 districts, 21 Maha seasons (start years 2004-2024) and 20 Yala seasons (2005-2024).
* Missing outcomes (empty printed cells): log_production 26, avg_yield 26, harvest_ratio 26.
* Flagged cells (Checks sheet, district rows): production/yield 8, ratio 0.
* Flood-flagged district rows: 125 (seasons: Maha 2012, Maha 2014, Maha 2021, Yala 2016, Yala 2017).
* Mahaweli/irrigation-system rows kept apart and not correlated (no index series): 54 (Mahaweli 'H', Uda Walawe).
* Indices: SPI-1, SPI-3, SSI-1, SSI-3 and the published MSDI-3 from the mixed-SPI cache. **Standardised MSDI-3: not run** (it does not exist in the current cache).
* Block permutation: 5000 permutations, seed 20261214.

## Pooled Spearman, season mean, detrended, flagged cells and flood seasons included

rho (block-permutation p, n pairs) for the three periods. With 5000 permutations the smallest possible p is 1/5001 = 0.0002.

| season | index | outcome | all | to Yala 2018 | from Maha 2018/19 |
|---|---|---|---|---|---|
| Maha | MSDI-3 (published) | avg_yield_kg_per_ha | -0.01 (p=0.9302, n=522) | +0.03 (p=0.7782, n=347) | +0.27 (p=0.3247, n=175) |
| Maha | MSDI-3 (published) | harvest_ratio | +0.06 (p=0.5027, n=522) | +0.20 (p=0.0884, n=347) | -0.04 (p=0.7764, n=175) |
| Maha | MSDI-3 (published) | log_production | +0.02 (p=0.8484, n=522) | +0.16 (p=0.2713, n=347) | +0.01 (p=0.9802, n=175) |
| Maha | SPI-1 | avg_yield_kg_per_ha | -0.25 (p=0.0824, n=522) | -0.13 (p=0.2563, n=347) | -0.21 (p=0.4895, n=175) |
| Maha | SPI-1 | harvest_ratio | +0.11 (p=0.2925, n=522) | +0.19 (p=0.1894, n=347) | +0.01 (p=0.9664, n=175) |
| Maha | SPI-1 | log_production | +0.08 (p=0.5713, n=522) | +0.28 (p=0.0952, n=347) | -0.20 (p=0.4271, n=175) |
| Maha | SPI-3 | avg_yield_kg_per_ha | -0.19 (p=0.2068, n=522) | -0.10 (p=0.3875, n=347) | -0.10 (p=0.7634, n=175) |
| Maha | SPI-3 | harvest_ratio | +0.12 (p=0.2128, n=522) | +0.24 (p=0.0916, n=347) | -0.02 (p=0.8690, n=175) |
| Maha | SPI-3 | log_production | +0.13 (p=0.3253, n=522) | +0.33 (p=0.0416, n=347) | -0.13 (p=0.6835, n=175) |
| Maha | SSI-1 | avg_yield_kg_per_ha | -0.21 (p=0.1588, n=522) | -0.10 (p=0.4061, n=347) | -0.21 (p=0.4653, n=175) |
| Maha | SSI-1 | harvest_ratio | +0.15 (p=0.1514, n=522) | +0.26 (p=0.0668, n=347) | -0.00 (p=0.9856, n=175) |
| Maha | SSI-1 | log_production | +0.16 (p=0.2418, n=522) | +0.35 (p=0.0244, n=347) | -0.14 (p=0.6047, n=175) |
| Maha | SSI-3 | avg_yield_kg_per_ha | -0.21 (p=0.1522, n=522) | -0.09 (p=0.4375, n=347) | -0.34 (p=0.1796, n=175) |
| Maha | SSI-3 | harvest_ratio | +0.15 (p=0.1240, n=522) | +0.26 (p=0.0588, n=347) | +0.02 (p=0.8582, n=175) |
| Maha | SSI-3 | log_production | +0.17 (p=0.2060, n=522) | +0.38 (p=0.0132, n=347) | -0.20 (p=0.4001, n=175) |
| Yala | MSDI-3 (published) | avg_yield_kg_per_ha | +0.09 (p=0.4319, n=477) | -0.04 (p=0.7487, n=333) | +0.49 (p=0.0264, n=144) |
| Yala | MSDI-3 (published) | harvest_ratio | +0.01 (p=0.8840, n=477) | +0.01 (p=0.9032, n=333) | +0.14 (p=0.6231, n=144) |
| Yala | MSDI-3 (published) | log_production | -0.05 (p=0.6857, n=477) | -0.18 (p=0.2316, n=333) | +0.36 (p=0.1310, n=144) |
| Yala | SPI-1 | avg_yield_kg_per_ha | +0.13 (p=0.3213, n=477) | +0.33 (p=0.0040, n=333) | -0.14 (p=0.7317, n=144) |
| Yala | SPI-1 | harvest_ratio | +0.28 (p=0.0002, n=477) | +0.28 (p=0.0002, n=333) | +0.53 (p=0.0750, n=144) |
| Yala | SPI-1 | log_production | +0.37 (p=0.0036, n=477) | +0.44 (p=0.0036, n=333) | +0.28 (p=0.3375, n=144) |
| Yala | SPI-3 | avg_yield_kg_per_ha | +0.06 (p=0.6677, n=477) | +0.29 (p=0.0102, n=333) | -0.20 (p=0.5807, n=144) |
| Yala | SPI-3 | harvest_ratio | +0.25 (p=0.0010, n=477) | +0.27 (p=0.0016, n=333) | +0.53 (p=0.0726, n=144) |
| Yala | SPI-3 | log_production | +0.39 (p=0.0020, n=477) | +0.60 (p=0.0002, n=333) | +0.32 (p=0.3015, n=144) |
| Yala | SSI-1 | avg_yield_kg_per_ha | +0.04 (p=0.7530, n=477) | +0.29 (p=0.0152, n=333) | -0.21 (p=0.5747, n=144) |
| Yala | SSI-1 | harvest_ratio | +0.27 (p=0.0004, n=477) | +0.27 (p=0.0042, n=333) | +0.51 (p=0.0978, n=144) |
| Yala | SSI-1 | log_production | +0.45 (p=0.0004, n=477) | +0.63 (p=0.0002, n=333) | +0.33 (p=0.2871, n=144) |
| Yala | SSI-3 | avg_yield_kg_per_ha | -0.02 (p=0.9004, n=477) | +0.24 (p=0.0506, n=333) | -0.25 (p=0.4867, n=144) |
| Yala | SSI-3 | harvest_ratio | +0.25 (p=0.0018, n=477) | +0.25 (p=0.0116, n=333) | +0.45 (p=0.1582, n=144) |
| Yala | SSI-3 | log_production | +0.45 (p=0.0006, n=477) | +0.62 (p=0.0002, n=333) | +0.29 (p=0.3437, n=144) |

Other features (season minimum, stage means), the not-detrended and 2006-onwards versions, and the runs without flagged cells or flood seasons are in pooled_spearman_all_runs.csv; per-district results with n in district_spearman_all_runs.csv.

## Contingency (season mean threshold vs lowest third of detrended outcome)

See contingency_season_mean.csv; every row gives hits, misses, false alarms, correct rejections and n. The published MSDI-3 is not standardised (mean about -1.1), so the -0.5 and -1 thresholds flag most seasons as dry for it; its Table 4 cut-off is listed as an extra row.

## Caveats

* Not-detrended pooled rho also contains differences between districts (index level and outcome level both differ by district); the block permutation keeps those, so a large not-detrended rho can have a large p. Detrended residuals have mean zero in every district, so the detrended rho is within-district.
* Season means of SPI and SSI rarely reach -1 (a 5- or 7-month mean of monthly values is closer to 0), so the -1 contingency tables have very few dry seasons.
* Stage months (paddy_stages.py) are an assumption to be checked against a crop calendar.
* Flood flags (flood_flags.csv) are national and mapped to seasons by assumption.
* Before Maha 2018/19 the Mahaweli 'H' and Uda Walawe areas are reported apart from the districts (except Maha 2010/11); the period split shows whether results depend on this.
* Many tests were run (5 indices x 5 features x 3 outcomes x 2 seasons x 3 versions x 3 periods x 4 exclusion settings = 5400 pooled tests); single small p-values should be read with that in mind.
