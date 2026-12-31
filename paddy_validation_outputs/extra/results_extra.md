# Paddy validation: extra analyses

All results are **associations**. They do not show that drought caused a change in the outcomes.
Indices: SPI-1, SPI-3, SSI-1 and SSI-3 from the mixed-SPI cache, and the **published** MSDI-3 (rainfall + TS, not standardised). Flagged cells and flood seasons are included unless stated otherwise.

## 1. Stage means: detrended Spearman rho with block-permutation p

Tests run: 162 (3 indices x 3 stages x 3 outcomes x 2 seasons x 3 periods); 5000 permutations, seed 20261214. Smallest possible p = 0.0002.
Check: 162 of 162 rows are identical to the same rows of the main run (pooled_spearman_all_runs.csv).
Tests with p < 0.05: 33 of 162.

| season | index | stage | outcome | all | to Yala 2018 | from Maha 2018/19 |
|---|---|---|---|---|---|---|
| Maha | MSDI-3 (published) | reproductive | avg_yield_kg_per_ha | +0.09 (p=0.5191, n=522) | +0.12 (p=0.2086, n=347) | +0.37 (p=0.2026, n=175) |
| Maha | MSDI-3 (published) | reproductive | harvest_ratio | +0.10 (p=0.2705, n=522) | +0.15 (p=0.2250, n=347) | -0.01 (p=0.9236, n=175) |
| Maha | MSDI-3 (published) | reproductive | log_production | +0.06 (p=0.6583, n=522) | +0.11 (p=0.4707, n=347) | +0.10 (p=0.7279, n=175) |
| Maha | MSDI-3 (published) | ripening | avg_yield_kg_per_ha | -0.14 (p=0.3047, n=522) | -0.10 (p=0.3319, n=347) | -0.06 (p=0.8554, n=175) |
| Maha | MSDI-3 (published) | ripening | harvest_ratio | -0.15 (p=0.0634, n=522) | -0.14 (p=0.2318, n=347) | -0.06 (p=0.6151, n=175) |
| Maha | MSDI-3 (published) | ripening | log_production | -0.19 (p=0.1016, n=522) | -0.12 (p=0.4101, n=347) | -0.18 (p=0.4015, n=175) |
| Maha | MSDI-3 (published) | vegetative | avg_yield_kg_per_ha | +0.09 (p=0.5169, n=522) | +0.11 (p=0.2521, n=347) | +0.24 (p=0.4321, n=175) |
| Maha | MSDI-3 (published) | vegetative | harvest_ratio | +0.08 (p=0.3525, n=522) | +0.31 (p=0.0024, n=347) | -0.14 (p=0.2919, n=175) |
| Maha | MSDI-3 (published) | vegetative | log_production | +0.11 (p=0.3965, n=522) | +0.28 (p=0.0520, n=347) | -0.09 (p=0.7516, n=175) |
| Maha | SPI-3 | reproductive | avg_yield_kg_per_ha | -0.13 (p=0.3727, n=522) | -0.05 (p=0.6681, n=347) | -0.04 (p=0.9084, n=175) |
| Maha | SPI-3 | reproductive | harvest_ratio | +0.17 (p=0.0912, n=522) | +0.29 (p=0.0322, n=347) | -0.05 (p=0.7429, n=175) |
| Maha | SPI-3 | reproductive | log_production | +0.18 (p=0.1678, n=522) | +0.36 (p=0.0184, n=347) | -0.07 (p=0.8468, n=175) |
| Maha | SPI-3 | ripening | avg_yield_kg_per_ha | -0.31 (p=0.0310, n=522) | -0.15 (p=0.1362, n=347) | -0.21 (p=0.4639, n=175) |
| Maha | SPI-3 | ripening | harvest_ratio | +0.02 (p=0.8362, n=522) | -0.03 (p=0.8312, n=347) | +0.15 (p=0.2665, n=175) |
| Maha | SPI-3 | ripening | log_production | -0.00 (p=0.9742, n=522) | +0.10 (p=0.5455, n=347) | +0.04 (p=0.8898, n=175) |
| Maha | SPI-3 | vegetative | avg_yield_kg_per_ha | -0.11 (p=0.4629, n=522) | -0.04 (p=0.7405, n=347) | -0.13 (p=0.6723, n=175) |
| Maha | SPI-3 | vegetative | harvest_ratio | +0.15 (p=0.1402, n=522) | +0.30 (p=0.0336, n=347) | -0.14 (p=0.2819, n=175) |
| Maha | SPI-3 | vegetative | log_production | +0.11 (p=0.4041, n=522) | +0.34 (p=0.0398, n=347) | -0.19 (p=0.4803, n=175) |
| Maha | SSI-3 | reproductive | avg_yield_kg_per_ha | -0.14 (p=0.3311, n=522) | -0.03 (p=0.7776, n=347) | -0.21 (p=0.5169, n=175) |
| Maha | SSI-3 | reproductive | harvest_ratio | +0.19 (p=0.0658, n=522) | +0.33 (p=0.0184, n=347) | -0.06 (p=0.6799, n=175) |
| Maha | SSI-3 | reproductive | log_production | +0.18 (p=0.1772, n=522) | +0.41 (p=0.0062, n=347) | -0.16 (p=0.6171, n=175) |
| Maha | SSI-3 | ripening | avg_yield_kg_per_ha | -0.21 (p=0.1416, n=522) | -0.06 (p=0.6095, n=347) | -0.13 (p=0.6601, n=175) |
| Maha | SSI-3 | ripening | harvest_ratio | +0.20 (p=0.0626, n=522) | +0.28 (p=0.0396, n=347) | +0.21 (p=0.1000, n=175) |
| Maha | SSI-3 | ripening | log_production | +0.19 (p=0.1594, n=522) | +0.39 (p=0.0102, n=347) | +0.05 (p=0.7974, n=175) |
| Maha | SSI-3 | vegetative | avg_yield_kg_per_ha | -0.18 (p=0.2102, n=522) | -0.13 (p=0.2318, n=347) | -0.34 (p=0.2096, n=175) |
| Maha | SSI-3 | vegetative | harvest_ratio | +0.10 (p=0.3217, n=522) | +0.19 (p=0.1678, n=347) | -0.04 (p=0.7702, n=175) |
| Maha | SSI-3 | vegetative | log_production | +0.12 (p=0.3355, n=522) | +0.30 (p=0.0548, n=347) | -0.20 (p=0.4291, n=175) |
| Yala | MSDI-3 (published) | reproductive | avg_yield_kg_per_ha | +0.16 (p=0.2549, n=477) | +0.01 (p=0.9582, n=333) | +0.60 (p=0.0162, n=144) |
| Yala | MSDI-3 (published) | reproductive | harvest_ratio | +0.10 (p=0.2486, n=477) | +0.06 (p=0.5697, n=333) | +0.23 (p=0.4667, n=144) |
| Yala | MSDI-3 (published) | reproductive | log_production | +0.01 (p=0.9662, n=477) | -0.18 (p=0.2557, n=333) | +0.47 (p=0.0734, n=144) |
| Yala | MSDI-3 (published) | ripening | avg_yield_kg_per_ha | +0.09 (p=0.4817, n=477) | -0.07 (p=0.5643, n=333) | +0.28 (p=0.2450, n=144) |
| Yala | MSDI-3 (published) | ripening | harvest_ratio | -0.12 (p=0.1558, n=477) | -0.11 (p=0.2350, n=333) | -0.34 (p=0.2160, n=144) |
| Yala | MSDI-3 (published) | ripening | log_production | -0.10 (p=0.4359, n=477) | -0.30 (p=0.0494, n=333) | -0.22 (p=0.3963, n=144) |
| Yala | MSDI-3 (published) | vegetative | avg_yield_kg_per_ha | -0.03 (p=0.8208, n=477) | +0.01 (p=0.9422, n=333) | -0.28 (p=0.1404, n=144) |
| Yala | MSDI-3 (published) | vegetative | harvest_ratio | +0.02 (p=0.8280, n=477) | +0.03 (p=0.7431, n=333) | +0.13 (p=0.5665, n=144) |
| Yala | MSDI-3 (published) | vegetative | log_production | -0.07 (p=0.5859, n=477) | +0.02 (p=0.8848, n=333) | +0.07 (p=0.7884, n=144) |
| Yala | SPI-3 | reproductive | avg_yield_kg_per_ha | +0.16 (p=0.2276, n=477) | +0.26 (p=0.0270, n=333) | +0.08 (p=0.8484, n=144) |
| Yala | SPI-3 | reproductive | harvest_ratio | +0.26 (p=0.0004, n=477) | +0.24 (p=0.0120, n=333) | +0.58 (p=0.0542, n=144) |
| Yala | SPI-3 | reproductive | log_production | +0.28 (p=0.0360, n=477) | +0.33 (p=0.0450, n=333) | +0.49 (p=0.0884, n=144) |
| Yala | SPI-3 | ripening | avg_yield_kg_per_ha | +0.09 (p=0.5019, n=477) | +0.15 (p=0.2166, n=333) | -0.12 (p=0.7622, n=144) |
| Yala | SPI-3 | ripening | harvest_ratio | +0.16 (p=0.0598, n=477) | +0.20 (p=0.0170, n=333) | +0.34 (p=0.2146, n=144) |
| Yala | SPI-3 | ripening | log_production | +0.20 (p=0.1366, n=477) | +0.18 (p=0.2561, n=333) | +0.08 (p=0.7578, n=144) |
| Yala | SPI-3 | vegetative | avg_yield_kg_per_ha | -0.10 (p=0.4837, n=477) | +0.20 (p=0.1008, n=333) | -0.45 (p=0.1714, n=144) |
| Yala | SPI-3 | vegetative | harvest_ratio | +0.13 (p=0.1294, n=477) | +0.15 (p=0.1336, n=333) | +0.37 (p=0.2402, n=144) |
| Yala | SPI-3 | vegetative | log_production | +0.32 (p=0.0152, n=477) | +0.58 (p=0.0002, n=333) | +0.13 (p=0.6699, n=144) |
| Yala | SSI-3 | reproductive | avg_yield_kg_per_ha | +0.01 (p=0.9600, n=477) | +0.26 (p=0.0332, n=333) | -0.24 (p=0.5065, n=144) |
| Yala | SSI-3 | reproductive | harvest_ratio | +0.23 (p=0.0068, n=477) | +0.24 (p=0.0178, n=333) | +0.46 (p=0.1490, n=144) |
| Yala | SSI-3 | reproductive | log_production | +0.44 (p=0.0010, n=477) | +0.64 (p=0.0002, n=333) | +0.31 (p=0.3245, n=144) |
| Yala | SSI-3 | ripening | avg_yield_kg_per_ha | +0.10 (p=0.4377, n=477) | +0.30 (p=0.0112, n=333) | -0.10 (p=0.8134, n=144) |
| Yala | SSI-3 | ripening | harvest_ratio | +0.27 (p=0.0006, n=477) | +0.29 (p=0.0022, n=333) | +0.53 (p=0.0770, n=144) |
| Yala | SSI-3 | ripening | log_production | +0.43 (p=0.0004, n=477) | +0.62 (p=0.0002, n=333) | +0.34 (p=0.2378, n=144) |
| Yala | SSI-3 | vegetative | avg_yield_kg_per_ha | -0.16 (p=0.2731, n=477) | +0.12 (p=0.3631, n=333) | -0.33 (p=0.3647, n=144) |
| Yala | SSI-3 | vegetative | harvest_ratio | +0.20 (p=0.0158, n=477) | +0.17 (p=0.1096, n=333) | +0.34 (p=0.2274, n=144) |
| Yala | SSI-3 | vegetative | log_production | +0.39 (p=0.0032, n=477) | +0.51 (p=0.0006, n=333) | +0.20 (p=0.4797, n=144) |

* Maha: 10 of 81 tests reach p < 0.05.

* Yala: 23 of 81 tests reach p < 0.05.

## 2. AUC for seasons in the lowest third of the detrended outcome

Analyses run: 90 (5 indices x 3 features x 3 outcomes x 2 seasons), all seasons. AUC above 0.5 means lower (drier) index values go with poor seasons. 95% interval from 2000 block-bootstrap resamples of years.
Intervals that exclude 0.5: 24 of 90 (24 above, 0 below).

| season | index | feature | outcome | AUC (95% interval) | n seasons | n lowest third |
|---|---|---|---|---|---|---|
| Maha | MSDI-3 (published) | mean | avg_yield_kg_per_ha | 0.53 (0.42 to 0.64) | 522 | 175 |
| Maha | MSDI-3 (published) | min | avg_yield_kg_per_ha | 0.45 (0.33 to 0.57) | 522 | 175 |
| Maha | MSDI-3 (published) | stage_reproductive | avg_yield_kg_per_ha | 0.58 (0.44 to 0.69) | 522 | 175 |
| Maha | SPI-1 | mean | avg_yield_kg_per_ha | 0.39 (0.28 to 0.51) | 522 | 175 |
| Maha | SPI-1 | min | avg_yield_kg_per_ha | 0.37 (0.26 to 0.50) | 522 | 175 |
| Maha | SPI-1 | stage_reproductive | avg_yield_kg_per_ha | 0.41 (0.29 to 0.56) | 522 | 175 |
| Maha | SPI-3 | mean | avg_yield_kg_per_ha | 0.41 (0.30 to 0.53) | 522 | 175 |
| Maha | SPI-3 | min | avg_yield_kg_per_ha | 0.37 (0.25 to 0.51) | 522 | 175 |
| Maha | SPI-3 | stage_reproductive | avg_yield_kg_per_ha | 0.43 (0.32 to 0.55) | 522 | 175 |
| Maha | SSI-1 | mean | avg_yield_kg_per_ha | 0.41 (0.29 to 0.53) | 522 | 175 |
| Maha | SSI-1 | min | avg_yield_kg_per_ha | 0.38 (0.27 to 0.52) | 522 | 175 |
| Maha | SSI-1 | stage_reproductive | avg_yield_kg_per_ha | 0.46 (0.34 to 0.58) | 522 | 175 |
| Maha | SSI-3 | mean | avg_yield_kg_per_ha | 0.41 (0.29 to 0.54) | 522 | 175 |
| Maha | SSI-3 | min | avg_yield_kg_per_ha | 0.40 (0.28 to 0.55) | 522 | 175 |
| Maha | SSI-3 | stage_reproductive | avg_yield_kg_per_ha | 0.44 (0.32 to 0.56) | 522 | 175 |
| Maha | MSDI-3 (published) | mean | harvest_ratio | 0.58 (0.49 to 0.66) | 522 | 175 |
| Maha | MSDI-3 (published) | min | harvest_ratio | 0.49 (0.41 to 0.56) | 522 | 175 |
| Maha | MSDI-3 (published) | stage_reproductive | harvest_ratio | 0.58 (0.49 to 0.67) | 522 | 175 |
| Maha | SPI-1 | mean | harvest_ratio | 0.58 (0.43 to 0.69) | 522 | 175 |
| Maha | SPI-1 | min | harvest_ratio | 0.58 (0.47 to 0.68) | 522 | 175 |
| Maha | SPI-1 | stage_reproductive | harvest_ratio | 0.57 (0.44 to 0.67) | 522 | 175 |
| Maha | SPI-3 | mean | harvest_ratio | 0.58 (0.42 to 0.71) | 522 | 175 |
| Maha | SPI-3 | min | harvest_ratio | 0.54 (0.41 to 0.66) | 522 | 175 |
| Maha | SPI-3 | stage_reproductive | harvest_ratio | 0.60 (0.44 to 0.73) | 522 | 175 |
| Maha | SSI-1 | mean | harvest_ratio | 0.59 (0.43 to 0.71) | 522 | 175 |
| Maha | SSI-1 | min | harvest_ratio | 0.59 (0.46 to 0.70) | 522 | 175 |
| Maha | SSI-1 | stage_reproductive | harvest_ratio | 0.60 (0.45 to 0.73) | 522 | 175 |
| Maha | SSI-3 | mean | harvest_ratio | 0.59 (0.44 to 0.71) | 522 | 175 |
| Maha | SSI-3 | min | harvest_ratio | 0.59 (0.46 to 0.70) | 522 | 175 |
| Maha | SSI-3 | stage_reproductive | harvest_ratio | 0.60 (0.45 to 0.72) | 522 | 175 |
| Maha | MSDI-3 (published) | mean | log_production | 0.47 (0.35 to 0.60) | 522 | 175 |
| Maha | MSDI-3 (published) | min | log_production | 0.40 (0.28 to 0.51) | 522 | 175 |
| Maha | MSDI-3 (published) | stage_reproductive | log_production | 0.49 (0.38 to 0.61) | 522 | 175 |
| Maha | SPI-1 | mean | log_production | 0.53 (0.38 to 0.67) | 522 | 175 |
| Maha | SPI-1 | min | log_production | 0.47 (0.31 to 0.64) | 522 | 175 |
| Maha | SPI-1 | stage_reproductive | log_production | 0.55 (0.42 to 0.68) | 522 | 175 |
| Maha | SPI-3 | mean | log_production | 0.55 (0.40 to 0.70) | 522 | 175 |
| Maha | SPI-3 | min | log_production | 0.50 (0.34 to 0.66) | 522 | 175 |
| Maha | SPI-3 | stage_reproductive | log_production | 0.58 (0.45 to 0.70) | 522 | 175 |
| Maha | SSI-1 | mean | log_production | 0.56 (0.42 to 0.70) | 522 | 175 |
| Maha | SSI-1 | min | log_production | 0.51 (0.35 to 0.66) | 522 | 175 |
| Maha | SSI-1 | stage_reproductive | log_production | 0.60 (0.47 to 0.72) | 522 | 175 |
| Maha | SSI-3 | mean | log_production | 0.56 (0.42 to 0.71) | 522 | 175 |
| Maha | SSI-3 | min | log_production | 0.54 (0.38 to 0.69) | 522 | 175 |
| Maha | SSI-3 | stage_reproductive | log_production | 0.57 (0.42 to 0.71) | 522 | 175 |
| Yala | MSDI-3 (published) | mean | avg_yield_kg_per_ha | 0.53 (0.42 to 0.64) | 477 | 168 |
| Yala | MSDI-3 (published) | min | avg_yield_kg_per_ha | 0.47 (0.39 to 0.54) | 477 | 168 |
| Yala | MSDI-3 (published) | stage_reproductive | avg_yield_kg_per_ha | 0.57 (0.44 to 0.70) | 477 | 168 |
| Yala | SPI-1 | mean | avg_yield_kg_per_ha | 0.60 (0.43 to 0.75) | 477 | 168 |
| Yala | SPI-1 | min | avg_yield_kg_per_ha | 0.57 (0.45 to 0.67) | 477 | 168 |
| Yala | SPI-1 | stage_reproductive | avg_yield_kg_per_ha | 0.57 (0.45 to 0.68) | 477 | 168 |
| Yala | SPI-3 | mean | avg_yield_kg_per_ha | 0.57 (0.41 to 0.71) | 477 | 168 |
| Yala | SPI-3 | min | avg_yield_kg_per_ha | 0.51 (0.36 to 0.65) | 477 | 168 |
| Yala | SPI-3 | stage_reproductive | avg_yield_kg_per_ha | 0.60 (0.48 to 0.71) | 477 | 168 |
| Yala | SSI-1 | mean | avg_yield_kg_per_ha | 0.56 (0.42 to 0.69) | 477 | 168 |
| Yala | SSI-1 | min | avg_yield_kg_per_ha | 0.55 (0.40 to 0.69) | 477 | 168 |
| Yala | SSI-1 | stage_reproductive | avg_yield_kg_per_ha | 0.59 (0.46 to 0.70) | 477 | 168 |
| Yala | SSI-3 | mean | avg_yield_kg_per_ha | 0.53 (0.40 to 0.66) | 477 | 168 |
| Yala | SSI-3 | min | avg_yield_kg_per_ha | 0.52 (0.38 to 0.65) | 477 | 168 |
| Yala | SSI-3 | stage_reproductive | avg_yield_kg_per_ha | 0.54 (0.41 to 0.66) | 477 | 168 |
| Yala | MSDI-3 (published) | mean | harvest_ratio | 0.52 (0.42 to 0.62) | 477 | 168 |
| Yala | MSDI-3 (published) | min | harvest_ratio | 0.43 (0.34 to 0.54) | 477 | 168 |
| Yala | MSDI-3 (published) | stage_reproductive | harvest_ratio | 0.57 (0.45 to 0.67) | 477 | 168 |
| Yala | SPI-1 | mean | harvest_ratio | 0.70 (0.61 to 0.76) * | 477 | 168 |
| Yala | SPI-1 | min | harvest_ratio | 0.66 (0.55 to 0.74) * | 477 | 168 |
| Yala | SPI-1 | stage_reproductive | harvest_ratio | 0.66 (0.56 to 0.73) * | 477 | 168 |
| Yala | SPI-3 | mean | harvest_ratio | 0.68 (0.59 to 0.76) * | 477 | 168 |
| Yala | SPI-3 | min | harvest_ratio | 0.67 (0.56 to 0.75) * | 477 | 168 |
| Yala | SPI-3 | stage_reproductive | harvest_ratio | 0.68 (0.57 to 0.77) * | 477 | 168 |
| Yala | SSI-1 | mean | harvest_ratio | 0.68 (0.57 to 0.76) * | 477 | 168 |
| Yala | SSI-1 | min | harvest_ratio | 0.69 (0.59 to 0.76) * | 477 | 168 |
| Yala | SSI-1 | stage_reproductive | harvest_ratio | 0.68 (0.57 to 0.76) * | 477 | 168 |
| Yala | SSI-3 | mean | harvest_ratio | 0.66 (0.55 to 0.75) * | 477 | 168 |
| Yala | SSI-3 | min | harvest_ratio | 0.68 (0.58 to 0.75) * | 477 | 168 |
| Yala | SSI-3 | stage_reproductive | harvest_ratio | 0.65 (0.54 to 0.74) * | 477 | 168 |
| Yala | MSDI-3 (published) | mean | log_production | 0.50 (0.37 to 0.62) | 477 | 168 |
| Yala | MSDI-3 (published) | min | log_production | 0.43 (0.32 to 0.54) | 477 | 168 |
| Yala | MSDI-3 (published) | stage_reproductive | log_production | 0.55 (0.39 to 0.67) | 477 | 168 |
| Yala | SPI-1 | mean | log_production | 0.70 (0.57 to 0.79) * | 477 | 168 |
| Yala | SPI-1 | min | log_production | 0.67 (0.54 to 0.76) * | 477 | 168 |
| Yala | SPI-1 | stage_reproductive | log_production | 0.69 (0.54 to 0.79) * | 477 | 168 |
| Yala | SPI-3 | mean | log_production | 0.69 (0.58 to 0.79) * | 477 | 168 |
| Yala | SPI-3 | min | log_production | 0.65 (0.53 to 0.75) * | 477 | 168 |
| Yala | SPI-3 | stage_reproductive | log_production | 0.66 (0.52 to 0.77) * | 477 | 168 |
| Yala | SSI-1 | mean | log_production | 0.73 (0.61 to 0.82) * | 477 | 168 |
| Yala | SSI-1 | min | log_production | 0.70 (0.59 to 0.79) * | 477 | 168 |
| Yala | SSI-1 | stage_reproductive | log_production | 0.72 (0.61 to 0.81) * | 477 | 168 |
| Yala | SSI-3 | mean | log_production | 0.72 (0.61 to 0.82) * | 477 | 168 |
| Yala | SSI-3 | min | log_production | 0.71 (0.59 to 0.80) * | 477 | 168 |
| Yala | SSI-3 | stage_reproductive | log_production | 0.71 (0.60 to 0.81) * | 477 | 168 |

\* interval excludes 0.5.
* Maha: **no AUC interval excludes 0.5**.
* Yala: 24 of 45 intervals exclude 0.5.

## 3. Documented drought seasons (Sheet1) and flood seasons against other seasons

Sheet1 rows with at least one TRUE district cell (Rathnapura = Ratnapura; North Central Province = Anuradhapura and Polonnaruwa):

| Sheet1 row | label | TRUE columns | season rule basis |
|---|---|---|---|
| 17 | 1995–1996 | Ampara, North Central Province | years only; before the DCS tables |
| 19 | 2000-2001 | Ampara, Rathnapura, Kurunegala, North Central Province | years only; before the DCS tables |
| 22 | 2004 | Ampara, Rathnapura, Kurunegala, North Central Province | year only (the source cell also lists 2004-2005, 2006-2007, 2009-2010; not used) |
| 24 | 2012 | Rathnapura, North Central Province | year only |
| 25 | 2013 | Ampara, North Central Province | year only |
| 26 | 2013–2014 (Sep 2013 -March 2014) | Ampara, North Central Province | months given: Sep 2013 to Mar 2014 = Maha 2013/14 |
| 30 | 2016 | Ampara, Kurunegala, North Central Province | remark '2016 Oct': October 2016 = Maha 2016/17 |
| 31 | 2017 | Ampara, Rathnapura, Kurunegala | remark '2017 March': March 2017 = Maha 2016/17 |
| 32 | 2019 | Ampara, Rathnapura, Kurunegala, North Central Province | year only |
| 34 | 2023 | Ampara, North Central Province | remark '2023 Aug Sep': August = Yala 2023; September opens the Maha 2023/24 window |

The year-to-season mapping is an **assumption** (broad = every season overlapping an undated year; narrow = Yala of that year only). Rows with months are mapped by their months. Rows before 2004 fall outside the DCS tables (Maha 2004/05 to Maha 2024/25), so they add no seasons.
Tests run: 30 (24 drought comparisons = 3 outcomes x 2 seasons x 2 rules x 2 flood settings, and 6 flood comparisons = 3 outcomes x 2 seasons). 5000 block permutations each.

| comparison | rule | flood seasons | season | outcome | n flagged / n other | median flagged | median other | difference | p |
|---|---|---|---|---|---|---|---|---|---|
| documented drought | broad | included | Maha | log_production | 33 / 72 | +0.071 | +0.046 | +0.025 | 0.7017 |
| documented drought | broad | excluded | Maha | log_production | 29 / 61 | +0.029 | +0.049 | -0.019 | 0.8132 |
| documented drought | narrow | included | Maha | log_production | 8 / 97 | -0.353 | +0.062 | -0.415 | 0.0092 |
| documented drought | narrow | excluded | Maha | log_production | 8 / 82 | -0.353 | +0.062 | -0.415 | 0.0138 |
| flood season (national) | flood_flags.csv | n/a | Maha | log_production | 75 / 447 | +0.062 | +0.031 | +0.031 | 0.7590 |
| documented drought | broad | included | Yala | log_production | 14 / 86 | +0.003 | +0.076 | -0.074 | 0.3975 |
| documented drought | broad | excluded | Yala | log_production | 14 / 76 | +0.003 | +0.089 | -0.086 | 0.3111 |
| documented drought | narrow | included | Yala | log_production | 14 / 86 | +0.003 | +0.076 | -0.074 | 0.3975 |
| documented drought | narrow | excluded | Yala | log_production | 14 / 76 | +0.003 | +0.089 | -0.086 | 0.3111 |
| flood season (national) | flood_flags.csv | n/a | Yala | log_production | 48 / 429 | -0.339 | +0.091 | -0.429 | 0.0124 |
| documented drought | broad | included | Maha | avg_yield_kg_per_ha | 33 / 72 | +157.990 | -1.731 | +159.721 | 0.2296 |
| documented drought | broad | excluded | Maha | avg_yield_kg_per_ha | 29 / 61 | +261.769 | +6.978 | +254.790 | 0.0690 |
| documented drought | narrow | included | Maha | avg_yield_kg_per_ha | 8 / 97 | +167.541 | +13.397 | +154.144 | 0.5411 |
| documented drought | narrow | excluded | Maha | avg_yield_kg_per_ha | 8 / 82 | +167.541 | +35.573 | +131.968 | 0.6593 |
| flood season (national) | flood_flags.csv | n/a | Maha | avg_yield_kg_per_ha | 75 / 447 | -104.188 | +6.978 | -111.166 | 0.6387 |
| documented drought | broad | included | Yala | avg_yield_kg_per_ha | 14 / 86 | -189.440 | +31.018 | -220.459 | 0.1484 |
| documented drought | broad | excluded | Yala | avg_yield_kg_per_ha | 14 / 76 | -189.440 | +55.927 | -245.368 | 0.1484 |
| documented drought | narrow | included | Yala | avg_yield_kg_per_ha | 14 / 86 | -189.440 | +31.018 | -220.459 | 0.1484 |
| documented drought | narrow | excluded | Yala | avg_yield_kg_per_ha | 14 / 76 | -189.440 | +55.927 | -245.368 | 0.1484 |
| flood season (national) | flood_flags.csv | n/a | Yala | avg_yield_kg_per_ha | 48 / 429 | -85.228 | +17.710 | -102.938 | 0.5375 |
| documented drought | broad | included | Maha | harvest_ratio | 33 / 72 | +0.004 | +0.012 | -0.008 | 0.3431 |
| documented drought | broad | excluded | Maha | harvest_ratio | 29 / 61 | +0.004 | +0.013 | -0.009 | 0.4149 |
| documented drought | narrow | included | Maha | harvest_ratio | 8 / 97 | -0.069 | +0.013 | -0.082 | 0.0076 |
| documented drought | narrow | excluded | Maha | harvest_ratio | 8 / 82 | -0.069 | +0.014 | -0.082 | 0.0231 |
| flood season (national) | flood_flags.csv | n/a | Maha | harvest_ratio | 75 / 447 | +0.007 | +0.010 | -0.003 | 0.7608 |
| documented drought | broad | included | Yala | harvest_ratio | 14 / 86 | -0.002 | +0.008 | -0.009 | 0.0688 |
| documented drought | broad | excluded | Yala | harvest_ratio | 14 / 76 | -0.002 | +0.008 | -0.010 | 0.0570 |
| documented drought | narrow | included | Yala | harvest_ratio | 14 / 86 | -0.002 | +0.008 | -0.009 | 0.0688 |
| documented drought | narrow | excluded | Yala | harvest_ratio | 14 / 76 | -0.002 | +0.008 | -0.010 | 0.0570 |
| flood season (national) | flood_flags.csv | n/a | Yala | harvest_ratio | 48 / 429 | +0.004 | +0.008 | -0.004 | 0.4521 |

Comparisons with p < 0.05: 5 of 30.

District-seasons used (each listed once per rule; the outcome residuals for every comparison are in event_comparison_district_seasons_used.csv):

* broad (47): Ampara Maha 2004; Anuradhapura Maha 2004; Kurunegala Maha 2004; Polonnaruwa Maha 2004; Ratnapura Maha 2004; Anuradhapura Maha 2011; Polonnaruwa Maha 2011; Ratnapura Maha 2011; Ampara Maha 2012 (flood season); Anuradhapura Maha 2012 (flood season); Polonnaruwa Maha 2012 (flood season); Ratnapura Maha 2012 (flood season); Ampara Maha 2013; Anuradhapura Maha 2013; Polonnaruwa Maha 2013; Ampara Maha 2016; Anuradhapura Maha 2016; Kurunegala Maha 2016; Polonnaruwa Maha 2016; Ratnapura Maha 2016; Ampara Maha 2018; Anuradhapura Maha 2018; Kurunegala Maha 2018; Polonnaruwa Maha 2018; Ratnapura Maha 2018; Ampara Maha 2019; Anuradhapura Maha 2019; Kurunegala Maha 2019; Polonnaruwa Maha 2019; Ratnapura Maha 2019; Ampara Maha 2023; Anuradhapura Maha 2023; Polonnaruwa Maha 2023; Anuradhapura Yala 2012; Polonnaruwa Yala 2012; Ratnapura Yala 2012; Ampara Yala 2013; Anuradhapura Yala 2013; Polonnaruwa Yala 2013; Ampara Yala 2019; Anuradhapura Yala 2019; Kurunegala Yala 2019; Polonnaruwa Yala 2019; Ratnapura Yala 2019; Ampara Yala 2023; Anuradhapura Yala 2023; Polonnaruwa Yala 2023
* narrow (22): Ampara Maha 2013; Anuradhapura Maha 2013; Polonnaruwa Maha 2013; Ampara Maha 2016; Anuradhapura Maha 2016; Kurunegala Maha 2016; Polonnaruwa Maha 2016; Ratnapura Maha 2016; Anuradhapura Yala 2012; Polonnaruwa Yala 2012; Ratnapura Yala 2012; Ampara Yala 2013; Anuradhapura Yala 2013; Polonnaruwa Yala 2013; Ampara Yala 2019; Anuradhapura Yala 2019; Kurunegala Yala 2019; Polonnaruwa Yala 2019; Ratnapura Yala 2019; Ampara Yala 2023; Anuradhapura Yala 2023; Polonnaruwa Yala 2023

## Number of tests

162 correlation tests + 90 AUC intervals + 30 event comparisons = 282 in this file, on top of the 5400 pooled tests of the main run. At p < 0.05, about 1 in 20 tests would fall below the line by chance alone, so single results near 0.05 should not be read as findings.

## Caveats

* Stage months (paddy_stages.py) are an assumption to be checked against a crop calendar.
* Sheet1 gives years, not seasons; both season rules are assumptions. Sheet1 marks districts that a source names, so a FALSE cell does not mean that a district had no drought.
* Before Maha 2018/19 the Mahaweli 'H' and Uda Walawe areas are reported apart from the districts, which affects Anuradhapura, Polonnaruwa and Ampara in particular.
* Flood flags are national and mapped to seasons by the user's stated assumption.
