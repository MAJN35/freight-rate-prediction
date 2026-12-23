# Data audit

Reproduce with `.venv/bin/python src/audit.py` (about 5 s). All numbers are in `reports/audit.json`.
"Expected rate" is a simple out-of-fold additive model of log rate per mile (rpm): distance, weight, equipment, cities, calendar day.

| Issue | Evidence | Treatment |
|---|---|---|
| `quote_signal` leaks the target | Equals rpm + noise (sd 0.022) in Jan, Feb, Mar, Jun, Sep; equals 4.15 − rpm + noise (sd 0.030) in Apr, May, Jul, Oct; noise in Aug (ρ = −0.02). The regime holds on every day of each month. In Nov and Dec its correlation with expected rpm is −0.01. | Drop it. Random-split scores that use it are not credible. |
| Corrupted labels | 677 of 48,000 (1.41%): 340 at 2.24× to 5.28× and 337 at 0.17× to 0.44× expected. No load lies between 8.2% and 81% log error, so any cut-off from 0.1 to 0.7 selects the same 677. In the direct-leak months `quote_signal` tracks the clean rate, not these labels. | Remove from training. Report scores with and without them. |
| Negative weight | 292 train, 145 validation. Log RMSE on these rows: 0.0181 with abs(weight), 0.0302 with the median, 0.0386 with shuffled weights; ordinary rows score 0.0184. | Use abs(weight). |
| Missing weight | 300 train, 165 validation. Median fill costs accuracy: log RMSE 0.031 against 0.018. | Fill with the median. |
| Missing `market_index` | 374 train, 249 validation. Within a day it varies little (sd 0.025, against 0.168 overall). | Fill with the same-day median. |
| Bad inputs are two to three times as common in validation | Missing weight 1.4% vs 0.6%; negative weight 1.2% vs 0.6%; missing `market_index` 2.1% vs 0.8%. | Same cleaning applied to both files. |
| New cities | 8 cities (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) are on 1,447 validation loads (12.1%): 725 pickups, 722 deliveries, never both. | Location enters as coordinates, not city names. Checked with a city hold-out in `src/train.py`. |
| Quarter-end rise | Mix-adjusted rates climb about 4% over the last 28 days of each quarter (Mar 3.9%, Jun 4.5%, Sep 3.5%), then drop back. `market_index` plus trend explains 85% of daily variation; adding the ramp explains 98%. | Quarter-end ramp feature. December should show it too, but that is an extrapolation from three quarters. The three sizes here are fitted without the market-jump term. |
| `market_index` drift | Median 1.056 in train, 0.923 in validation. It jumped up on 16 Apr, down on 25 Jul and up on 3 Oct. | Validation is on later months than training. The model has a time trend (about 0.6% per month) and a term for the jumps. |
| Other drift | None found. With `market_index` excluded and known cities only, a classifier cannot tell train from validation (AUC 0.504). Distance, weight and equipment mix match. | None needed. |
| Clipped values | Weight 47,500 on 1,204 train and 301 validation loads; distance 70 on 48 and 21. | Keep; they are valid limits. |
| Coordinates | One location per city, but offset from the real one. Boston and Providence share longitude −69.5 and Laredo sits at latitude 25.5, which look like clipping bounds. | Use for relative position only, not with outside maps. |
| Distance against straight line | Median ratio 1.18, 99% below 1.41. Extremes are close pairs at the 70-mile floor (New York–Allentown 78×, New Orleans–Shreveport 9.6×); otherwise the maximum is 2.29×. | Use the given distance. Do not use the raw ratio as a feature. |
| Duplicates | No duplicate IDs or loads in either file, and no load shared between them. | None needed. |

Figures, in `reports/figures/`: `fig_quote_signal.png`, `fig_label_outliers.png`, `fig_market_season.png`.
