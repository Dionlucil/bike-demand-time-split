# How much does a random split flatter a demand forecast?

Forecasting hourly bike rentals, comparing shuffled cross-validation with a split that respects time.

## Data
UCI Bike Sharing Dataset (Fanaee-T and Gama, 2013): 17,379 hourly records from Capital Bikeshare, Washington, D.C., 2011 and 2012. Licence CC BY 4.0. The notebook downloads it from the UCI repository. `casual` and `registered` add up to the target and are excluded.

## Method
A lookup table (mean by hour and working day), a Poisson GLM and gradient boosted trees with Poisson loss, with hyperparameters fixed in advance. All are scored on the 2012 hours under three splits:

1. Shuffled 5-fold over hours (5 seeds)
2. Shuffled 5-fold over whole days (5 seeds)
3. Forward in time: train on everything before a month, test that month

## Results on 2012

| Model | Split | RMSLE | MAE | Total bias |
|---|---|---|---|---|
| Lookup table | random hours | 0.537 | 82.3 | -19.6% |
| Lookup table | random days | 0.538 | 82.4 | -19.6% |
| Lookup table | forward | 0.571 | 93.2 | -30.1% |
| Poisson GLM | random hours | 0.370 | 39.6 | -0.1% |
| Poisson GLM | random days | 0.373 | 40.2 | -0.1% |
| Poisson GLM | forward | 0.476 | 55.2 | +6.2% |
| Boosted trees | random hours | 0.274 | 24.7 | -0.4% |
| Boosted trees | random days | 0.310 | 29.1 | -0.7% |
| Boosted trees | forward | 0.409 | 44.7 | -8.4% |

For the trees, forward MAE is 1.81 times the shuffled-hour MAE.

A correction that rescales each forecast using the previous 28 days did not help the learned models (trees RMSLE 0.466, GLM 0.526). It helped only the lookup table (0.480).

## Limits
One city and two years. Weather features are observed values, so a real forecast would do worse. No hyperparameter tuning. The shuffled schemes train on more data than most forward folds, so the gap mixes future information with training size. The rescaling idea was tried after seeing the forward results.

## Files
- `bike_demand_time_split.ipynb`: executed notebook
- `figures/`: charts from the notebook
- `cards/`: summary graphics
- `results_summary.csv`, `results_adjusted.csv`, `monthly_forward.csv`

## Run it
```
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook bike_demand_time_split.ipynb
```
Setting `OMP_NUM_THREADS=2` keeps the boosted trees from oversubscribing a small CPU.

## Reference
Fanaee-T, H. and Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. Progress in Artificial Intelligence. https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
