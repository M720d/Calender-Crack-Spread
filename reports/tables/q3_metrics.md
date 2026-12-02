| model | RMSE ($/bbl) | MAE ($/bbl) | Direction correct | RMSE vs RW (%) | DM stat vs RW | DM p-value |
|---|---|---|---|---|---|---|
| Random walk | 4.82 | 3.50 | n/a | 0.00 | - | - |
| Linear + cal. spread | 5.59 | 3.95 | 51.3% | 15.94 | 2.27 | 0.03 |
| Linear no cal. spread | 5.11 | 3.55 | 61.5% | 5.91 | 1.35 | 0.18 |
| Neural net + cal. spread | 5.10 | 3.69 | 53.8% | 5.73 | 1.66 | 0.11 |
| Neural net no cal. spread | 4.88 | 3.39 | 66.7% | 1.18 | 0.39 | 0.70 |
| RBF net + cal. spread | 4.69 | 3.36 | 66.7% | -2.74 | -1.31 | 0.20 |
| RBF net no cal. spread | 4.69 | 3.36 | 66.7% | -2.85 | -1.40 | 0.17 |

Test months: 39. Share of months with a rising crack (always-up direction benchmark): 66.7%.
RMSE/MAE in $/bbl of crude. DM = Diebold-Mariano (squared error, HLN-corrected); positive stat = worse than random walk.
