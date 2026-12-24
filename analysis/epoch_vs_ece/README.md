# Calibration error and the kept epoch

Each run kept the checkpoint with the highest validation macro-F1. This analysis compares the epoch of that
checkpoint with the ECE before temperature scaling. It uses results already in this repository; nothing was retrained.

```
node analysis/epoch_vs_ece/epoch_vs_ece.js
```

Needs Node.js 18 or later and no packages.

| Output | Content |
|---|---|
| `full_ft_runs.csv` | kept epoch, epoch with the lowest validation loss, and ECE for every full-FT run and test set |
| `correlation_by_setting.csv` | Pearson correlation between kept epoch and ECE in each of the eight settings (n = 5) |
| `t4_vs_a100_epochs.csv` | kept epoch and ECE change for the 14 runs repeated on a second GPU |

Results:

- Full FT's ECE rises with the kept epoch in all eight settings (r = 0.85 to 0.99).
- The lowest validation loss falls at an earlier epoch in 16 of the 20 full-FT runs.
- The seven GPU pairs that kept the same epoch differ in ECE by at most 0.017; the other seven differ by 0.009 to 0.096.

These are descriptive results. The epoch was not varied on purpose, and each correlation rests on five runs.
