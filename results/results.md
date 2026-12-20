# Results

Clean INT8 mAP@0.5: **0.763**


## Attack vs. baselines (same flip budget)

| Method | ASR (trigger) | flips | clean mAP drop |
|---|---|---|---|
| ours | 1.00 | 3 | 0.010 |
| random | 0.27 | 8 | 0.000 |
| signbit_dnl | 0.32 | 8 | 0.038 |

## Defenses (ASR with trigger; lower = better defense)

| Defense | ASR |
|---|---|
| none | 1.00 |
| clipping | 1.00 |
| checksum | 0.26 |
