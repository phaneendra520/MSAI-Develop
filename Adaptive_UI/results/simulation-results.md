# Simulation results (top-3 hit rate / MRR)

| Persona | n | Static (no adaptation) | Frequency only | Sequence only (Markov) | Time-of-day only | AdaptiveUI ensemble |
|---|---|---|---|---|---|---|
| Routine analyst (fixed sequences) | 200 | 32.2% / 0.30 | 31.7% / 0.31 | 70.9% / 0.66 | 56.8% / 0.46 | 76.4% / 0.67 |
| Context worker (time-of-day, random order) | 300 | 18.4% / 0.27 | 29.4% / 0.30 | 58.5% / 0.45 | 88.6% / 0.58 | 88.0% / 0.57 |
| Explorer (popularity only, Zipf) | 300 | 13.0% / 0.22 | 56.9% / 0.49 | 47.5% / 0.41 | 54.5% / 0.47 | 57.2% / 0.49 |
| Role change (concept drift at midpoint) | 180 | 16.8% / 0.23 | 28.5% / 0.29 | 82.1% / 0.69 | 55.3% / 0.41 | 83.2% / 0.68 |
| **Average** | | **20.1% / 0.25** | **36.6% / 0.35** | **64.7% / 0.55** | **63.8% / 0.48** | **76.2% / 0.60** |

## Learned ensemble weights (end of run)

| Persona | Frequency | Sequence | Time of day |
|---|---|---|---|
| Routine analyst (fixed sequences) | 2.0% | 96.1% | 2.0% |
| Context worker (time-of-day, random order) | 2.0% | 2.0% | 96.1% |
| Explorer (popularity only, Zipf) | 94.2% | 3.6% | 2.3% |
| Role change (concept drift at midpoint) | 10.8% | 84.9% | 4.3% |
