# Hole A: delay and dropouts on the new demo

| clip | first P>=0.85 (vision+F/T) | first P>=0.85 (F/T only) | dropouts vision+F/T | dropouts F/T only | dropouts vision, neutral F/T |
|---|---|---|---|---|---|
| NEW | 0.42 | 0.42 | 6 | 3 | 0 |
| episode_000_seg00_ (old, unseen) | 0.28 | 0.29 | 1 | 1 | 1 |
| episode_001_seg00_ (old, unseen) | 0.26 | 0.37 | 1 | 1 | 2 |
| episode_002_seg00_ (old, unseen) | 0.11 | never | 0 | 0 | 0 |

Selected frames: [('before fire', 58), ('first fire', 78), ('dropout', 115), ('re-fire', 132), ('late', 172), ('end', 185)]

