# kNN Report

- arff file: /home/galberghini/workspaces/FVAA/learning/resources/data/small.arff
- distance metric: euclidean (1)
- k (nearest neighbors): 3
- p (minkowski exponent): n/a
- execution time: 0.156015 seconds
- peak memory: 36.23 MB
- accuracy: 270/336 (0.8036)

## Confusion Matrix (rows=actual, columns=predicted)

| actual \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 137 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| 1 | 5 | 57 | 0 | 0 | 14 | 0 | 0 | 1 |
| 2 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 |
| 3 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| 4 | 1 | 13 | 1 | 0 | 19 | 0 | 0 | 1 |
| 5 | 1 | 1 | 0 | 0 | 0 | 14 | 0 | 4 |
| 6 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| 7 | 7 | 2 | 1 | 0 | 2 | 2 | 0 | 38 |

## Per-Class Metrics

| class | precision | recall | f1 | sensitivity | specificity |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.9073 | 0.9580 | 0.9320 | 0.9580 | 0.9275 |
| 1 | 0.7703 | 0.7403 | 0.7550 | 0.7403 | 0.9344 |
| 2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9940 |
| 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| 4 | 0.5278 | 0.5429 | 0.5352 | 0.5429 | 0.9435 |
| 5 | 0.8750 | 0.7000 | 0.7778 | 0.7000 | 0.9937 |
| 6 | 0.8333 | 1.0000 | 0.9091 | 1.0000 | 0.9970 |
| 7 | 0.7451 | 0.7308 | 0.7379 | 0.7308 | 0.9542 |
| macro avg | 0.5823 | 0.5840 | 0.5809 | 0.5840 | 0.9680 |
