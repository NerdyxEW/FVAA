# kNN Ensemble Report

arff file: ../../resources/data/small.arff
config file: C:\Users\nedwa\FVAA\learning\Ned\PA3\classifiers.yaml
classifier count: 4

## Individual Classifiers

### classifier 1: euclidean (k=3)

randomFeatureSubsetToggle: False
binaryRelevanceToggle: False
featureMask: [1, 1, 1, 1, 1, 1, 1]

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

accuracy: 270/336 (0.8036)

### classifier 2: manhattan (k=4)

randomFeatureSubsetToggle: False
binaryRelevanceToggle: False
featureMask: [1, 1, 1, 1, 1, 1, 1]

| actual \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 138 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| 1 | 5 | 56 | 0 | 0 | 16 | 0 | 0 | 0 |
| 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 |
| 3 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| 4 | 1 | 16 | 0 | 0 | 18 | 0 | 0 | 0 |
| 5 | 0 | 1 | 0 | 0 | 0 | 15 | 0 | 4 |
| 6 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| 7 | 8 | 1 | 1 | 0 | 2 | 2 | 0 | 38 |

accuracy: 270/336 (0.8036)

### classifier 3: minkowski (k=3, p=3.0)

randomFeatureSubsetToggle: True
binaryRelevanceToggle: False
featureMask: [0, 1, 1, 0, 0, 0, 1]

| actual \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 134 | 2 | 1 | 0 | 0 | 2 | 0 | 4 |
| 1 | 8 | 59 | 0 | 0 | 7 | 1 | 1 | 1 |
| 2 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 0 |
| 4 | 3 | 19 | 1 | 1 | 11 | 0 | 0 | 0 |
| 5 | 3 | 1 | 0 | 0 | 0 | 0 | 1 | 15 |
| 6 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| 7 | 13 | 1 | 0 | 0 | 0 | 7 | 0 | 31 |

accuracy: 240/336 (0.7143)

### classifier 4: euclidean (k=3)

randomFeatureSubsetToggle: False
binaryRelevanceToggle: True
featureMask: [1, 1, 0, 1, 0, 1, 1]

| actual \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 139 | 0 | 0 | 0 | 0 | 2 | 0 | 2 |
| 1 | 7 | 59 | 0 | 0 | 11 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 |
| 3 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| 4 | 0 | 15 | 0 | 0 | 19 | 1 | 0 | 0 |
| 5 | 5 | 0 | 0 | 0 | 0 | 1 | 2 | 12 |
| 6 | 0 | 1 | 0 | 1 | 0 | 2 | 1 | 0 |
| 7 | 9 | 2 | 0 | 0 | 0 | 6 | 0 | 35 |

accuracy: 254/336 (0.7560)

## Ensemble

combination: majority vote across configured classifiers

| actual \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 137 | 0 | 0 | 0 | 0 | 1 | 0 | 5 |
| 1 | 5 | 59 | 0 | 0 | 13 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 |
| 3 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| 4 | 1 | 14 | 0 | 0 | 20 | 0 | 0 | 0 |
| 5 | 0 | 1 | 0 | 0 | 0 | 14 | 0 | 5 |
| 6 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| 7 | 8 | 1 | 1 | 0 | 2 | 2 | 0 | 38 |

accuracy: 273/336 (0.8125)
