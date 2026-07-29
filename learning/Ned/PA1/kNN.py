# uv run kNN.py ../../resources/data/small.arff --distance 1 --k 3
# uv run kNN.py ../../resources/data/small.arff --distance 3 --k 3 --p 4
import argparse
import math
import time

def euclideanDistance(a, b): return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def manhattanDistance(a, b): return sum(abs(x - y) for x, y in zip(a, b))

def minkowskiDistance(a, b, p): return sum(abs(x - y) ** p for x, y in zip(a, b)) ** (1 / p)

def getDistFunc(distFlag, pVal):
    if distFlag == 1: return 'euclidean', 2.0, euclideanDistance
    if distFlag == 2: return 'manhattan', 1.0, manhattanDistance
    return 'minkowski', pVal, lambda a, b: minkowskiDistance(a, b, pVal)

def getArffData(filename):
    features, labels = [], []
    inData = False
    with open(filename) as file:
        for line in file:
            line = line.strip().lower()
            if line.startswith('@data'):
                inData = True
            elif inData and line and not line.startswith('@'):
                values = line.split(',')
                features.append([float(v) for v in values[:-1]])
                labels.append(values[-1].strip())
    return features, labels

def predictLabel(distances, trainLabels, k):
    """Majority vote over the k nearest (distance, trainIndex) pairs."""
    kNearest = sorted(distances)[:min(k, len(distances))]
    votes = {}
    for _, idx in kNearest:
        label = trainLabels[idx]
        votes[label] = votes.get(label, 0) + 1
    maxVotes = max(votes.values())
    tied = [label for label, count in votes.items() if count == maxVotes]
    if len(tied) == 1:
        return tied[0]
    # break ties in favor of the closest neighbor
    return next(trainLabels[idx] for _, idx in kNearest if trainLabels[idx] in tied)

def runLeaveOneOut(features, labels, k, distFunc):
    predictions = []
    for i, testPoint in enumerate(features):
        trainFeatures = features[:i] + features[i + 1:]
        trainLabels = labels[:i] + labels[i + 1:]
        distances = [(distFunc(testPoint, f), j) for j, f in enumerate(trainFeatures)]
        predictions.append((labels[i], predictLabel(distances, trainLabels, k)))
    return predictions

def buildConfusionMatrix(predictions, classes):
    matrix = {actual: {pred: 0 for pred in classes} for actual in classes}
    for actual, predicted in predictions:
        matrix[actual][predicted] += 1
    return matrix

def getAccuracy(matrix, classes):
    total = sum(matrix[a][p] for a in classes for p in classes)
    correct = sum(matrix[c][c] for c in classes)
    return correct, total, correct / total if total else 0.0

def formatConfusionMatrix(matrix, classes):
    labelWidth = max(len(c) for c in classes + ['actual \\ pred'])
    colWidth = max(6, max(len(c) for c in classes))
    lines = [' ' * (labelWidth + 2) + '  '.join(c.rjust(colWidth) for c in classes)]
    for actual in classes:
        lines.append(actual.ljust(labelWidth) + '  ' + '  '.join(str(matrix[actual][pred]).rjust(colWidth) for pred in classes))
    return '\n'.join(lines)

def parseArgs(defaultOutput='knn_results.txt'):
    parser = argparse.ArgumentParser(description='kNN classifier with leave-one-out validation')
    parser.add_argument('arffFile', help='path to training data in ARFF format')
    parser.add_argument('--distance', type=int, choices=[1, 2, 3], required=True, help='1=euclidean, 2=manhattan, 3=minkowski')
    parser.add_argument('--k', type=int, required=True, help='number of nearest neighbors')
    parser.add_argument('--p', type=float, default=3.0, help='minkowski exponent (only used with --distance 3)')
    parser.add_argument('--output', default=defaultOutput, help='results file path')
    return parser.parse_args()

if __name__ == '__main__':
    args = parseArgs()
    distName, pVal, distFunc = getDistFunc(args.distance, args.p)
    features, labels = getArffData(args.arffFile)

    startTime = time.time()
    predictions = runLeaveOneOut(features, labels, args.k, distFunc)
    elapsed = time.time() - startTime

    classes = sorted(set(labels))
    matrix = buildConfusionMatrix(predictions, classes)
    correct, total, accuracy = getAccuracy(matrix, classes)

    report = '\n'.join([
        f"arff file: {args.arffFile}",
        f"distance metric: {distName} ({args.distance})",
        f"k (nearest neighbors): {args.k}",
        f"p (minkowski exponent): {pVal if args.distance == 3 else 'n/a'}",
        f"operation time: {elapsed:.6f} seconds",
        "",
        "confusion matrix (rows=actual, columns=predicted):",
        formatConfusionMatrix(matrix, classes),
        "",
        f"accuracy: {correct}/{total} ({accuracy:.4f})",
    ])

    with open(args.output, 'w') as file:
        file.write(report + '\n')
    print(report)
    print(f"\nresults written to: {args.output}")
