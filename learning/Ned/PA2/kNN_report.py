# uv run kNN_report.py ../../resources/data/small.arff --distance 1 --k 3
# uv run kNN_report.py ../../resources/data/medium.arff --distance 3 --k 3 --p 4
import os
import resource
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'PA1'))
from kNN import buildConfusionMatrix, getAccuracy, getArffData, getDistFunc, parseArgs, runLeaveOneOut

def getClassMetrics(matrix, classes):
    """Per-class (precision, recall, f1, sensitivity, specificity) rows. Sensitivity equals recall."""
    def div(n, d): return n / d if d else 0.0

    total = sum(matrix[a][p] for a in classes for p in classes)
    rows = []
    for c in classes:
        tp = matrix[c][c]
        fp = sum(matrix[a][c] for a in classes) - tp
        fn = sum(matrix[c][p] for p in classes) - tp
        tn = total - tp - fp - fn
        precision = div(tp, tp + fp)
        recall = div(tp, tp + fn)
        f1 = div(2 * precision * recall, precision + recall)
        specificity = div(tn, tn + fp)
        rows.append((c, precision, recall, f1, recall, specificity))
    return rows

def formatConfusionMatrixMd(matrix, classes):
    lines = [
        '| actual \\ pred | ' + ' | '.join(classes) + ' |',
        '| --- | ' + ' | '.join(['---'] * len(classes)) + ' |',
    ]
    for actual in classes:
        lines.append(f'| {actual} | ' + ' | '.join(str(matrix[actual][pred]) for pred in classes) + ' |')
    return '\n'.join(lines)

def formatMetricsTableMd(matrix, classes):
    rows = getClassMetrics(matrix, classes)
    lines = [
        '| class | precision | recall | f1 | sensitivity | specificity |',
        '| --- | --- | --- | --- | --- | --- |',
    ]
    for row in rows:
        lines.append('| ' + row[0] + ' | ' + ' | '.join(f'{v:.4f}' for v in row[1:]) + ' |')
    macro = [sum(row[i] for row in rows) / len(rows) for i in range(1, 6)]
    lines.append('| macro avg | ' + ' | '.join(f'{v:.4f}' for v in macro) + ' |')
    return '\n'.join(lines)

if __name__ == '__main__':
    args = parseArgs(defaultOutput='knn_report.md')
    distName, pVal, distFunc = getDistFunc(args.distance, args.p)
    features, labels = getArffData(args.arffFile)

    startTime = time.time()
    predictions = runLeaveOneOut(features, labels, args.k, distFunc)
    elapsed = time.time() - startTime
    peakMemoryMb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    classes = sorted(set(labels))
    matrix = buildConfusionMatrix(predictions, classes)
    correct, total, accuracy = getAccuracy(matrix, classes)

    report = '\n'.join([
        '# kNN Report',
        '',
        f'- arff file: {args.arffFile}',
        f'- distance metric: {distName} ({args.distance})',
        f'- k (nearest neighbors): {args.k}',
        f'- p (minkowski exponent): {pVal if args.distance == 3 else "n/a"}',
        f'- execution time: {elapsed:.6f} seconds',
        f'- peak memory: {peakMemoryMb:.2f} MB',
        f'- accuracy: {correct}/{total} ({accuracy:.4f})',
        '',
        '## Confusion Matrix (rows=actual, columns=predicted)',
        '',
        formatConfusionMatrixMd(matrix, classes),
        '',
        '## Per-Class Metrics',
        '',
        formatMetricsTableMd(matrix, classes),
    ])

    with open(args.output, 'w') as file:
        file.write(report + '\n')
    print(report)
    print(f"\nresults written to: {args.output}")
