# uv run kNN_ensemble.py ../../resources/data/small.arff
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'PA1'))
from kNN import buildConfusionMatrix, getAccuracy, getArffData, getDistFunc, runLeaveOneOut

# three kNN classifiers, each with a different distance metric (per the assignment)
classifierConfigs = [
    {'k': 3, 'distFlag': 1, 'p': 3.0},
    {'k': 3, 'distFlag': 2, 'p': 3.0},
    {'k': 3, 'distFlag': 3, 'p': 3.0},
]
outputPath = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output_ensemble.md')

def formatConfusionMatrixMd(matrix, classes):
    lines = [
        '| actual \\ pred | ' + ' | '.join(classes) + ' |',
        '| --- | ' + ' | '.join(['---'] * len(classes)) + ' |',
    ]
    for actual in classes:
        lines.append(f'| {actual} | ' + ' | '.join(str(matrix[actual][pred]) for pred in classes) + ' |')
    return '\n'.join(lines)

def combinePredictions(allPredictions):
    """Majority vote across classifiers; ties broken by classifier order."""
    ensemble = []
    for i in range(len(allPredictions[0])):
        actual = allPredictions[0][i][0]
        predicted = [predictions[i][1] for predictions in allPredictions]
        votes = {}
        for label in predicted:
            votes[label] = votes.get(label, 0) + 1
        maxVotes = max(votes.values())
        winner = next(label for label in predicted if votes[label] == maxVotes)
        ensemble.append((actual, winner))
    return ensemble

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ensemble of three kNN classifiers with different distance metrics')
    parser.add_argument('arffFile', help='path to training data in ARFF format')
    args = parser.parse_args()

    features, labels = getArffData(args.arffFile)
    classes = sorted(set(labels))

    lines = [
        '# kNN Ensemble Report',
        '',
        f'arff file: {args.arffFile}',
        f'classifier count: {len(classifierConfigs)}',
        '',
        '## Individual Classifiers',
        '',
    ]
    allPredictions = []
    for idx, config in enumerate(classifierConfigs):
        distName, pVal, distFunc = getDistFunc(config['distFlag'], config['p'])
        predictions = runLeaveOneOut(features, labels, config['k'], distFunc)
        allPredictions.append(predictions)
        matrix = buildConfusionMatrix(predictions, classes)
        correct, total, accuracy = getAccuracy(matrix, classes)
        pLine = f', p={pVal}' if config['distFlag'] == 3 else ''
        lines.extend([
            f'### classifier {idx + 1}: {distName} (k={config["k"]}{pLine})',
            '',
            formatConfusionMatrixMd(matrix, classes),
            '',
            f'accuracy: {correct}/{total} ({accuracy:.4f})',
            '',
        ])

    ensemblePredictions = combinePredictions(allPredictions)
    ensembleMatrix = buildConfusionMatrix(ensemblePredictions, classes)
    correct, total, accuracy = getAccuracy(ensembleMatrix, classes)
    lines.extend([
        '## Ensemble',
        '',
        'combination: majority vote across the three classifiers',
        '',
        formatConfusionMatrixMd(ensembleMatrix, classes),
        '',
        f'accuracy: {correct}/{total} ({accuracy:.4f})',
    ])

    with open(outputPath, 'w') as file:
        file.write('\n'.join(lines) + '\n')
    print(f'results written to: {outputPath}')
