# uv run kNN_ensemble.py ../../resources/data/small.arff [config.yaml]
import os
import random
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'PA1'))
from kNN import (
    getArffData,
    getUniqueClasses,
    getDistFunc,
    getAllDistances,
    getKNearest,
    predictLabel,
    runLeaveOneOut,
    buildConfusionMatrix,
)

scriptDir = os.path.dirname(os.path.abspath(__file__))
outputPath = os.path.join(scriptDir, 'output_ensemble.md')
defaultConfigPath = os.path.join(scriptDir, 'classifiers.yaml')
distanceFlags = {'euclidean': 1, 'manhattan': 2, 'minkowski': 3}

def parseArgs(argv):
    if len(argv) < 2:
        print("command: uv run kNN_ensemble.py <arff_file> [config.yaml]")
        sys.exit(1)
    arffPath = argv[1]
    configPath = argv[2] if len(argv) > 2 else defaultConfigPath
    return arffPath, configPath

def loadClassifierConfigs(path):
    with open(path, 'r') as file:
        data = yaml.safe_load(file)
    if not data or 'classifiers' not in data or not data['classifiers']:
        print(f"error: no classifiers found in {path}")
        sys.exit(1)
    configs = []
    for idx, raw in enumerate(data['classifiers']):
        if 'k' not in raw or 'distance' not in raw:
            print(f"error: classifier {idx} missing required k or distance")
            sys.exit(1)
        distance = str(raw['distance']).lower()
        if distance not in distanceFlags:
            print(f"error: unknown distance '{raw['distance']}' (use euclidean|manhattan|minkowski)")
            sys.exit(1)
        configs.append({
            'k': int(raw['k']),
            'distance': distance,
            'distFlag': distanceFlags[distance],
            'p': float(raw.get('p', 3.0)),
            'randomFeatureSubsetToggle': bool(raw.get('randomFeatureSubsetToggle', False)),
            'binaryRelevanceToggle': bool(raw.get('binaryRelevanceToggle', False)),
            'featureMask': raw.get('featureMask'),
        })
    return configs

def resolveFeatureMask(config, featureCount):
    if config['featureMask'] is not None:
        mask = [int(v) for v in config['featureMask']]
        if len(mask) != featureCount:
            print(f"error: featureMask length {len(mask)} does not match feature count {featureCount}")
            sys.exit(1)
        if sum(mask) == 0:
            print("error: featureMask must keep at least one feature active")
            sys.exit(1)
        return mask
    if config['randomFeatureSubsetToggle']:
        keepCount = max(1, featureCount // 2)
        active = set(random.sample(range(featureCount), keepCount))
        return [1 if i in active else 0 for i in range(featureCount)]
    return [1] * featureCount

def applyFeatureMask(point, featureMask):
    return [point[i] for i in range(len(point)) if featureMask[i]]

def wrapDistFunc(distFunc, featureMask):
    if all(featureMask):
        return distFunc
    def maskedDist(a, b):
        return distFunc(applyFeatureMask(a, featureMask), applyFeatureMask(b, featureMask))
    return maskedDist

def runBinaryRelevanceLeaveOneOut(features, labels, k, distFunc, classes):
    predictions = []
    for i in range(len(features)):
        testPoint = features[i]
        actual = labels[i]
        trainFeatures = [features[j] for j in range(len(features)) if j != i]
        trainLabels = [labels[j] for j in range(len(labels)) if j != i]
        effectiveK = min(k, len(trainFeatures))
        allDistances = getAllDistances(testPoint, trainFeatures, distFunc)
        kNearest = getKNearest(allDistances, effectiveK)
        classScores = {}
        for classLabel in classes:
            binaryLabels = ['pos' if lbl == classLabel else 'neg' for lbl in trainLabels]
            predicted, votes = predictLabel(kNearest, binaryLabels)
            classScores[classLabel] = (predicted == 'pos', votes.get('pos', 0))
        positives = [(c, score) for c, (isPos, score) in classScores.items() if isPos]
        if positives:
            maxScore = max(score for _, score in positives)
            predicted = next(c for c, score in positives if score == maxScore)
        else:
            maxScore = max(score for _, score in classScores.values())
            predicted = next(c for c in classes if classScores[c][1] == maxScore)
        predictions.append((actual, predicted))
    return predictions

def getAccuracy(matrix, classes):
    total = sum(matrix[a][p] for a in classes for p in classes)
    correct = sum(matrix[c][c] for c in classes)
    return correct, total, correct / total if total else 0.0

def formatConfusionMatrixMd(matrix, classes):
    header = '| actual \\ pred | ' + ' | '.join(classes) + ' |'
    separator = '| --- | ' + ' | '.join(['---'] * len(classes)) + ' |'
    rows = [header, separator]
    for actual in classes:
        cells = ' | '.join(str(matrix[actual][pred]) for pred in classes)
        rows.append(f'| {actual} | {cells} |')
    return '\n'.join(rows)

def runEnsemble(features, labels, classes, configs):
    featureCount = len(features[0]) if features else 0
    results = []
    for idx, config in enumerate(configs):
        featureMask = resolveFeatureMask(config, featureCount)
        distName, pVal, distFunc = getDistFunc(config['distFlag'], config['p'])
        maskedDist = wrapDistFunc(distFunc, featureMask)
        if config['binaryRelevanceToggle']:
            preds = runBinaryRelevanceLeaveOneOut(features, labels, config['k'], maskedDist, classes)
        else:
            preds = runLeaveOneOut(features, labels, config['k'], maskedDist)
        matrix = buildConfusionMatrix(preds, classes)
        results.append({
            'k': config['k'],
            'distName': distName,
            'distFlag': config['distFlag'],
            'pVal': pVal,
            'randomFeatureSubsetToggle': config['randomFeatureSubsetToggle'],
            'binaryRelevanceToggle': config['binaryRelevanceToggle'],
            'featureMask': featureMask,
            'predictions': preds,
            'matrix': matrix,
        })
    return results

def combinePredictions(classifierResults):
    sampleCount = len(classifierResults[0]['predictions'])
    ensemblePreds = []
    for i in range(sampleCount):
        actual = classifierResults[0]['predictions'][i][0]
        votes = {}
        for result in classifierResults:
            label = result['predictions'][i][1]
            votes[label] = votes.get(label, 0) + 1
        maxVotes = max(votes.values())
        tied = [label for label, count in votes.items() if count == maxVotes]
        if len(tied) == 1:
            predicted = tied[0]
        else:
            predicted = None
            for result in classifierResults:
                label = result['predictions'][i][1]
                if label in tied:
                    predicted = label
                    break
        ensemblePreds.append((actual, predicted))
    return ensemblePreds

def writeOutput(arffPath, configPath, classes, classifierResults, ensemblePreds):
    lines = [
        '# kNN Ensemble Report',
        '',
        f'arff file: {arffPath}',
        f'config file: {configPath}',
        f'classifier count: {len(classifierResults)}',
        '',
        '## Individual Classifiers',
        '',
    ]
    for idx, result in enumerate(classifierResults):
        correct, total, accuracy = getAccuracy(result['matrix'], classes)
        pLine = f', p={result["pVal"]}' if result['distFlag'] == 3 else ''
        lines.extend([
            f'### classifier {idx + 1}: {result["distName"]} (k={result["k"]}{pLine})',
            '',
            f'randomFeatureSubsetToggle: {result["randomFeatureSubsetToggle"]}',
            f'binaryRelevanceToggle: {result["binaryRelevanceToggle"]}',
            f'featureMask: {result["featureMask"]}',
            '',
            formatConfusionMatrixMd(result['matrix'], classes),
            '',
            f'accuracy: {correct}/{total} ({accuracy:.4f})',
            '',
        ])
    ensembleMatrix = buildConfusionMatrix(ensemblePreds, classes)
    correct, total, accuracy = getAccuracy(ensembleMatrix, classes)
    lines.extend([
        '## Ensemble',
        '',
        'combination: majority vote across configured classifiers',
        '',
        formatConfusionMatrixMd(ensembleMatrix, classes),
        '',
        f'accuracy: {correct}/{total} ({accuracy:.4f})',
        '',
    ])
    with open(outputPath, 'w') as file:
        file.write('\n'.join(lines))

if __name__ == '__main__':
    arffPath, configPath = parseArgs(sys.argv)
    configs = loadClassifierConfigs(configPath)
    features, labels = getArffData(arffPath)
    classes = getUniqueClasses(labels)
    classifierResults = runEnsemble(features, labels, classes, configs)
    ensemblePreds = combinePredictions(classifierResults)
    writeOutput(arffPath, configPath, classes, classifierResults, ensemblePreds)
    print(f'results written to: {outputPath}')
