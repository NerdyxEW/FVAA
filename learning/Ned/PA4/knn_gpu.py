# uv run --extra pa4-gpu knn_gpu.py ../../resources/data/small.arff --k 3
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'PA1'))
from kNN import buildConfusionMatrix, euclideanDistance, formatConfusionMatrix, getAccuracy, getArffData, predictLabel, runLeaveOneOut

try:
    import cupy as cp
    gpuReady = True
except ImportError:
    gpuReady = False

scriptDir = os.path.dirname(os.path.abspath(__file__))

def runGpuLeaveOneOut(features, labels, k):
    """Distances are computed on the GPU in parallel; top-k selection and voting reuse the PA1 CPU logic so predictions match exactly."""
    if not gpuReady:
        return runLeaveOneOut(features, labels, k, euclideanDistance)
    gpuFeatures = cp.asarray(features)
    predictions = []
    for i in range(len(features)):
        trainLabels = labels[:i] + labels[i + 1:]
        dists = cp.asnumpy(cp.sqrt(cp.sum((gpuFeatures - gpuFeatures[i]) ** 2, axis=1)))
        distances = [(float(dists[j]), j if j < i else j - 1) for j in range(len(dists)) if j != i]
        predictions.append((labels[i], predictLabel(distances, trainLabels, k)))
    return predictions

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GPU-accelerated kNN compared against the CPU baseline')
    parser.add_argument('arffFile', help='path to training data in ARFF format')
    parser.add_argument('--k', type=int, required=True, help='number of nearest neighbors')
    parser.add_argument('--output', default=os.path.join(scriptDir, 'gpu_knn_results.txt'), help='results file path')
    args = parser.parse_args()

    features, labels = getArffData(args.arffFile)
    classes = sorted(set(labels))

    # warm up the GPU: the first CuPy call JIT-compiles kernels, which would
    # otherwise be charged to the timed run
    if gpuReady:
        warm = cp.asarray(features[:2])
        cp.asnumpy(cp.sqrt(cp.sum((warm - warm[0]) ** 2, axis=1)))

    startTime = time.time()
    cpuPredictions = runLeaveOneOut(features, labels, args.k, euclideanDistance)
    cpuTime = time.time() - startTime

    startTime = time.time()
    gpuPredictions = runGpuLeaveOneOut(features, labels, args.k)
    gpuTime = time.time() - startTime

    matches = sum(1 for cpu, gpu in zip(cpuPredictions, gpuPredictions) if cpu[1] == gpu[1])
    total = len(cpuPredictions)
    matrix = buildConfusionMatrix(gpuPredictions, classes)
    correct, _, accuracy = getAccuracy(matrix, classes)

    report = '\n'.join([
        f'arff file: {args.arffFile}',
        f'k: {args.k}',
        f'gpu enabled: {gpuReady}',
        f'cpu operation time: {cpuTime:.6f} seconds',
        f'gpu operation time: {gpuTime:.6f} seconds',
        f'speedup (cpu time / gpu time): {cpuTime / gpuTime:.4f}x',
        f'predictions matching cpu: {matches}/{total}',
        f'verification: {"passed" if matches == total else "FAILED"}',
        '',
        'gpu confusion matrix (rows=actual, columns=predicted):',
        formatConfusionMatrix(matrix, classes),
        '',
        f'accuracy: {correct}/{total} ({accuracy:.4f})',
    ])

    with open(args.output, 'w') as file:
        file.write(report + '\n')
    print(report)
    print(f'\nresults written to: {args.output}')
    if matches != total:
        sys.exit(1)
