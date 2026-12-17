# GMMD: Gaussian-Mixture Mahalanobis Scoring for Untrained-Class Identification and Group-Level OOD Detection

Code for the paper by Taeyeon Kim and Heung-Seok Chae.

GMMD fits one Gaussian component per class on L2-normalized pre-logit features,
with a rank-`R` covariance plus an isotropic residual. A group of `N` images is
scored in two ways on this reference model:

- **GMMD-Central** averages the normalized features of a same-class group and
  evaluates the mean under the class Gaussian with covariance `Sigma_c / N`
  (Equation (4)).
- **GMMD-Mean** computes the image-level score of Equation (5) for every image
  and takes the arithmetic mean over the group (Equation (6)).

The paper uses `R = 128` and `nu = 5`.

## Requirements

```bash
conda env create -f environment.yml
conda activate group-ood-gmmd
```

Datasets and checkpoints are not included. CIFAR-10 is downloaded through
`torchvision`. Experiment 2 uses the data lists and the pretrained checkpoints
of [OpenOOD v1.5](https://github.com/Jingkang50/OpenOOD).

## Experiment 1: untrained-class identification

One CIFAR-10 class is withheld from training, and a group of `N` test images of
one class is scored as trained or untrained. CNC-Local, GEM, DN2, and
GMMD-Central are compared on the same groups.

Train a ResNet-20 for every training seed in `0..9` and every withheld class in
`0..9` (100 models):

```bash
PYTHONPATH=src python experiments/train_resnet20.py \
  --data-root data/raw \
  --output-root checkpoints/experiment1 \
  --training-seed <seed> \
  --excluded-class <class-index>
```

Evaluate the ten models of one seed, then aggregate the ten seeds:

```bash
PYTHONPATH=src python experiments/evaluate_experiment1.py \
  --data-root data/raw \
  --checkpoint-root checkpoints/experiment1 \
  --training-seed <seed> \
  --output outputs/experiment1/seed_<seed>.json

python experiments/aggregate_experiment1.py \
  --input-root outputs/experiment1 \
  --output outputs/experiment1/aggregate.json
```

The evaluated checkpoint is the epoch with the highest nine-class test accuracy
(`best.pth`). The GMMD-Central reference model is fitted and scored on the CPU
by default, as for the paper values; `--gmmd-device cuda` moves it to the GPU.
The ResNet-20 feature has 64 dimensions, the residual variance is then the
smallest eigenvalue of a class covariance, and its `float32` value on a GPU
moves the AUROC by up to about 0.2 points.

AUROC (%) with ResNet-20, mean ± sample standard deviation over ten independent
runs:

| Method | N=2 | N=4 | N=8 | N=10 |
|---|---:|---:|---:|---:|
| CNC-Local | 67.44 ± 3.14 | 77.84 ± 3.04 | 88.49 ± 2.46 | 91.29 ± 2.22 |
| GEM | 64.19 ± 2.34 | 85.67 ± 1.75 | 97.55 ± 0.56 | 98.83 ± 0.53 |
| DN2 | 68.73 ± 2.66 | 89.23 ± 1.59 | 97.97 ± 0.58 | 98.92 ± 0.45 |
| GMMD-Central | 82.10 ± 1.39 | 91.56 ± 0.89 | 97.65 ± 0.44 | 98.84 ± 0.33 |

[`results/experiment1.json`](results/experiment1.json) holds the per-run AUROC,
sensitivity, and specificity of the paper, including `N=1`, GMMD-Mean on the
same groups, and the second classifier (WideResNet-40-2, evaluated with the
same procedure; its training script is not included).

## Experiment 2: group-level OOD detection

Nine image-level OOD scores are averaged over groups of `N` randomly drawn
images on four OpenOOD v1.5 benchmarks.

Extract the pre-logit features and logits of each checkpoint for the ID
training set, the ID test set, and every OOD dataset, and store them as
`float32` arrays:

```text
train.npz:   features, logits, labels
test_id.npz: features, labels
ood_*.npz:   features, labels
```

Compute the GMMD image scores of one checkpoint:

```bash
PYTHONPATH=src python experiments/score_gmmd.py \
  --train features/cifar10_s0/train.npz \
  --classifier-weight features/cifar10_s0/fc_weight.npy \
  --test-id features/cifar10_s0/test_id.npz \
  --ood cifar100=features/cifar10_s0/nearood_cifar100.npz \
  --ood tin=features/cifar10_s0/nearood_tin.npz \
  --ood mnist=features/cifar10_s0/farood_mnist.npz \
  --ood svhn=features/cifar10_s0/farood_svhn.npz \
  --ood texture=features/cifar10_s0/farood_texture.npz \
  --ood places365=features/cifar10_s0/farood_places365.npz \
  --output scores/scores_cifar10_s0_GMMD.npz
```

The other eight scores (MSP, MaxLogit, Energy, ReAct, Mahalanobis, RMDS, ViM,
and KNN with `k=50`) follow their OpenOOD v1.5 definitions; ViM and ReAct are
also implemented in `src/group_ood_gmmd/experiment2_comparators.py`. Store one
file `scores_<benchmark>_s<seed>_<method>.npz` per method with the arrays
`test_id_scores` and `ood_<dataset>_scores`, where a larger value means more
OOD-like. Then form the groups and compute the metrics:

```bash
PYTHONPATH=src python experiments/aggregate_scores.py \
  --score-root scores \
  --official-index data/indices/official_id_indices.npz \
  --output outputs/experiment2/aggregate.json \
  --trial-output outputs/experiment2/partitions
```

For every checkpoint and group size the script draws 30 random partitions of
the ID and OOD images into non-overlapping groups. OpenOOD v1.5 evaluates 9,000
CIFAR ID test images; `data/indices/official_id_indices.npz` selects them from a
10,000-image score file.

AUROC (%) averaged over the OOD datasets of each benchmark. CIFAR-10, CIFAR-100,
and ImageNet-200 use three ResNet-18 checkpoints, and ImageNet-1K uses one
ResNet-50 checkpoint. `N=1` is the single-image AUROC, and the GMMD row is
GMMD-Mean.

| CIFAR-10 | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---:|---:|---:|---:|---:|
| MSP | 89.81 | 92.96 | 96.23 | 99.13 | 99.95 |
| MaxLogit | 89.89 | 96.03 | 99.22 | 99.96 | 100.00 |
| Energy | 89.99 | 96.11 | 99.24 | 99.96 | 100.00 |
| ReAct | 87.14 | 93.92 | 98.18 | 99.71 | 99.98 |
| Mahalanobis | 87.84 | 93.71 | 97.93 | 99.65 | 99.98 |
| RMDS | 91.35 | 95.96 | 99.16 | 99.96 | 100.00 |
| ViM | 91.85 | 97.19 | 99.53 | 99.98 | 100.00 |
| KNN | 92.16 | 96.49 | 99.34 | 99.97 | 100.00 |
| GMMD | 92.67 | 97.76 | 99.70 | 99.99 | 100.00 |

| CIFAR-100 | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---:|---:|---:|---:|---:|
| MSP | 78.62 | 83.93 | 91.33 | 97.07 | 99.53 |
| MaxLogit | 80.14 | 88.99 | 95.90 | 99.28 | 99.97 |
| Energy | 80.16 | 89.14 | 96.01 | 99.32 | 99.97 |
| ReAct | 79.40 | 87.74 | 94.44 | 98.30 | 99.70 |
| Mahalanobis | 65.76 | 70.31 | 75.90 | 81.92 | 87.73 |
| RMDS | 82.00 | 90.47 | 96.69 | 99.45 | 99.97 |
| ViM | 79.42 | 87.86 | 94.71 | 98.56 | 99.81 |
| KNN | 81.66 | 90.06 | 96.38 | 99.34 | 99.96 |
| GMMD | 82.47 | 90.96 | 96.89 | 99.45 | 99.96 |

| ImageNet-200 | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---:|---:|---:|---:|---:|
| MSP | 87.41 | 93.18 | 97.75 | 99.61 | 99.98 |
| MaxLogit | 87.83 | 94.50 | 98.39 | 99.74 | 99.99 |
| Energy | 87.51 | 94.19 | 98.22 | 99.70 | 99.98 |
| ReAct | 82.14 | 89.43 | 94.97 | 98.23 | 99.67 |
| Mahalanobis | 70.26 | 75.58 | 81.64 | 87.58 | 92.43 |
| RMDS | 86.10 | 93.83 | 98.28 | 99.77 | 99.99 |
| ViM | 86.23 | 92.96 | 97.17 | 99.20 | 99.88 |
| KNN | 87.53 | 94.18 | 98.09 | 99.62 | 99.97 |
| GMMD | 85.83 | 92.85 | 97.38 | 99.39 | 99.94 |

| ImageNet-1K | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---:|---:|---:|---:|---:|
| MSP | 81.55 | 88.26 | 94.50 | 98.16 | 99.62 |
| MaxLogit | 84.33 | 91.48 | 96.44 | 98.93 | 99.83 |
| Energy | 84.04 | 91.23 | 96.25 | 98.85 | 99.81 |
| ReAct | 86.33 | 92.49 | 96.60 | 98.85 | 99.79 |
| Mahalanobis | 67.00 | 70.87 | 74.81 | 78.77 | 82.53 |
| RMDS | 82.43 | 90.41 | 96.04 | 98.77 | 99.76 |
| ViM | 83.83 | 90.15 | 94.60 | 97.36 | 99.01 |
| KNN | 82.19 | 88.92 | 93.89 | 96.86 | 98.63 |
| GMMD | 79.41 | 86.59 | 92.42 | 96.29 | 98.41 |

[`results/experiment2.json`](results/experiment2.json) also holds FPR95 and the
near- and far-OOD means. `aggregate_scores.py` covers the three ResNet-18
benchmarks; the ImageNet-1K values were computed with the same grouping and
metric functions on the 45,000 ID validation images of OpenOOD v1.5.

The square-root prediction of the paper (Equation (7)) estimates the AUROC at
group size `N` from the single-image AUROC:

```python
from group_ood_gmmd.metrics import sqrt_prediction
sqrt_prediction(92.67, 4)  # AUROC (%) predicted for N=4
```

## Changes since the first release

- GMMD-Mean is the arithmetic mean of the image scores of Equation (5) on every
  benchmark. The first release evaluated the discriminative directions beyond
  `R` separately on ImageNet-200; that variant is kept as
  `--separate-directions`. The ImageNet-200 values of GMMD-Mean changed (87.82
  to 85.83 at `N=1`).
- Experiment 1 is evaluated with the input normalization used for training.
  The first release evaluated with a different standard deviation (GMMD-Central
  with ResNet-20 at `N=2`: 82.48 before, 82.10 now).
- ViM and ReAct follow their OpenOOD v1.5 definitions. In the first release ViM
  used normalized features and a different energy term, and ReAct took its
  threshold from training features instead of the ID validation images.
- The log-determinant of the isotropic fallback component is corrected. The
  paper settings do not use this component.
- WideResNet-40-2 and `N=1` are added to Experiment 1, and ImageNet-1K is added
  to Experiment 2.

## License and acknowledgements

The code is released under the MIT License. The benchmark protocol, data lists,
and pretrained checkpoints of Experiment 2 come from
[OpenOOD v1.5](https://github.com/Jingkang50/OpenOOD), and the ViM and ReAct
implementations follow its postprocessors. Datasets and checkpoints remain
under their own licenses and are not redistributed here.
