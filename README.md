# Conformal Prediction with Multidimensional Nonconformity

This repository contains the official implementations of two papers on conformal prediction with several
nonconformity scores. Rather than calibrating a single score, both methods represent the scores of every candidate label
jointly in a multidimensional nonconformity space and derive from this space a single fused score. The fused score is
calibrated with standard split conformal prediction, so the resulting prediction sets retain its finite-sample marginal
coverage guarantee.

| Folder | Paper | Venue | Task |
|---|---|---|---|
| [`MDCP/`](MDCP) | [Multi-Dimensional Conformal Prediction](https://openreview.net/forum?id=loDppyW7e2) | ICLR 2025 | Classification |
| [`CPFF/`](CPFF) | A Unified Framework for Combining Conformal Prediction Methods via Multidimensional Nonconformity | AAAI 2027 | Regression and classification |

The supplementary material of the CPFF paper, which contains Appendices A to J referenced in the paper, is provided as
[`CPFF/supplementary_material.pdf`](CPFF/supplementary_material.pdf).

## Repository structure

```
Multi-CP/
├── MDCP/                           Multi-Dimensional Conformal Prediction (ICLR 2025)
│   ├── demo.ipynb                  demonstration on stored CIFAR-100 outputs
│   ├── multi_dim_cp.py             the algorithm, configured by configs/multi_dim_cp_config.yaml
│   ├── backbone/                   training code for the multi-head backbone (requires PyTorch)
│   └── outputs/                    stored backbone outputs for CIFAR-100 and PathMNIST
├── CPFF/                           Conformal Prediction Fusion Framework (AAAI 2027)
│   ├── cpff.py                     the complete method in a single module
│   ├── demo.ipynb                  four examples that reproduce results of the paper
│   ├── outputs/                    stored model outputs used by the examples
│   └── supplementary_material.pdf  Appendices A to J of the paper
└── assets/                         the overview figure below
```

Each folder has its own README that documents its code and demonstrations in detail.

## Installation

The demonstrations run on a CPU and require neither a GPU nor any training, since all model outputs they use are stored
in the repository. They require Python 3.9 or later. Because of the stored outputs, the cloned repository occupies
about 400 MB.

```bash
git clone https://github.com/yamtawa/Multi-CP.git
cd Multi-CP
python3 -m venv .venv
source .venv/bin/activate
pip install -r CPFF/requirements.txt jupyter pyyaml
```

This environment runs both demonstrations. Training a new MDCP backbone additionally requires PyTorch and the pinned
versions in [`MDCP/requirements.txt`](MDCP/requirements.txt).

## Running the demonstrations

Each notebook loads its data through relative paths and must therefore be started from its own folder.

**CPFF.** The notebook reproduces four results of the paper and prints every reproduced value next to the value reported
in the paper. It runs in about five minutes on a laptop CPU.

```bash
cd CPFF
jupyter notebook demo.ipynb
```

**MDCP.** The notebook applies Multi-Dimensional Conformal Prediction to the stored outputs of a seven-head ResNet-50 on
CIFAR-100 and compares the prediction-set sizes obtained with one, two, four and seven heads.

```bash
cd MDCP
jupyter notebook demo.ipynb
```

To execute a notebook without opening it, replace `jupyter notebook demo.ipynb` with
`jupyter nbconvert --to notebook --execute --inplace demo.ipynb`. The results are then saved into the notebook.

## Method overview

![Overview of the Conformal Prediction Fusion Framework](assets/main_figure.png)

Each conformal prediction method assigns a nonconformity score to every candidate label of a test point. Different
methods capture different aspects of predictive uncertainty, and no single method is the most efficient across all
datasets and models. CPFF combines a library of such methods in four steps.

1. **Axes.** Each method is evaluated on a common grid of candidates, the bins of a discretized regression target or the
   classes of a classification problem. Each method thereby becomes one axis of a shared nonconformity space.
2. **Denoising.** A projection fitted on one half of the calibration data retains the directions along which the scores
   of true labels separate from those of false candidates, and discards uninformative and redundant directions.
3. **Cells.** The projected space is partitioned into cells centered at the true-label points of the same half. Each cell
   is assigned a score that increases with its number of false candidates per true label.
4. **Calibration.** The fused score of a candidate is the mean cell score of its nearest cells. It is calibrated on the
   second half of the calibration data with standard split conformal prediction.

Since the fused score is a fixed function of the input and the candidate label when it is calibrated, the coverage
guarantee holds for every library of axes. MDCP is the special case in which the axes are the scores of several
classification heads trained on a shared backbone and no projection is applied.

## Citation

If you use this code, please cite the corresponding paper.

```bibtex
@inproceedings{tawachi2025mdcp,
  title     = {Multi-Dimensional Conformal Prediction},
  author    = {Tawachi, Yam and Laufer-Goldshtein, Bracha},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025}
}

@inproceedings{tawachi2027cpff,
  title     = {A Unified Framework for Combining Conformal Prediction Methods via Multidimensional Nonconformity},
  author    = {Tawachi, Yam and Laufer-Goldshtein, Bracha},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
