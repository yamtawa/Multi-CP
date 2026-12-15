# Conformal Prediction with Multidimensional Nonconformity

Official implementations of two papers that build conformal prediction sets from **several nonconformity scores at
once**, instead of committing to a single one:

| Folder | Paper | Task |
|---|---|---|
| [`MDCP/`](MDCP) | [Multi-Dimensional Conformal Prediction](https://openreview.net/forum?id=loDppyW7e2) (ICLR 2025) | Classification |
| [`CPFF/`](CPFF) | A Unified Framework for Combining Conformal Prediction Methods via Multidimensional Nonconformity (AAAI 2027), [supplementary material](CPFF/supplementary_material.pdf) | Regression and classification |

Each folder is self-contained: its own README, requirements, demo notebook and saved model outputs. Nothing needs to be
retrained to run the demos.

The supplementary material of the CPFF paper (technical appendices A to J, cited in the paper as "App. A" to "App. J")
is [`CPFF/supplementary_material.pdf`](CPFF/supplementary_material.pdf).

## The idea in one figure

![The CP fusion framework](assets/main_figure.png)

A conformal prediction method is, for every candidate label of a test point, a nonconformity score. Different methods
disagree about which candidates look plausible, and none of them is the most efficient everywhere. **CPFF** treats each
method as an **axis** of a shared multidimensional nonconformity space:

- **(a)** every method is rendered into a score curve over a common grid of candidates (the bins of a regression target,
  or the classes),
- **(b)** a projection, fitted on a held-out part of the calibration data, keeps the directions along which true labels
  separate from false candidates and filters out the rest,
- **(c)** the projected space is partitioned into cells around the true-label points, and each cell is scored by how
  many false candidates it attracts per true label, and
- **(d)** reading that cell score along the candidates of a test point, averaged over the nearest cells, gives a single
  one-dimensional score, which is calibrated with ordinary split conformal prediction.

Because the fused score is a fixed function of the test point and the candidate label, the finite-sample coverage
guarantee of split conformal prediction holds for any choice of axes. The same construction serves regression, where the
candidates are bins of a discretized target, and classification, where they are the classes.

**MDCP** is the special case in which the axes are the scores of several diverse classification heads trained on one
backbone, with no projection. **CPFF** generalizes it to any library of conformal methods: ensemble members, local
feature-space densities, Laplace-adjusted densities, classical classification scores, quantile regressors, or whatever
else is at hand, in any number, with the projection deciding what to keep.

## Layout

```
MDCP/                 Multi-Dimensional Conformal Prediction (ICLR 2025): code, demo notebook, CIFAR-100 and PathMNIST outputs
CPFF/                 CPFF: cpff.py (the method), demo.ipynb (four examples), saved regression outputs, the 41-axis library
                      and the supplementary material (supplementary_material.pdf)
assets/               the figure above
```

## Citing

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
