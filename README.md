# Natural Selection Is Empirical Risk Minimization

**R. Craig Stillwell** · Independent Researcher  
Prepared for submission to *Journal of Machine Learning Research*

---

## Abstract

Natural selection and machine learning training are not analogous processes. They are *the same* process—empirical risk minimization on a Fisher-information manifold under a capacity constraint—expressed in different empirical coordinates. The quantities evolutionary geneticists have measured for decades (V_A, h², N_e, **G**) are the exact functional counterparts of the quantities ML engineers care about most: Rademacher complexity, signal-to-noise ratio, training set size, and VC dimension.

This isomorphism is not metaphorical. It is provably geometric, and it yields a computable training stability threshold with demonstrated predictive power of r = 0.96 across nine independent validation datasets. We present four formal theorems establishing the correspondence, derive a real-time training diagnostic suite from evolutionary sample complexity theory, and validate all three quantitative predictions on CIFAR-10.

---

## Repository Contents

```
evograd_cifar10_experiments.py   Main experiments (CIFAR-10 validation)
fix_figure2.py                   Figure 2 generation utility
figures/                         Paper figures (PNG + PDF)
stillwell2026_natural_selection_erm.tex   Paper source (LaTeX / JMLR style)
stillwell2026_coverletter.tex    Cover letter source
stillwell2026.bib                Bibliography
jmlr2e.sty                       JMLR style file
jmlr-style/                      JMLR style directory
```

---

## Experiments

Two experiments are implemented in `evograd_cifar10_experiments.py`:

**Experiment 1 — Regime discrimination**  
The N_e*/N̂_e ratio discriminates selection-dominant from drift-dominant training regimes on CIFAR-10 (n = 500 vs. n = 5,000).

**Experiment 2 — Early heritability as a generalization predictor**  
Early ĥ² correlates with final generalization gap across a label-noise sweep on CIFAR-10 (n = 5,000).

### Requirements

```bash
pip install torch torchvision numpy scipy matplotlib
```

CIFAR-10 data is downloaded automatically via `torchvision` on first run.

### Running

```bash
python evograd_cifar10_experiments.py
```

Figures are saved to `./figures/`.

---

## Citation

```bibtex
@article{stillwell2026natural,
  title   = {Natural Selection Is Empirical Risk Minimization:
             A Unifying Framework for Training Stability,
             Sample Complexity, and Regime Collapse},
  author  = {Stillwell, R. Craig},
  journal = {Journal of Machine Learning Research},
  year    = {2026}
}
```

---

## License

MIT
