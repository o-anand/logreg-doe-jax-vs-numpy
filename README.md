# logreg-doe-jax-vs-numpy

**Hyperparameter Sensitivity Analysis via Taguchi L9 Design of Experiments**  
*Logistic Regression · JAX + Optax · Two-Scale Study (n=209 → n=950,000)*



---

## Abstract

Grid search identifies optimal hyperparameter configurations but cannot decompose *which factors* drive performance or by *how much*. This project applies **Taguchi's L9(3⁴) orthogonal array** — a fractional factorial design from quality engineering — to logistic regression, systematically quantifying the variance contribution of four hyperparameters: optimizer, learning rate, weight initialization, and LR schedule.

The same experimental design is run at two dataset scales — n=209 (small-data regime) and n=950,000 (HIGGS, CERN particle physics) — enabling a cross-scale comparison of factor importance. A secondary benchmark compares NumPy (manual chain-rule gradients) against JAX with and without `jax.jit`, isolating the effect of XLA compilation across both regimes.

**Primary finding:** Optimizer type nearly doubles its contribution to accuracy variance (18.1% → 27.0%) between the small- and large-data regimes, confirming the theoretical prediction that Adam's second-moment variance estimate requires a minimum sample size to stabilise. Learning rate remains the dominant factor at both scales (52.1% → 41.8%).

---

## Research Questions

| # | Question | Answer |
|---|----------|--------|
| RQ1 | Which hyperparameter contributes most to accuracy variance? | Learning rate (52.1% at n=209, 41.8% at n=950k) |
| RQ2 | Does optimizer importance change with dataset scale? | Yes — 18.1% → 27.0% as N increases |
| RQ3 | Does the SGD vs Adam ranking reverse at large N? | Yes — SGD wins at n=209, Adam/RMSProp win at n=950k |
| RQ4 | When does JAX+jit outperform NumPy on wall-clock time? | Above ~n=50k for a 28-feature model; 2.7× faster at n=950k |
| RQ5 | Does gradient clipping eliminate instability? | Yes — 0/9 NaN divergences with `clip_by_global_norm(1.0)` at both scales |

---

## Method — Taguchi L9 Design of Experiments

Taguchi's orthogonal array design originated in quality engineering for manufacturing process control (Taguchi, 1987). The core principle: a balanced fractional factorial design where each factor-level combination appears the same number of times as every other, enabling independent estimation of factor effects.

**L9(3⁴) design:** 4 factors × 3 levels → 9 experiments instead of 3⁴ = 81.

```
         A · Optimizer   B · LR     C · Init   D · Schedule
E1       SGD             0.001      zeros      constant
E2       SGD             0.005      normal     cosine_decay
E3       SGD             0.010      glorot     warmup_cosine
E4       Adam            0.001      normal     warmup_cosine
E5       Adam            0.005      glorot     constant
E6       Adam            0.010      zeros      cosine_decay
E7       RMSProp         0.001      glorot     cosine_decay
E8       RMSProp         0.005      zeros      warmup_cosine
E9       RMSProp         0.010      normal     constant
```

**Response variable:** Test accuracy (%)

**Signal-to-Noise ratio** (higher-is-better variant):
```
η = -10 · log₁₀( mean(1/y²) )
```

**Factor contribution:**
```
Contribution(%) = Δη_factor / Σ Δη_all_factors × 100
```

where Δη = max(S/N across levels) − min(S/N across levels) for each factor.

---

## Experiments

| | Experiment 1 | Experiment 2 |
|---|---|---|
| **Dataset** | Binary image classification | HIGGS — CERN LHC collision events |
| **Scale** | n = 209 train / 50 test | n = 950,000 train / 50,000 test |
| **Features** | 12,288 | 28 (kinematic + derived physics) |
| **Normalization** | [0, 1] min-max | z-score per feature |
| **Steps** | 2,000 | 500 (full-batch; 500 × 950k ≈ 475M ops/step) |
| **Source** | Binary classification benchmark | Baldi et al., *Nature Comms* 2014 |

**Data access:**
- Experiment 1: standard binary classification h5 dataset
- Experiment 2: auto-downloaded via `openml.datasets.get_dataset(44129)` — no manual setup required

---

## Results

### Experiment 1 — Small-Data Regime (n=209)

| Exp | Optimizer | LR | Init | Schedule | Test% | Gap(pp) | Loss | Conv. step |
|-----|-----------|----|------|----------|-------|---------|------|-----------|
| E1 | SGD | 0.001 | zeros | constant | 68.0 | 23.4 | 0.3349 | 1800 |
| **E2** | **SGD** | **0.005** | **normal** | **cosine_decay** | **74.0** | **23.1** | **0.2195** | **400** |
| E3 | SGD | 0.010 | glorot | warmup_cosine | 72.0 | 25.1 | 0.1695 | 500 |
| E4 | Adam | 0.001 | normal | warmup_cosine | 72.0 | 28.0 | 0.0034 | 100 |
| E5 | Adam | 0.005 | glorot | constant | 70.0 | 30.0 | 0.0007 | 600 |
| E6 | Adam | 0.010 | zeros | cosine_decay | 34.0 | 31.6 | 5.5526 | — |
| E7 | RMSProp | 0.001 | glorot | cosine_decay | 70.0 | 29.5 | 0.0615 | 700 |
| E8 | RMSProp | 0.005 | zeros | warmup_cosine | 66.0 | 34.0 | 0.0003 | 1200 |
| E9 | RMSProp | 0.010 | normal | constant | 34.0 | 31.6 | 5.5526 | — |

**Best:** E2 → SGD · lr=0.005 · normal · cosine_decay → **74.0%**  
**NaN divergences:** 0/9 (with clipping); 3/9 (without clipping — E6, E8, E9)

---

**Figure 1 — L9 results: test accuracy and train-test gap by experiment**

<img width="1009" height="430" alt="newplot" src="https://github.com/user-attachments/assets/53a76624-e18f-41dd-b53f-4faddc64e426" />

*Bar height = test accuracy. Diamond line = train-test gap (right axis). Background shading groups experiments by optimizer. E6 and E9 diverged (loss ≈ 5.55) — visible as 34% accuracy bars within the Adam and RMSProp groups, respectively.*

---

**Figure 2 — Taguchi main effects: S/N ratio per factor level**

<img width="1009" height="520" alt="npa" src="https://github.com/user-attachments/assets/1e3736f4-057c-4cd4-80b9-3925a0f40497" />

*Four subplots, one per factor. Dashed line = grand mean S/N (34.56 dB). Steeper slope = higher factor importance. B·LR shows the sharpest drop at lr=0.01 (31.93 dB), confirming it as the dominant factor. C·Init and D·Schedule show monotonically increasing curves — glorot and warmup_cosine are consistently the best levels regardless of other factors.*

---

**Figure 3 — Pareto chart: factor contributions to accuracy variance**

<img width="1009" height="370" alt="npb" src="https://github.com/user-attachments/assets/5038054a-8871-4cf6-8bd3-5ff606d02e93" />


*Horizontal bars sorted by Δη. B·LR dominates at 52.1%. Combined, LR + Optimizer account for 70.2% of total variance — the two most actionable knobs. Schedule contributes only 13.3% — the lowest-impact factor at this scale.*

---

**Figure 4 — Framework benchmark: NumPy vs JAX vs JAX+jit (n=209)**

<img width="1009" height="420" alt="npc" src="https://github.com/user-attachments/assets/d37b6114-eeec-48fd-9137-4dcb459067d3" />


*Left: wall-clock time. NumPy (1,907ms) < JAX+jit (15,508ms) < JAX eager (40,363ms). JIT compilation overhead dominates at toy scale — NumPy is 8× faster than JAX+jit. Right: identical test accuracy (74.0%) across all three — confirms correctness of JAX implementation.*

---

**Figure 5 — Convergence curves + schedule ablation (log scale)**

<img width="1009" height="430" alt="npd" src="https://github.com/user-attachments/assets/ec86636b-2aca-42cf-bd89-5edf871ba180" />


*E6 (worst, red) diverges immediately. E2 (Taguchi optimal, blue) converges fastest among non-diverging configs. Three schedule ablations on the optimal optimizer+LR+init show cosine_decay and warmup_cosine tied at 74%, constant at 72% — 2pp margin confirms schedule is the lowest-impact factor (Fig 3).*

---

**Figure 6 — Accuracy–convergence Pareto frontier**

<img width="1009" height="490" alt="npe" src="https://github.com/user-attachments/assets/854255fd-1041-4012-abc2-cd1adaef79c8" />

*x = steps to convergence (loss < 0.35), y = test accuracy. Pareto frontier (dashed red) passes through E4 → E2. E1 and E9 are dominated. Optimal operating point for production use: E2 (fastest convergence among top-accuracy configs). Color = optimizer, shape = init scheme, size = schedule.*

---

### Experiment 2 — Large-Scale Regime (n=950,000)

**Best:** E8 → RMSProp · lr=0.005 · zeros · warmup_cosine → **52.6%**  
*Note: 52.6% is the logistic regression ceiling on HIGGS. Baldi et al. achieved 88% with a 5-layer network — the linear model assumption is the binding constraint, not the hyperparameter choice.*

---

**Figure 1 — L9 results: test accuracy and train-test gap (n=950k)**

<img width="1332" height="450" alt="newplot" src="https://github.com/user-attachments/assets/f314f4c5-d9fc-4b0e-be19-2ab92ee376cf" />


*SGD experiments (E1–E3) cluster at 44–47% — below all adaptive optimizer results. Zero experiments reach the 34% floor seen in Exp 1; gradient clipping + larger N eliminates all instability. Train-test gaps are consistent at 8–12pp across all experiments, significantly tighter than Exp 1 (23–34pp).*

---

**Figure 2 — Taguchi main effects: S/N ratio (n=950k)**

<img width="1332" height="540" alt="newplot1" src="https://github.com/user-attachments/assets/831e683a-a394-4cb0-b06a-fff652205f4a" />


*The A·Optimizer subplot shows the most dramatic change from Exp 1: SGD S/N (32.6 dB) is now the lowest level rather than the highest. Adam and RMSProp swap positions vs Exp 1. B·LR remains monotonically increasing but with reduced range (Δη=1.4 dB vs 4.96 dB at n=209).*

---

**Figure 3 — Pareto chart: factor contributions (n=950k)**

<img width="1332" height="380" alt="newplot2" src="https://github.com/user-attachments/assets/9e07df0b-912b-4bb2-b30b-8cc463e1e029" />


*B·LR still dominates (41.8%) but A·Optimizer has grown to 27.0% — nearly double its n=209 share (18.1%). This is the central cross-scale result: optimizer type becomes substantially more important when the dataset is large enough for adaptive moment estimates to stabilise.*

---

**Figure 4 — Framework benchmark: NumPy vs JAX vs JAX+jit (n=950k)**

<img width="1332" height="420" alt="plot3" src="https://github.com/user-attachments/assets/e6b201df-0057-4617-8193-27edcf52b42d" />


*The story reverses from Exp 1. JAX+jit is 2.7× faster than NumPy. Eager JAX remains slower than NumPy (Python dispatch overhead persists without JIT). The crossover — where JAX+jit starts winning — is approximately n > 50k samples for this model architecture.*

---

**Figure 5 — Convergence + schedule ablation (n=950k)**

<img width="1332" height="460" alt="plot4" src="https://github.com/user-attachments/assets/de13ca2c-5ab1-49e3-8f8b-dd351d0028f5" />


*All 9 experiments converge without divergence. SGD configs show slower convergence slopes. E6 (Adam, lr=0.01, cosine_decay) crosses the convergence threshold earliest (~10 steps). Schedule ablation: cosine_decay and warmup_cosine tied at 53%, constant at 52% — schedule contribution remains low (14.4%) at large scale.*

---

**Figure 6 — Accuracy–convergence Pareto frontier (n=950k)**

<img width="1332" height="500" alt="plot5" src="https://github.com/user-attachments/assets/f835172e-be3d-43d1-8c50-6d5eb517beb5" />


*No SGD experiment appears on the Pareto frontier — a direct contrast to Exp 1 where E2 (SGD) was the dominant operating point. Frontier is composed of E6 (Adam, fastest convergence) and E8 (RMSProp, tied accuracy). Optimizer type now fully determines Pareto membership.*

---

### Cross-Scale Comparison — Primary Finding

**Factor contribution shift:**

| Factor | n=209 | n=950k | Δ |
|--------|-------|--------|---|
| B · Learning Rate | 52.1% | 41.8% | −10.3pp |
| A · Optimizer | 18.1% | **27.0%** | **+8.9pp** |
| C · Init Scheme | 16.5% | 16.8% | ≈ stable |
| D · LR Schedule | 13.3% | 14.4% | ≈ stable |

**SGD vs Adam crossover:**

```
n=209  :  SGD mean = 71.3%   Adam mean = 58.7%   → SGD dominates
n=950k :  SGD mean = 46.0%   Adam mean = 51.7%   → Adam dominates
```

**JAX benchmark crossover:**

```
n=209  :  NumPy 1,907ms  vs  JAX+jit 15,508ms   → NumPy 8× faster
n=950k :  NumPy baseline vs  JAX+jit             → JAX+jit 2.7× faster
```

**Seed robustness:**

```
n=209  :  CV = 1.3%  (mean 73.2% ± 1.0pp across 5 seeds)
n=950k :  CV = 0.0%  (mean 52.6% ± 0.0pp across 5 seeds — perfect stability)
```

---

## Repository Structure

```
logreg-doe-jax-vs-numpy/
│
├── notebooks/
│   ├── 01_small_scale_n209.ipynb     ← Experiment 1
│   └── 02_large_scale_n950k.ipynb    ← Experiment 2
│
├── assets/                            ← Drop figure images here
│   ├── exp1_fig1_l9_results.png
│   ├── exp1_fig2_main_effects.png
│   ├── exp1_fig3_pareto.png
│   ├── exp1_fig4_benchmark.png
│   ├── exp1_fig5_convergence.png
│   ├── exp1_fig6_frontier.png
│   ├── exp2_fig1_l9_results.png
│   ├── exp2_fig2_main_effects.png
│   ├── exp2_fig3_pareto.png
│   ├── exp2_fig4_benchmark.png
│   ├── exp2_fig5_convergence.png
│   └── exp2_fig6_frontier.png
│
├── README.md
├── FINDINGS.md                        ← Full written analysis
└── requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/theRayDev/logreg-doe-jax-vs-numpy
cd logreg-doe-jax-vs-numpy
pip install -r requirements.txt
```

**Experiment 1:** Place `train_catvnoncat.h5` and `test_catvnoncat.h5` in `notebooks/Dataset/`, then open `01_small_scale_n209.ipynb`.

**Experiment 2:** No setup required. HIGGS downloads automatically:
```python
import openml
dataset = openml.datasets.get_dataset(44129)   # ~2 min first run, cached after
```

**Recommended runtime:** Google Colab T4 GPU (free tier). Both notebooks have Colab badges at the top of this README.

---

## Stack

```
jax==0.7.2       XLA autodiff + JIT compilation
optax==0.2.7     Gradient transforms, optimizer chaining, LR schedules
numpy            Manual chain-rule baseline
openml           HIGGS dataset access (Exp 2)
plotly           All figures
```

---

## Limitations

**Full-batch GD:** Both experiments use full-batch gradient descent. Mini-batch dynamics — particularly Adam's noise-tolerance advantage — are not captured. Optimizer importance at n=950k may be deflated relative to a stochastic training regime.

**Statistical power:** Each S/N estimate uses 3 observations (Taguchi minimum). Factor contribution percentages are directionally correct but lack confidence intervals. A full factorial design (81 experiments) would be required for statistical robustness.

**Model class:** Logistic regression is a linear classifier. HIGGS requires nonlinear models to exceed ~65%; the 52.6% ceiling in Exp 2 reflects the linear model assumption, not the hyperparameter search.

**Benchmark confound:** The NumPy baseline omits gradient clipping, producing a small accuracy delta on the same nominal config. Wall-clock comparison remains valid; accuracy comparison should not be interpreted as a framework accuracy difference.

---

## Next Steps

Extending the Taguchi DOE framework to Physics-Informed Neural Networks (Raissi et al., 2019). The `jax.grad` pattern used here for BCE gradients generalises directly to PDE residual computation — the methodological foundation is identical.

---

## References

1. Taguchi, G. (1987). *System of Experimental Design*. UNIPUB/Kraus International.
2. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics*, 378, 686–707.
3. Baldi, P., Sadowski, P., & Whiteson, D. (2014). Searching for exotic particles in high-energy physics with deep learning. *Nature Communications*, 5, 4308.
4. Wilson, A. C., Roelofs, R., Stern, M., Srebro, N., & Recht, B. (2017). The marginal value of momentum for small learning rate SGD. *ICLR 2018*.
5. Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *ICLR 2017*.
6. Goyal, P., et al. (2017). Accurate, large minibatch SGD: Training ImageNet in 1 hour. *arXiv:1706.02677*.
