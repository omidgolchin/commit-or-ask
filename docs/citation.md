# How to cite commit-or-ask

Cite the software, and cite the method you actually used. This
library is a priced, drop-in implementation layer over established
ideas; the per-method table below says which prior work each door
stands on, so a paper using one door credits the right source
instead of only this package.

## Software

```bibtex
@software{golchin_commit_or_ask_2026,
  author  = {Golchin, Omid},
  title   = {commit-or-ask: a priced commit-or-ask gate between
             candidate scores and acting on them},
  version = {0.10.0},
  year    = {2026},
  url     = {https://github.com/omidgolchin/commit-or-ask},
  license = {MIT}
}
```

Version note: 0.10.0 is the current release, recorded in
`CITATION.cff` and published on PyPI. Code installed from the git
default branch may include unreleased changes on top of 0.10.0 — if
you used those, cite the version above **and** the exact commit you
ran (the install section of the README shows how to pin one), so
the result is reproducible.

## Per-method citations

| What you used | Cite this (in addition to the software) |
|---|---|
| Core priced gate, budget/target doors, risk–coverage | Chow (1970); El-Yaniv & Wiener (2010); Geifman & El-Yaniv (2017) |
| Certified selective-risk ceiling (SGR contrast) | Geifman & El-Yaniv (2017), SGR |
| Certified threshold / CRC expectation ceiling (assurance bundle) | Angelopoulos et al. (2025), Learn then Test; Angelopoulos et al. (2024), conformal risk control |
| Conformal coverage / risk guarantees beyond the named error metric (contrast) | Vovk, Gammerman & Shafer (2005); Angelopoulos & Bates (2023); Angelopoulos et al. (2024), conformal risk control; Angelopoulos et al. (2025), Learn then Test |
| Ask-for-help planning with conformal sets | Ren et al. (2023), KnowNo |
| Clarification as a cost-sensitive robot decision | Ogbadu, Lukin & Matuszek (2026), Ask-to-Act |
| Ask-to-Act task/benchmark, RL fine-tuning to ask | Ramrakhya et al. (2025) — paper title "Grounding Multimodal LLMs to Embodied Agents that Ask for Help with Reinforcement Learning"; Ask-to-Act is the task name |
| Learning to defer (trained deferral; contrast) | Madras, Pitassi & Zemel (2018); Mozannar & Sontag (2020) |
| Score-free agreement / self-consistency | Wang et al. (2023) |
| Temperature scaling, ECE | Guo, Pleiss, Sun & Weinberger (2017) |
| Platt / beta / isotonic recalibration | Platt (1999); Kull, Silva Filho & Flach (2017), beta calibration; Zadrozny & Elkan (2002), isotonic |
| AURC / excess AURC | Geifman & El-Yaniv (2017), risk-coverage |
| Screening EVPI/EVSI, value of information | Raiffa & Schlaifer (1961); Howard (1966) |
| Bayesian-optimisation bridge (BoTorch / Ax posteriors) | Balandat et al. (2020), BoTorch; Olson et al. (2025), Ax |
| AUROC intervals at large n (DeLong variance) | DeLong, DeLong & Clarke-Pearson (1988) |
| Referral sensitivity floor (exact binomial bound) | Clopper & Pearson (1934) |
| Requirements text-defect scan | INCOSE Guide to Writing Requirements, Version 4 (2023); ISO/IEC/IEEE 29148:2018 |
| Operator ask-rate capacity anchor | EEMUA Publication 191; ANSI/ISA-18.2 (alarm-management benchmarks; see `action.md` for the qualifiers) |

## References

- Angelopoulos, A. N. & Bates, S. (2023). A Gentle Introduction to
  Conformal Prediction and Distribution-Free Uncertainty
  Quantification. *Foundations and Trends in Machine Learning*.
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L. & Schuster, T.
  (2024). Conformal Risk Control. *ICLR 2024*.
- Angelopoulos, A. N. et al. (2025). Learn then Test: Calibrating
  Predictive Algorithms to Achieve Risk Control. *Annals of Applied
  Statistics*.
- Balandat, M. et al. (2020). BoTorch: A Framework for Efficient
  Monte-Carlo Bayesian Optimization. *NeurIPS 2020*.
- Chow, C. K. (1970). On optimum recognition error and reject
  tradeoff. *IEEE Transactions on Information Theory*, 16(1), 41–46.
- Clopper, C. J. & Pearson, E. S. (1934). The use of confidence or
  fiducial limits illustrated in the case of the binomial.
  *Biometrika*, 26(4), 404–413.
- DeLong, E. R., DeLong, D. M. & Clarke-Pearson, D. L. (1988).
  Comparing the areas under two or more correlated receiver
  operating characteristic curves: a nonparametric approach.
  *Biometrics*, 44(3), 837–845.
- El-Yaniv, R. & Wiener, Y. (2010). On the foundations of noise-free
  selective classification. *Journal of Machine Learning Research*,
  11, 1605–1641.
- Geifman, Y. & El-Yaniv, R. (2017). Selective Classification for
  Deep Neural Networks. *NeurIPS 2017*.
- Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On
  Calibration of Modern Neural Networks. *ICML 2017* (PMLR 70).
- Howard, R. A. (1966). Information Value Theory. *IEEE
  Transactions on Systems Science and Cybernetics*, 2(1), 22–26.
- INCOSE (2023). *Guide to Writing Requirements* (GtWR), Version 4
  (INCOSE-TP-2010-006-04).
- ISO/IEC/IEEE 29148:2018. *Systems and software engineering — Life
  cycle processes — Requirements engineering*.
- Madras, D., Pitassi, T. & Zemel, R. (2018). Predict Responsibly:
  Improving Fairness and Accuracy by Learning to Defer. *NeurIPS
  2018*.
- Mozannar, H. & Sontag, D. (2020). Consistent Estimators for
  Learning to Defer to an Expert. *ICML 2020* (PMLR 119), 7076–7087.
- Ogbadu, E. A., Lukin, S. & Matuszek, C. (2026). Ask-to-Act:
  Learning when Robots Should Clarify Ambiguous Grounded
  Instructions. *IEEE RO-MAN 2026*.
- Olson, M. et al. (2025). Ax: A Platform for Adaptive
  Experimentation. *AutoML 2025*.
- Kull, M., Silva Filho, T. M. & Flach, P. (2017). Beta
  calibration: a well-founded and easily implemented
  improvement on logistic calibration for binary classifiers.
  AISTATS 2017.
- Zadrozny, B. & Elkan, C. (2002). Transforming classifier
  scores into accurate multiclass probability estimates.
  KDD 2002.
- Platt, J. C. (1999). Probabilistic outputs for support vector
  machines and comparisons to regularized likelihood methods. In
  *Advances in Large Margin Classifiers*.
- Raiffa, H. & Schlaifer, R. (1961). *Applied Statistical Decision
  Theory*. Harvard University.
- Ramrakhya, R. et al. (2025). Grounding Multimodal LLMs to
  Embodied Agents that Ask for Help with Reinforcement Learning.
  arXiv:2504.00907. (Introduces the Ask-to-Act task/benchmark.)
- Ren, A. Z. et al. (2023). Robots That Ask For Help: Uncertainty
  Alignment for Large Language Model Planners. *CoRL 2023*.
- Vovk, V., Gammerman, A. & Shafer, G. (2005). *Algorithmic
  Learning in a Random World*. Springer.
- Wang, X. et al. (2023). Self-Consistency Improves Chain of
  Thought Reasoning in Language Models. *ICLR 2023*.
