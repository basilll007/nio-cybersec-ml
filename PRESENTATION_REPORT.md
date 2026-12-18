# NIO for Cyber Defense 


> **Project:** Neural Inverse Optimization (NIO) & Neural Input Optimization on Memory-Forensics Malware Detection**Dataset:** CIC-MalMem-2022 (`58,596` Volatility memory dumps, `55` features, `2,887` malware binaries + benign)**Tracks:**
>
> 1. **Detector (A1)** — Honest baselines, unseen malware generalization, and per-plugin signal
> 2. **Weights → Data? (B1)** — Neural Inverse Optimization (NIO) data-primer extraction & leakage audit
> 3. **Defense (B3)** — DP-SGD-style clipping/noise and weight decay privacy–utility trade-offs
> 4. **Containment Policy (C1)** — Neural Input Optimization through a differentiable SIR malware-spread simulator
> 5. **Results** — Key takeaways, numbers, and limitations

---

## 1 · Detector (A1)

### Goal & Setup

- **Question:** How good is a memory-forensics malware detector once you stop leaking binaries across train/test splits? Can it catch an *unseen* malware type? Which Volatility plugin carries the signal?
- **Dataset:** CIC-MalMem-2022 (`58,596` dumps, `55` features across 9 Volatility plugins, `2,887` malware binaries + benign).
- **Models:** Logistic Regression (`LR`), Random Forest (`RF`), and Multi-Layer Perceptron (`MLP`).
- **Split:**
  - *Random split* leaks multiple memory dumps from the same binary across train and test.
  - *Group split* keeps all dumps of a binary in one split.

### Key Findings

1. **Binary detection is saturated:**
   - Group-split MLP accuracy: **`0.9998 ± 0.0002`** (ROC-AUC **`1.0000 ± 0.0000`**).
   - RF: **`1.0000 ± 0.0001`**, LR: **`0.9994 ± 0.0001`**.
2. **4-class type identification is the real challenge:**
   - Keeping all dumps of a binary in one split drops RF macro-F1 from **`0.8131 ± 0.0074`** (random) → **`0.7738 ± 0.0097`** (group).
   - Group-split 4-class accuracy: RF `0.8488 ± 0.0057`, MLP `0.7686 ± 0.0098`, LR `0.7494 ± 0.0054`.
3. **Unseen malware type (Leave-One-Type-Out, LOTO):**
   - Trained on Benign + 2 malware types, tested on the unseen 3rd type (threshold `0.5`).
   - MLP unseen-type TPR:
     - **Ransomware:** `0.9995 ± 0.0007`
     - **Spyware:** `0.9953 ± 0.0034`
     - **Trojan:** `0.9998 ± 0.0003`
   - *Caveat:* Benign class comes from one VM's normal behavior, making it trivially separable; LOTO generalization here is an upper bound.
4. **Which Volatility plugin carries the signal?**
   - **5 of 9 single plugins** reach ROC-AUC ≥ `0.999` alone: `pslist` (`1.0000`), `ldrmodules` (`0.9999`), `handles` (`0.9999`), `svcscan` (`0.9999`), `dlllist` (`0.9998`).
   - `malfind` (`0.9908`), `psxview` (`0.9218`), `callbacks` (`0.8741` — used as the **weak detector** in C1), `modules` (`0.5190`, near chance).
   - **Top permutation importances (4-class, group split):** `handles.nfile` (RF ΔmacroF1 `0.0444`), `handles.nsection` (MLP ΔmacroF1 `0.0586`), `handles.nsemaphore`, `ldrmodules.not_in_mem`.

---

## 2 · Weights → Data? (B1)

### Goal & Setup

- **Question:** If a defender *releases* the detector's weights ($\theta_{\text{ref}}$), can an auditor reconstruct its training data using a learned **data primer** (Neural Inverse Optimization, Ch10)? Does it leak *individual records* or only *population structure*?
- **Method:** Optimize a tiny synthetic dataset ($P \in \{2, 4, 8, 16, 32, 64\}$ rows) so that $T = 20$ unrolled SGD steps from $\theta_0$ on the primer reproduce the released weights $\theta_{\text{ref}}$.

### Key Findings

1. **A tiny synthetic primer retrains the detector:**
   - At **$P = 2$** rows: NIO primer twin reaches **`0.985 ± 0.007`** test accuracy (full data: `0.996 ± 0.001`), vs **`0.918 ± 0.036`** for 2 random real rows and **`0.362 ± 0.248`** for Gaussian noise.
   - At **$P = 16$** rows: NIO primer reaches **`0.989 ± 0.004`** (ROC-AUC `0.9960 ± 0.0014`) vs `0.966 ± 0.030` for 16 random real rows.
   - Outperforms same-size random real subsets at **6/6** primer sizes ($P = 2$ to $64$).
2. **It leaks *structure*, not *records*:**
   - **Distance-to-Closest-Record (DCR) membership test:** Primer rows sit **`6.71`** (median) from their nearest real record (vs `0.109` between real records).
   - Share closer to train: **`0.495`** ($n = 378$, binomial $p = 0.6$, Wilcoxon $p = 0.66$) — indistinguishable from non-members. (Positive control with near-copies scores `0.922`, $p = 3.4 \times 10^{-32}$.)
   - **Structure recovery:** The primer's `(malware − benign)` class-mean direction matches the real training data with cosine similarity **`0.86 ± 0.06`** at $P = 16$ and **`12.3 ± 1.2`** overlap on the top-15 discriminative features (`1.00` sign agreement).
3. **Training cost:**
   - NIO takes **`7.0 s`** (300 outer iterations, CPU) vs **`0.331 s`** for $T = 20$ reference SGD steps (~**21×** slower). It does **not** reduce total training cost.

---

## 3 · Defense (B3)

### Goal & Setup

- **Question:** Do DP-SGD-style per-example clipping/noise ($\sigma \in \{0, 0.5, 1, 2, 4, 8\}$) or weight decay ($\text{wd} \in \{0.01, 0.03, 0.1\}$) stop primer extraction, and at what accuracy cost?

### Key Findings ($P = 16$)

1. **DP-style clipping & noise:**
   - **Utility cost:** Released-model accuracy drops by ~1.0 point (`0.9958 ± 0.0010` → `0.9858 ± 0.0033` at $\sigma = 2$), mostly from clipping and lot sampling rather than $\sigma$.
   - **Weight-matching error rises:** `0.152 ± 0.082` (undefended) → `0.378 ± 0.209` ($\sigma = 2$) → `0.722 ± 0.033` ($\sigma = 8$), because the attacker's assumed full-batch recipe no longer matches.
   - **Primer usefulness stays high:** Twin accuracy is **`0.963 ± 0.035`** at $\sigma = 2$ and **`0.977 ± 0.005`** at $\sigma = 8$.
2. **Weight decay:**
   - Only fools a *naive* attacker (`rel. weight error` `0.727 ± 0.061` at $\text{wd} = 0.1$).
   - An attacker who *knows* `wd` matches **better** than with no defense (`0.050 ± 0.047` weight error, twin accuracy **`0.988 ± 0.002`**).
3. **Why defenses don't stop NIO:**
   - Loss-based Membership Inference Attack (MIA) stays at chance (**AUC `0.504–0.507`**) in every configuration.
   - `0 / 26` pooled DCR tests survive Bonferroni correction ($\alpha = 0.0019$).
   - DP and weight decay target *record-level* membership, which wasn't leaking; they cannot hide the *population-level* decision structure that NIO extracts.

---

## 4 · Containment Policy (C1)

### Goal & Setup

- **Question:** Given a trained detector, what firewall ($x_1$), automated-response ($x_2$), and alert-threshold ($x_3 = \tau$) policy minimizes peak infection in a differentiable **SIR malware-spread model** (Ch7)? How does a weaker detector change the optimal policy?
- **Method:** Neural Input Optimization (Adam through the differentiable SIR simulator), verified against a $21^3$ brute-force grid.
- **Main run parameters:** $\lambda = 0.05$ (deployment cost weight), $\mu = 0.5$ (false-quarantine cost weight); default Ch7 manual policy is $(x_1=0.3, x_2=0.4, \tau=0.5)$.

### Key Findings

1. **Massive reduction in peak infection:**
   - Cuts peak infection from **`9.74%`** (Ch7 default policy) down to **`1.071%`** (all-feature known-type and LOTO detectors).
   - Optimal policy (Spyware): `x₁ = 0.468`, `x₂ = 0.551`, `τ = 0.493` (known) vs `0.471, 0.552, τ = 0.477` (LOTO).
2. **Brute-force grid verification:**
   - On known-type and LOTO detectors, Adam lands within `+1.28%` of the $21^3$ grid optimum in all `378` runs (median **`-0.51%`**, i.e., slightly *better* than the discrete grid).
   - On single-plugin detectors, `187 / 1,701` runs ended $>1\%$ above the grid optimum (mostly `modules`-only, plus occasional local-basin stalls up to `+23.66%` on `callbacks`-only). Single-start gradient descent is local, so grid verification is essential.
3. **Weaker detector → buy firewall ($x_1$):**
   - With `callbacks`-only (AUC `0.8747`): optimal policy shifts to `x₁ = 0.843`, `x₂ = 0.482`, `τ = 0.788` (peak infection `1.062%`, vs `11.6%–14.5%` under default policy).
   - Under hypothetical TPR degradation ($q \cdot \text{TPR}(\tau)$): `x₁` rises from **`0.468`** ($q=1.0$) → **`0.824`** ($q=0.5$) → **`0.990`** ($q=0.1$).
4. **Time-varying policy (10 windows):**
   - Improves the objective by **`5.43–5.46%`** (known/LOTO) and **`1.13–1.15%`** (`callbacks`-only) over the best fixed policy.

---

## 5 · Results Summary

| Track                           | Core Question               | Key Quantitative Result                                                                                                                       | Takeaway                                                                             |
| ------------------------------- | --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| **A1 · Detector**        | Honest split & unseen types | Binary MLP acc **`0.9998`**; 4-class RF F1 `0.813` → **`0.774`** (group); LOTO TPR **`0.9953–0.9998`**            | Binary is saturated; type attribution & `handles.*` features are the real signal   |
| **B1 · Weights → Data** | NIO primer extraction       | **`0.985`** acc with $P=2$, **`0.989`** with $P=16$; DCR share **`0.495`** ($p=0.6$); cosine **`0.86`** | Leaks *population structure*, not *individual records*; costs 21× reference SGD |
| **B3 · Defense**         | DP-SGD & weight decay       | DP $\sigma=2$: model **`0.9858`**, twin **`0.963`**; `wd=0.1` (known): twin **`0.988`**                           | Record-level defenses don't stop NIO from extracting decision structure              |
| **C1 · Containment**     | SIR policy optimization     | Peak infection **`9.74%` → `1.071%`**; weaker TPR shifts $x_1$ `0.468` → **`0.990`**                                  | Differentiable SIR finds optimal policy; weaker detectors force heavy firewalling    |
