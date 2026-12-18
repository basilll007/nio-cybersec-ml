# Live demo: talk track (6–7 min)

## Before class (5 min, once)

```bash
bash demo/run_demo.sh          # macOS / Linux / Git Bash
demo\run_demo.bat              # Windows (cmd or PowerShell)
```

The launcher creates `.venv` if needed and installs the project pins plus `demo/requirements-demo.txt`. It runs
`demo/prepare.py` only if `demo/artifacts/bundle.pkl` is missing (about 1 min; the first run also downloads the
dataset). Then it opens Streamlit at http://localhost:8501. After prepare the app makes no network calls, so the
Wi-Fi can drop. On Intel Macs the launcher uses `demo/requirements-intel-mac.txt` (torch 2.2.2, NumPy 1.26).

Warm-up: click each live button once before you present (the first torch call is slower), then reload the page.
Every live tab has a **use precomputed** toggle: it shows the original run with an orange **CACHED** badge and a
**Re-run live** button. Green **LIVE** badges mark numbers computed on stage. Each table shows the live value next
to the **original run, seed 0** and **RESULTS.md (3 seeds)**.

Laptop-CPU timings (Intel i7, 4 cores): tab 1 < 0.5 s · tab 2 6–14 s · tab 3 about 12 s · tab 4 sliders < 0.5 s,
**Optimize 23–30 s**: keep talking while the curves animate.

---

## 0:00 – 0:45 · Framing (title bar)

"Memory-forensics malware detection on CIC-MalMem-2022: 58,596 Volatility memory dumps, 52 usable features. One
small MLP detector, used three ways: detect, audit what its released weights leak, and plan a containment policy
with the detector in the loop. Everything green on screen is computed right now on this laptop's CPU."

## 0:45 – 1:45 · Tab 1 Detector (A1)

- Click **Pick a random memory dump** two or three times. Point at the true label vs the two probability bar charts.
- "These dumps come from malware *binaries the detector never saw*: the group split keeps all ~10 dumps of one
  binary in one split."
- Turn on **Unseen malware type**, choose **Spyware**, click **Pick**. "This detector was trained without a single
  Spyware dump, and it still flags it." Point at the table: unseen Spyware TPR **0.993** (seed 0, live = original).
- Scroll to **Split honesty**: binary accuracy barely moves, but 4-class RF macro-F1 drops **0.813 → 0.774**.
  "Random splits flatter you on the hard task."

## 1:45 – 3:30 · Tab 2 Weights → data? (B1, live)

- "Suppose the defender publishes the trained weights. Can an auditor get the training data back?"
- Keep **P = 16, 300 iterations**, click **Run NIO primer** (about 12 s). While the loss curve drops: "Adam is
  optimising 16 fake rows so that 20 SGD steps on them reproduce the released weights; the gradient goes back
  through the whole unrolled training loop."
- Table 1: a twin trained on the **16 primer rows gets 0.984**, against **0.924 for 16 real rows** and **0.119 for
  noise**; all 40,868 rows give **0.994**. Live equals the original seed 0 exactly. (P = 2 gives 0.974.)
- DCR table: "Is a primer row closer to a training record than to a held-out one? Share **0.50**: a coin flip. Our
  positive control, near-copies of training rows, scores **0.89**, so the test can see memorisation. It finds none."
- "Primer rows sit about **8** units (median, P = 16) from any real record; real records sit **0.09** from each other." Point at
  the PCA: the X marks are off the data cloud, yet the malware-minus-benign direction matches at cosine **0.78**.
- Line to land: **"It leaks the structure, not the records."**

## 3:30 – 4:30 · Tab 3 Defense (B3, live)

- Set **σ = 2**, click **Train DP model + attack** (about 12 s).
- The orange star lands on the precomputed curve: released accuracy **0.981**, twin still **0.913**; membership
  inference AUC **0.51** (chance).
- "DP-style noise costs about one point of accuracy and protects *records*, but it does not stop someone from
  extracting the detector's *function*." If time: σ = 8 still gives a 0.976 twin.

## 4:30 – 6:15 · Tab 4 Containment policy (C1, live)

- Ransomware / known detector. Drag **x1 firewall** and **x2 response**: curves update instantly; the dashed line is
  the default policy [0.3, 0.4, 0.5] with peak **9.73%**.
- Click **Optimize with NIO** (23–30 s). While it animates: "The detector's real true- and false-positive rates
  sit inside a differentiable epidemic model. Adam picks firewall, automated response and alert threshold together.
  Loss = peak infection + deployment cost + cost of quarantining benign machines."
- Result: policy **(0.467, 0.552, 0.537)**, peak **9.73% → 1.07%**, and within a fraction of a percent of the
  9,261-point brute-force grid (checked live).
- Optional second run (another 25 s or so): **Spyware + weak callbacks-only detector** → firewall jumps to **0.92**.
  "Weaker detection, so the optimiser buys more firewall." The **q** slider shows the same effect (q = 0.1 → x1 0.99).

## 6:15 – 7:00 · Tab 5 Results + close

- The four headline tiles, then scroll the figure gallery (fig07 is the key figure).
- Close: "One detector, three uses: honest evaluation, a leakage audit showing structure-not-records, and a
  containment policy optimised end-to-end with the detector in the loop."

---

## Likely questions

**1. Why the group split? Isn't a random split standard?**
Each malware binary contributes about 10.1 memory dumps (2,887 binaries). With a random split, sibling dumps of
the same binary land in train and test, so the model is partly tested on things it has effectively seen. The group
split keeps every dump of a binary (identified by the SHA-256 in the filename) in one split, inside each family
stratum. Benign rows carry no binary identity, so each is its own group: that is a residual optimism we document.

**2. So can someone reconstruct the training data from released weights?**
Not individual records, in this setting. The distance-to-closest-record test cannot tell primer rows apart from
non-members (share 0.495, n = 378, p = 0.6), and the same test flags near-copies of training rows at p = 3e-32, so
it has power. What leaks is class structure: the malware-vs-benign direction (cosine 0.86 at P = 16) and the
detector's function. Caveat: our auditor knows θ₀ and the exact recipe (T = 20 full-batch SGD, lr 0.5): the Ch10
threat model, which is generous to the attacker.

**3. Is your DP defence real differential privacy?**
No. It is DP-SGD *style*: per-example clipping (C = 1), lot size 256, Gaussian noise σ·C. We do no privacy
accounting and claim no ε. Loss-based membership inference stays at chance (AUC 0.504–0.507) in every
configuration, with or without noise, while the primer still extracts a working twin.

**4. Are the SIR parameters realistic?**
β₀ = 0.5, the 0.8 firewall efficacy, λ, μ and q are illustrative assumptions, as in the Ch7 README, not measured
network properties. What is real is the detector: TPR(τ) and FPR(τ) come from its scores on held-out dumps. That is
why we sweep λ, μ (Pareto) and q instead of reporting a single "optimal" policy.

**5. Why gradient descent when a 3-D grid is cheap?**
For three knobs the grid is cheap, and we use it as a check: with the real known and leave-one-type-out detectors,
Adam is within +1.28% of the 21³ grid optimum in all 378 runs. NIO is what scales, for example to the 10-window
time-varying policy (21 parameters, 4.2% better). It is also local: with single-plugin detectors 187 of 1,701 runs
ended more than 1% above the grid. We report that as a negative result instead of hiding it with multi-start.

**(spare) Why does the NIO run on CPU?**
The tensors are tiny, so the GPU is kernel-launch-bound: about 2.4 s vs 5.5 s per 100 iterations on the RTX 5060.
The GPU was used for detector training and per-example DP gradients.
