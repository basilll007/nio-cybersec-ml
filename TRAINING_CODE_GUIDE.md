# Training & Optimization Code Walkthrough (Professor Presentation Guide)

This guide maps **every place where training or optimization happens** in the repository, gives you **terminal commands** to print and flag the exact code segments live during your explanation, and explains what each segment does step by step.

---

## Quick Map: Where Does Training Happen?

| Track | What is Being Trained / Optimized? | Core Implementation File | Driver Script |
|---|---|---|---|
| **Model Architecture** | 3-layer MLP (`52 → 64 → 32 → k`) | `src/models.py` (L9–L29) | Used by A1, B1, B3 |
| **A1 · Detector Training** | Standard supervised training (Adam + early stopping for MLP; sklearn LR & RF) | `src/train.py` (L22–L99) | `scripts/01_baselines_malmem.py` |
| **B1 · NIO Inverse (Primer)** | Optimizing a tiny synthetic dataset (`Primer.x`) so $T$ unrolled SGD steps match $\theta_{\text{ref}}$ | `src/nio_inverse.py` (L31–L46, L91–L153) | `scripts/03_primer_malmem.py` |
| **B3 · Defended Training** | DP-SGD-style per-example clipping + Gaussian noise, and Weight Decay SGD | `src/nio_inverse.py` (L49–L88) | `scripts/05_primer_defense.py` |
| **C1 · NIO Input (Policy)** | Optimizing defense policy $(x_1, x_2, \tau)$ through a differentiable SIR simulator | `src/nio_input.py` (L67–L103, L131–L169) & `src/sir.py` (L13–L31) | `scripts/06_policy_malware.py` |

---

## 1. Model Architecture (`src/models.py`)

### Command to show this segment in terminal
```bash
nl -ba src/models.py | sed -n '9,29p'
```

### What the code does (annotated)
```python
# [FLAG 1A] Neural network architecture: Input (52 features) -> 64 -> ReLU -> 32 -> ReLU -> k classes
class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: tuple = (64, 32)):
        super().__init__()
        dims = (in_dim, *hidden)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], out_dim))
        self.net = nn.Sequential(*layers)

# [FLAG 1B] Deterministic initialization: same seed always gives the exact same starting weights theta_0
# (Critical for B1/B3 so the reference model and NIO twin start from the identical theta_0)
def make_mlp(in_dim: int, out_dim: int, seed: int, device=None) -> MLP:
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    m = MLP(in_dim, out_dim)
    torch.random.set_rng_state(state)
    return m.to(device) if device is not None else m
```

---

## 2. Part A1 — Baseline Detector Training (`src/train.py`)

### Commands to show & run this segment
```bash
# Inspect the PyTorch MLP training loop (lines 33-68)
nl -ba src/train.py | sed -n '33,68p'

# Inspect where LR / RF / MLP are instantiated and fit (lines 82-99)
nl -ba src/train.py | sed -n '82,99p'

# Run Part A1 end-to-end
.venv/bin/python scripts/01_baselines_malmem.py
```

### What the code does (annotated)
```python
# [FLAG 2A] Setup: seed RNG, build MLP, create Adam optimizer (lr=1e-3, wd=1e-5)
def fit(self, X, y, X_val=None, y_val=None):
    set_seed(self.seed)
    self.model = make_mlp(X.shape[1], self.k, self.seed, self.device)
    opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg["lr"], weight_decay=self.cfg["weight_decay"])

    # [FLAG 2B] Epoch loop (up to 40 epochs, mini-batch size 512)
    for ep in range(self.cfg["epochs"]):
        self.model.train()
        perm = torch.randperm(n, generator=g).to(self.device)
        for i in range(0, n, self.cfg["batch_size"]):
            b = perm[i:i + self.cfg["batch_size"]]
            # Forward pass -> Cross-Entropy loss -> Backprop -> Adam update
            loss = F.cross_entropy(self.model(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()

        # [FLAG 2C] Validation & Early Stopping (patience = 6 epochs)
        if X_val is not None:
            self.model.eval()
            with torch.no_grad():
                vl = F.cross_entropy(self.model(Xv), yv).item()
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.cfg["patience"]:
                    break

    # [FLAG 2D] Restore the best validation checkpoint before returning
    if best_state is not None:
        self.model.load_state_dict(best_state)
```

- **How `scripts/01_baselines_malmem.py` calls it:**
  - Lines `49–76`: Trains `LR`, `RF`, and `MLP` on both `random` and `group` splits for `binary` and `4class` tasks, and saves MLP malware probability scores to `data/scores/known_seed*.csv` for Part C1.
  - Lines `79–90`: Runs **Leave-One-Type-Out (LOTO)** by masking out one malware type during training and testing detection on the unseen type.

---

## 3. Part B1 — Neural Inverse Optimization / Data Primer (`src/nio_inverse.py`)

This is the core of **Ch10 (Neural Inverse Optimization)**: instead of optimizing model weights directly, we optimize **synthetic input data** (`primer.x`) so that running $T$ steps of SGD on it reproduces the released weights $\theta_{\text{ref}}$.

### Commands to show & run this segment
```bash
# Inner loop: differentiable T-step SGD unroll (lines 31-46)
nl -ba src/nio_inverse.py | sed -n '31,46p'

# Loss function + learnable Primer class (lines 91-121)
nl -ba src/nio_inverse.py | sed -n '91,121p'

# Outer loop: Adam optimizing the primer (lines 124-153)
nl -ba src/nio_inverse.py | sed -n '124,153p'

# Run a quick smoke test of Part B1
.venv/bin/python scripts/03_primer_malmem.py --quick
```

### What the code does (annotated)
```python
# [FLAG 3A] INNER LOOP: Unroll T steps of full-batch SGD from theta_0 on data (X, Y)
# create_graph=True keeps the computation graph alive so gradients flow BACK into X and Y!
def sgd_unroll(model, theta0, X, Y, T, lr, create_graph=False, weight_decay=0.0):
    params = {n: p.detach().clone().requires_grad_(True) for n, p in theta0.items()}
    for _ in range(T):
        # Functional forward pass using current `params` dictionary
        loss = soft_ce(functional_call(model, params, (X,)), Y)
        # Compute gradients w.r.t. weights; create_graph=True enables higher-order differentiation
        grads = torch.autograd.grad(loss, tuple(params.values()), create_graph=create_graph)
        # Manual differentiable SGD step
        params = {n: p - lr * (g + weight_decay * p) for (n, p), g in zip(params.items(), grads)}
    return params

# [FLAG 3B] WEIGHT-MATCHING LOSS: Normalized MSE between twin weights and released weights theta_ref
# Divided by ||theta_ref - theta_0||^2 per layer so every layer contributes equally
def weight_match_loss(params, ref, theta0, normalize=True):
    total = 0.0
    for n in ref:
        mse = ((params[n] - ref[n]) ** 2).mean()
        if normalize:
            mse = mse / (((ref[n] - theta0[n]) ** 2).mean() + 1e-12)
        total = total + mse
    return total

# [FLAG 3C] OUTER LOOP: Optimize ONLY the primer (P synthetic rows) using Adam
def run_nio(model, theta0, theta_ref, d, k, P, T, lr_inner, iters=300, nio_lr=0.05, ...):
    primer = Primer(P, d, k, seed, learn_labels).to(device)      # P x d learnable tensor
    opt = torch.optim.Adam(primer.parameters(), lr=nio_lr)       # Adam updates primer.x, NOT model weights

    for it in range(iters):
        Y = primer.labels()
        # 1. Simulate training a twin from theta_0 on the synthetic primer for T steps
        params = sgd_unroll(model, theta0, primer.x, Y, T, lr_inner, create_graph=True)
        # 2. Measure how close the twin's final weights are to the released weights theta_ref
        loss = weight_match_loss(params, theta_ref, theta0, normalize=True)
        # 3. Backpropagate through all T SGD steps to update primer.x
        opt.zero_grad()
        loss.backward()
        opt.step()
```

---

## 4. Part B3 — Defended Reference Training: DP-SGD & Weight Decay (`src/nio_inverse.py`)

### Commands to show & run this segment
```bash
# Inspect train_reference() with DP-SGD clipping + noise (lines 49-88)
nl -ba src/nio_inverse.py | sed -n '49,88p'

# Inspect the informed weight-decay attacker in Part B3 (lines 38-53)
nl -ba scripts/05_primer_defense.py | sed -n '38,53p'

# Run a quick smoke test of Part B3
.venv/bin/python scripts/05_primer_defense.py --quick
```

### What the code does (annotated)
```python
# [FLAG 4A] Plain SGD vs DP-SGD-style reference training
def train_reference(model, theta0, X, y, k, T, lr, weight_decay=0.0, dp_sigma=None, clip_norm=1.0, lot_size=256):
    if dp_sigma is None:
        # Undefended or Weight-Decay-only reference model
        return sgd_unroll(model, theta0, X, Y, T, lr, create_graph=False, weight_decay=weight_decay)

    # [FLAG 4B] Per-example gradient computation via torch.func.vmap + grad
    per_ex_grad = vmap(grad(loss_one), in_dims=(None, 0, 0))

    for _ in range(T):
        # 1. Sample a random lot of `lot_size` (256) rows
        idx = torch.randperm(n, generator=g)[:lot_size].to(X.device)
        # 2. Compute one gradient vector per sample in the lot
        gs = per_ex_grad(params, X[idx], Y[idx])
        flat = torch.cat([gs[nm].reshape(lot_size, -1) for nm in names], dim=1)
        # 3. Clip each sample's L2 gradient norm to `clip_norm` (C = 1.0)
        norms = flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
        flat = flat * torch.clamp(clip_norm / norms, max=1.0)
        # 4. Sum clipped gradients and add Gaussian noise N(0, (dp_sigma * clip_norm)^2)
        summed = flat.sum(0)
        if dp_sigma > 0:
            summed = summed + dp_sigma * clip_norm * torch.randn(summed.shape, generator=g).to(X.device)
        # 5. Average over lot_size and apply the SGD update
        upd = summed / lot_size
```

---

## 5. Part C1 — Neural Input Optimization / SIR Policy (`src/nio_input.py` & `src/sir.py`)

Here, the model is **not** a neural network being trained—it is a **differentiable SIR epidemic simulator** (`src/sir.py`). We use Adam to optimize the defender's **control inputs** $x = (x_1\text{ firewall}, x_2\text{ response}, \tau\text{ alert threshold})$.

### Commands to show & run this segment
```bash
# Differentiable SIR simulator (lines 13-31)
nl -ba src/sir.py | sed -n '13,31p'

# Objective function & Adam policy optimization loop (lines 67-103)
nl -ba src/nio_input.py | sed -n '67,103p'

# Time-varying 10-window policy optimization (lines 131-169)
nl -ba src/nio_input.py | sed -n '131,169p'

# Run Part C1 end-to-end
.venv/bin/python scripts/06_policy_malware.py
```

### What the code does (annotated)
```python
# [FLAG 5A] Differentiable SIR Simulation (src/sir.py, lines 22-31)
# Unrolls 500 Euler steps (dt=0.1) so PyTorch can backpropagate peak infection back to (beta, gamma)
for t in range(steps):
    inf = b * S * I
    rec = g * I
    S = S - dt * inf
    I = I + dt * (inf - rec)
    R = R + dt * rec

# [FLAG 5B] Detector-in-the-loop Objective (src/nio_input.py, lines 67-80)
def objective(x, bank, idx, lam, mu, c, q=1.0):
    x1, x2, tau = x[:, 0], x[:, 1], x[:, 2]
    # Differentiable soft TPR & FPR using sigmoid((score - tau) / 0.02)
    tpr, fpr = bank.soft_rates(tau, c["temp"], idx)
    # Firewall reduces infection rate beta; detector + response increases recovery rate gamma
    beta, gamma = rates(x1, x2, tpr, c, q)
    _, I, _ = simulate(beta, gamma)
    peak = I.max(-1).values                         # Peak infected fraction
    deploy = x1 ** 2 + x2 ** 2                      # Cost of firewall + response
    fq = x2 * fpr                                   # Cost of false quarantines on benign hosts
    return peak + lam * deploy + mu * fq

# [FLAG 5C] Neural Input Optimization Loop (src/nio_input.py, lines 88-96)
z = torch.nn.Parameter(torch.full((B, 3), 0.0))     # Unconstrained logits
opt = torch.optim.Adam([z], lr=lr)                  # Optimize ONLY the policy inputs z
for _ in range(iters):
    x = torch.sigmoid(z)                            # Map z -> [0, 1]^3
    loss = objective(x, bank, idx, lam, mu, c, q)
    opt.zero_grad(); loss.sum().backward(); opt.step()
```

---

## One-Command Summary Check (Live Demo Cheat Sheet)

If your professor asks *"Show me all training/optimization loops across the project"* in one terminal command:
```bash
grep -nE "def (fit|sgd_unroll|train_reference|run_nio|optimize_fixed|optimize_time_varying|simulate)\(" src/*.py
```
