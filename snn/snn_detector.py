"""Spiking-neural-network spoofing detector (pure NumPy, no PyTorch needed).

Network (per feature window, simulated for T time steps):
    input features x (standardised) --direct current encoding--> I = x W1 + b1
    hidden layer : leaky integrate-and-fire (LIF), reset by subtraction
                   v[t] = beta*v[t-1] + I - thr*s[t-1];  s[t] = 1 if v[t] > thr
    readout      : leaky (non-spiking) integrator, logit = mean_t o[t]
Training: back-propagation through time with a fast-sigmoid surrogate
gradient for the spike function (Neftci et al., "Surrogate gradient
learning in spiking neural networks").

Sub-commands
    synth     make a SYNTHETIC feature file to test the pipeline (no data)
    gradcheck verify the hand-written BPTT against numerical gradients
    train     train on features.npz (from extract_features.py), evaluate
    flags     run a trained model over a feature file and write the
              spoofFlags.mat read by postNavigation.m

IMPORTANT: results on `synth` data only show the code runs. They say nothing
about real spoofing.
"""
import argparse

import numpy as np
from scipy.io import savemat


# ----------------------------------------------------------------- model --
class SNN:
    def __init__(self, n_in, n_hid=32, T=25, beta=0.9, alpha=0.8, thr=1.0,
                 k=10.0, seed=0, smooth=False):
        rng = np.random.default_rng(seed)
        self.n_in, self.n_hid, self.T = n_in, n_hid, T
        self.beta, self.alpha, self.thr, self.k = beta, alpha, thr, k
        self.smooth = smooth  # smooth spikes: only for the gradient check
        self.p = dict(
            W1=rng.normal(0, 1.0 / np.sqrt(n_in), (n_in, n_hid)),
            b1=np.zeros(n_hid),
            W2=rng.normal(0, 1.0 / np.sqrt(n_hid), n_hid),
            b2=np.zeros(1),
        )
        # logit = sum_t c_t * (W2 . s_t) + b2 * sum(c); readout leak folded in
        c = np.array([sum(alpha ** (t - j) for t in range(j, T)) / T
                      for j in range(T)])
        self.c, self.sumc = c, c.sum()

    def _spike(self, v):
        u = v - self.thr
        if self.smooth:
            s = 1.0 / (1.0 + np.exp(-self.k * u))
            return s, self.k * s * (1 - s)
        s = (u > 0).astype(float)
        return s, 1.0 / (1.0 + self.k * np.abs(u)) ** 2  # fast sigmoid

    def forward(self, X):
        p = self.p
        I = X @ p["W1"] + p["b1"]
        B = X.shape[0]
        v = np.zeros((B, self.n_hid))
        s_prev = np.zeros((B, self.n_hid))
        logit = np.full(B, p["b2"][0] * self.sumc)
        S, G = [], []
        for t in range(self.T):
            v = self.beta * v + I - self.thr * s_prev
            s, g = self._spike(v)
            logit += self.c[t] * (s @ p["W2"])
            S.append(s); G.append(g)
            s_prev = s
        return logit, (X, S, G)

    def backward(self, cache, gl):
        """gl = dLoss/dlogit, shape (B,). Returns gradient dict."""
        X, S, G = cache
        p = self.p
        dW2 = np.zeros_like(p["W2"])
        dI = np.zeros((X.shape[0], self.n_hid))
        dv_next = np.zeros_like(dI)
        for t in range(self.T - 1, -1, -1):
            dW2 += self.c[t] * (S[t].T @ gl)
            r = (gl[:, None] * self.c[t]) * p["W2"][None, :]   # readout -> s_t
            ds = r - self.thr * dv_next                        # + reset path
            dv = ds * G[t] + self.beta * dv_next               # surrogate + leak
            dI += dv
            dv_next = dv
        return dict(W1=X.T @ dI, b1=dI.sum(0), W2=dW2,
                    b2=np.array([gl.sum() * self.sumc]))

    def predict_proba(self, X):
        z, _ = self.forward(X)
        return 1.0 / (1.0 + np.exp(-z))


def weighted_bce(model, X, y, w1, w0):
    z, cache = model.forward(X)
    p = 1.0 / (1.0 + np.exp(-z))
    eps = 1e-12
    loss = -np.mean(np.where(y == 1, w1 * np.log(p + eps), w0 * np.log(1 - p + eps)))
    gl = np.where(y == 1, -w1 * (1 - p), w0 * p) / len(y)
    return loss, gl, cache


# ------------------------------------------------------------- utilities --
def standardise_fit(X):
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd < 1e-9] = 1.0
    return mu, sd


def standardise(X, mu, sd):
    return np.clip((X - mu) / sd, -5, 5)


def time_split(d, train_frac=0.6, guard_windows=5):
    """Split by TIME (never random): within every channel and each class, the
    first `train_frac` of that class's windows (in time order) train, then a
    guard gap is skipped, the rest test. Avoids neighbouring overlapping
    windows landing on both sides."""
    ch, st, y = d["channel"], d["start_ms"], d["label"]
    tr = np.zeros(len(y), bool); te = np.zeros(len(y), bool)
    for c in np.unique(ch):
        for lab in (0, 1):
            idx = np.where((ch == c) & (y == lab))[0]
            idx = idx[np.argsort(st[idx])]
            n_tr = int(len(idx) * train_frac)
            tr[idx[:n_tr]] = True
            te[idx[n_tr + guard_windows:]] = True
    return tr, te


def debounce(pred, channel, start_ms, k=3, m=5):
    """Flag a window only if >= k of the last m windows of that channel were
    positive (causal). Cuts isolated false alarms at a small delay cost."""
    out = np.zeros_like(pred)
    for c in np.unique(channel):
        idx = np.where(channel == c)[0]
        idx = idx[np.argsort(start_ms[idx])]
        x = pred[idx].astype(int)
        cs = np.concatenate([[0], np.cumsum(x)])
        win = cs[np.arange(1, len(x) + 1)] - cs[np.maximum(np.arange(1, len(x) + 1) - m, 0)]
        out[idx] = (win >= k).astype(pred.dtype)
    return out


def metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return dict(acc=(tp + tn) / max(len(y), 1),
                detection_rate=tp / max(tp + fn, 1),
                false_alarm_rate=fp / max(fp + tn, 1), tp=tp, fn=fn, fp=fp, tn=tn)


def detection_delay_ms(d, pred_db):
    """Per channel: time from the first spoofed window to the first flagged
    window at/after it. Meaningful only on data the model was NOT trained on."""
    out = {}
    for c in np.unique(d["channel"]):
        idx = np.where(d["channel"] == c)[0]
        idx = idx[np.argsort(d["start_ms"][idx])]
        on = idx[d["label"][idx] == 1]
        if len(on) == 0:
            continue
        t0 = d["start_ms"][on[0]]
        hit = on[pred_db[on] == 1]
        out[int(d["prn"][idx[0]])] = (None if len(hit) == 0 else int(d["start_ms"][hit[0]] - t0))
    return out


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


# --------------------------------------------------------------- commands --
def cmd_synth(a):
    """Synthetic features: 8 features, correlated in time (AR(1)), spoofed
    segment shifted by `sep` standard deviations on a few features."""
    rng = np.random.default_rng(a.seed)
    names = ["cn0_dbhz", "e_over_p", "l_over_p", "dll_mean", "p_cv", "q_over_p",
             "dopp_slope_hz", "code_carr_div_hz"]
    mean = np.array([45, .5, .5, 0, .06, .05, .2, 0.0])
    sd = np.array([1.5, .05, .05, .04, .02, .02, .3, .15])
    shift = np.array([1, 1, -1, 1, 1, 0, 0, 1.0]) * a.sep
    win, hop = 20, 10
    n_win = (a.n_ms - win) // hop + 1
    X, ch, prn, st, lab = [], [], [], [], []
    for c in range(a.channels):
        z = np.zeros((n_win, 8)); e = rng.normal(size=(n_win, 8))
        for i in range(1, n_win):
            z[i] = 0.8 * z[i - 1] + 0.6 * e[i]
        starts = np.arange(n_win) * hop
        spoof = starts >= a.onset_s * 1000
        feat = mean + sd * (z + spoof[:, None] * shift)
        X.append(feat); ch += [c] * n_win; prn += [c + 3] * n_win
        st.append(starts); lab.append(spoof.astype(int))
    np.savez(a.out, X=np.vstack(X), channel=np.array(ch), prn=np.array(prn),
             start_ms=np.concatenate(st), label=np.concatenate(lab),
             win_ms=win, hop_ms=hop, feature_names=np.array(names),
             n_channels=a.channels, n_ms=a.n_ms)
    print(f"SYNTHETIC features ({a.sep} sd shift): {len(ch)} windows -> {a.out}")


def cmd_gradcheck(a):
    rng = np.random.default_rng(1)
    m = SNN(5, n_hid=7, T=8, smooth=True, seed=2)
    X = rng.normal(size=(6, 5)); y = rng.integers(0, 2, 6)
    w1, w0 = 1.3, 0.8
    _, gl, cache = weighted_bce(m, X, y, w1, w0)
    g = m.backward(cache, gl)
    worst = 0.0
    for name, arr in m.p.items():
        num = np.zeros_like(arr); it = np.nditer(arr, flags=["multi_index"])
        for _ in it:
            i = it.multi_index; old = arr[i]; h = 1e-5
            arr[i] = old + h; lp = weighted_bce(m, X, y, w1, w0)[0]
            arr[i] = old - h; lm = weighted_bce(m, X, y, w1, w0)[0]
            arr[i] = old; num[i] = (lp - lm) / (2 * h)
        err = np.max(np.abs(num - g[name]) / (np.abs(num) + np.abs(g[name]) + 1e-8))
        worst = max(worst, err)
        print(f"  {name}: max relative error {err:.2e}")
    print("gradcheck", "PASSED" if worst < 1e-4 else "FAILED")


def train(d, epochs, hidden, steps, lr, batch, seed, train_frac):
    tr, te = time_split(d, train_frac)
    mu, sd = standardise_fit(d["X"][tr])
    Xtr = standardise(d["X"][tr], mu, sd); ytr = d["label"][tr]
    n1, n0 = ytr.sum(), (1 - ytr).sum()
    w1, w0 = len(ytr) / (2 * max(n1, 1)), len(ytr) / (2 * max(n0, 1))
    model = SNN(Xtr.shape[1], hidden, steps, seed=seed)
    rng = np.random.default_rng(seed)
    m_ = {k: np.zeros_like(v) for k, v in model.p.items()}
    v_ = {k: np.zeros_like(v) for k, v in model.p.items()}
    step = 0
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(ytr)); tot = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss, gl, cache = weighted_bce(model, Xtr[b], ytr[b], w1, w0)
            g = model.backward(cache, gl); step += 1; tot += loss * len(b)
            for k in model.p:  # Adam
                m_[k] = 0.9 * m_[k] + 0.1 * g[k]; v_[k] = 0.999 * v_[k] + 0.001 * g[k] ** 2
                mh = m_[k] / (1 - 0.9 ** step); vh = v_[k] / (1 - 0.999 ** step)
                model.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        if ep == 1 or ep % max(epochs // 10, 1) == 0:
            print(f"  epoch {ep:3d}  train loss {tot / len(perm):.4f}")
    return model, mu, sd, tr, te


def evaluate(model, mu, sd, d, mask, label, k, m):
    X = standardise(d["X"][mask], mu, sd)
    pred = (model.predict_proba(X) > 0.5).astype(int)
    r = metrics(d["label"][mask], pred)
    sub = {kk: d[kk][mask] for kk in ("channel", "start_ms")}
    pdb = debounce(pred, sub["channel"], sub["start_ms"], k, m)
    rd = metrics(d["label"][mask], pdb)
    print(f"[{label}] raw       : acc {r['acc']:.3f}  detect {r['detection_rate']:.3f}  false-alarm {r['false_alarm_rate']:.3f}")
    print(f"[{label}] debounced : acc {rd['acc']:.3f}  detect {rd['detection_rate']:.3f}  false-alarm {rd['false_alarm_rate']:.3f}  ({k} of last {m})")
    return pred, pdb


def cmd_train(a):
    d = load_npz(a.features)
    assert "label" in d, "features file has no labels: extract with --onset-s"
    print(f"{len(d['X'])} windows, {d['X'].shape[1]} features, {d['label'].mean():.2%} spoofed")
    model, mu, sd, tr, te = train(d, a.epochs, a.hidden, a.steps, a.lr, a.batch, a.seed, a.train_frac)
    print("held-out windows from the SAME recording (later in time):")
    evaluate(model, mu, sd, d, te, "same-file test", a.k, a.m)
    if a.test:
        d2 = load_npz(a.test)
        allm = np.ones(len(d2["X"]), bool)
        print(f"different recording/scenario ({a.test}):")
        _, pdb = evaluate(model, mu, sd, d2, allm, "cross test", a.k, a.m)
        print("  detection delay per PRN [ms]:", detection_delay_ms(d2, pdb))
    np.savez(a.out, mu=mu, sd=sd, hidden=a.hidden, steps=a.steps,
             **{f"p_{k}": v for k, v in model.p.items()},
             feature_names=d["feature_names"])
    savemat(a.out.replace(".npz", ".mat"), dict(mu=mu, sd=sd, **{k: v for k, v in model.p.items()},
            beta=model.beta, alpha=model.alpha, thr=model.thr, steps=a.steps))
    print(f"model saved -> {a.out} (+ .mat copy of the weights for a MATLAB port)")


def load_model(path):
    z = np.load(path, allow_pickle=True)
    m = SNN(len(z["mu"]), int(z["hidden"]), int(z["steps"]))
    for k in m.p:
        m.p[k] = z[f"p_{k}"]
    return m, z["mu"], z["sd"]


def cmd_flags(a):
    d = load_npz(a.features)
    model, mu, sd = load_model(a.model)
    pred = (model.predict_proba(standardise(d["X"], mu, sd)) > 0.5).astype(int)
    pdb = debounce(pred, d["channel"], d["start_ms"], a.k, a.m)
    win, hop = int(d["win_ms"]), int(d["hop_ms"])
    flag = np.zeros((int(d["n_channels"]), int(d["n_ms"])), dtype=np.uint8)
    for c, s, f in zip(d["channel"], d["start_ms"], pdb):
        if f:  # decision is available at the window end -> flag its last `hop` ms
            flag[int(c), int(s) + win - hop: int(s) + win] = 1
    savemat(a.out, dict(spoofFlag=flag))
    print(f"spoofFlag {flag.shape} ({flag.mean():.1%} of channel-ms flagged) -> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth"); s.add_argument("out"); s.add_argument("--sep", type=float, default=1.0)
    s.add_argument("--channels", type=int, default=6); s.add_argument("--n-ms", type=int, default=60000)
    s.add_argument("--onset-s", type=float, default=30); s.add_argument("--seed", type=int, default=0)
    sub.add_parser("gradcheck")
    t = sub.add_parser("train"); t.add_argument("features"); t.add_argument("--out", default="model.npz")
    t.add_argument("--test", default=None, help="features of a different recording/scenario")
    t.add_argument("--epochs", type=int, default=40); t.add_argument("--hidden", type=int, default=32)
    t.add_argument("--steps", type=int, default=25); t.add_argument("--lr", type=float, default=5e-3)
    t.add_argument("--batch", type=int, default=128); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--train-frac", type=float, default=0.6)
    t.add_argument("--k", type=int, default=3); t.add_argument("--m", type=int, default=5)
    f = sub.add_parser("flags"); f.add_argument("features"); f.add_argument("model")
    f.add_argument("--out", default="spoofFlags.mat")
    f.add_argument("--k", type=int, default=3); f.add_argument("--m", type=int, default=5)
    a = ap.parse_args()
    {"synth": cmd_synth, "gradcheck": cmd_gradcheck, "train": cmd_train, "flags": cmd_flags}[a.cmd](a)
