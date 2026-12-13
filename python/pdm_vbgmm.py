"""
pdm_vbgmm.py - Wang et al.'s Probability Density Map (PDM) from the detection
vectors vd of pdm_features.py.

Wang et al. (Sec. IV-A-2), three steps:
  Step 1  A VBGMM (variational Bayesian Gaussian mixture) is fitted to each of
          the 27 detection features, using AUTHENTIC (clean) samples only.
          K-means initialises the mixture; components whose weight is below a
          threshold are removed, so the number of components is chosen
          automatically.
  Step 2  For a sample vd, feature i: the fitted PDF p_i is sampled at M
          equally spaced points CENTRED ON vd_i. The sampling range is the
          width of the 95 % interval of p_i. The PDF is normalised (peak = 1).
  Step 3  The 27 rows of M values form PDM in R^{27 x M}.

So for a normal value the row shows (part of) the bump of the clean PDF; for a
value far in the tail the whole row is close to 0 - this is what the PDM
branch learns to reconstruct. Wang gives no value for M or the weight
threshold: ours are --m 32 and --prune 0.01 (change them if you like).

Each feature is first scaled robustly, z = (v - median) / IQR, so all 27
mixtures are fitted on similar numbers; the model stores this scaling.

Usage (in the python folder):
  python pdm_vbgmm.py fit   --train runs/vd_cleanStatic.npz [more clean .npz] --out pdm_model.json
  python pdm_vbgmm.py check --model pdm_model.json --vd runs/vd_test_PRN23.npz
  python pdm_vbgmm.py show  --model pdm_model.json --vd runs/vd_test_PRN23.npz --t 90 [--t2 200]

In other code:
  from pdm_vbgmm import PDMModel
  model = PDMModel.load("pdm_model.json")
  pdm = model.transform(vd)          # (N, 27, M) float32 in [0, 1]
"""

import argparse
import json
import warnings

import numpy as np
from scipy.stats import norm


class PDMModel:
    """Per-feature VBGMMs + the PDM construction (Wang Steps 1-3)."""

    def __init__(self, m=32, max_components=10, prune=0.01, conf=0.95,
                 max_fit_samples=20000, seed=0):
        self.m = int(m)
        self.max_components = int(max_components)
        self.prune = float(prune)
        self.conf = float(conf)
        self.max_fit_samples = int(max_fit_samples)
        self.seed = int(seed)
        self.features = []      # one dict per feature (see fit)
        self.names = []

    # ------------------------------------------------------------------ Step 1
    def fit(self, vd, names=None, verbose=True):
        """vd : (N, 27) clean detection vectors (rows with NaN are skipped)."""
        from sklearn.mixture import BayesianGaussianMixture
        vd = np.asarray(vd, np.float64)
        rng = np.random.default_rng(self.seed)
        self.names = list(names) if names is not None else [f"v{i+1}" for i in range(vd.shape[1])]
        self.features = []
        for i in range(vd.shape[1]):
            x = vd[:, i]
            x = x[np.isfinite(x)]
            if len(x) > self.max_fit_samples:
                x = rng.choice(x, self.max_fit_samples, replace=False)
            center = float(np.median(x))
            q25, q75 = np.percentile(x, [25, 75])
            scale = float(q75 - q25) or float(np.std(x)) or 1.0
            z = ((x - center) / scale)[:, None]

            gm = BayesianGaussianMixture(
                n_components=self.max_components,
                weight_concentration_prior_type="dirichlet_process",
                init_params="kmeans", max_iter=5000, n_init=1,
                random_state=self.seed)
            with warnings.catch_warnings():       # report convergence ourselves
                warnings.simplefilter("ignore")
                gm.fit(z)
            w = gm.weights_
            keep = w >= self.prune                     # remove negligible components
            if not keep.any():
                keep = w == w.max()
            w = w[keep] / w[keep].sum()
            mu = gm.means_[keep, 0]
            sd = np.sqrt(gm.covariances_[keep].reshape(-1))
            f = dict(center=center, scale=scale, weights=w.tolist(),
                     means=mu.tolist(), stds=sd.tolist(), n_fit=int(len(x)))
            lo, hi = self._quantiles(f, (1 - self.conf) / 2, (1 + self.conf) / 2)
            f["half_width"] = float((hi - lo) / 2)    # in z units
            f["peak"] = float(self._pdf_z(f, self._grid(f)).max())
            self.features.append(f)
            if verbose:
                print(f"{self.names[i]:48s} {len(w):2d} components kept "
                      f"(of {self.max_components}), 95% width {2*f['half_width']*scale:.4g}"
                      + ("" if gm.converged_ else "  (not fully converged)"))
        return self

    # ------------------------------------------------------------------ PDF
    @staticmethod
    def _pdf_z(f, z):
        """Mixture PDF in z units at the points z (any shape)."""
        z = np.asarray(z, np.float64)[..., None]
        w, mu, sd = (np.asarray(f[k]) for k in ("weights", "means", "stds"))
        return np.sum(w * norm.pdf(z, mu, sd), axis=-1)

    @staticmethod
    def _grid(f, n=4001):
        mu, sd = np.asarray(f["means"]), np.asarray(f["stds"])
        return np.linspace((mu - 6 * sd).min(), (mu + 6 * sd).max(), n)

    def _quantiles(self, f, *ps):
        g = self._grid(f)
        w, mu, sd = (np.asarray(f[k]) for k in ("weights", "means", "stds"))
        cdf = np.sum(w * norm.cdf(g[:, None], mu, sd), axis=1)
        return [float(np.interp(p, cdf, g)) for p in ps]

    def pdf(self, i, v):
        """Clean PDF of feature i at values v (original units)."""
        f = self.features[i]
        return self._pdf_z(f, (np.asarray(v) - f["center"]) / f["scale"]) / f["scale"]

    # ------------------------------------------------------------ Steps 2+3
    def transform(self, vd):
        """vd (N, 27) -> PDM (N, 27, M) float32 in [0, 1].
        Row i = clean PDF of feature i sampled at M points centred on vd_i
        over the 95 % width, divided by the PDF's peak. NaN features -> row 0."""
        vd = np.atleast_2d(np.asarray(vd, np.float64))
        n, d = vd.shape
        u = np.linspace(-1.0, 1.0, self.m)                 # relative positions
        out = np.zeros((n, d, self.m), np.float32)
        for i, f in enumerate(self.features):
            z = (vd[:, i] - f["center"]) / f["scale"]
            ok = np.isfinite(z)
            pts = z[ok, None] + f["half_width"] * u[None, :]
            out[ok, i, :] = self._pdf_z(f, pts) / f["peak"]
        return np.clip(out, 0.0, 1.0)

    # ------------------------------------------------------------------ I/O
    def save(self, path):
        with open(path, "w") as fh:
            json.dump(dict(m=self.m, max_components=self.max_components,
                           prune=self.prune, conf=self.conf, seed=self.seed,
                           names=self.names, features=self.features), fh, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        obj = cls(m=d["m"], max_components=d["max_components"], prune=d["prune"],
                  conf=d["conf"], seed=d.get("seed", 0))
        obj.names, obj.features = d["names"], d["features"]
        return obj


# =============================================================================
# Command line
# =============================================================================
def _load_vd(paths, valid_only=True):
    vds, names = [], None
    for p in paths:
        z = np.load(p, allow_pickle=False)
        vd = z["vd"]
        if valid_only:
            vd = vd[z["valid"]]
        vds.append(vd)
        names = [str(s) for s in z["names"]]
        print(f"{p}: {len(vd)} vectors (PRN {int(z['prn'])})")
    return np.concatenate(vds), names


def cmd_fit(a):
    vd, names = _load_vd(a.train)
    model = PDMModel(m=a.m, max_components=a.components, prune=a.prune)
    model.fit(vd, names)
    model.save(a.out)
    print(f"saved {a.out}")


def cmd_check(a):
    """How clean (or spoofed) vectors sit inside the fitted distributions."""
    model = PDMModel.load(a.model)
    z = np.load(a.vd)
    vd, t = z["vd"], z["file_time_s"]
    pdm = model.transform(vd)
    lo_p, hi_p = (1 - model.conf) / 2, (1 + model.conf) / 2
    print(f"{len(vd)} vectors, {t[0]:.1f}-{t[-1]:.1f} s; M = {model.m}")
    print(f"{'feature':48s} {'outside 95%':>11s} {'mean centre value':>18s}")
    for i, f in enumerate(model.features):
        lo, hi = model._quantiles(f, lo_p, hi_p)
        x = (vd[:, i] - f["center"]) / f["scale"]
        fin = np.isfinite(x)
        out = np.mean((x[fin] < lo) | (x[fin] > hi)) if fin.any() else np.nan
        print(f"{model.names[i]:48s} {100*out:10.1f}% "
              f"{pdm[fin, i, model.m // 2].mean() if fin.any() else np.nan:18.3f}")
    print("\nOn clean data about 5 % should be outside the 95 % range; "
          "the centre value is the normalised PDF at the sample itself (1 = mode).")


def cmd_show(a):
    import matplotlib.pyplot as plt
    model = PDMModel.load(a.model)
    z = np.load(a.vd)
    vd, t = z["vd"], z["file_time_s"]
    times = [a.t] + ([a.t2] if a.t2 is not None else [])
    fig, axs = plt.subplots(1, len(times), figsize=(5 * len(times), 6), squeeze=False)
    for ax, tt in zip(axs[0], times):
        n = int(np.argmin(np.abs(t - tt)))
        pdm = model.transform(vd[n:n + 1])[0]
        im = ax.imshow(pdm, aspect="auto", vmin=0, vmax=1, cmap="viridis",
                       extent=[-1, 1, 27.5, 0.5])
        ax.set_yticks(range(1, 28))
        ax.set_yticklabels([s.split()[0] for s in model.names], fontsize=7)
        ax.set_xlabel("position in the 95% window (0 = sample value)")
        ax.set_title(f"PDM at t = {t[n]:.2f} s")
    fig.colorbar(im, ax=axs[0].tolist(), shrink=0.8)

    # the fitted PDFs with a histogram of the given vectors
    fig2, axs2 = plt.subplots(9, 3, figsize=(14, 18))
    for i, ax in enumerate(axs2.T.ravel()):
        x = vd[:, i][np.isfinite(vd[:, i])]
        if len(x):
            lo, hi = np.percentile(x, [0.5, 99.5])
            ax.hist(x, bins=80, range=(lo, hi), density=True, alpha=0.5)
            g = np.linspace(lo, hi, 400)
            ax.plot(g, model.pdf(i, g), "r", lw=1)
        ax.set_title(model.names[i], fontsize=8)
        ax.tick_params(labelsize=7)
    fig2.suptitle("histogram of --vd (blue) and fitted clean VBGMM PDF (red)")
    fig2.tight_layout()
    plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit", help="fit the VBGMMs on clean detection vectors")
    p.add_argument("--train", nargs="+", required=True, help="clean vd .npz files")
    p.add_argument("--out", required=True, help="model .json")
    p.add_argument("--m", type=int, default=32, help="PDF samples per row (default 32)")
    p.add_argument("--components", type=int, default=10, help="max components (default 10)")
    p.add_argument("--prune", type=float, default=0.01,
                   help="drop components with weight below this (default 0.01)")
    p.set_defaults(func=cmd_fit)
    p = sub.add_parser("check", help="where vectors of a file fall in the clean PDFs")
    p.add_argument("--model", required=True)
    p.add_argument("--vd", required=True)
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("show", help="plot PDM image(s) and the fitted PDFs")
    p.add_argument("--model", required=True)
    p.add_argument("--vd", required=True)
    p.add_argument("--t", type=float, required=True, help="time in file [s]")
    p.add_argument("--t2", type=float, help="second time to compare (e.g. during an attack)")
    p.set_defaults(func=cmd_show)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
