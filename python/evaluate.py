"""
evaluate.py - test a trained stage-1 detector (train.py) on the TEXBAT
spoofing recordings ds2-ds8.

For every spoofed file:
  1. Calibrate it on its own clean first 30 s (noise floor), then normalise
     with the P the model was trained with (from the run folder), exactly as
     in training.
  2. Score every 10th CAF (10 Hz, as Wang et al.) with the trained network:
     mean / last / smse reconstruction error (the same three scores as
     train.py). --score picks the one used for decisions.
  3. Label each CAF: 0 before the attack start, 1 from the attack start on.
     Attack starts: TEXBAT documentation (ds2-ds6 "about 100 s", ds7/ds8
     110 s), override with --attack-start ds2=85. The script also estimates
     the onset from the data (5-sigma rule on the 1-s moving mean of the
     centre CAF cell, baseline = first 30 s) and prints both, so you can see
     where the documented time and the data disagree.
  4. Transient detection (Wang et al.): CAF flagged if score > KDE threshold
     from the clean validation scores of training.
     --thresholds shared   : one threshold for all files (as trained)
                  per-type : static files (ds2-4, ds7, ds8) use the threshold of
                             the static clean recording, dynamic files (ds5,
                             ds6) that of the dynamic one
  5. Fast detection (Wang et al., eq. 18): CUSUM on the score, standardised
     with the clean validation mean and std. Once it alarms the alarm stays on
     (Wang's Fig. 14). Wang gives no CUSUM parameters. The textbook settings
     (two-sided, k = 0.5, h = 5) alarmed within the first clean validation
     samples: the clean scores drift slowly, are correlated in time, contain
     single spikes, and the lower sum fires when a file is reconstructed
     slightly better than average. Defaults chosen on the clean validation
     scores (no false alarm for any score type): upper side only, k = 2,
     h = 20, each CAF's contribution capped at 5. That detects a sustained
     rise of 3 std within ~2 s, 2 std within ~10 s; smaller shifts are left to
     the transient detector. Wang's two-sided version: --cusum-sides two.
  6. Metrics as in SpoofSpike Table II and Wang et al.: AUC, G-mean, MCC, ACC,
     PRE, REC, F1, FAR (false alarm rate), MAR (missed alarm rate).
  7. SSIM (structural similarity, Wang, Bovik et al. 2004; 11x11 Gaussian
     window, sigma 1.5, data range 1) between each measured CAF and its
     time-averaged reconstruction, as Wang et al. use it in Fig. 12 to judge
     reconstruction quality (1 = identical). Reported only, not used for
     decisions. Unlike the squared-error score, SSIM hardly depends on the
     CAF's amplitude, so it shows whether the SHAPE is reconstructed.
     --score ssim decides on 1 - SSIM instead (our variant, not Wang's
     decision score), with the training baseline from <run>/val_ssim.npz:
     run add_val_ssim.py --run <run> once first.
  8. Plots: score, SSIM and CUSUM vs time with threshold and attack start, and
     the measured vs reconstructed CAF at a few times (before and during attack).

Outputs (default <run>/eval_<score>_<thresholds>/):
  summary.csv            one row per file and detector (transient, cusum)
  <scenario>.npz         times, all scores, SSIM, labels, centre-cell power
  <scenario>_scores.png  score, threshold, SSIM, CUSUM
  <scenario>_recon.png   measured vs reconstructed CAFs

Run from the python folder (environment snn-spoof-detection), e.g. with the
stage-1 results unzipped to python/runs/stage1_none/:
  python evaluate.py --run runs/stage1_none/run
  python evaluate.py --run runs/stage1_none/run --files ../cafResults_ds7_PRN23.mat
  python evaluate.py --run runs/stage1_none/run --thresholds per-type
"""

import argparse
import csv
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from caf_data import CAFDataset, CAFNormalizer, attack_labels, load_caf_file
from snn_detector import SpikingAutoencoder
from train import kde_threshold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCORE_TYPES = ("mean", "last", "smse")

# TEXBAT scenarios: receiver type, documented attack start [s in the recording],
# description. ds2-ds6: Humphreys et al. 2012 ("no spoofing during the first
# 100 seconds or so"; ds2's takeover is also described "at around 80 s").
# ds7/ds8: TEXBAT ds7/ds8 note, spoofing starts at 110 s.
SCENARIOS = {
    "ds2": ("static", 100.0, "overpowered time push (10 dB)"),
    "ds3": ("static", 100.0, "matched-power time push (1.3 dB)"),
    "ds4": ("static", 100.0, "matched-power position push (0.4 dB)"),
    "ds5": ("dynamic", 100.0, "dynamic overpowered time push (9.9 dB)"),
    "ds6": ("dynamic", 100.0, "dynamic matched-power position push (0.8 dB)"),
    "ds7": ("static", 110.0, "matched power, carrier-phase aligned"),
    "ds8": ("static", 110.0, "code estimation and replay"),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a trained stage-1 detector on ds2-ds8")
    p.add_argument("--run", required=True,
                   help="run folder of train.py (with best.pt, normalizer.json, val_scores.npz)")
    p.add_argument("--files", nargs="+",
                   help="spoofed cafResults .mat files (default: all cafResults_ds*_PRN*.mat in GPS_L1CA)")
    p.add_argument("--out", help="output folder (default <run>/eval_<score>_<thresholds>)")
    p.add_argument("--score", choices=SCORE_TYPES + ("ssim",), default="mean",
                   help="score used for decisions (ssim = 1 - SSIM, needs add_val_ssim.py first)")
    p.add_argument("--thresholds", choices=("shared", "per-type"), default="shared",
                   help="one threshold for all files, or one per receiver type")
    p.add_argument("--threshold-q", type=float, default=None,
                   help="KDE quantile (default: the one used in training, 0.99)")
    p.add_argument("--every", type=int, default=10, help="score every n-th CAF (10 = 10 Hz)")
    p.add_argument("--attack-start", nargs="*", default=[],
                   help="override documented attack starts, e.g. ds2=85 ds3=100")
    p.add_argument("--labels", choices=("documented", "estimated"), default="documented",
                   help="attack start used for the labels")
    p.add_argument("--cusum-k", type=float, default=2.0,
                   help="CUSUM slack, in standard deviations of the clean score")
    p.add_argument("--cusum-h", type=float, default=20.0,
                   help="CUSUM alarm limit, in standard deviations of the clean score")
    p.add_argument("--cusum-cap", type=float, default=5.0,
                   help="largest contribution of one CAF (std units), so one outlier cannot alarm")
    p.add_argument("--cusum-sides", choices=("two", "upper"), default="upper",
                   help="only score increases (default), or two-sided as Wang eq. 18")
    p.add_argument("--recon-times", nargs="*", type=float,
                   help="times [s] for the reconstruction plots (default: automatic)")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    return p.parse_args(argv)


# =============================================================================
# Model and reference values from the run folder
# =============================================================================
def load_run(run_dir, device):
    """Model, normaliser, thresholds info and clean validation scores of a train.py run."""
    run_dir = Path(run_dir)
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    if ck.get("stage", 1) != 1:
        raise ValueError("This evaluate.py is for stage-1 runs (train.py).")
    model = SpikingAutoencoder(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    norm = CAFNormalizer.load(run_dir / "normalizer.json")
    if not np.isclose(norm.P, ck["P"]):
        raise ValueError("normalizer.json and best.pt have different P")
    val = dict(np.load(run_dir / "val_scores.npz"))
    add_val_ssim_scores(val, run_dir)
    return model, norm, ck, val


def add_val_ssim_scores(val, run_dir):
    """Add val['ssim'] = 1 - SSIM of the clean validation CAFs, if add_val_ssim.py
    has written <run>/val_ssim.npz (needed for --score ssim with a training baseline)."""
    f = Path(run_dir) / "val_ssim.npz"
    if f.is_file():
        ssim = np.load(f)["ssim"]
        if len(ssim) != len(next(iter(val.values()))):
            raise ValueError(f"{f} does not match val_scores.npz (different number of CAFs)")
        val["ssim"] = 1.0 - ssim
    return val


def split_val_by_type(val, recordings):
    """Split the clean validation scores into static / dynamic parts, using the
    recording order and sizes stored in best.pt (validation loader is not shuffled)."""
    parts, start = {}, 0
    for rec in recordings:
        kind = "dynamic" if "dynamic" in rec["file"].lower() else "static"
        n = rec["n_val"]
        parts[kind] = {k: v[start:start + n] for k, v in val.items()}
        start += n
    if start != len(next(iter(val.values()))):
        raise ValueError("validation scores do not match the recordings in best.pt")
    return parts


# =============================================================================
# Scoring
# =============================================================================
def ssim_batch(x, y, data_range=1.0, sigma=1.5):
    """Mean SSIM of each image pair x[i], y[i]: (N, H, W) -> (N,).

    Standard SSIM (Wang, Bovik, Sheikh, Simoncelli 2004): local means,
    variances and covariance in an 11x11 Gaussian window (sigma 1.5),
    K1 = 0.01, K2 = 0.03; borders of the window radius excluded from the mean.
    Gives the same values as skimage.metrics.structural_similarity(...,
    gaussian_weights=True, sigma=1.5, use_sample_covariance=False).
    """
    from scipy.ndimage import gaussian_filter
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)

    def f(a):                                   # Gaussian filter over H and W only
        return gaussian_filter(a, sigma=(0, sigma, sigma), truncate=3.5, mode="reflect")

    mx, my = f(x), f(y)
    vx, vy = f(x * x) - mx * mx, f(y * y) - my * my
    cxy = f(x * y) - mx * my
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    pad = int(3.5 * sigma + 0.5)                # window radius = 5
    return s[:, pad:-pad, pad:-pad].mean(axis=(1, 2))


@torch.no_grad()
def score_cafs(model, cafs, idx, device, batch):
    """mean / last / smse scores and SSIM for the normalised CAFs cafs[idx].
    Returns (scores dict, ssim array)."""
    ds = CAFDataset(cafs, idx, window=1, step=1)
    loader = DataLoader(ds, batch_size=batch, shuffle=False)
    scores = {k: [] for k in SCORE_TYPES}
    ssim = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        seq = model(x)["recon_seq"][:, :, 0]                  # (T, B, H, W)
        recon = seq.mean(dim=0)                               # time-averaged reconstruction
        scores["smse"].append(((seq - y) ** 2).mean(dim=(0, 2, 3)).cpu())
        scores["mean"].append(((recon - y) ** 2).mean(dim=(1, 2)).cpu())
        scores["last"].append(((seq[-1] - y) ** 2).mean(dim=(1, 2)).cpu())
        ssim.append(ssim_batch(y.cpu().numpy(), recon.cpu().numpy()))
    return {k: torch.cat(v).numpy() for k, v in scores.items()}, np.concatenate(ssim)


@torch.no_grad()
def reconstruct(model, cafs, idx, device):
    """Time-averaged reconstruction (what the 'mean' score compares) of cafs[idx]."""
    x = torch.from_numpy(np.ascontiguousarray(cafs[idx])).unsqueeze(1).to(device)
    return model(x)["recon_seq"][:, :, 0].mean(dim=0).cpu().numpy()


# =============================================================================
# Attack onset, metrics, CUSUM
# =============================================================================
def estimate_onset(t, centre, calib_s=30.0, win_s=1.0, nsig=5.0):
    """First time the 1-s moving mean of the centre-cell power leaves
    mean +- nsig * std of its first calib_s seconds. None if it never does."""
    dt = float(np.median(np.diff(t)))
    w = max(1, int(round(win_s / dt)))
    mm = np.convolve(centre, np.ones(w) / w, mode="valid")
    tm = t[w - 1:]
    base = tm < t[0] + calib_s
    mu, sd = mm[base].mean(), mm[base].std()
    hit = np.nonzero((np.abs(mm - mu) > nsig * sd) & ~base)[0]
    return float(tm[hit[0]]) if len(hit) else None


def auc_score(labels, scores):
    """Area under the ROC curve (Mann-Whitney U, ties averaged)."""
    from scipy.stats import rankdata
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def metrics(labels, pred):
    """Confusion-matrix metrics; spoofing = positive class (as in Wang et al.)."""
    labels, pred = np.asarray(labels).astype(bool), np.asarray(pred).astype(bool)
    tp = int(np.sum(pred & labels)); tn = int(np.sum(~pred & ~labels))
    fp = int(np.sum(pred & ~labels)); fn = int(np.sum(~pred & labels))

    def div(a, b):
        return a / b if b else float("nan")

    rec, spec = div(tp, tp + fn), div(tn, tn + fp)
    pre = div(tp, tp + fp)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "G-mean": float(np.sqrt(rec * spec)), "MCC": div(tp * tn - fp * fn, den),
            "ACC": div(tp + tn, tp + tn + fp + fn), "PRE": pre, "REC": rec,
            "F1": div(2 * pre * rec, pre + rec), "FAR": div(fp, fp + tn), "MAR": div(fn, fn + tp)}


def cusum(z, k, h, sides="upper", cap=None):
    """CUSUM on standardised scores z (Wang eq. 18: upper and lower sums).
    cap limits the contribution of one sample to +-cap, so a single outlier
    cannot raise an alarm on its own.
    Returns (upper sums, lower sums, index of the first alarm or None)."""
    up, lo = np.zeros(len(z)), np.zeros(len(z))
    u = l = 0.0
    first = None
    for i, v in enumerate(z):
        if cap is not None:
            v = min(max(v, -cap), cap)
        u = max(0.0, u + v - k)
        l = min(0.0, l + v + k)
        up[i], lo[i] = u, l
        if first is None and (u > h or (sides == "two" and l < -h)):
            first = i
    return up, lo, first


# =============================================================================
# Plots
# =============================================================================
def plot_scores(path, name, t, s, thr, start, start_est, up, lo, h, alarm_t, score, ssim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True)
    ax[0].plot(t, s, lw=0.7, label=f"score ({score})")
    ax[0].axhline(thr, color="r", lw=1, label=f"KDE threshold {thr:.2e}")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("spoofing score")
    ax[1].plot(t, ssim, lw=0.7, color="tab:purple", label="SSIM measured vs reconstruction")
    ax[1].set_ylabel("SSIM (1 = identical)")
    ax[2].plot(t, up, lw=0.9, label="upper cumulative sum")
    ax[2].axhline(h, color="r", ls=":", lw=1, label="control limit")
    if lo is not None:                       # two-sided CUSUM only
        ax[2].plot(t, lo, lw=0.9, label="lower cumulative sum")
        ax[2].axhline(-h, color="r", ls=":", lw=1)
    ax[2].set_ylabel("CUSUM (std. units)")
    ax[2].set_xlabel("time in the recording [s]")
    if up.max() > 5 * h:                     # the sum keeps growing after an alarm
        bottom = -5 * h if lo is not None else -0.2 * h
        ax[2].set_ylim(bottom, 5 * h)
        ax[2].set_ylabel("CUSUM (std. units,\naxis cut at 5 x limit)")
    for a in ax:
        a.axvline(start, color="k", ls="--", lw=1, label=f"attack start (used) {start:.0f} s")
        if start_est is not None:
            a.axvline(start_est, color="g", ls="--", lw=1, label=f"estimated onset {start_est:.1f} s")
        if alarm_t is not None:
            a.axvline(alarm_t, color="m", lw=1, label=f"CUSUM alarm {alarm_t:.1f} s")
        a.legend(fontsize=7, loc="upper left")
        a.grid(alpha=0.3)
    ax[0].set_title(f"{name}: spoofing score, SSIM and CUSUM")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_recon(path, name, ch, cafs, recon, idx, scores, thr, start):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ic, jc = int(np.argmin(np.abs(ch.tau))), int(np.argmin(np.abs(ch.freq)))
    ext = [ch.freq[0], ch.freq[-1], ch.tau[0], ch.tau[-1]]
    n = len(idx)
    ssims = ssim_batch(cafs[idx], recon)
    fig, ax = plt.subplots(n, 5, figsize=(19, 3.4 * n), squeeze=False)
    for r, (i, rec, sc, ss) in enumerate(zip(idx, recon, scores, ssims)):
        x = cafs[i]
        t = ch.file_time_s[i]
        vmax = max(float(x.max()), float(rec.max()))
        diff = x - rec
        dmax = float(np.abs(diff).max()) or 1.0
        state = "SPOOFED period" if t >= start else "clean period"
        flag = "flagged" if sc > thr else "not flagged"
        for c, (img, title, kw) in enumerate([
                (x, "measured CAF", dict(vmin=0, vmax=vmax)),
                (rec, "reconstruction (mean over T)", dict(vmin=0, vmax=vmax)),
                (diff, "measured - reconstruction", dict(vmin=-dmax, vmax=dmax, cmap="RdBu_r"))]):
            im = ax[r, c].imshow(img, origin="lower", aspect="auto", extent=ext, **kw)
            ax[r, c].set_title(f"{title}\nt = {t:.1f} s ({state})", fontsize=8)
            ax[r, c].set_xlabel("Doppler offset [Hz]", fontsize=7)
            ax[r, c].set_ylabel("code offset [chips]", fontsize=7)
            fig.colorbar(im, ax=ax[r, c])
        ax[r, 3].plot(ch.tau, x[:, jc], label="measured")
        ax[r, 3].plot(ch.tau, rec[:, jc], "--", label="reconstruction")
        ax[r, 3].set_title("code-delay slice (zero Doppler offset)", fontsize=8)
        ax[r, 3].set_xlabel("code offset [chips]", fontsize=7)
        ax[r, 4].plot(ch.freq, x[ic, :], label="measured")
        ax[r, 4].plot(ch.freq, rec[ic, :], "--", label="reconstruction")
        ax[r, 4].set_title(f"Doppler slice (zero code offset)\nscore {sc:.2e} ({flag}),"
                           f" SSIM {ss:.3f}", fontsize=8)
        ax[r, 4].set_xlabel("Doppler offset [Hz]", fontsize=7)
        for c in (3, 4):
            ax[r, c].legend(fontsize=7)
            ax[r, c].grid(alpha=0.3)
    fig.suptitle(f"{name}: measured vs reconstructed CAFs", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# =============================================================================
# Main
# =============================================================================
def scenario_of(path):
    m = re.search(r"(ds\d+)", Path(path).name)
    if not m or m.group(1) not in SCENARIOS:
        raise ValueError(f"{path}: cannot tell the TEXBAT scenario (expected ds2..ds8 in the name)")
    return m.group(1)


def main(argv=None):
    args = parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Default: only the original files cafResults_ds<N>_PRN<N>.mat (not the receiver's
    # *_demo.mat CAFs or detect.py's *_spoof.mat results)
    files = args.files or sorted(str(f) for f in ROOT.glob("cafResults_ds*_PRN*.mat")
                                 if re.fullmatch(r"cafResults_ds\d+_PRN\d+\.mat", f.name))
    if not files:
        raise FileNotFoundError(f"no cafResults_ds*_PRN*.mat files found in {ROOT}")
    overrides = {}
    for item in args.attack_start:
        key, _, val = item.partition("=")
        overrides[key.strip()] = float(val)

    model, norm, ck, val = load_run(args.run, device)
    if args.score == "ssim" and "ssim" not in val:
        raise SystemExit(f"--score ssim needs the SSIM of the clean validation CAFs: run\n"
                         f"  python add_val_ssim.py --run {args.run}\nfirst.")
    q = args.threshold_q if args.threshold_q is not None else ck.get("threshold_q", 0.99)
    out = Path(args.out) if args.out else Path(args.run) / f"eval_{args.score}_{args.thresholds}"
    out.mkdir(parents=True, exist_ok=True)

    # Reference statistics of the clean validation scores (threshold, CUSUM scaling)
    parts = split_val_by_type(val, ck["recordings"])
    groups = {"shared": {k: v for k, v in val.items()}}
    if args.thresholds == "per-type":
        groups.update(parts)
    ref = {}
    for g, sc in groups.items():
        s = sc[args.score]
        ref[g] = {"thr": kde_threshold(s, q), "mu": float(s.mean()), "sd": float(s.std())}
    print(f"Run {args.run}: best epoch {ck['epoch']}, config {ck['config']}")
    print(f"Score '{args.score}', thresholds '{args.thresholds}' ({q:.0%} KDE of clean validation scores):")
    for g, r in ref.items():
        print(f"  {g:<8} threshold {r['thr']:.3e}   clean mean {r['mu']:.3e}  std {r['sd']:.3e}")
    print(f"CUSUM: k = {args.cusum_k}, h = {args.cusum_h}, cap = {args.cusum_cap} (std units),"
          f" {args.cusum_sides}-sided")
    # Check: CUSUM run over each clean validation block (in time order) should never alarm
    for kind, sc in parts.items():
        r = ref[kind] if args.thresholds == "per-type" else ref["shared"]
        _, _, first = cusum((sc[args.score] - r["mu"]) / r["sd"], args.cusum_k,
                            args.cusum_h, args.cusum_sides, args.cusum_cap)
        verdict = "no alarm (good)" if first is None else \
            f"FALSE ALARM at sample {first} of {len(sc[args.score])} -> raise --cusum-h or --cusum-k"
        print(f"  check on clean validation ({kind}): {verdict}")
    print()

    rows, onset_rows = [], []
    for path in files:
        name = scenario_of(path)
        kind, doc_start, desc = SCENARIOS[name]
        t0 = time.time()
        print(f"{name} ({desc}), {Path(path).name}")
        channels, _ = load_caf_file(path)
        if len(channels) != 1:
            raise ValueError(f"{path}: expected one channel, found {len(channels)}")
        ch = channels[0]

        # Calibration on the file's own clean start, centre-cell power for the onset estimate
        noise_ref = norm.calibrate(ch)
        ic, jc = int(np.argmin(np.abs(ch.tau))), int(np.argmin(np.abs(ch.freq)))
        centre = ch.caf[:, ic, jc] / noise_ref
        est = estimate_onset(ch.file_time_s, centre, norm.calib_seconds)
        cafs = norm.transform(ch.caf, noise_ref, inplace=True)

        documented = overrides.get(name, doc_start)
        start = documented if args.labels == "documented" or est is None else est
        calib_end = ch.file_time_s[0] + norm.calib_seconds
        if start < calib_end:
            print(f"  WARNING: attack start {start:.1f} s lies inside the calibration window "
                  f"(ends {calib_end:.1f} s); calibration may include spoofed CAFs")

        idx = np.arange(0, len(ch), args.every)
        scores, ssim = score_cafs(model, cafs, idx, device, args.batch)
        if args.score == "ssim":
            scores["ssim"] = 1.0 - ssim
        t = ch.file_time_s[idx]
        labels = attack_labels(t, start)
        s = scores[args.score]
        ssim_clean = float(np.median(ssim[labels == 0])) if np.any(labels == 0) else float("nan")
        ssim_spoof = float(np.median(ssim[labels == 1])) if np.any(labels == 1) else float("nan")

        r = ref[kind] if args.thresholds == "per-type" else ref["shared"]
        pred = (s > r["thr"]).astype(np.int8)
        z = (s - r["mu"]) / r["sd"]
        up, lo, first = cusum(z, args.cusum_k, args.cusum_h, args.cusum_sides, args.cusum_cap)
        pred_cusum = np.zeros_like(pred)
        alarm_t, side = None, ""
        if first is not None:
            pred_cusum[first:] = 1
            alarm_t = float(t[first])
            side = "upper" if up[first] > args.cusum_h else "lower"

        aucs = {k: auc_score(labels, v) for k, v in scores.items()}
        for det, pr in (("transient", pred), ("cusum", pred_cusum)):
            m = metrics(labels, pr)
            rows.append({"scenario": name, "type": kind, "detector": det, "score": args.score,
                         "threshold": r["thr"], "attack_start": start,
                         "n_clean": int((labels == 0).sum()), "n_spoof": int((labels == 1).sum()),
                         "AUC": aucs[args.score], **{f"AUC_{k}": v for k, v in aucs.items()},
                         "AUC_1-SSIM": auc_score(labels, 1.0 - ssim),
                         "SSIM_clean_median": ssim_clean, "SSIM_spoof_median": ssim_spoof, **m,
                         "cusum_alarm_s": alarm_t if det == "cusum" else None,
                         "cusum_side": side if det == "cusum" else None,
                         "delay_s": (alarm_t - start) if (det == "cusum" and alarm_t is not None) else None})
        onset_rows.append((name, kind, documented, est, start, alarm_t, side))

        m_tr = metrics(labels, pred)
        print(f"  {len(idx)} CAFs scored ({int((labels == 0).sum())} clean, {int((labels == 1).sum())} spoofed),"
              f" attack start used {start:.1f} s (documented {documented:.0f} s, estimated "
              f"{'-' if est is None else f'{est:.1f} s'})")
        print(f"  AUC {aucs[args.score]:.4f}   transient: G-mean {m_tr['G-mean']:.4f}  ACC {m_tr['ACC']:.4f}"
              f"  FAR {m_tr['FAR']:.4f}  MAR {m_tr['MAR']:.4f}")
        print(f"  SSIM median: clean part {ssim_clean:.3f}, spoofed part {ssim_spoof:.3f}")
        if alarm_t is None:
            print("  CUSUM: no alarm")
        else:
            when = "FALSE ALARM before the attack" if alarm_t < start else f"delay {alarm_t - start:.1f} s"
            print(f"  CUSUM: alarm at {alarm_t:.1f} s ({side} sum), {when}")

        np.savez(out / f"{name}.npz", t=t, labels=labels, centre_power=centre[idx], ssim=ssim,
                 attack_start=start, estimated_onset=np.nan if est is None else est,
                 **{k: v for k, v in scores.items() if k != "ssim"})
        if not args.no_plots:
            plot_scores(out / f"{name}_scores.png", name, t, s, r["thr"], start, est,
                        up, lo if args.cusum_sides == "two" else None,
                        args.cusum_h, alarm_t, args.score, ssim)
            times = args.recon_times or [ch.file_time_s[0] + norm.calib_seconds / 2,
                                         start + 30, start + 150, ch.file_time_s[-1] - 10]
            sel = [int(np.argmin(np.abs(ch.file_time_s - tt))) for tt in times]
            rec = reconstruct(model, cafs, sel, device)
            sel_scores = [float(((cafs[i] - rr) ** 2).mean()) for i, rr in zip(sel, rec)]
            if args.score != "mean":
                print("  (reconstruction plots show the 'mean' score of the plotted CAFs)")
            plot_recon(out / f"{name}_recon.png", name, ch, cafs, rec, sel, sel_scores,
                       r["thr"] if args.score == "mean" else float("nan"), start)
        print(f"  {time.time() - t0:.0f} s\n")
        del channels, ch, cafs

    # Summary
    fields = list(rows[0].keys())
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print("Attack starts [s]:")
    print(f"  {'file':<5} {'type':<8} {'documented':>10} {'estimated':>10} {'used':>7} {'CUSUM alarm':>12}")
    for name, kind, doc, est, used, alarm, side in onset_rows:
        print(f"  {name:<5} {kind:<8} {doc:>10.1f} {('-' if est is None else f'{est:.1f}'):>10}"
              f" {used:>7.1f} {('-' if alarm is None else f'{alarm:.1f} ({side})'):>12}")
    for det in ("transient", "cusum"):
        print(f"\n{det} detection ({args.score} score, {args.thresholds} thresholds):")
        print(f"  {'file':<5} {'AUC':>7} {'G-mean':>7} {'MCC':>7} {'ACC':>7} {'FAR':>7} {'MAR':>7}"
              f" {'TP':>6} {'FN':>6} {'FP':>5} {'TN':>5}")
        for r in rows:
            if r["detector"] == det:
                print(f"  {r['scenario']:<5} {r['AUC']:>7.4f} {r['G-mean']:>7.4f} {r['MCC']:>7.4f}"
                      f" {r['ACC']:>7.4f} {r['FAR']:>7.4f} {r['MAR']:>7.4f}"
                      f" {r['TP']:>6} {r['FN']:>6} {r['FP']:>5} {r['TN']:>5}")
    print("\nReconstruction quality, SSIM median (Wang Fig. 12: clean CAFs > 0.95):")
    print(f"  {'file':<5} {'clean part':>10} {'spoofed part':>13} {'AUC of 1-SSIM':>14}")
    for r in rows:
        if r["detector"] == "transient":
            print(f"  {r['scenario']:<5} {r['SSIM_clean_median']:>10.3f} {r['SSIM_spoof_median']:>13.3f}"
                  f" {r['AUC_1-SSIM']:>14.4f}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
