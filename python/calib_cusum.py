"""
calib_cusum.py - choose the CUSUM settings k and h on CLEAN data the detector
has never seen, instead of on the spoofed test files (ds2-ds8).

What it does
  1. Loads a trained run (stage 1, 2 or 3) exactly as evaluate.py / evaluate2.py do.
  2. Reads every channel (satellite) of a clean multi-satellite cafResults file,
     one channel at a time and only every --every-th CAF (saves memory and time),
     calibrates and normalises it like evaluate.py, and scores it.
  3. Runs the same CUSUM as evaluate.py (training baseline = mean / std of the
     clean validation scores, upper-sided, cap 5) for a grid of k values and
     reports, per satellite, the HIGHEST CUSUM value reached. On clean data an
     alarm is always false, so h must stay above all of these.
  4. Recommends, for each k, the smallest h that is --margin times above the
     largest clean CUSUM value of all satellites.

The scores of step 2 are cached in <out>.npz, so changing --k, --margin or
--skip-seconds afterwards is instant (--from-cache, no model needed).

Not changed: evaluate.py, evaluate2.py, detect.py. Same score definitions.

Notes
  * The cleanStatic recording is also the source of the training data for its
    training PRN (23 in our runs). That satellite is marked "seen" in the
    table: its first 80 % were training data, so it is not a fair clean test.
    The other PRNs were never seen by the network.
  * Calibration (noise floor of the first 30 s) uses the subsampled CAFs, so
    it can differ very slightly from evaluate.py, which uses every CAF.
  * --skip-seconds S ignores the first S s of every channel in the CUSUM
    (like detect.py, which arms the CUSUM after its 30-s start-up).
    Default 0 = from the first CAF, like evaluate.py.

Run from the python folder (environment snn-spoof-detection):
  python calib_cusum.py --run runs/stage3_results/run
  python calib_cusum.py --run runs/stage3_results/run --score mean
  python calib_cusum.py --run runs/stage3_results/run --from-cache --k 2 2.5 3 --margin 2
"""

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from caf_data import ChannelCAF, _is_empty, _np, _read_value
from evaluate import cusum

DEFAULT_FILE = str(Path(__file__).resolve().parent.parent / "cafResults_cleanStatic_multi.mat")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Calibrate CUSUM k and h on unseen clean data")
    p.add_argument("--run", required=True, help="run folder (best.pt, normalizer.json, val_scores.npz)")
    p.add_argument("--file", default=DEFAULT_FILE, help="clean multi-channel cafResults .mat file")
    p.add_argument("--score", default=None,
                   help="score to calibrate (default: Wang's score of the stage, "
                        "'mean' for stage 1, 'combined' for stage 2/3)")
    p.add_argument("--every", type=int, default=10, help="score every n-th CAF (10 = 10 Hz, as evaluate.py)")
    p.add_argument("--k", type=float, nargs="+", default=[1.5, 2.0, 2.5, 3.0, 3.5],
                   help="CUSUM k values to test (std units)")
    p.add_argument("--cap", type=float, default=5.0, help="CUSUM cap per sample (std units)")
    p.add_argument("--margin", type=float, default=1.5,
                   help="recommended h = margin x the largest clean CUSUM value")
    p.add_argument("--skip-seconds", type=float, default=0.0,
                   help="ignore the first S s of each channel in the CUSUM (detect.py arms after 30 s)")
    p.add_argument("--prns", type=int, nargs="*", default=None, help="only these PRNs (default all)")
    p.add_argument("--out", default=None, help="cache file (default <run>/calib_<score>.npz)")
    p.add_argument("--from-cache", action="store_true", help="reuse the cached scores, do not run the model")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    return p.parse_args(argv)


# =============================================================================
# Loading: one channel at a time, only every n-th CAF
# =============================================================================
def channel_count(path):
    with h5py.File(path, "r") as f:
        caf = f["cafResults"]["CAF"]
        is_array = isinstance(caf, h5py.Dataset) and caf.dtype == h5py.ref_dtype
        return caf.size if is_array else 1


def load_channel(path, i, every):
    """Channel i of a cafResults file, keeping only every `every`-th valid CAF.
    Same reading rules as caf_data.load_caf_file (CAFs with CAFIndex 0 dropped)."""
    with h5py.File(path, "r") as f:
        fs = float(_read_value(f, f["settings"])["samplingFreq"])
        grp = f["cafResults"]
        is_array = isinstance(grp["CAF"], h5py.Dataset) and grp["CAF"].dtype == h5py.ref_dtype

        def field(name):
            obj = grp[name]
            return f[np.ravel(obj[()])[i]] if is_array else obj

        caf_index = np.ravel(_np(_read_value(f, field("CAFIndex")))).astype(np.int64)
        abs_samp = np.ravel(_np(_read_value(f, field("absoluteSample")))).astype(np.float64)
        tau = np.ravel(_np(_read_value(f, field("CAFtau")))).astype(np.float64)
        freq = np.ravel(_np(_read_value(f, field("CAFfreq")))).astype(np.float64)
        prn = int(_read_value(f, field("PRN")))

        keep = np.flatnonzero(caf_index > 0)[::every]           # rows of the HDF5 dataset
        ds = field("CAF")
        if _is_empty(ds) or len(keep) == 0:
            return None
        n, n_freq, n_tau = ds.shape                             # HDF5 order: N x Doppler x code
        caf = np.empty((len(keep), n_tau, n_freq), np.float32)
        for s in range(0, len(keep), 200):                      # contiguous blocks, then pick rows
            rows = keep[s:s + 200]
            block = ds[rows[0]:rows[-1] + 1]
            caf[s:s + len(rows)] = np.transpose(block[rows - rows[0]], (0, 2, 1))
        caf_index = caf_index[keep]
        file_time_s = abs_samp[caf_index - 1] / fs + 0.001
    return ChannelCAF(source=str(path), prn=prn, caf=caf, caf_index=caf_index,
                      file_time_s=file_time_s, tau=tau, freq=freq)


def load_any(run_dir, device):
    """(model, normaliser, checkpoint, clean validation scores, score function, default score)."""
    stage = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False).get("stage", 1)
    if stage in (2, 3):
        import evaluate2
        model, norm, ck, val = evaluate2.load_run2(run_dir, device)
        return model, norm, ck, val, evaluate2.score_cafs2, "combined"
    import evaluate
    model, norm, ck, val = evaluate.load_run(run_dir, device)
    return model, norm, ck, val, evaluate.score_cafs, "mean"


def score_file(args, device):
    model, norm, ck, val, score_fn, default = load_any(args.run, device)
    score = args.score or default
    if score not in val:
        raise SystemExit(f"score '{score}' not in this run's validation scores {list(val)}")
    n_ch = channel_count(args.file)
    print(f"Run {args.run} (stage {ck.get('stage', 1)}, best epoch {ck['epoch']}), score '{score}'")
    print(f"File {args.file}: {n_ch} channels, every {args.every}th CAF\n")
    cache = {"score": score, "val": val[score], "file": args.file}
    for i in range(n_ch):
        t0 = time.time()
        ch = load_channel(args.file, i, args.every)
        if ch is None:
            print(f"  channel {i + 1}: no CAFs, skipped")
            continue
        if args.prns and ch.prn not in args.prns:
            continue
        noise_ref = norm.calibrate(ch)
        cafs = norm.transform(ch.caf, noise_ref, inplace=True)
        scores, _ = score_fn(model, cafs, np.arange(len(ch)), device, args.batch)
        cache[f"t_{ch.prn}"] = ch.file_time_s
        cache[f"s_{ch.prn}"] = scores[score]
        print(f"  PRN {ch.prn:>2}: {len(ch)} CAFs, {ch.file_time_s[0]:.0f}-{ch.file_time_s[-1]:.0f} s, "
              f"{time.time() - t0:.0f} s", flush=True)
        del ch, cafs
    seen = [r["prn"] for r in ck.get("recordings", []) if "static" in r["file"].lower()]
    cache["seen_prns"] = np.array(seen, dtype=int)
    return cache


# =============================================================================
# CUSUM analysis
# =============================================================================
def max_cusum(z, k, cap):
    up, _, _ = cusum(z, k, np.inf, "upper", cap)
    i = int(np.argmax(up))
    return float(up[i]), i


def analyse(cache, args):
    v = np.asarray(cache["val"])
    mu, sd = float(v.mean()), float(v.std())
    prns = sorted(int(key[2:]) for key in cache if key.startswith("s_"))
    seen = set(np.asarray(cache.get("seen_prns", [])).tolist())
    print(f"\nScore '{cache['score']}': training baseline mean {mu:.4g}, std {sd:.4g}; "
          f"CUSUM upper, cap {args.cap}, first {args.skip_seconds:.0f} s of each channel ignored")
    print("Highest CUSUM value on CLEAN data (an alarm happens when it exceeds h), and when:")
    head = "  PRN  mean z   " + "".join(f"   k={k:<4}       " for k in args.k)
    print(head)
    worst = {k: (0.0, None) for k in args.k}
    for prn in prns:
        t, s = cache[f"t_{prn}"], cache[f"s_{prn}"]
        keep = t >= t[0] + args.skip_seconds
        z = (s[keep] - mu) / sd
        cells = []
        for k in args.k:
            m, i = max_cusum(z, k, args.cap)
            cells.append(f"{m:6.1f} @{t[keep][i]:5.0f}s  ")
            if prn not in seen and m > worst[k][0]:
                worst[k] = (m, prn)
        tag = "  (seen in training)" if prn in seen else ""
        print(f"  {prn:>3}  {z.mean():+6.2f}   " + "".join(cells) + tag)

    print(f"\nRecommendation (unseen PRNs only, h = {args.margin} x largest clean value, at least 5):")
    for k in args.k:
        m, prn = worst[k]
        h = max(5.0, np.ceil(args.margin * m))
        where = f"PRN {prn}" if prn is not None else "-"
        print(f"  k = {k:<4}: largest clean CUSUM {m:6.1f} ({where})  ->  h >= {h:.0f}")
    print("\nPick k first (k = half the shift in std units you want to detect fast; Wang / our runs: 2),"
          "\nthen use the h printed for it. Then check the delays on ds2-ds8 with that k and h"
          "\n(python evaluate2.py --run <run> --cusum-k <k> --cusum-h <h>).")


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    if args.from_cache:
        out = Path(args.out) if args.out else Path(args.run) / f"calib_{args.score or 'combined'}.npz"
        if not out.exists():
            raise SystemExit(f"{out} not found: run once without --from-cache first")
        d = np.load(out, allow_pickle=True)
        cache = {k: d[k] for k in d.files}
        cache["score"] = str(cache["score"])
    else:
        cache = score_file(args, device)
        out = Path(args.out) if args.out else Path(args.run) / f"calib_{cache['score']}.npz"
        np.savez(out, **cache)
        print(f"\nScores cached in {out}")
    analyse(cache, args)


if __name__ == "__main__":
    sys.exit(main())
