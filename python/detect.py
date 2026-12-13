"""
detect.py - run the trained SNN spoofing detector on the CAFs that the MATLAB
receiver saved (postProcessing.m -> cafResults*.mat) and write the result
back for MATLAB.

Normally called by include/runSpoofDetection.m right after tracking. It can
also be run alone (python folder, environment snn-spoof-detection):
  python detect.py --run runs/stage1_results_none_maxpool/run --caf ../cafResults_ds4_PRN23.mat

Stage 1 or stage 2: --run may point to a train.py run (stage 1) or a
train2.py run (stage 2, read from best.pt). With --score mse the decision score
is Wang's spoofing score of that stage:
  stage 1: S_con, the reconstruction error (eq. 16, 'mean' score)
  stage 2: S = lam * S_con + (1 - lam) * S_lat (eq. 15, 'combined' score of
           evaluate2.py / train2.py, lam = 0.9)
  --stage2-score (stage-2 runs only) picks the score instead:
           combined (default, Wang eq. 15) | mean (reconstruction error S_con
           of the stage-2 model only) | lat (latent error S_lat only)

For every channel (satellite) in the file:
  1. Start-up (first 30 s, assumed clean, as for training): calibrate the gain
     (noise floor) and learn the normal score level of this run.
  2. Score every 10th CAF (10 Hz) with the trained network ('mean' score =
     squared error between the CAF and its time-averaged reconstruction).
  3. Transient detection: CAF flagged if score > threshold.
     CUSUM: alarm when the scores stay above normal (upper side, k 2, h 20,
     cap 5; see evaluate.py). Armed after the start-up period; once raised,
     the alarm stays on.
     --score mse (default) reconstruction error S_con of Wang et al. eq. 16
                         (CAF only). This is the stage-1 part of Wang's
                         spoofing score (eq. 15); the latent term S_lat
                         (eq. 17) needs the stage-2 encoder E.
     --score ssim        NOT Wang (analysis/comparison only): 1 - SSIM between
                         the CAF and its reconstruction. The squared error grows
                         with signal strength (clean static scores correlate
                         r = 0.77-0.82 with the centre-cell power), SSIM
                         compares the shape only. Baselines as below:
                         file     = threshold 99% KDE of this run's start-up,
                                    CUSUM mean/std from the start-up
                         training = threshold 99% KDE of the clean validation
                                    1 - SSIM, CUSUM mean/std from them; needs
                                    <run>/val_ssim.npz (python add_val_ssim.py --run <run>)
     With --score mse:
     --baseline file     (default) threshold and CUSUM statistics adapted to
                         this run: training threshold x (median score of this
                         run's first 30 s / median clean validation score);
                         CUSUM mean and std from the first 30 s. Reason: the
                         clean part of the spoofed TEXBAT recordings scored
                         ~1.5x higher than training's clean data (ds2), which
                         gave false alarms before the attack.
     --baseline training threshold and CUSUM statistics from training's clean
                         validation data (as evaluate.py).

Output (default <caf file>_spoof.mat), readable in MATLAB:
  channels{k}.PRN, t [s], score, ssim, threshold, flagged (0/1 per CAF),
  cusum, alarm (0/1 per CAF, latched), alarm_time [s] (NaN = no alarm),
  calib_end [s]; plus run, baseline, any_alarm.
"""

import argparse
import re
import time
from pathlib import Path

import numpy as np
import scipy.io
import torch

from caf_data import load_caf_file
from evaluate import SCENARIOS, cusum, estimate_onset, load_run, score_cafs
from train import kde_threshold


def load_any_run(run_dir, device):
    """Stage-1 (train.py), stage-2 (train2.py) or stage-3 (train3.py) run.
    Returns model, normaliser, checkpoint, clean validation scores, the scoring
    function and the key of Wang's score for that stage."""
    stage = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False).get("stage", 1)
    if stage in (2, 3):              # stage 3 = stage-2 generator trained with a discriminator
        import evaluate2
        model, norm, ck, val = evaluate2.load_run2(run_dir, device)
        return model, norm, ck, val, evaluate2.score_cafs2, "combined"
    model, norm, ck, val = load_run(run_dir, device)
    return model, norm, ck, val, score_cafs, "mean"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the trained SNN spoofing detector on a CAF file")
    p.add_argument("--run", required=True, help="run folder of train.py (best.pt, normalizer.json, val_scores.npz)")
    p.add_argument("--caf", required=True, help="cafResults .mat file saved by the MATLAB receiver")
    p.add_argument("--out", help="output .mat file (default <caf file>_spoof.mat)")
    p.add_argument("--score", choices=("mse", "ssim"), default="mse",
                   help="spoofing score: squared error (default, Wang eq. 16) or 1 - SSIM (comparison only)")
    p.add_argument("--stage2-score", choices=("combined", "mean", "lat"), default="combined",
                   help="stage-2 and stage-3 runs only: combined (Wang eq. 15), mean (reconstruction only) or lat")
    p.add_argument("--baseline", choices=("file", "training"), default="file",
                   help="mse score only: normal score level from this run's first 30 s, or from training")
    p.add_argument("--every", type=int, default=10, help="score every n-th CAF (10 = 10 Hz)")
    p.add_argument("--cusum-k", type=float, default=2.0)
    p.add_argument("--cusum-h", type=float, default=20.0)
    p.add_argument("--cusum-cap", type=float, default=5.0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    caf_path = Path(args.caf)
    out_path = Path(args.out) if args.out else caf_path.with_name(caf_path.stem + "_spoof.mat")

    model, norm, ck, val, score_fn, key = load_any_run(args.run, device)
    if args.score == "ssim" and args.baseline == "training":
        if "ssim" not in val:
            raise SystemExit("--score ssim with --baseline training needs the SSIM of the clean "
                             f"validation CAFs: run\n  python add_val_ssim.py --run {args.run}\n"
                             "first (or use --baseline file).")
        val_ssim = val["ssim"]                                   # 1 - SSIM, clean validation CAFs
        thr_ssim = float(kde_threshold(val_ssim, ck.get("threshold_q", 0.99)))
    stage = ck.get("stage", 1)
    if stage in (2, 3):
        key = args.stage2_score
    thr_train = float(ck["thresholds"][key])
    val_mean = val[key]
    print(f"SNN spoofing detector: model {args.run} (stage {stage}, best epoch {ck['epoch']}), "
          f"score '{args.score}', baseline '{args.baseline}'")
    if args.score == "mse":
        if stage == 1 or key == "mean":
            desc = "S_con, reconstruction error (Wang eq. 16)"
        elif key == "lat":
            desc = "S_lat, latent error only (Wang eq. 17)"
        else:
            desc = f"S = {ck['score_lambda']:g} S_con + {1 - ck['score_lambda']:g} S_lat (Wang eq. 15)"
        print(f"  decision score: {desc}" + (f"  [stage-2 score '{key}']" if stage in (2, 3) else ""))

    m = re.search(r"(ds\d+)", caf_path.name)
    scenario = SCENARIOS.get(m.group(1)) if m else None

    t0 = time.time()
    channels, _ = load_caf_file(caf_path)
    results = []
    for ch in channels:
        calib_end = ch.file_time_s[0] + norm.calib_seconds
        if ch.file_time_s[-1] <= calib_end + 1.0:
            print(f"  PRN {ch.prn}: shorter than the {norm.calib_seconds:.0f}-s start-up period, skipped")
            continue

        # Start-up: gain calibration, then normalisation with the trained P
        noise_ref = norm.calibrate(ch)
        ic, jc = int(np.argmin(np.abs(ch.tau))), int(np.argmin(np.abs(ch.freq)))
        centre = ch.caf[:, ic, jc] / noise_ref
        onset = estimate_onset(ch.file_time_s, centre, norm.calib_seconds)
        cafs = norm.transform(ch.caf, noise_ref, inplace=True)

        idx = np.arange(0, len(ch), args.every)
        scores, ssim = score_fn(model, cafs, idx, device, args.batch)
        t = ch.file_time_s[idx]
        start = t < calib_end

        # Normal score level: this run's start-up, or training's clean validation data
        if args.score == "ssim":
            s = 1.0 - ssim
            if args.baseline == "file":
                thr = float(kde_threshold(s[start], 0.99))
                mu, sd = float(s[start].mean()), float(s[start].std())
            else:
                thr = thr_ssim
                mu, sd = float(val_ssim.mean()), float(val_ssim.std())
        elif args.baseline == "file":
            s = scores[key]
            thr = thr_train * float(np.median(s[start]) / np.median(val_mean))
            mu, sd = float(s[start].mean()), float(s[start].std())
        else:
            s = scores[key]
            thr = thr_train
            mu, sd = float(val_mean.mean()), float(val_mean.std())
        flagged = (s > thr).astype(np.int8)

        # CUSUM armed after the start-up period
        z = (s - mu) / sd
        up = np.zeros(len(s))
        armed = ~start
        up_armed, _, first = cusum(z[armed], args.cusum_k, args.cusum_h, "upper", args.cusum_cap)
        up[armed] = up_armed
        alarm = np.zeros(len(s), np.int8)
        alarm_time = float("nan")
        if first is not None:
            k0 = np.nonzero(armed)[0][first]
            alarm[k0:] = 1
            alarm_time = float(t[k0])

        before = armed & (alarm == 0)
        flag_rate = 100 * float(flagged[before].mean()) if before.any() else float("nan")
        if np.isnan(alarm_time):
            verdict = "no spoofing detected"
        else:
            verdict = f"SPOOFING DETECTED at t = {alarm_time:.1f} s"
        print(f"  PRN {ch.prn}: {verdict}")
        print(f"     {len(idx)} CAFs scored (t = {t[0]:.0f}-{t[-1]:.0f} s), threshold {thr:.2e}, "
              f"{flag_rate:.1f}% of CAFs flagged before the alarm, SSIM median "
              f"{np.median(ssim[before]) if before.any() else float('nan'):.3f} before"
              + ("" if np.isnan(alarm_time) else f" / {np.median(ssim[alarm == 1]):.3f} after the alarm"))
        if onset is not None:
            print(f"     power-based onset estimate: {onset:.1f} s")
        if scenario is not None:
            print(f"     TEXBAT documentation: {scenario[2]}, attack from about {scenario[1]:.0f} s")

        results.append({"PRN": int(ch.prn), "t": t, "score": s, "ssim": ssim, "mse": scores["mean"],
                        "threshold": thr, "flagged": flagged, "cusum": up, "alarm": alarm,
                        "alarm_time": alarm_time, "calib_end": float(calib_end),
                        "onset_estimate": float("nan") if onset is None else onset})
        del cafs

    if not results:
        raise SystemExit("No channel long enough to evaluate.")
    cell = np.empty(len(results), dtype=object)
    for k, r in enumerate(results):
        cell[k] = r
    any_alarm = any(not np.isnan(r["alarm_time"]) for r in results)
    scipy.io.savemat(out_path, {"channels": cell, "run": str(args.run), "stage": int(stage),
                                "score_key": key,
                                "score_type": args.score,
                                "baseline": args.baseline, "any_alarm": int(any_alarm),
                                "caf_file": str(caf_path)})
    print(f"Result saved to {out_path} ({time.time() - t0:.0f} s)")
    print("SPOOFING ALARM" if any_alarm else "No spoofing alarm")


if __name__ == "__main__":
    main()
