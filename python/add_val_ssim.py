"""
add_val_ssim.py - compute the SSIM of the clean VALIDATION CAFs for an existing
training run (train.py stage 1 or train2.py stage 2), without retraining.

Why: a training baseline for the 1 - SSIM score (threshold = 99% KDE of the
clean validation scores, CUSUM mean/std from them) needs the SSIM of the
validation CAFs. train.py / train2.py only saved the error scores
(val_scores.npz), so this script recreates exactly the same validation CAFs
and scores them with the trained model:
  1. reads the run's settings (run.json): validation fraction, gap, every,
     margin, and the clean recordings in training order
  2. rebuilds the split, calibration and normalisation with train.py's
     prepare_data (the same code as in training) from the clean CAF files in
     the GPS_L1CA folder
  3. checks that this reproduces the run: same P, noise references and number
     of validation CAFs; and that the recomputed 'mean' score matches the
     saved one (small differences are possible: training ran on a GPU,
     this runs on the CPU)
  4. computes the SSIM of every validation CAF vs its time-averaged
     reconstruction (evaluate.ssim_batch, the same as in evaluation)
  5. saves <run>/val_ssim.npz with
       ssim : SSIM per validation CAF (same order as val_scores.npz)
       mean : the recomputed 'mean' score (for the check)

evaluate.py / evaluate2.py (--score ssim) and detect.py (score 'ssim' with
baseline 'training') then use 1 - ssim from this file.

Run from the python folder (environment snn-spoof-detection), once per run:
  python add_val_ssim.py --run runs/stage1_results_none_maxpool/run
  python add_val_ssim.py --run runs/stage2_bn_results/run
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

import evaluate
from train import ROOT, prepare_data


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SSIM of the clean validation CAFs of a training run")
    p.add_argument("--run", required=True, help="run folder (best.pt, run.json, normalizer.json, val_scores.npz)")
    p.add_argument("--clean-dir", default=str(ROOT),
                   help="folder with the clean cafResults files (default: GPS_L1CA)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    return p.parse_args(argv)


def load_model(run_dir, device):
    """Stage-1 or stage-2 model of the run (the stage is read from best.pt)."""
    stage = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False).get("stage", 1)
    if stage == 2:
        import evaluate2
        model, norm, ck, val = evaluate2.load_run2(run_dir, device)
    else:
        model, norm, ck, val = evaluate.load_run(run_dir, device)
    return stage, model, norm, ck, val


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.run)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    summary = json.loads((run_dir / "run.json").read_text())
    stage, model, norm, ck, val = load_model(run_dir, device)
    print(f"Run {run_dir}: stage {stage}, best epoch {ck['epoch']}")

    # 1-2. Same data settings as in training, clean files from this computer
    t_args = summary["args"]
    clean = [str(Path(args.clean_dir) / rec["file"]) for rec in summary["recordings"]]
    for f in clean:
        if not Path(f).is_file():
            raise FileNotFoundError(f"clean recording not found: {f} (use --clean-dir)")
    data_args = SimpleNamespace(clean=clean, val_fraction=t_args["val_fraction"], gap=t_args["gap"],
                                every=t_args["every"], margin_db=t_args["margin_db"])
    print("Rebuilding the validation CAFs with train.prepare_data:")
    for f in clean:
        print(f"  {f}")
    t0 = time.time()
    _, val_ds, norm2, noise_refs, info = prepare_data(data_args)

    # 3. Same split and normalisation as the training run?
    problems = []
    if not np.isclose(norm2.P, ck["P"], rtol=1e-6):
        problems.append(f"P {norm2.P:.6g} vs {ck['P']:.6g} in best.pt")
    for rec_new, rec_old in zip(info, ck["recordings"]):
        if rec_new["n_val"] != rec_old["n_val"]:
            problems.append(f"{rec_new['file']}: {rec_new['n_val']} validation CAFs vs {rec_old['n_val']}")
        if not np.isclose(rec_new["noise_ref"], rec_old["noise_ref"], rtol=1e-6):
            problems.append(f"{rec_new['file']}: noise reference differs")
    if len(val_ds) != len(val["mean"]):
        problems.append(f"{len(val_ds)} validation CAFs vs {len(val['mean'])} in val_scores.npz")
    if problems:
        raise SystemExit("The rebuilt validation data does not match the run:\n  " + "\n  ".join(problems))
    print(f"  same P ({norm2.P:.3f}), noise references and {len(val_ds)} validation CAFs as the run "
          f"({time.time() - t0:.0f} s)")

    # 4. Score: same computation as evaluate.score_cafs
    ssim, mean = [], []
    with torch.no_grad():
        for x, y in DataLoader(val_ds, batch_size=args.batch, shuffle=False):
            x, y = x.to(device), y.to(device)
            recon = model(x)["recon_seq"][:, :, 0].mean(dim=0)          # (B, H, W)
            mean.append(((recon - y) ** 2).mean(dim=(1, 2)).cpu().numpy())
            ssim.append(evaluate.ssim_batch(y.cpu().numpy(), recon.cpu().numpy()))
    ssim, mean = np.concatenate(ssim), np.concatenate(mean)

    rel = np.abs(mean - val["mean"]) / np.maximum(val["mean"], 1e-12)
    corr = float(np.corrcoef(mean, val["mean"])[0, 1])
    print(f"Check of the 'mean' score against val_scores.npz: correlation {corr:.6f}, "
          f"median relative difference {np.median(rel):.2e}, max {rel.max():.2e}")
    if corr < 0.99:
        raise SystemExit("Recomputed scores do not match the saved ones: not saving.")

    out = run_dir / "val_ssim.npz"
    np.savez(out, ssim=ssim, mean=mean)
    print(f"Clean validation SSIM: median {np.median(ssim):.4f}, 1st percentile {np.percentile(ssim, 1):.4f}")
    print(f"1 - SSIM threshold ({ck.get('threshold_q', 0.99):.0%} KDE): "
          f"{evaluate.kde_threshold(1.0 - ssim, ck.get('threshold_q', 0.99)):.4e}")
    print(f"Saved to {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
