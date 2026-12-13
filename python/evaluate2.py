"""
evaluate2.py - test a trained STAGE-2 detector (train2.py) or STAGE-3 detector
(train3.py, same generator and scores) on the TEXBAT spoofing recordings ds2-ds8.

Everything (calibration, labels, KDE threshold, transient detection, CUSUM,
metrics, SSIM, plots, outputs) is done by evaluate.py, which is NOT changed.
This file only swaps in the two stage-specific parts:
  * load_run2   : rebuilds snn_stage2.SpikingGANomalyGenerator (G_E, G_D and
                  the second encoder E) from the stage-2 best.pt
  * score_cafs2 : besides the reconstruction scores of stage 1 it computes
                    lat      ||z - z_hat||^2 per timestep   (Wang eq. 17)
                    lat_rate the same on firing rates
                    combined Wang eq. 15: lam * S_con + (1 - lam) * S_lat,
                             each part divided by its median on the clean
                             validation CAFs, lam from training (0.9).
                  exactly as train2.py computed them for its thresholds.

Default decision score: combined (Wang's spoofing score). Any other score can
be chosen with --score (mean / last / smse / lat / lat_rate / combined, or ssim =
1 - SSIM after add_val_ssim.py), so
stage 1 and stage 2 can be compared score by score.

Outputs: <run>/eval_<score>_<thresholds>/, the same files as evaluate.py
(summary.csv also has AUC_lat, AUC_lat_rate, AUC_combined).

Run from the python folder (environment snn-spoof-detection), with the
stage-2 results unzipped to python/runs/stage2_results/:
  python evaluate2.py --run runs/stage2_results/run
  python evaluate2.py --run runs/stage2_results/run --score mean      reconstruction part only
  python evaluate2.py --run runs/stage2_results/run --files ../cafResults_ds4_PRN23.mat
All options of evaluate.py work (python evaluate.py --help).
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import evaluate
from caf_data import CAFDataset, CAFNormalizer
from snn_stage2 import SpikingGANomalyGenerator, latent_per_sample

SCORE_TYPES2 = ("mean", "last", "smse", "lat", "lat_rate", "combined")


def load_run2(run_dir, device):
    """Model, normaliser, checkpoint and clean validation scores of a train2.py run."""
    run_dir = Path(run_dir)
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    if ck.get("stage", 1) not in (2, 3):
        raise ValueError("evaluate2.py is for stage-2 (train2.py) and stage-3 (train3.py) runs; "
                         "use evaluate.py for stage 1.")
    # Stage 3: same generator and scores as stage 2 (the discriminator is not part of the score)
    for key in ("score_scale", "score_lambda", "score_lat_key", "thresholds"):
        if key not in ck:
            raise ValueError(f"best.pt has no '{key}': the training did not finish")
    model = SpikingGANomalyGenerator(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    norm = CAFNormalizer.load(run_dir / "normalizer.json")
    if not np.isclose(norm.P, ck["P"]):
        raise ValueError("normalizer.json and best.pt have different P")
    val = dict(np.load(run_dir / "val_scores.npz"))
    evaluate.add_val_ssim_scores(val, run_dir)            # 1 - SSIM, if add_val_ssim.py was run
    model.score_info = {k: ck[k] for k in ("score_scale", "score_lambda", "score_lat_key")}
    return model, norm, ck, val


@torch.no_grad()
def score_cafs2(model, cafs, idx, device, batch):
    """All stage-2 scores and SSIM for the normalised CAFs cafs[idx].
    Returns (scores dict, ssim array), like evaluate.score_cafs."""
    ds = CAFDataset(cafs, idx, window=1, step=1)
    loader = DataLoader(ds, batch_size=batch, shuffle=False)
    raw = ("mean", "last", "smse", "lat", "lat_rate")
    scores = {k: [] for k in raw}
    ssim = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        seq = out["recon_seq"][:, :, 0]                       # (T, B, H, W)
        recon = seq.mean(dim=0)                               # time-averaged reconstruction
        z, z_hat = out["latent"], out["latent_hat"]
        scores["smse"].append(((seq - y) ** 2).mean(dim=(0, 2, 3)).cpu())
        scores["mean"].append(((recon - y) ** 2).mean(dim=(1, 2)).cpu())
        scores["last"].append(((seq[-1] - y) ** 2).mean(dim=(1, 2)).cpu())
        scores["lat"].append(latent_per_sample(z, z_hat, "step").cpu())
        scores["lat_rate"].append(latent_per_sample(z, z_hat, "rate").cpu())
        ssim.append(evaluate.ssim_batch(y.cpu().numpy(), recon.cpu().numpy()))
    scores = {k: torch.cat(v).numpy() for k, v in scores.items()}

    # Wang eq. 15, scaled exactly as in train2.py (add_combined)
    info = model.score_info
    lam, key, scale = info["score_lambda"], info["score_lat_key"], info["score_scale"]
    scores["combined"] = lam * scores["mean"] / scale["con"] + (1 - lam) * scores[key] / scale["lat"]
    return scores, np.concatenate(ssim)


def install():
    """Make evaluate.py use the stage-2 model and scores (evaluate.py itself is unchanged)."""
    evaluate.SCORE_TYPES = SCORE_TYPES2
    evaluate.load_run = load_run2
    evaluate.score_cafs = score_cafs2


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(a == "--score" or a.startswith("--score=") for a in argv):
        argv += ["--score", "combined"]      # Wang's spoofing score is the stage-2 default
    install()
    evaluate.main(argv)


if __name__ == "__main__":
    main()
