"""
train2.py - stage 2 training: the stage-1 autoencoder plus the second encoder
E (snn_stage2.py), trained together with reconstruction + latent loss.

train.py (stage 1) is NOT changed. This script imports its data pipeline
(load, split, calibrate, normalise) and its KDE threshold, so both stages use
exactly the same data. What is new compared with train.py:
  * model : snn_stage2.SpikingGANomalyGenerator (autoencoder + E)
  * loss  : w_con * SMSE + w_lat * ||z - z_hat||^2      (GANomaly weights 50 / 1)
  * history.csv also logs both loss parts and the firing rates of z, z_hat and
    E's input spikes. If z or z_hat go silent (rate ~0), the latent loss is 0
    for a useless reason: the skip connection lets the decoder work without z,
    so the network can switch the latent off. Watch these columns.
  * scores on the clean validation CAFs, each with a KDE threshold:
      mean / last / smse : reconstruction error S_con, as in stage 1
      lat / lat_rate     : latent error S_lat, per timestep / on firing rates
      combined           : Wang eq. 15, S = lam * S_con + (1 - lam) * S_lat,
                           with S_con = mean score and S_lat = the --lat-mode
                           score. The two parts have very different sizes, so
                           each is first divided by its median on the clean
                           validation CAFs (our choice; Wang gives no scaling).
                           lam = --score-lambda, default 0.9 (Skip-GANomaly).

Output folder (default python/runs/stage2): same files as train.py.

Run from the python folder (environment snn-spoof-detection):
  python train2.py --epochs 1 --max-steps-per-epoch 20 --out runs/quick2   quick test
  python train2.py                                                         full run
  python train2.py --resume                                               continue after an interruption
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from snn_detector import MAXPOOL_CHOICES, SKIP_JOIN_CHOICES, count_parameters
from snn_stage2 import (E_INPUTS, LAT_MODES, SpikingGANomalyGenerator,
                        latent_per_sample, stage2_loss)
from train import DEFAULT_CLEAN, HERE, kde_threshold, prepare_data

DEFAULT_OUT = str(HERE / "runs" / "stage2")
SCORE_TYPES = ("mean", "last", "smse", "lat", "lat_rate", "combined")
HISTORY_FIELDS = ["epoch", "train_loss", "train_con", "train_lat", "val_loss", "val_con",
                  "val_lat", "z_rate", "zhat_rate", "e_in_rate", "seconds", "improved"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the stage-2 network (autoencoder + E) on clean CAFs")
    p.add_argument("--clean", nargs="+", default=DEFAULT_CLEAN,
                   help="clean cafResults .mat files (default: the two clean runs)")
    p.add_argument("--out", default=DEFAULT_OUT, help="output folder")
    p.add_argument("--epochs", type=int, default=20, help="maximum number of epochs")
    p.add_argument("--patience", type=int, default=3,
                   help="stop after this many epochs without validation improvement")
    p.add_argument("--batch", type=int, default=32, help="batch size")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    p.add_argument("--every", type=int, default=10, help="use every n-th CAF")
    p.add_argument("--val-fraction", type=float, default=0.2,
                   help="fraction of each recording used for validation (at the end)")
    p.add_argument("--gap", type=int, default=100,
                   help="CAFs left out between the training and validation blocks")
    p.add_argument("--margin-db", type=float, default=2.0, help="margin added to P, in dB")
    p.add_argument("--threshold-q", type=float, default=0.99,
                   help="quantile of the KDE of clean validation scores used as threshold")
    # stage 2
    p.add_argument("--w-con", type=float, default=50.0, help="weight of the reconstruction loss")
    p.add_argument("--w-lat", type=float, default=1.0, help="weight of the latent loss")
    p.add_argument("--lat-mode", choices=LAT_MODES, default="step",
                   help="latent loss per timestep or on firing rates")
    p.add_argument("--e-input", choices=E_INPUTS, default="mlif",
                   help="how the decoder output is turned into spikes for E")
    p.add_argument("--score-lambda", type=float, default=0.9,
                   help="weight of the reconstruction part in the combined score (eq. 15)")
    # model (as in train.py)
    p.add_argument("--base", type=int, default=16, help="channels after the SCM")
    p.add_argument("--T", type=int, default=10, help="timesteps")
    p.add_argument("--maxpool", choices=MAXPOOL_CHOICES, default="none", help="decoder max-pool")
    p.add_argument("--skip-join", choices=SKIP_JOIN_CHOICES, default="cat",
                   help="how the skip joins the decoder")
    p.add_argument("--no-skip", action="store_true", help="remove the SRC skip connection")
    p.add_argument("--no-bottleneck-src", action="store_true",
                   help="remove the SRC at the bottleneck")
    p.add_argument("--resume", action="store_true",
                   help="continue from last.pt in the output folder")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--max-steps-per-epoch", type=int, default=0,
                   help="QUICK TEST ONLY: limit training and validation batches (0 = all)")
    return p.parse_args(argv)


def build_model(args):
    return SpikingGANomalyGenerator(e_input=args.e_input, in_channels=1, base=args.base,
                                    T=args.T, maxpool=args.maxpool, skip=not args.no_skip,
                                    skip_join=args.skip_join,
                                    bottleneck_src=not args.no_bottleneck_src)


def train_epoch(model, loader, opt, device, args):
    """One pass over the training data. Returns mean (total, contextual, latent) loss."""
    model.train()
    sums, count = np.zeros(3), 0
    for b, (x, y) in enumerate(loader, 1):
        if args.max_steps_per_epoch and b > args.max_steps_per_epoch:
            break
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss, con, lat = stage2_loss(model(x), y, args.w_con, args.w_lat, args.lat_mode)
        loss.backward()
        opt.step()
        sums += len(x) * np.array([loss.item(), con.item(), lat.item()])
        count += len(x)
        if b % 20 == 0:
            print(f"    batch {b:>5}/{len(loader)}  loss {loss.item():.5f}"
                  f"  (SMSE {con.item():.5f}, latent {lat.item():.5f})", flush=True)
    return sums / max(count, 1)


@torch.no_grad()
def evaluate(model, loader, device, args):
    """Validation losses, firing rates and the per-CAF scores.

    Returns (stats dict, {score type: numpy array, one value per CAF}).
    The 'combined' score is added later, once its scaling is known.
    """
    model.eval()
    raw = ("mean", "last", "smse", "lat", "lat_rate")
    scores = {k: [] for k in raw}
    rates, count = np.zeros(3), 0
    for b, (x, y) in enumerate(loader, 1):
        if args.max_steps_per_epoch and b > args.max_steps_per_epoch:
            break
        x, y = x.to(device), y.to(device)
        out = model(x)
        seq = out["recon_seq"][:, :, 0]                        # (T, B, H, W)
        z, z_hat = out["latent"], out["latent_hat"]
        scores["smse"].append(((seq - y) ** 2).mean(dim=(0, 2, 3)).cpu())
        scores["mean"].append(((seq.mean(dim=0) - y) ** 2).mean(dim=(1, 2)).cpu())
        scores["last"].append(((seq[-1] - y) ** 2).mean(dim=(1, 2)).cpu())
        scores["lat"].append(latent_per_sample(z, z_hat, "step").cpu())
        scores["lat_rate"].append(latent_per_sample(z, z_hat, "rate").cpu())
        rates += len(x) * np.array([z.mean().item(), z_hat.mean().item(),
                                    out["e_spikes"].mean().item()])
        count += len(x)
    scores = {k: torch.cat(v).numpy() for k, v in scores.items()}
    con = float(scores["smse"].mean())
    lat = float(scores["lat" if args.lat_mode == "step" else "lat_rate"].mean())
    z_rate, zhat_rate, e_in_rate = rates / max(count, 1)
    stats = {"loss": args.w_con * con + args.w_lat * lat, "con": con, "lat": lat,
             "z_rate": z_rate, "zhat_rate": zhat_rate, "e_in_rate": e_in_rate}
    return stats, scores


def lat_key(args):
    return "lat" if args.lat_mode == "step" else "lat_rate"


def add_combined(scores, scale, lam, key):
    """Wang eq. 15 with each part divided by its clean-validation median."""
    scores["combined"] = (lam * scores["mean"] / scale["con"]
                          + (1 - lam) * scores[key] / scale["lat"])
    return scores


def write_history(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out / "last.pt", out / "best.pt"
    if args.max_steps_per_epoch:
        print(f"QUICK TEST: only {args.max_steps_per_epoch} batches per epoch. "
              "Results are not meaningful.\n")

    train_ds, val_ds, norm, noise_refs, info = prepare_data(args)     # from train.py
    print("Recordings:")
    for row in info:
        print(f"  {row['file']}  PRN {row['prn']}: {row['n_caf']} CAFs, "
              f"{row['n_train']} training and {row['n_val']} validation samples "
              f"(every {args.every}th), noise reference {row['noise_ref']:.3e}")
    print(f"Normaliser: P = {norm.P:.1f} ({10 * np.log10(norm.P):.1f} dB), "
          f"fitted on the training CAFs only (margin {args.margin_db} dB)")
    norm.save(out / "normalizer.json")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)
    model = build_model(args).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"Model: {count_parameters(model):,} parameters, device {device}, "
          f"config {model.config}")
    print(f"Loss: {args.w_con} x SMSE + {args.w_lat} x latent ({args.lat_mode})\n")

    # Settings that must not change between a run and its --resume
    data_args = {k: getattr(args, k) for k in
                 ("clean", "every", "val_fraction", "gap", "margin_db", "batch", "lr",
                  "w_con", "w_lat", "lat_mode")}
    state = {"epoch": 0, "best": float("inf"), "bad": 0, "history": []}
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck["config"] != model.config:
            raise ValueError(f"{last_path} was made with another model config: {ck['config']}")
        if ck.get("data_args", data_args) != data_args:
            raise ValueError(f"{last_path} was made with other data/training settings: "
                             f"{ck['data_args']}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"Resumed after epoch {state['epoch']}\n")
    elif args.resume:
        print("No last.pt found, starting from scratch.\n")

    already_stopped = state["bad"] >= args.patience
    if already_stopped:
        print("This run had already stopped early; only recomputing the thresholds.\n")

    for epoch in range(state["epoch"] + 1, args.epochs + 1):
        if already_stopped:
            break
        t0 = time.time()
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        tr_loss, tr_con, tr_lat = train_epoch(model, train_loader, opt, device, args)
        val, _ = evaluate(model, val_loader, device, args)

        improved = val["loss"] < state["best"]
        if improved:
            state["best"], state["bad"] = val["loss"], 0
            torch.save({"model": model.state_dict(), "config": model.config, "stage": 2,
                        "P": norm.P, "noise_refs": noise_refs, "margin_db": args.margin_db,
                        "every": args.every, "w_con": args.w_con, "w_lat": args.w_lat,
                        "lat_mode": args.lat_mode, "epoch": epoch,
                        "val_loss": val["loss"]}, best_path)
            status = "saved best"
        else:
            state["bad"] += 1
            status = f"no improvement ({state['bad']}/{args.patience})"

        secs = time.time() - t0
        state["epoch"] = epoch
        state["history"].append({
            "epoch": epoch, "train_loss": tr_loss, "train_con": tr_con, "train_lat": tr_lat,
            "val_loss": val["loss"], "val_con": val["con"], "val_lat": val["lat"],
            "z_rate": val["z_rate"], "zhat_rate": val["zhat_rate"],
            "e_in_rate": val["e_in_rate"], "seconds": round(secs, 1), "improved": improved})
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "state": state, "config": model.config,
                    "data_args": data_args}, last_path)
        write_history(out / "history.csv", state["history"])
        print(f"  train {tr_loss:.5f} (SMSE {tr_con:.5f}, latent {tr_lat:.5f})"
              f"  val {val['loss']:.5f} (SMSE {val['con']:.5f}, latent {val['lat']:.5f})")
        print(f"  firing rates  z {val['z_rate']:.3f}  z_hat {val['zhat_rate']:.3f}"
              f"  E input {val['e_in_rate']:.3f}   best {state['best']:.5f}  {status}"
              f"  {secs / 60:.1f} min\n", flush=True)
        if val["z_rate"] < 1e-3 or val["zhat_rate"] < 1e-3 or val["e_in_rate"] < 1e-3:
            print("  WARNING: a spiking layer is (almost) silent, so the latent loss "
                  "says little. See the docstring of train2.py.\n")

        if state["bad"] >= args.patience:
            print(f"Early stopping: no validation improvement for {args.patience} epochs.")
            break

    # Thresholds from the best model's scores on the clean validation CAFs
    if not best_path.exists():
        raise RuntimeError("No epoch finished, so there is no best model to save.")
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    _, val_scores = evaluate(model, val_loader, device, args)
    key = lat_key(args)
    scale = {"con": max(float(np.median(val_scores["mean"])), 1e-12),
             "lat": max(float(np.median(val_scores[key])), 1e-12)}
    if np.median(val_scores[key]) <= 0:
        print("WARNING: median latent score is 0 (z and z_hat identical or silent); "
              "the combined score then rests on the reconstruction part.")
    add_combined(val_scores, scale, args.score_lambda, key)
    thresholds = {k: kde_threshold(val_scores[k], args.threshold_q) for k in SCORE_TYPES}
    ck.update({"thresholds": thresholds, "threshold": thresholds["combined"],
               "threshold_q": args.threshold_q, "score_scale": scale,
               "score_lambda": args.score_lambda, "score_lat_key": key, "recordings": info})
    torch.save(ck, best_path)
    np.savez(out / "val_scores.npz", **val_scores)

    summary = {"args": vars(args), "stage": 2, "epochs_run": state["epoch"],
               "best_val_loss": state["best"], "best_epoch": ck["epoch"],
               "P": norm.P, "noise_refs": noise_refs, "recordings": info,
               "thresholds": thresholds, "threshold_q": args.threshold_q,
               "score_scale": scale, "score_lambda": args.score_lambda,
               "val_score_median": {k: float(np.median(v)) for k, v in val_scores.items()},
               "val_score_count": int(len(val_scores["mean"]))}
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    print(f"Best epoch {ck['epoch']}, validation loss {state['best']:.5f}")
    print(f"Thresholds ({args.threshold_q:.0%} KDE of {len(val_scores['mean'])} clean "
          f"validation scores):")
    for k in SCORE_TYPES:
        print(f"  {k:<9} {thresholds[k]:.5f}   (median clean score "
              f"{np.median(val_scores[k]):.5f})")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
