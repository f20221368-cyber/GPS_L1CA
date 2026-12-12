"""
train3.py - stage 3 training: the stage-2 generator (autoencoder + E) and the
spiking discriminator D (snn_stage3.py), trained adversarially, GANomaly style.

train.py and train2.py are NOT changed. This script uses their data pipeline
(prepare_data), KDE threshold, validation scores and combined score, so all
three stages are trained and scored on exactly the same data. Per batch:

  1. G step : w_adv * L_adv + w_con * SMSE + w_lat * ||z - z_hat||^2
              (GANomaly weights 1 / 50 / 1), only G's optimiser steps
  2. D step : 0.5 * (BCE(D(real) -> 1) + BCE(D(fake) -> 0)), only D's
              optimiser steps (every --d-every batches)
  3. if D's loss < --d-reset (1e-5): D gets fresh random weights
     (GANomaly's rule against a discriminator that has won completely)

Best epoch = lowest validation w_con * SMSE + w_lat * latent, the same number
stage 2 uses. The adversarial term is NOT part of it: it depends on how strong
D happens to be at that epoch, so it cannot be compared between epochs.
The spoofing score is unchanged (Wang eq. 15); D is not saved into the score.

history.csv: as train2.py plus train_adv, d_loss, d_real, d_fake (mean
D(real) / D(fake) over the epoch) and d_resets. Healthy: d_loss clearly above
0, D(real) above D(fake) but not 1.000 / 0.000 all the time, d_resets small.

Options to weaken D if it wins all the time (all off by default, Wang gives
no adversarial settings): --d-base 8 (D ~1/4 the size), --d-lr (smaller D
learning rate), --d-every 2 (update D every 2nd batch).
--init-from: start G from a trained stage-2 best.pt instead of from scratch.

Output folder (default python/runs/stage3): same files as train2.py, and
best.pt also holds D's weights (key "disc") for analysis.

Run from the python folder (environment snn-spoof-detection):
  python train3.py --epochs 1 --max-steps-per-epoch 20 --out runs/quick3      quick test
  python train3.py                                                            full run
  python train3.py --resume                                                  continue after an interruption
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from snn_detector import MAXPOOL_CHOICES, SKIP_JOIN_CHOICES, count_parameters
from snn_stage2 import E_INPUTS, LAT_MODES
from snn_stage3 import (ADV_LOSSES, SpikingDiscriminator, discriminator_loss,
                        generator_loss, reinit_discriminator)
from train import DEFAULT_CLEAN, HERE, kde_threshold, prepare_data
from train2 import (HISTORY_FIELDS as HISTORY2, SCORE_TYPES, add_combined,
                    build_model, evaluate, lat_key)

DEFAULT_OUT = str(HERE / "runs" / "stage3")
HISTORY_FIELDS = (HISTORY2[:4] + ["train_adv"] + HISTORY2[4:-2]
                  + ["d_loss", "d_real", "d_fake", "d_resets"] + HISTORY2[-2:])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the stage-3 network (generator + discriminator) on clean CAFs")
    p.add_argument("--clean", nargs="+", default=DEFAULT_CLEAN,
                   help="clean cafResults .mat files (default: the two clean runs)")
    p.add_argument("--out", default=DEFAULT_OUT, help="output folder")
    p.add_argument("--epochs", type=int, default=20, help="maximum number of epochs")
    p.add_argument("--patience", type=int, default=3,
                   help="stop after this many epochs without validation improvement")
    p.add_argument("--batch", type=int, default=32, help="batch size")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate of G")
    p.add_argument("--beta1", type=float, default=0.5,
                   help="Adam beta1 of both optimisers (0.5 = GANomaly; 0.9 = Adam default)")
    p.add_argument("--every", type=int, default=10, help="use every n-th CAF")
    p.add_argument("--val-fraction", type=float, default=0.2,
                   help="fraction of each recording used for validation (at the end)")
    p.add_argument("--gap", type=int, default=100,
                   help="CAFs left out between the training and validation blocks")
    p.add_argument("--margin-db", type=float, default=2.0, help="margin added to P, in dB")
    p.add_argument("--threshold-q", type=float, default=0.99,
                   help="quantile of the KDE of clean validation scores used as threshold")
    # stage 2 (as in train2.py)
    p.add_argument("--w-con", type=float, default=50.0, help="weight of the reconstruction loss")
    p.add_argument("--w-lat", type=float, default=1.0, help="weight of the latent loss")
    p.add_argument("--lat-mode", choices=LAT_MODES, default="step",
                   help="latent loss per timestep or on firing rates")
    p.add_argument("--e-input", choices=E_INPUTS, default="mlif",
                   help="how the decoder output is turned into spikes for E")
    p.add_argument("--score-lambda", type=float, default=0.9,
                   help="weight of the reconstruction part in the combined score (eq. 15)")
    # stage 3
    p.add_argument("--w-adv", type=float, default=1.0, help="weight of the adversarial loss")
    p.add_argument("--adv-loss", choices=ADV_LOSSES, default="feat",
                   help="generator's adversarial loss: feature matching (GANomaly) or BCE")
    p.add_argument("--d-base", type=int, default=16, help="channels after D's SCM")
    p.add_argument("--d-k3", type=int, default=5, help="kernel of D's wide branch F3")
    p.add_argument("--d-lr", type=float, default=0.0,
                   help="Adam learning rate of D (0 = same as --lr)")
    p.add_argument("--d-every", type=int, default=1, help="update D every n-th batch")
    p.add_argument("--d-reset", type=float, default=1e-5,
                   help="re-initialise D when its loss falls below this (0 = never)")
    p.add_argument("--init-from", default="",
                   help="stage-2 best.pt to start G from (default: random weights)")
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


def train_epoch(gen, disc, loader, opt_g, opt_d, device, args):
    """One pass over the training data, alternating G and D steps.
    Returns a dict of epoch means and the number of D resets."""
    gen.train()
    disc.train()
    keys = ("loss", "con", "lat", "adv", "d_loss", "d_real", "d_fake")
    sums, count, d_count, resets = dict.fromkeys(keys, 0.0), 0, 0, 0
    for b, (x, _y) in enumerate(loader, 1):
        if args.max_steps_per_epoch and b > args.max_steps_per_epoch:
            break
        x = x.to(device)
        out = gen(x)

        # 1) generator step (D's weights get gradients here, but opt_d does not step)
        opt_g.zero_grad()
        loss, con, lat, adv = generator_loss(out, x, disc, args.w_adv, args.w_con,
                                             args.w_lat, args.lat_mode, args.adv_loss)
        loss.backward()
        opt_g.step()
        n = len(x)
        for k, v in zip(keys[:4], (loss, con, lat, adv)):
            sums[k] += n * v.item()
        count += n

        # 2) discriminator step, on the same (detached) reconstructions
        if b % args.d_every == 0:
            opt_d.zero_grad()
            d_loss, p_real, p_fake = discriminator_loss(out, x, disc)
            d_loss.backward()
            opt_d.step()
            for k, v in zip(keys[4:], (d_loss, p_real, p_fake)):
                sums[k] += n * v.item()
            d_count += n
            # 3) GANomaly: D has won completely -> start D again
            if args.d_reset > 0 and d_loss.item() < args.d_reset:
                reinit_discriminator(disc)
                resets += 1

        if b % 20 == 0:
            print(f"    batch {b:>5}/{len(loader)}  G {loss.item():.5f}"
                  f"  (SMSE {con.item():.5f}, latent {lat.item():.5f}, adv {adv.item():.5f})"
                  f"  D {sums['d_loss'] / max(d_count, 1):.4f}", flush=True)
    means = {k: sums[k] / max(count, 1) for k in keys[:4]}
    means.update({k: sums[k] / max(d_count, 1) for k in keys[4:]})
    return means, resets


def write_history(path, rows):
    import csv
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
    gen = build_model(args).to(device)                                # from train2.py
    disc = SpikingDiscriminator(base=args.d_base, T=args.T, k3=args.d_k3).to(device)
    d_lr = args.d_lr if args.d_lr > 0 else args.lr
    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=d_lr, betas=(args.beta1, 0.999))
    print(f"Generator    : {count_parameters(gen):,} parameters, config {gen.config}")
    print(f"Discriminator: {count_parameters(disc):,} parameters, config {disc.config}")
    print(f"Device {device}.  G loss: {args.w_adv} x adv ({args.adv_loss}) + {args.w_con} x SMSE"
          f" + {args.w_lat} x latent ({args.lat_mode}).  lr G {args.lr}, D {d_lr},"
          f" beta1 {args.beta1}, D every {args.d_every} batch(es), D reset below {args.d_reset}\n")

    # Settings that must not change between a run and its --resume
    data_args = {k: getattr(args, k) for k in
                 ("clean", "every", "val_fraction", "gap", "margin_db", "batch", "lr",
                  "w_con", "w_lat", "lat_mode", "w_adv", "adv_loss", "d_lr", "d_every",
                  "beta1", "init_from")}
    state = {"epoch": 0, "best": float("inf"), "bad": 0, "history": []}
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck["config"] != gen.config or ck["disc_config"] != disc.config:
            raise ValueError(f"{last_path} was made with another model config: "
                             f"{ck['config']} / {ck['disc_config']}")
        if ck.get("data_args", data_args) != data_args:
            raise ValueError(f"{last_path} was made with other data/training settings: "
                             f"{ck['data_args']}")
        gen.load_state_dict(ck["model"])
        disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt"])
        opt_d.load_state_dict(ck["opt_d"])
        state = ck["state"]
        print(f"Resumed after epoch {state['epoch']}\n")
    elif args.resume:
        print("No last.pt found, starting from scratch.\n")
    if args.init_from and state["epoch"] == 0:
        ck2 = torch.load(args.init_from, map_location=device, weights_only=False)
        if ck2.get("stage") != 2 or ck2["config"] != gen.config:
            raise ValueError(f"{args.init_from} is not a stage-2 run with the same config "
                             f"(stage {ck2.get('stage')}, config {ck2['config']})")
        gen.load_state_dict(ck2["model"])
        print(f"Generator starts from {args.init_from} (stage-2 epoch {ck2['epoch']})\n")

    already_stopped = state["bad"] >= args.patience
    if already_stopped:
        print("This run had already stopped early; only recomputing the thresholds.\n")

    for epoch in range(state["epoch"] + 1, args.epochs + 1):
        if already_stopped:
            break
        t0 = time.time()
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        tr, resets = train_epoch(gen, disc, train_loader, opt_g, opt_d, device, args)
        val, _ = evaluate(gen, val_loader, device, args)                 # from train2.py

        improved = val["loss"] < state["best"]
        if improved:
            state["best"], state["bad"] = val["loss"], 0
            torch.save({"model": gen.state_dict(), "config": gen.config, "stage": 3,
                        "disc": disc.state_dict(), "disc_config": disc.config,
                        "P": norm.P, "noise_refs": noise_refs, "margin_db": args.margin_db,
                        "every": args.every, "w_con": args.w_con, "w_lat": args.w_lat,
                        "w_adv": args.w_adv, "adv_loss": args.adv_loss,
                        "lat_mode": args.lat_mode, "epoch": epoch,
                        "val_loss": val["loss"]}, best_path)
            status = "saved best"
        else:
            state["bad"] += 1
            status = f"no improvement ({state['bad']}/{args.patience})"

        secs = time.time() - t0
        state["epoch"] = epoch
        state["history"].append({
            "epoch": epoch, "train_loss": tr["loss"], "train_con": tr["con"],
            "train_lat": tr["lat"], "train_adv": tr["adv"],
            "val_loss": val["loss"], "val_con": val["con"], "val_lat": val["lat"],
            "z_rate": val["z_rate"], "zhat_rate": val["zhat_rate"],
            "e_in_rate": val["e_in_rate"], "d_loss": tr["d_loss"], "d_real": tr["d_real"],
            "d_fake": tr["d_fake"], "d_resets": resets,
            "seconds": round(secs, 1), "improved": improved})
        torch.save({"model": gen.state_dict(), "opt": opt_g.state_dict(),
                    "disc": disc.state_dict(), "opt_d": opt_d.state_dict(),
                    "state": state, "config": gen.config, "disc_config": disc.config,
                    "data_args": data_args}, last_path)
        write_history(out / "history.csv", state["history"])
        print(f"  train G {tr['loss']:.5f} (SMSE {tr['con']:.5f}, latent {tr['lat']:.5f},"
              f" adv {tr['adv']:.5f})  val {val['loss']:.5f} (SMSE {val['con']:.5f},"
              f" latent {val['lat']:.5f})")
        print(f"  D loss {tr['d_loss']:.4f}  D(real) {tr['d_real']:.3f}  D(fake) {tr['d_fake']:.3f}"
              f"  D resets {resets}")
        print(f"  firing rates  z {val['z_rate']:.3f}  z_hat {val['zhat_rate']:.3f}"
              f"  E input {val['e_in_rate']:.3f}   best {state['best']:.5f}  {status}"
              f"  {secs / 60:.1f} min\n", flush=True)
        if val["z_rate"] < 1e-3 or val["zhat_rate"] < 1e-3 or val["e_in_rate"] < 1e-3:
            print("  WARNING: a spiking layer is (almost) silent, so the latent loss "
                  "says little. See the docstring of train2.py.\n")

        if state["bad"] >= args.patience:
            print(f"Early stopping: no validation improvement for {args.patience} epochs.")
            break

    # Thresholds from the best generator's scores on the clean validation CAFs
    if not best_path.exists():
        raise RuntimeError("No epoch finished, so there is no best model to save.")
    ck = torch.load(best_path, map_location=device, weights_only=False)
    gen.load_state_dict(ck["model"])
    _, val_scores = evaluate(gen, val_loader, device, args)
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

    summary = {"args": vars(args), "stage": 3, "epochs_run": state["epoch"],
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
