"""
train.py - stage 1 training of the spiking autoencoder (snn_detector.py).

Trains on the CLEAN recordings only. The network learns to reconstruct normal
CAFs; later (evaluate.py) a CAF it reconstructs badly is flagged as spoofed.

What happens, in order
  1. Load the clean .mat files and check they used the same CAF settings.
  2. Split each recording in time: first 80% train, 100-CAF gap, last 20% validation.
  3. Calibrate each recording on its clean first 30 s (noise floor), then fit the
     normaliser limit P on the TRAINING part only (+ --margin-db). Save it.
  4. Train with Adam on SMSE (eq. 14), using every --every-th CAF, batch --batch.
     After each epoch: validation loss, checkpoint, early stopping.
  5. Take the best model, score the validation CAFs, and set the detection
     threshold at the --threshold-q point of a Gaussian KDE of those scores.

Output folder (default python/runs/stage1)
  normalizer.json   fitted P and calibration settings
  last.pt           latest epoch (used by --resume)
  best.pt           best model so far + config + P + noise references + thresholds
  history.csv       train and validation loss per epoch
  val_scores.npz    clean validation scores (mean, last, smse) of the best model
  run.json          summary of this run

Run from the python folder (environment snn-spoof-detection):
  python train.py --epochs 1 --max-steps-per-epoch 20 --out runs/quick   quick test
  python train.py                                                        full run
  python train.py --resume                                              continue after an interruption
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from snn_detector import (MAXPOOL_CHOICES, SKIP_JOIN_CHOICES, SpikingAutoencoder,
                          count_parameters, smse_loss)
from caf_data import (CAFDataset, CAFNormalizer, check_consistent,
                      load_caf_file, time_block_split)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_CLEAN = [str(ROOT / "cafResults_cleanStatic_PRN23.mat"),
                 str(ROOT / "cafResults_cleanDynamic_PRN15.mat")]
DEFAULT_OUT = str(HERE / "runs" / "stage1")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the stage 1 spiking autoencoder on clean CAFs")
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
    return SpikingAutoencoder(in_channels=1, base=args.base, T=args.T,
                              maxpool=args.maxpool, skip=not args.no_skip,
                              skip_join=args.skip_join,
                              bottleneck_src=not args.no_bottleneck_src)


def prepare_data(args):
    """Load, split, calibrate and normalise the clean recordings.

    Returns (train_dataset, val_dataset, normalizer, noise_refs, info).
    """
    channels, settings, names = [], [], []
    for path in args.clean:
        chs, s = load_caf_file(path)
        if len(chs) != 1:
            raise ValueError(f"{path}: expected one channel, found {len(chs)}")
        channels.append(chs[0])
        settings.append(s)
        names.append(Path(path).name)
    check_consistent(settings, names)      # raises if the files differ in CAF settings

    norm = CAFNormalizer(margin_db=args.margin_db)
    splits, noise_refs, train_peaks = [], [], []
    for ch in channels:
        train_idx, val_idx = time_block_split(len(ch), args.val_fraction, args.gap)
        noise_ref = norm.calibrate(ch)                       # clean first 30 s
        cal_peaks = CAFNormalizer.peaks(ch.caf) / noise_ref
        train_peaks.append(cal_peaks[train_idx])             # TRAINING part only
        splits.append((train_idx, val_idx))
        noise_refs.append(float(noise_ref))

    # Same rule as CAFNormalizer.fit, but on the training part only
    p = float(np.percentile(np.concatenate(train_peaks), norm.percentile))
    norm.P = p * 10 ** (args.margin_db / 10)

    train_sets, val_sets, info = [], [], []
    for ch, name, noise_ref, (tr, va) in zip(channels, names, noise_refs, splits):
        cafs = norm.transform(ch.caf, noise_ref, inplace=True)   # normalise in place
        train_sets.append(CAFDataset(cafs, tr, window=1, step=args.every))
        val_sets.append(CAFDataset(cafs, va, window=1, step=args.every))
        info.append({"file": name, "prn": int(ch.prn), "n_caf": len(ch),
                     "n_train": len(train_sets[-1]), "n_val": len(val_sets[-1]),
                     "noise_ref": noise_ref})
    return ConcatDataset(train_sets), ConcatDataset(val_sets), norm, noise_refs, info


def train_epoch(model, loader, opt, device, max_batches=0):
    model.train()
    total, count = 0.0, 0
    for b, (x, y) in enumerate(loader, 1):
        if max_batches and b > max_batches:
            break
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = smse_loss(model(x)["recon_seq"], y)
        loss.backward()
        opt.step()
        total += loss.item() * len(x)
        count += len(x)
        if b % 20 == 0:
            print(f"    batch {b:>5}/{len(loader)}  loss {loss.item():.5f}", flush=True)
    return total / max(count, 1)


SCORE_TYPES = ("mean", "last", "smse")


@torch.no_grad()
def evaluate(model, loader, device, max_batches=0):
    """Mean SMSE loss over the loader, and three per-CAF spoofing scores
    (the three options evaluate.py will compare):
      mean : squared error between the CAF and the time-average of the output
      last : squared error between the CAF and the output at the last timestep
      smse : squared error at every timestep, averaged (= the training loss)
    Returns (loss, {score type: numpy array with one score per CAF})."""
    model.eval()
    scores = {k: [] for k in SCORE_TYPES}
    for b, (x, y) in enumerate(loader, 1):
        if max_batches and b > max_batches:
            break
        x, y = x.to(device), y.to(device)
        seq = model(x)["recon_seq"][:, :, 0]                 # (T, B, H, W)
        scores["smse"].append(((seq - y) ** 2).mean(dim=(0, 2, 3)).cpu())  # = smse_per_sample
        scores["mean"].append(((seq.mean(dim=0) - y) ** 2).mean(dim=(1, 2)).cpu())
        scores["last"].append(((seq[-1] - y) ** 2).mean(dim=(1, 2)).cpu())
    scores = {k: torch.cat(v).numpy() for k, v in scores.items()}
    return float(scores["smse"].mean()), scores


def kde_threshold(scores, q):
    """Value below which a fraction q of a Gaussian kernel density estimate of
    `scores` lies (Silverman bandwidth). Scores above it are flagged."""
    s = torch.as_tensor(np.asarray(scores), dtype=torch.float64)
    n = len(s)
    if n < 2:
        raise ValueError("kde_threshold needs at least 2 scores")
    h = 1.06 * max(s.std().item(), 1e-12) * n ** (-0.2)
    grid = torch.linspace(s.min().item() - 4 * h, s.max().item() + 4 * h, 4001,
                          dtype=torch.float64)
    cdf = torch.special.ndtr((grid[:, None] - s[None, :]) / h).mean(dim=1)
    return float(grid[torch.nonzero(cdf >= q)[0, 0]])


def save_best(path, model, norm, noise_refs, args, epoch, val_loss):
    torch.save({"model": model.state_dict(), "config": model.config, "P": norm.P,
                "noise_refs": noise_refs, "margin_db": args.margin_db,
                "every": args.every, "epoch": epoch, "val_loss": val_loss}, path)


def write_history(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss",
                                          "seconds", "improved"])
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

    train_ds, val_ds, norm, noise_refs, info = prepare_data(args)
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
          f"config {model.config}\n")

    # Settings that must not change between a run and its --resume
    data_args = {k: getattr(args, k) for k in
                 ("clean", "every", "val_fraction", "gap", "margin_db", "batch", "lr")}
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
        print("This run had already stopped early; only recomputing the threshold.\n")

    for epoch in range(state["epoch"] + 1, args.epochs + 1):
        if already_stopped:
            break
        t0 = time.time()
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        train_loss = train_epoch(model, train_loader, opt, device, args.max_steps_per_epoch)
        val_loss, _ = evaluate(model, val_loader, device, args.max_steps_per_epoch)

        improved = val_loss < state["best"]
        if improved:
            state["best"], state["bad"] = val_loss, 0
            save_best(best_path, model, norm, noise_refs, args, epoch, val_loss)
            status = "saved best"
        else:
            state["bad"] += 1
            status = f"no improvement ({state['bad']}/{args.patience})"

        secs = time.time() - t0
        state["epoch"] = epoch
        state["history"].append({"epoch": epoch, "train_loss": train_loss,
                                 "val_loss": val_loss, "seconds": round(secs, 1),
                                 "improved": improved})
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "state": state, "config": model.config,
                    "data_args": data_args}, last_path)
        write_history(out / "history.csv", state["history"])
        print(f"  train {train_loss:.5f}  val {val_loss:.5f}  "
              f"best {state['best']:.5f}  {status}  {secs / 60:.1f} min\n", flush=True)

        if state["bad"] >= args.patience:
            print(f"Early stopping: no validation improvement for {args.patience} epochs.")
            break

    # Threshold from the best model's scores on the clean validation CAFs
    if not best_path.exists():
        raise RuntimeError("No epoch finished, so there is no best model to save.")
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    _, val_scores = evaluate(model, val_loader, device, args.max_steps_per_epoch)
    thresholds = {k: kde_threshold(v, args.threshold_q) for k, v in val_scores.items()}
    ck["thresholds"] = thresholds          # one threshold per score type
    ck["threshold"] = thresholds["mean"]   # default score
    ck["threshold_q"] = args.threshold_q
    ck["recordings"] = info
    torch.save(ck, best_path)
    np.savez(out / "val_scores.npz", **val_scores)   # for re-fitting thresholds later

    summary = {"args": vars(args), "epochs_run": state["epoch"],
               "best_val_loss": state["best"], "best_epoch": ck["epoch"],
               "P": norm.P, "noise_refs": noise_refs, "recordings": info,
               "thresholds": thresholds, "threshold_q": args.threshold_q,
               "val_score_median": {k: float(np.median(v)) for k, v in val_scores.items()},
               "val_score_count": int(len(val_scores["mean"]))}
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    print(f"Best epoch {ck['epoch']}, validation loss {state['best']:.5f}")
    print(f"Thresholds ({args.threshold_q:.0%} KDE of {len(val_scores['mean'])} clean "
          f"validation scores):")
    for k in SCORE_TYPES:
        print(f"  {k:<5} {thresholds[k]:.5f}   (median clean score "
              f"{np.median(val_scores[k]):.5f})")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
