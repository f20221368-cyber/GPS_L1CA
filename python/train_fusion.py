"""
train_fusion.py - training of Wang et al.'s two-modality detection network:
G1 (CAF generator, as stages 2/3) + G2 (PDM generator, snn_pdm.py) + the
fusion discriminator with CAFM (snn_fusion.py), GANomaly style.

Nothing existing is changed. The CAF side uses train.py's data pipeline
(prepare_data: load, split, calibrate, normalise), so the CAFs, the
training/validation split and every-n-th sampling are exactly those of
stages 1-3. The PDM of the same moment is added to every CAF:

  --clean  cafResults_*.mat   (one channel each, as before)
  --vd     vd_*.npz           pdm_features.py build output of the SAME receiver
                              runs, in the same order as --clean
  PDM model: the VBGMMs are fitted HERE on the training block of the --vd files
             only (not on validation data) and saved as pdm_model.json in the
             output folder; --pdm-model <file> uses an existing one instead.
  CAFs whose detection vector is not complete (the first ~3 s of a run, before
  the first position fixes) are left out.

Per batch (as train3.py):
  1. G step : G1 + G2 together, one optimiser:
              (w_con SMSE_CAF + w_lat lat_CAF) + w_pdm (w_con SMSE_PDM + w_lat lat_PDM)
              + w_adv L_adv  (feature matching through the fusion D, default)
  2. D step : 0.5 (BCE(D(CAF, PDM) -> real) + BCE(D(CAF_hat, PDM_hat) -> fake))
  3. D gets fresh weights if its loss falls below --d-reset.
Best epoch = lowest validation loss without the adversarial term (as train3.py).

Scores on the clean validation samples (each with a KDE threshold):
  con_caf, lat_caf, con_pdm, lat_pdm : the four parts (con = 'mean' score of train2.py)
  fused     : Wang eqs. 15-17, each part divided by its clean median first,
              lam1 = --lam1 (CAF vs PDM), lam2 = --score-lambda (con vs lat)
  caf_only  : the same with lam1 = 1 (CAF modality alone, for the ablation)
  pdm_only  : the same with lam1 = 0 (PDM modality alone)

Output folder (default runs/fusion): best.pt (G1, G2, D, configs, PDM model,
normaliser, thresholds), last.pt (for --resume), history.csv, val_scores.npz,
run.json, pdm_model.json, normalizer.json.

Run from the python folder:
  python train_fusion.py --clean ../cafResults_A.mat ../cafResults_B.mat --vd runs/vd_A.npz runs/vd_B.npz \
                         --epochs 1 --max-steps-per-epoch 20 --out runs/quickF          quick test
  ... --init-from runs/stage3/best.pt --epochs 50 --patience 50                          full run (Kaggle)
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from caf_data import time_block_split
from snn_detector import MAXPOOL_CHOICES, SKIP_JOIN_CHOICES, count_parameters
from snn_stage2 import E_INPUTS, LAT_MODES, latent_per_sample
from snn_fusion import (ADV_LOSSES, FusionDiscriminator, discriminator_loss,
                        fused_score, generator_loss, reinit_discriminator)
from snn_pdm import build_pdm_generator
from pdm_vbgmm import PDMModel
from train import DEFAULT_CLEAN, HERE, kde_threshold, prepare_data
from train2 import build_model

DEFAULT_OUT = str(HERE / "runs" / "fusion")
PARTS = ("con_caf", "lat_caf", "con_pdm", "lat_pdm")
SCORE_TYPES = PARTS + ("fused", "caf_only", "pdm_only")
HISTORY_FIELDS = ["epoch", "train_loss", "train_con_caf", "train_con_pdm", "train_lat_caf",
                  "train_lat_pdm", "train_adv", "val_loss", "val_con_caf", "val_con_pdm",
                  "val_lat_caf", "val_lat_pdm", "z1_rate", "z1hat_rate", "e1_in_rate",
                  "z2_rate", "z2hat_rate", "e2_in_rate", "d_loss", "d_real", "d_fake",
                  "d_resets", "seconds", "improved"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train G1 (CAF) + G2 (PDM) + fusion discriminator")
    p.add_argument("--clean", nargs="+", default=DEFAULT_CLEAN, help="clean cafResults .mat files")
    p.add_argument("--vd", nargs="+", required=True,
                   help="vd .npz files of the same runs, same order as --clean")
    p.add_argument("--pdm-model", default="", help="existing pdm_model.json (default: fit here)")
    p.add_argument("--pdm-m", type=int, default=32, help="PDM width M when fitting here")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--beta1", type=float, default=0.5)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--gap", type=int, default=100)
    p.add_argument("--margin-db", type=float, default=2.0)
    p.add_argument("--threshold-q", type=float, default=0.99)
    # losses
    p.add_argument("--w-con", type=float, default=50.0)
    p.add_argument("--w-lat", type=float, default=1.0)
    p.add_argument("--w-pdm", type=float, default=1.0, help="weight of G2's loss relative to G1's")
    p.add_argument("--w-adv", type=float, default=1.0)
    p.add_argument("--adv-loss", choices=ADV_LOSSES, default="feat")
    p.add_argument("--lat-mode", choices=LAT_MODES, default="step")
    # score
    p.add_argument("--lam1", type=float, default=0.5, help="CAF weight in eqs. 16-17 (PDM: 1 - lam1)")
    p.add_argument("--score-lambda", type=float, default=0.9, help="lam2 of eq. 15 (reconstruction part)")
    # G1 (as train2/3)
    p.add_argument("--e-input", choices=E_INPUTS, default="bn_mlif")
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--maxpool", choices=MAXPOOL_CHOICES, default="none")
    p.add_argument("--skip-join", choices=SKIP_JOIN_CHOICES, default="cat")
    p.add_argument("--no-skip", action="store_true")
    p.add_argument("--no-bottleneck-src", action="store_true")
    p.add_argument("--init-from", default="", help="stage-2 or stage-3 best.pt to start G1 from")
    # G2
    p.add_argument("--pdm-base", type=int, default=8)
    p.add_argument("--pdm-e-bn-affine", action="store_true",
                   help="learnable BN before G2's E (old behaviour, E tends to go silent)")
    # D
    p.add_argument("--d-base", type=int, default=8)
    p.add_argument("--d-hidden", type=int, default=128)
    p.add_argument("--d-k3", type=int, default=5)
    p.add_argument("--d-lr", type=float, default=0.0, help="D learning rate (0 = --lr)")
    p.add_argument("--d-every", type=int, default=1)
    p.add_argument("--d-reset", type=float, default=1e-5)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-steps-per-epoch", type=int, default=0,
                   help="QUICK TEST ONLY: limit training and validation batches")
    args = p.parse_args(argv)
    if len(args.vd) != len(args.clean):
        p.error("--vd needs one file per --clean file, in the same order")
    return args


# =============================================================================
# Data: CAF (from train.prepare_data) + PDM of the same CAF
# =============================================================================
class PairedDataset(Dataset):
    """(CAF input (1, 61, 61), PDM (1, 27, M)) for the CAFs of one CAFDataset
    whose detection vector is complete."""

    def __init__(self, caf_ds, vd, valid, pdm_model):
        keep = valid[caf_ds.idx]
        self.caf_ds = caf_ds
        self.items = np.flatnonzero(keep)                       # positions in caf_ds
        self.pdm = torch.from_numpy(pdm_model.transform(vd[caf_ds.idx[keep]])).unsqueeze(1)
        self.n_dropped = int((~keep).sum())

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        x, _y = self.caf_ds[int(self.items[k])]
        return x, self.pdm[k]


def prepare_paired(args, out):
    train_ds, val_ds, norm, noise_refs, info = prepare_data(args)       # from train.py
    vds = []
    for path, row in zip(args.vd, info):
        z = np.load(path)
        if len(z["vd"]) != row["n_caf"]:
            raise ValueError(f"{path} has {len(z['vd'])} vectors but {row['file']} has "
                             f"{row['n_caf']} CAFs: not the same receiver run?")
        if int(z["prn"]) != row["prn"]:
            raise ValueError(f"{path} is PRN {int(z['prn'])}, {row['file']} is PRN {row['prn']}")
        vds.append((z["vd"], z["valid"], [str(s) for s in z["names"]]))

    if args.pdm_model:
        pdm_model = PDMModel.load(args.pdm_model)
        print(f"PDM model: {args.pdm_model} (make sure it was NOT fitted on validation data)")
    else:
        train_rows = []
        for vd, valid, _ in vds:
            tr, _va = time_block_split(len(vd), args.val_fraction, args.gap)
            train_rows.append(vd[tr][valid[tr]])
        print(f"Fitting the PDM model (VBGMM per feature) on "
              f"{sum(len(r) for r in train_rows)} training vectors...")
        pdm_model = PDMModel(m=args.pdm_m).fit(np.concatenate(train_rows), vds[0][2],
                                               verbose=False)
    pdm_model.save(out / "pdm_model.json")

    def pair(concat):
        sets = [PairedDataset(ds, vd, valid, pdm_model)
                for ds, (vd, valid, _) in zip(concat.datasets, vds)]
        return torch.utils.data.ConcatDataset(sets), sets

    train_p, train_sets = pair(train_ds)
    val_p, val_sets = pair(val_ds)
    for row, a, b in zip(info, train_sets, val_sets):
        row.update(n_train=len(a), n_val=len(b), dropped_incomplete=a.n_dropped + b.n_dropped)
    return train_p, val_p, norm, noise_refs, info, pdm_model


# =============================================================================
# Training and evaluation
# =============================================================================
def train_epoch(g1, g2, disc, loader, opt_g, opt_d, device, args):
    g1.train(); g2.train(); disc.train()
    keys = ("loss", "con_caf", "con_pdm", "lat_caf", "lat_pdm", "adv", "d_loss", "d_real", "d_fake")
    sums, count, d_count, resets = dict.fromkeys(keys, 0.0), 0, 0, 0
    for b, (caf, pdm) in enumerate(loader, 1):
        if args.max_steps_per_epoch and b > args.max_steps_per_epoch:
            break
        caf, pdm = caf.to(device), pdm.to(device)
        out1, out2 = g1(caf), g2(pdm)

        opt_g.zero_grad()
        loss, parts = generator_loss(out1, caf, out2, pdm, disc, args.w_adv, args.w_con,
                                     args.w_lat, args.w_pdm, args.lat_mode, args.adv_loss)
        loss.backward()
        opt_g.step()
        n = len(caf)
        sums["loss"] += n * loss.item()
        for k in keys[1:6]:
            sums[k] += n * parts[k].item()
        count += n

        if b % args.d_every == 0:
            opt_d.zero_grad()
            d_loss, p_real, p_fake = discriminator_loss(out1, caf, out2, pdm, disc)
            d_loss.backward()
            opt_d.step()
            for k, v in zip(keys[6:], (d_loss, p_real, p_fake)):
                sums[k] += n * v.item()
            d_count += n
            if args.d_reset > 0 and d_loss.item() < args.d_reset:
                reinit_discriminator(disc)
                resets += 1

        if b % 20 == 0:
            print(f"    batch {b:>5}/{len(loader)}  G {loss.item():.4f}  (SMSE caf {parts['con_caf'].item():.5f}"
                  f" pdm {parts['con_pdm'].item():.5f}, lat caf {parts['lat_caf'].item():.4f}"
                  f" pdm {parts['lat_pdm'].item():.4f}, adv {parts['adv'].item():.4f})"
                  f"  D {sums['d_loss'] / max(d_count, 1):.4f}", flush=True)
    means = {k: sums[k] / max(count, 1) for k in keys[:6]}
    means.update({k: sums[k] / max(d_count, 1) for k in keys[6:]})
    return means, resets


@torch.no_grad()
def evaluate(g1, g2, loader, device, args):
    """Validation losses, firing rates and the four per-sample score parts."""
    g1.eval(); g2.eval()
    parts = {k: [] for k in PARTS}
    smse = {"caf": [], "pdm": []}
    rates, count = np.zeros(6), 0
    for b, (caf, pdm) in enumerate(loader, 1):
        if args.max_steps_per_epoch and b > args.max_steps_per_epoch:
            break
        caf, pdm = caf.to(device), pdm.to(device)
        for name, g, x in (("caf", g1, caf), ("pdm", g2, pdm)):
            out = g(x)
            seq, y = out["recon_seq"][:, :, 0], x[:, -1]
            smse[name].append(((seq - y) ** 2).mean(dim=(0, 2, 3)).cpu())
            parts[f"con_{name}"].append(((seq.mean(dim=0) - y) ** 2).mean(dim=(1, 2)).cpu())
            parts[f"lat_{name}"].append(
                latent_per_sample(out["latent"], out["latent_hat"], args.lat_mode).cpu())
            j = 0 if name == "caf" else 3
            rates[j:j + 3] += len(x) * np.array([out["latent"].mean().item(),
                                                 out["latent_hat"].mean().item(),
                                                 out["e_spikes"].mean().item()])
        count += len(caf)
    parts = {k: torch.cat(v).numpy() for k, v in parts.items()}
    s_caf, s_pdm = float(torch.cat(smse["caf"]).mean()), float(torch.cat(smse["pdm"]).mean())
    l_caf, l_pdm = float(parts["lat_caf"].mean()), float(parts["lat_pdm"].mean())
    stats = {"loss": args.w_con * s_caf + args.w_lat * l_caf
                     + args.w_pdm * (args.w_con * s_pdm + args.w_lat * l_pdm),
             "con_caf": s_caf, "con_pdm": s_pdm, "lat_caf": l_caf, "lat_pdm": l_pdm}
    stats.update(zip(("z1_rate", "z1hat_rate", "e1_in_rate", "z2_rate", "z2hat_rate", "e2_in_rate"),
                     rates / max(count, 1)))
    return stats, parts


def add_scores(parts, scale, lam1, lam2):
    scores = dict(parts)
    scores["fused"] = fused_score(parts, lam1, lam2, scale)
    scores["caf_only"] = fused_score(parts, 1.0, lam2, scale)
    scores["pdm_only"] = fused_score(parts, 0.0, lam2, scale)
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
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out / "last.pt", out / "best.pt"
    if args.max_steps_per_epoch:
        print(f"QUICK TEST: only {args.max_steps_per_epoch} batches per epoch. "
              "Results are not meaningful.\n")

    train_ds, val_ds, norm, noise_refs, info, pdm_model = prepare_paired(args, out)
    print("Recordings:")
    for row in info:
        print(f"  {row['file']}  PRN {row['prn']}: {row['n_caf']} CAFs, {row['n_train']} training"
              f" and {row['n_val']} validation pairs (every {args.every}th;"
              f" {row['dropped_incomplete']} left out, detection vector incomplete)")
    print(f"Normaliser: P = {norm.P:.1f};  PDM: 27 x {pdm_model.m}")
    norm.save(out / "normalizer.json")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)
    g1 = build_model(args).to(device)
    g2 = build_pdm_generator(base=args.pdm_base, T=args.T, maxpool=args.maxpool,
                             e_bn_affine=args.pdm_e_bn_affine).to(device)
    disc = FusionDiscriminator(base=args.d_base, T=args.T, k3=args.d_k3,
                               pdm_size=(27, pdm_model.m), hidden=args.d_hidden).to(device)
    d_lr = args.d_lr if args.d_lr > 0 else args.lr
    opt_g = torch.optim.Adam(list(g1.parameters()) + list(g2.parameters()), lr=args.lr,
                             betas=(args.beta1, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=d_lr, betas=(args.beta1, 0.999))
    print(f"G1 (CAF): {count_parameters(g1):,} parameters, config {g1.config}")
    print(f"G2 (PDM): {count_parameters(g2):,} parameters, config {g2.config}")
    print(f"D (fusion): {count_parameters(disc):,} parameters, config {disc.config}")
    print(f"Device {device}.  lr G {args.lr}, D {d_lr}, beta1 {args.beta1}; "
          f"w_con {args.w_con}, w_lat {args.w_lat}, w_pdm {args.w_pdm}, w_adv {args.w_adv} ({args.adv_loss})\n")

    data_args = {k: getattr(args, k) for k in
                 ("clean", "vd", "pdm_model", "pdm_m", "every", "val_fraction", "gap",
                  "margin_db", "batch", "lr", "w_con", "w_lat", "w_pdm", "lat_mode", "w_adv",
                  "adv_loss", "d_lr", "d_every", "beta1", "init_from")}
    state = {"epoch": 0, "best": float("inf"), "bad": 0, "history": []}
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if (ck["g1_config"], ck["g2_config"], ck["disc_config"]) != (g1.config, g2.config, disc.config):
            raise ValueError(f"{last_path} was made with another model config")
        if ck["data_args"] != data_args:
            raise ValueError(f"{last_path} was made with other settings: {ck['data_args']}")
        g1.load_state_dict(ck["g1"]); g2.load_state_dict(ck["g2"]); disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        state = ck["state"]
        print(f"Resumed after epoch {state['epoch']}\n")
    elif args.resume:
        print("No last.pt found, starting from scratch.\n")
    if args.init_from and state["epoch"] == 0:
        ck2 = torch.load(args.init_from, map_location=device, weights_only=False)
        if ck2.get("stage") not in (2, 3) or ck2["config"] != g1.config:
            raise ValueError(f"{args.init_from} is not a stage-2/3 run with G1's config "
                             f"(stage {ck2.get('stage')}, config {ck2['config']})")
        g1.load_state_dict(ck2["model"])
        print(f"G1 starts from {args.init_from} (stage {ck2['stage']}, epoch {ck2['epoch']})\n")

    already_stopped = state["bad"] >= args.patience
    for epoch in range(state["epoch"] + 1, args.epochs + 1):
        if already_stopped:
            break
        t0 = time.time()
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        tr, resets = train_epoch(g1, g2, disc, train_loader, opt_g, opt_d, device, args)
        val, _ = evaluate(g1, g2, val_loader, device, args)

        improved = val["loss"] < state["best"]
        if improved:
            state["best"], state["bad"] = val["loss"], 0
            torch.save({"stage": "fusion", "g1": g1.state_dict(), "g1_config": g1.config,
                        "g2": g2.state_dict(), "g2_config": g2.config,
                        "disc": disc.state_dict(), "disc_config": disc.config,
                        "pdm_model": json.loads((out / "pdm_model.json").read_text()),
                        "P": norm.P, "noise_refs": noise_refs, "margin_db": args.margin_db,
                        "every": args.every, "w_con": args.w_con, "w_lat": args.w_lat,
                        "w_pdm": args.w_pdm, "w_adv": args.w_adv, "lat_mode": args.lat_mode,
                        "epoch": epoch, "val_loss": val["loss"]}, best_path)
            status = "saved best"
        else:
            state["bad"] += 1
            status = f"no improvement ({state['bad']}/{args.patience})"

        secs = time.time() - t0
        state["epoch"] = epoch
        row = {"epoch": epoch, "train_loss": tr["loss"], "train_adv": tr["adv"],
               "val_loss": val["loss"], "d_loss": tr["d_loss"], "d_real": tr["d_real"],
               "d_fake": tr["d_fake"], "d_resets": resets, "seconds": round(secs, 1),
               "improved": improved}
        for k in ("con_caf", "con_pdm", "lat_caf", "lat_pdm"):
            row[f"train_{k}"], row[f"val_{k}"] = tr[k], val[k]
        for k in ("z1_rate", "z1hat_rate", "e1_in_rate", "z2_rate", "z2hat_rate", "e2_in_rate"):
            row[k] = val[k]
        state["history"].append(row)
        torch.save({"g1": g1.state_dict(), "g2": g2.state_dict(), "disc": disc.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "state": state,
                    "g1_config": g1.config, "g2_config": g2.config, "disc_config": disc.config,
                    "data_args": data_args}, last_path)
        write_history(out / "history.csv", state["history"])
        print(f"  train G {tr['loss']:.4f} (SMSE caf {tr['con_caf']:.5f} pdm {tr['con_pdm']:.5f},"
              f" adv {tr['adv']:.4f})  val {val['loss']:.4f} (SMSE caf {val['con_caf']:.5f}"
              f" pdm {val['con_pdm']:.5f}, lat caf {val['lat_caf']:.4f} pdm {val['lat_pdm']:.4f})")
        print(f"  D loss {tr['d_loss']:.4f}  D(real) {tr['d_real']:.3f}  D(fake) {tr['d_fake']:.3f}"
              f"  resets {resets}")
        print(f"  rates G1: z {val['z1_rate']:.3f} z_hat {val['z1hat_rate']:.3f} E-in {val['e1_in_rate']:.3f}"
              f" | G2: z {val['z2_rate']:.3f} z_hat {val['z2hat_rate']:.3f} E-in {val['e2_in_rate']:.3f}"
              f"   best {state['best']:.4f}  {status}  {secs / 60:.1f} min\n", flush=True)
        if min(val[k] for k in ("z1_rate", "z1hat_rate", "e1_in_rate",
                                "z2_rate", "z2hat_rate", "e2_in_rate")) < 1e-3:
            print("  WARNING: a spiking layer is (almost) silent; the latent loss says little.\n")
        if state["bad"] >= args.patience:
            print(f"Early stopping: no validation improvement for {args.patience} epochs.")
            break

    # thresholds from the best generators on the clean validation pairs
    if not best_path.exists():
        raise RuntimeError("No epoch finished, so there is no best model to save.")
    ck = torch.load(best_path, map_location=device, weights_only=False)
    g1.load_state_dict(ck["g1"]); g2.load_state_dict(ck["g2"])
    _, parts = evaluate(g1, g2, val_loader, device, args)
    scale = {k: max(float(np.median(parts[k])), 1e-12) for k in PARTS}
    scores = add_scores(parts, scale, args.lam1, args.score_lambda)
    thresholds = {k: kde_threshold(scores[k], args.threshold_q) for k in SCORE_TYPES}
    ck.update({"thresholds": thresholds, "threshold": thresholds["fused"],
               "threshold_q": args.threshold_q, "score_scale": scale, "lam1": args.lam1,
               "score_lambda": args.score_lambda, "recordings": info})
    torch.save(ck, best_path)
    np.savez(out / "val_scores.npz", **scores)
    summary = {"args": vars(args), "stage": "fusion", "epochs_run": state["epoch"],
               "best_val_loss": state["best"], "best_epoch": ck["epoch"], "P": norm.P,
               "recordings": info, "thresholds": thresholds, "score_scale": scale,
               "lam1": args.lam1, "score_lambda": args.score_lambda,
               "val_score_median": {k: float(np.median(v)) for k, v in scores.items()},
               "val_score_count": int(len(scores["fused"]))}
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    print(f"Best epoch {ck['epoch']}, validation loss {state['best']:.4f}")
    print(f"Thresholds ({args.threshold_q:.0%} KDE of {len(scores['fused'])} clean validation scores):")
    for k in SCORE_TYPES:
        print(f"  {k:<9} {thresholds[k]:.5f}   (median clean score {np.median(scores[k]):.5f})")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
