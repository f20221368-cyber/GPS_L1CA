"""
snn_pdm.py - G2, the generator for the PDM branch (Wang et al. Fig. 5: "two
independent parallel generators G1 and G2", one for the CAF and one for the PDM).

Wang uses the SAME generator structure for both modalities (encoder-decoder-
encoder with SCM, SRC, LIF-IFT readout), only trained on different inputs,
and the two generators never exchange information. So G2 is simply our
stage-2 generator, snn_stage2.SpikingGANomalyGenerator, built for a 27 x M
input instead of a 61 x 61 CAF. Nothing in that class depends on the image
size (pooling halves it, upsampling copies back to the size of the matching
encoder layer), so no existing file is changed:

    PDM (27 x 32) -SCM-> 27x32 -enc1-> 13x16 -enc2-> 6x8 = z
                  -dec1-> 13x16 (+ SRC skip) -dec2-> 27x32 -LIF-IFT-> PDM_hat
    PDM_hat spikes -E-> z_hat (6x8)

Score of this branch: S_con,PDM = SMSE(PDM, PDM_hat), S_lat,PDM = ||z - z_hat||^2,
combined with the CAF branch by lambda1 in eqs. 16-17 (step 6).

This file adds:
  build_pdm_generator()   G2 with our default settings for the PDM
  PDMDataset              PyTorch dataset of PDMs from vd .npz files + pdm_model.json
  self-test               shapes, gradients, firing rates, optional overfit test

Self-test (in the python folder, environment snn-spoof-detection):
    python snn_pdm.py                                   random 27x32 input
    python snn_pdm.py --vd runs/vd_test_PRN23.npz --model runs/pdm_model_test.json --steps 400
    python snn_pdm.py ... --steps 400 --e-bn-affine     the old behaviour, for comparison
"""

import argparse
import sys
import time

import numpy as np
import torch

from snn_detector import MAXPOOL_CHOICES, count_parameters, firing_rates
from snn_stage2 import (E_INPUTS, LAT_MODES, SpikingGANomalyGenerator,
                        stage2_loss)

N_FEATURES = 27


def build_pdm_generator(base=8, T=10, tau=2.0, maxpool="none", e_input="bn_mlif",
                        e_bn_affine=False):
    """G2 for the PDM. Defaults: base 8 (the PDM is ~4x smaller than a CAF),
    e_input 'bn_mlif' (as stages 2 and 3: plain 'mlif' made E go silent).

    e_bn_affine=False (default): the BN in front of E's input neuron has NO
    learnable scale/shift. Why: the latent loss ||z - z_hat||^2 on spikes is
    smallest for z_hat = 0 when E cannot predict where z's sparse spikes are,
    and with a learnable shift training simply pushes it negative until E's
    input stops firing (12 Dec test on PDMs: E input 1.8% -> 0 by step 300,
    also with --lat-mode rate). With a fixed BN, E's input keeps firing.
    Always rebuild a saved G2 with this function and its saved config."""
    g = SpikingGANomalyGenerator(e_input=e_input, in_channels=1, base=base, T=T,
                                 tau=tau, maxpool=maxpool, skip=True,
                                 skip_join="cat", bottleneck_src=True)
    g.config["e_bn_affine"] = bool(e_bn_affine)
    if e_input == "bn_mlif" and not e_bn_affine:
        g.e_bn = torch.nn.BatchNorm2d(1, affine=False)
    return g


class PDMDataset(torch.utils.data.Dataset):
    """PDMs of the valid detection vectors of one or more vd .npz files.

    The PDMs are computed once here (N x 27 x M float32: 6000 vectors with
    M = 32 take 21 MB). Items are (1, 27, M) tensors.
    Also keeps caf_index / file_time_s / source so step 6 can pair every PDM
    with the CAF of the same moment.
    """

    def __init__(self, vd_paths, pdm_model, valid_only=True):
        from pdm_vbgmm import PDMModel
        model = PDMModel.load(pdm_model) if isinstance(pdm_model, str) else pdm_model
        pdms, idx, times, src = [], [], [], []
        for k, p in enumerate([vd_paths] if isinstance(vd_paths, str) else vd_paths):
            z = np.load(p)
            keep = z["valid"] if valid_only else np.ones(len(z["vd"]), bool)
            pdms.append(model.transform(z["vd"][keep]))
            idx.append(z["caf_index"][keep])
            times.append(z["file_time_s"][keep])
            src.append(np.full(keep.sum(), k))
        self.pdm = torch.from_numpy(np.concatenate(pdms))
        self.caf_index = np.concatenate(idx)
        self.file_time_s = np.concatenate(times)
        self.source = np.concatenate(src)

    def __len__(self):
        return len(self.pdm)

    def __getitem__(self, i):
        return self.pdm[i].unsqueeze(0)               # (1, 27, M)


def main(argv=None):
    p = argparse.ArgumentParser(description="Self-test of G2, the PDM generator")
    p.add_argument("--vd", help="vd .npz (pdm_features.py build); default: random input")
    p.add_argument("--model", help="pdm_model .json (pdm_vbgmm.py fit), needed with --vd")
    p.add_argument("--m", type=int, default=32, help="PDM width for random input")
    p.add_argument("--e-input", choices=E_INPUTS, default="bn_mlif")
    p.add_argument("--lat-mode", choices=LAT_MODES, default="step")
    p.add_argument("--maxpool", choices=MAXPOOL_CHOICES, default="none")
    p.add_argument("--e-bn-affine", action="store_true",
                   help="learnable BN before E (the old stage-2 behaviour; E tends to go silent)")
    p.add_argument("--w-con", type=float, default=50.0)
    p.add_argument("--w-lat", type=float, default=1.0)
    p.add_argument("--base", type=int, default=8)
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=0, help="overfit test on one batch")
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args(argv)

    torch.manual_seed(0)
    g2 = build_pdm_generator(base=args.base, T=args.T, maxpool=args.maxpool,
                             e_input=args.e_input, e_bn_affine=args.e_bn_affine)
    if args.vd:
        if not args.model:
            p.error("--vd needs --model")
        ds = PDMDataset(args.vd, args.model)
        idx = np.linspace(0, len(ds) - 1, args.batch).astype(int)
        x = torch.stack([ds[i] for i in idx])
        print(f"Real PDMs: {args.batch} of {len(ds)} from {args.vd}")
    else:
        x = torch.rand(args.batch, 1, N_FEATURES, args.m)
    target = x[:, 0]
    print(f"Input      : {tuple(x.shape)}, values {x.min():.2f}..{x.max():.2f}, mean {x.mean():.3f}")
    print(f"Config     : {g2.config}")
    print(f"Parameters : {count_parameters(g2):,}")

    g2.train()
    t0 = time.time()
    out = g2(x)
    loss, con, lat = stage2_loss(out, target, args.w_con, args.w_lat, args.lat_mode)
    loss.backward()
    print(f"One forward + backward, batch {args.batch}: {time.time() - t0:.2f} s")
    for key, val in out.items():
        print(f"  {key:<11} {tuple(val.shape)}")
    if out["recon"].shape != target.shape:
        raise RuntimeError("reconstruction and input have different shapes")
    print(f"Loss: total {loss.item():.5f} = {args.w_con} x SMSE {con.item():.5f}"
          f" + {args.w_lat} x latent {lat.item():.5f}")
    no_grad = [n for n, q in g2.named_parameters()
               if q.grad is None or q.grad.abs().sum() == 0]
    print(f"Parameter tensors with zero gradient: {len(no_grad)}"
          + (f"  {no_grad}" if no_grad else ""))
    print("Firing rate of each spiking layer (0 = silent, 1 = always firing):")
    for name, r in firing_rates(g2, x).items():
        print(f"  {name:<22} {r:.3f}")

    if args.steps > 0:
        print(f"\nOverfit test: {args.steps} steps on the same batch, lr {args.lr}")
        print(f"  (baseline: SMSE of always predicting the batch mean = "
              f"{(target - target.mean()).pow(2).mean().item():.5f})")
        opt = torch.optim.Adam(g2.parameters(), lr=args.lr)
        t0 = time.time()
        for step in range(1, args.steps + 1):
            opt.zero_grad()
            out = g2(x)
            loss, con, lat = stage2_loss(out, target, args.w_con, args.w_lat, args.lat_mode)
            loss.backward()
            opt.step()
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(f"  step {step:>4}  total {loss.item():.5f}  SMSE {con.item():.5f}"
                      f"  latent {lat.item():.5f}  z rate {out['latent'].mean().item():.3f}"
                      f"  z_hat rate {out['latent_hat'].mean().item():.3f}"
                      f"  E-input rate {out['e_spikes'].mean().item():.3f}")
        print(f"  {(time.time() - t0) / args.steps:.2f} s per step")


if __name__ == "__main__":
    sys.exit(main())
