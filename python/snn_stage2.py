"""
snn_stage2.py - Stage 2 of the spoofing detector: the stage-1 autoencoder
(snn_detector.SpikingAutoencoder = G_E + G_D) plus the second encoder E of
Wang et al.'s detection network (IEEE/CAA JAS, 2026, Fig. 4), GANomaly style.

    CAF --G_E--> z --G_D--> d --LIF-IFT--> reconstruction        (as in stage 1)
                            |
                            +--MLIF--> spikes --E--> z_hat        (new)

    E      = 2 x Conv-BN-Maxpool-MLIF, own weights, output shaped like z
    d      = output of the last decoder block (Conv-BN), i.e. the signal that
             feeds the LIF-IFT readout. E needs spikes, so a firing MLIF
             turns d into spikes first (Fig. 4: spike path into E, no SCM).
    loss   = w_con * SMSE(reconstruction) + w_lat * ||z - z_hat||^2
             (GANomaly: contextual loss + encoder loss)
    score  = S_con and S_lat (eqs. 15-17), combined in train2.py

snn_detector.py is NOT changed. This file subclasses SpikingAutoencoder and
repeats its forward pass, so that d is available for E.

Two choices the paper does not fix (options, so they can be compared):
  --lat-mode   step : ||z - z_hat||^2 at every timestep, averaged (like SMSE)
               rate : compare the firing rates (mean over timesteps) instead
  --e-input    mlif    : spikes = MLIF(d)                  (handoff decision)
               bn_mlif : spikes = MLIF(BN(d)), a learnable scale before the
                         neuron. Use it if MLIF(d) stays silent: training
                         pulls d towards the CAF values (< 1), and an MLIF
                         with threshold 1 hardly fires on such small inputs.

Try it (in the python folder, environment snn-spoof-detection):
    python snn_stage2.py
    python snn_stage2.py --e-input bn_mlif
    python snn_stage2.py --mat ../cafResults_cleanStatic_PRN23.mat --steps 50
"""

import argparse
import sys
import time

import torch
import torch.nn as nn
from spikingjelly.activation_based import functional

from snn_detector import (MAXPOOL_CHOICES, SKIP_JOIN_CHOICES, ConvBNLIF,
                          SpikingAutoencoder, count_parameters, firing_rates,
                          load_real_batch, mlif, over_time, smse_loss)

LAT_MODES = ("step", "rate")
E_INPUTS = ("mlif", "bn_mlif")


class SpikingGANomalyGenerator(SpikingAutoencoder):
    """Stage-1 autoencoder + spike coding of d + second encoder E.

    Takes all SpikingAutoencoder arguments, plus
    e_input : 'mlif' or 'bn_mlif' (see the module docstring)
    """

    def __init__(self, e_input="mlif", **kwargs):
        super().__init__(**kwargs)
        if e_input not in E_INPUTS:
            raise ValueError(f"e_input must be one of {E_INPUTS}")
        self.config["e_input"] = e_input      # saved with the weights, for rebuilding
        base, tau = self.config["base"], self.config["tau"]
        c1, c2 = 2 * base, 4 * base           # same channels as encoder blocks 1 and 2

        # d (T, B, 1, 61, 61) -> spikes
        self.e_bn = nn.BatchNorm2d(1) if e_input == "bn_mlif" else None
        self.to_spikes = mlif(tau)
        # E: 61x61 -> 30x30 -> 15x15, same shape as the latent z
        self.e_enc1 = ConvBNLIF(1, c1, pool=nn.MaxPool2d(2), tau=tau)
        self.e_enc2 = ConvBNLIF(c1, c2, pool=nn.MaxPool2d(2), tau=tau)

    def forward(self, x):
        """x : (B, in_channels, H, W), normalised CAFs.

        Returns a dict:
          recon_seq  : (T, B, 1, H, W)  reconstruction at every timestep
          recon      : (B, H, W)        reconstruction at the last timestep
          latent     : (T, B, 4*base, H/4, W/4)  z, spikes of G_E
          latent_hat : same shape        z_hat = E(spikes of d)
          e_spikes   : (T, B, 1, H, W)  the spikes that go into E
        """
        functional.reset_net(self)            # all neurons, E included, start from v = 0

        # --- G_E and G_D: the same steps as SpikingAutoencoder.forward ---
        x = x.unsqueeze(0).expand(self.T, -1, -1, -1, -1)
        s0 = self.scm(x)
        s1 = self.enc1(s0)
        z = self.enc2(s1)

        d = self.src_bottleneck(z) if self.src_bottleneck is not None else z
        d = self.dec1(self._upsample(d, like=s1))
        if self.src_skip is not None:
            d = self._join(d, self.src_skip(s1))
        d = over_time(self.dec2, self._upsample(d, like=s0))     # (T, B, 1, H, W)
        recon_seq = self.readout(d)

        # --- new in stage 2: spikes of d -> E -> z_hat ---
        e_in = over_time(self.e_bn, d) if self.e_bn is not None else d
        e_spikes = self.to_spikes(e_in)
        z_hat = self.e_enc2(self.e_enc1(e_spikes))

        return {"recon_seq": recon_seq, "recon": recon_seq[-1, :, 0],
                "latent": z, "latent_hat": z_hat, "e_spikes": e_spikes}


# =============================================================================
# Latent loss and score (GANomaly encoder loss, Wang eq. 17)
# =============================================================================
def latent_per_sample(z, z_hat, mode="step"):
    """||z - z_hat||^2 per CAF, averaged over neurons. One number per CAF: (B,).

    z, z_hat : (T, B, C, H, W) spikes
    mode     : 'step' = compare at every timestep, then average over time
               'rate' = average over time first (firing rates), then compare
    """
    if mode == "rate":
        z, z_hat = z.mean(dim=0, keepdim=True), z_hat.mean(dim=0, keepdim=True)
    elif mode != "step":
        raise ValueError(f"mode must be one of {LAT_MODES}")
    return (z - z_hat).pow(2).mean(dim=(0, 2, 3, 4))


def latent_loss(z, z_hat, mode="step"):
    """Training loss: mean of latent_per_sample over the batch."""
    return latent_per_sample(z, z_hat, mode).mean()


def stage2_loss(out, target, w_con=50.0, w_lat=1.0, lat_mode="step"):
    """Total stage-2 loss and its two parts: (total, contextual, latent)."""
    con = smse_loss(out["recon_seq"], target)
    lat = latent_loss(out["latent"], out["latent_hat"], lat_mode)
    return w_con * con + w_lat * lat, con, lat


# =============================================================================
# Self-test (command line)
# =============================================================================
def main(argv=None):
    p = argparse.ArgumentParser(description="Self-test of the stage-2 network (autoencoder + E)")
    p.add_argument("--e-input", choices=E_INPUTS, default="mlif",
                   help="how d is turned into spikes for E")
    p.add_argument("--lat-mode", choices=LAT_MODES, default="step",
                   help="latent loss per timestep or on firing rates")
    p.add_argument("--w-con", type=float, default=50.0, help="weight of the reconstruction loss")
    p.add_argument("--w-lat", type=float, default=1.0, help="weight of the latent loss")
    p.add_argument("--maxpool", choices=MAXPOOL_CHOICES, default="none", help="decoder max-pool")
    p.add_argument("--skip-join", choices=SKIP_JOIN_CHOICES, default="cat")
    p.add_argument("--no-skip", action="store_true")
    p.add_argument("--no-bottleneck-src", action="store_true")
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--mat", help="cafResults .mat file (default: random input)")
    p.add_argument("--norm", default="normalizer_2dB.json", help="normaliser file (with --mat)")
    p.add_argument("--steps", type=int, default=0,
                   help="train this many steps on the one batch (overfit test)")
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args(argv)

    torch.manual_seed(0)
    model = SpikingGANomalyGenerator(e_input=args.e_input, base=args.base, T=args.T,
                                     maxpool=args.maxpool, skip=not args.no_skip,
                                     skip_join=args.skip_join,
                                     bottleneck_src=not args.no_bottleneck_src)
    x = load_real_batch(args.mat, args.norm, args.batch) if args.mat \
        else torch.rand(args.batch, 1, 61, 61)
    target = x[:, -1]

    print(f"Config     : {model.config}")
    n_e = sum(q.numel() for n, q in model.named_parameters() if n.startswith(("e_", "to_spikes")))
    print(f"Parameters : {count_parameters(model):,} ({n_e:,} of them in E and its input)")

    model.train()
    t0 = time.time()
    out = model(x)
    loss, con, lat = stage2_loss(out, target, args.w_con, args.w_lat, args.lat_mode)
    loss.backward()
    dt = time.time() - t0

    for key, val in out.items():
        print(f"  {key:<11} {tuple(val.shape)}")
    if out["latent"].shape != out["latent_hat"].shape:
        raise RuntimeError("z and z_hat have different shapes")
    print(f"Loss: total {loss.item():.5f} = {args.w_con} x SMSE {con.item():.5f}"
          f" + {args.w_lat} x latent {lat.item():.5f}")
    print(f"One forward + backward, batch {args.batch}: {dt:.2f} s")
    no_grad = [n for n, q in model.named_parameters()
               if q.grad is None or q.grad.abs().sum() == 0]
    print(f"Parameter tensors with zero gradient: {len(no_grad)}"
          + (f"  {no_grad}" if no_grad else ""))

    print("Firing rate of each spiking layer (0 = silent, 1 = always firing):")
    for name, r in firing_rates(model, x).items():
        print(f"  {name:<22} {r:.3f}")

    if args.steps > 0:
        print(f"\nOverfit test: {args.steps} steps on the same batch, lr {args.lr}")
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        t0 = time.time()
        for step in range(1, args.steps + 1):
            opt.zero_grad()
            out = model(x)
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
