"""
snn_stage3.py - Stage 3 of the spoofing detector: the stage-2 generator
(snn_stage2.SpikingGANomalyGenerator = G_E + G_D + E) plus a spiking
discriminator D, trained adversarially as in GANomaly (Wang et al., IEEE/CAA
JAS, 2026, Sec. III-A-3 and Fig. 4).

    CAF --G_E--> z --G_D--> reconstruction --E--> z_hat     (stage 2, unchanged)

    real : CAF repeated T times         --D--> features f(x),  P(real)
    fake : reconstruction at each step  --D--> features f(x^), P(real)

What Wang et al. say about D: it "shares the structure of the recognition
network" (p. 1893): Spiking ResBlocks (eq. 23) -> flatten -> spiking
classifier. Their cross-attention fusion module (CAFM) joins CAF with PDM; we
use the CAF only, so there is no CAFM. Built here:

    D = SCM (Conv1x1-BN-MLIF)
        -> 3 x Spiking ResBlock      61x61 -> 30x30 -> 15x15 -> 7x7
        -> flatten -> Linear -> LIF-IFT -> mean over time = logit

    Spiking ResBlock (eq. 23):
        out = MLIF(F1(MLIF(F2(x))))  OR  MLIF(F3(x))
        F2, F3 : Conv-BN-MaxPool(2)   (downsampling), F3 with a larger kernel
        F1     : Conv-BN-MaxPool(3, stride 1)  (our choice: keeps the size so
                 both branches match; Wang calls every F "Conv-BN-Maxpool")

    features f(.) = firing rates of the last ResBlock (mean over time),
                    flattened: what GANomaly's feature-matching loss compares

Losses (Wang give no formula or weights for the adversarial part, so GANomaly
defaults are used and the choice is an option):
    generator     : w_adv * L_adv + w_con * SMSE + w_lat * ||z - z_hat||^2
                    weights 1 / 50 / 1 (GANomaly)
        --adv-loss feat : L_adv = ||f(x) - f(x^)||^2   (GANomaly, default)
                   bce  : L_adv = BCE(D(x^), real)      (classic GAN / Skip-GANomaly)
    discriminator : 0.5 * (BCE(D(x), real) + BCE(D(x^), fake))
                    (train3.py re-initialises D if this falls below 1e-5,
                    the GANomaly trick against a D that has won completely)

The spoofing score does NOT use D: it stays Wang eq. 15 (S_con and S_lat), as
in stage 2. D only shapes the generator during training.

snn_detector.py and snn_stage2.py are NOT changed.

Try it (in the python folder, environment snn-spoof-detection):
    python snn_stage3.py
    python snn_stage3.py --adv-loss bce
    python snn_stage3.py --mat ../cafResults_cleanStatic_PRN23.mat --steps 50
"""

import argparse
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import functional

from snn_detector import (MAXPOOL_CHOICES, SKIP_JOIN_CHOICES, ConvBNLIF,
                          LIFNoThreshold, conv_bn_pool, count_parameters,
                          firing_rates, load_real_batch, mlif, over_time,
                          spike_or)
from snn_stage2 import E_INPUTS, LAT_MODES, SpikingGANomalyGenerator, stage2_loss

ADV_LOSSES = ("feat", "bce")


# =============================================================================
# Discriminator
# =============================================================================
class SpikingResBlock(nn.Module):
    """Spiking ResBlock, Wang eq. 23:
        out = MLIF(F1(MLIF(F2(x))))  OR  MLIF(F3(x))
    Halves the height and width (max-pool 2 in F2 and F3)."""

    def __init__(self, c_in, c_out, k3=5, tau=2.0):
        super().__init__()
        self.f2 = conv_bn_pool(c_in, c_out, kernel=3, pool=nn.MaxPool2d(2))
        self.lif2 = mlif(tau)
        self.f1 = conv_bn_pool(c_out, c_out, kernel=3,
                               pool=nn.MaxPool2d(3, stride=1, padding=1))
        self.lif1 = mlif(tau)
        self.f3 = conv_bn_pool(c_in, c_out, kernel=k3, pool=nn.MaxPool2d(2))
        self.lif3 = mlif(tau)

    def forward(self, x):                          # x: (T, B, C, H, W) spikes
        main = self.lif1(over_time(self.f1, self.lif2(over_time(self.f2, x))))
        side = self.lif3(over_time(self.f3, x))
        return spike_or(main, side)


class SpikingDiscriminator(nn.Module):
    """SCM -> 3 Spiking ResBlocks -> flatten -> Linear -> LIF-IFT.

    in_channels : channels of one input image (1 = one CAF)
    base        : channels after the SCM; each ResBlock doubles them
    T           : timesteps (must match the generator)
    k3          : kernel size of the wide branch F3
    size        : input height = width (61 for our CAFs)
    """

    def __init__(self, in_channels=1, base=16, T=10, tau=2.0, k3=5, size=61):
        super().__init__()
        self.config = dict(in_channels=in_channels, base=base, T=T, tau=tau, k3=k3, size=size)
        self.T = T
        self.scm = ConvBNLIF(in_channels, base, kernel=1, tau=tau)
        self.res1 = SpikingResBlock(base, 2 * base, k3, tau)          # 30x30
        self.res2 = SpikingResBlock(2 * base, 4 * base, k3, tau)      # 15x15
        self.res3 = SpikingResBlock(4 * base, 8 * base, k3, tau)      # 7x7
        out_size = size // 2 // 2 // 2
        self.n_features = 8 * base * out_size * out_size
        self.fc = nn.Linear(self.n_features, 1)
        self.readout = LIFNoThreshold(tau)

    def forward(self, x):
        """x : (B, C, H, W) a static image, repeated over the T timesteps, or
               (T, B, C, H, W) a sequence (the generator's reconstruction).

        Returns (logit, features):
          logit    : (B,)  > 0 means "looks real (clean CAF)"
          features : (B, n_features)  firing rates of the last ResBlock
        """
        functional.reset_net(self)
        if x.dim() == 4:
            x = x.unsqueeze(0).expand(self.T, -1, -1, -1, -1)
        s = self.res3(self.res2(self.res1(self.scm(x))))   # (T, B, 8*base, 7, 7)
        flat = s.flatten(start_dim=2)                       # (T, B, n_features)
        v = self.readout(over_time(self.fc, flat))          # (T, B, 1)
        logit = v.mean(dim=0)[:, 0]
        return logit, flat.mean(dim=0)


# =============================================================================
# Stage-3 losses
# =============================================================================
def real_input(x):
    """What D sees as 'real': the clean target CAF, (B, 1, H, W)."""
    return x[:, -1:]


def fake_input(out):
    """What D sees as 'fake': the reconstruction at every timestep, (T, B, 1, H, W)."""
    return out["recon_seq"]


def adversarial_per_sample(feat_real, feat_fake, logit_fake, mode="feat"):
    """Generator's adversarial loss per CAF: (B,)."""
    if mode == "feat":
        return (feat_real - feat_fake).pow(2).mean(dim=1)
    if mode == "bce":
        return F.binary_cross_entropy_with_logits(
            logit_fake, torch.ones_like(logit_fake), reduction="none")
    raise ValueError(f"mode must be one of {ADV_LOSSES}")


def generator_loss(out, x, disc, w_adv=1.0, w_con=50.0, w_lat=1.0,
                   lat_mode="step", adv_mode="feat"):
    """Total generator loss and its parts: (total, contextual, latent, adversarial).

    The real features are computed without gradient (they are only a target);
    the gradient of L_adv flows through D into the generator. train3.py steps
    only the generator's optimiser with this loss, so D is not changed by it."""
    s2_total, con, lat = stage2_loss(out, x[:, -1], w_con, w_lat, lat_mode)
    with torch.no_grad():
        _, feat_real = disc(real_input(x))
    logit_fake, feat_fake = disc(fake_input(out))
    adv = adversarial_per_sample(feat_real, feat_fake, logit_fake, adv_mode).mean()
    return s2_total + w_adv * adv, con, lat, adv


def discriminator_loss(out, x, disc):
    """D's loss 0.5 * (BCE(real -> 1) + BCE(fake -> 0)) and D's mean outputs.

    The reconstruction is detached: this loss trains D only.
    Returns (loss, p_real, p_fake), p = mean sigmoid(logit) over the batch."""
    logit_real, _ = disc(real_input(x))
    logit_fake, _ = disc(fake_input(out).detach())
    loss = 0.5 * (F.binary_cross_entropy_with_logits(logit_real, torch.ones_like(logit_real))
                  + F.binary_cross_entropy_with_logits(logit_fake, torch.zeros_like(logit_fake)))
    return loss, torch.sigmoid(logit_real).mean(), torch.sigmoid(logit_fake).mean()


def reinit_discriminator(disc):
    """Fresh random weights for D (GANomaly: when D's loss collapses to ~0)."""
    for m in disc.modules():
        if hasattr(m, "reset_parameters") and m is not disc:
            m.reset_parameters()


# =============================================================================
# Self-test (command line)
# =============================================================================
def main(argv=None):
    p = argparse.ArgumentParser(description="Self-test of the stage-3 network (generator + discriminator)")
    p.add_argument("--adv-loss", choices=ADV_LOSSES, default="feat",
                   help="generator's adversarial loss: feature matching or BCE")
    p.add_argument("--w-adv", type=float, default=1.0, help="weight of the adversarial loss")
    p.add_argument("--w-con", type=float, default=50.0, help="weight of the reconstruction loss")
    p.add_argument("--w-lat", type=float, default=1.0, help="weight of the latent loss")
    p.add_argument("--d-base", type=int, default=16, help="channels after D's SCM")
    p.add_argument("--d-k3", type=int, default=5, help="kernel of D's wide branch F3")
    p.add_argument("--e-input", choices=E_INPUTS, default="mlif")
    p.add_argument("--lat-mode", choices=LAT_MODES, default="step")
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
                   help="train this many alternating D/G steps on the one batch")
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args(argv)

    torch.manual_seed(0)
    gen = SpikingGANomalyGenerator(e_input=args.e_input, base=args.base, T=args.T,
                                   maxpool=args.maxpool, skip=not args.no_skip,
                                   skip_join=args.skip_join,
                                   bottleneck_src=not args.no_bottleneck_src)
    disc = SpikingDiscriminator(base=args.d_base, T=args.T, k3=args.d_k3)
    x = load_real_batch(args.mat, args.norm, args.batch) if args.mat \
        else torch.rand(args.batch, 1, 61, 61)

    print(f"Generator config     : {gen.config}")
    print(f"Discriminator config : {disc.config}")
    print(f"Parameters           : generator {count_parameters(gen):,}, "
          f"discriminator {count_parameters(disc):,}")

    gen.train()
    disc.train()
    t0 = time.time()
    out = gen(x)
    logit, feat = disc(fake_input(out))
    print(f"  D logit    {tuple(logit.shape)}   D features {tuple(feat.shape)}")

    # 1) D loss: gradients must reach D, not the generator
    d_loss, p_real, p_fake = discriminator_loss(out, x, disc)
    d_loss.backward()
    d_zero = [n for n, q in disc.named_parameters() if q.grad is None or q.grad.abs().sum() == 0]
    g_touched = [n for n, q in gen.named_parameters() if q.grad is not None and q.grad.abs().sum() > 0]
    print(f"D loss {d_loss.item():.5f}   D(real) {p_real.item():.3f}   D(fake) {p_fake.item():.3f}")
    print(f"  D tensors with zero gradient: {len(d_zero)}" + (f"  {d_zero}" if d_zero else ""))
    print(f"  generator tensors changed by the D loss (should be 0): {len(g_touched)}")

    # 2) G loss: gradients must reach every generator tensor
    disc.zero_grad()
    g_loss, con, lat, adv = generator_loss(out, x, disc, args.w_adv, args.w_con, args.w_lat,
                                           args.lat_mode, args.adv_loss)
    g_loss.backward()
    dt = time.time() - t0
    g_zero = [n for n, q in gen.named_parameters() if q.grad is None or q.grad.abs().sum() == 0]
    print(f"G loss {g_loss.item():.5f} = {args.w_con} x SMSE {con.item():.5f}"
          f" + {args.w_lat} x latent {lat.item():.5f} + {args.w_adv} x adv ({args.adv_loss}) {adv.item():.5f}")
    print(f"  generator tensors with zero gradient: {len(g_zero)}" + (f"  {g_zero}" if g_zero else ""))
    print(f"One forward + D backward + G backward, batch {args.batch}: {dt:.2f} s")

    print("Firing rate of each spiking layer of D, on the real CAFs (0 = silent, 1 = always firing):")
    for name, r in firing_rates(disc, real_input(x)).items():
        print(f"  {name:<14} {r:.3f}")

    if args.steps > 0:
        print(f"\nOverfit test: {args.steps} alternating D/G steps on the same batch, lr {args.lr}")
        opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999))
        t0 = time.time()
        for step in range(1, args.steps + 1):
            out = gen(x)
            opt_g.zero_grad()
            g_loss, con, lat, adv = generator_loss(out, x, disc, args.w_adv, args.w_con,
                                                   args.w_lat, args.lat_mode, args.adv_loss)
            g_loss.backward()
            opt_g.step()

            opt_d.zero_grad()
            d_loss, p_real, p_fake = discriminator_loss(out, x, disc)
            d_loss.backward()
            opt_d.step()
            if d_loss.item() < 1e-5:
                reinit_discriminator(disc)
                print(f"  step {step}: D loss < 1e-5, D re-initialised")

            if step == 1 or step % 10 == 0 or step == args.steps:
                print(f"  step {step:>4}  G {g_loss.item():.5f}  SMSE {con.item():.5f}"
                      f"  latent {lat.item():.5f}  adv {adv.item():.5f}"
                      f"  | D {d_loss.item():.4f}  D(real) {p_real.item():.3f}  D(fake) {p_fake.item():.3f}")
        print(f"  {(time.time() - t0) / args.steps:.2f} s per step")


if __name__ == "__main__":
    sys.exit(main())
