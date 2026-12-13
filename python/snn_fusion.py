"""
snn_fusion.py - the two-modality detection network of Wang et al. (Fig. 5):
two independent generators, G1 for the CAF and G2 for the PDM, and ONE fusion
discriminator D that sees both modalities and joins them with the
Cross-Attention Fusion Module (CAFM, eqs. 24-29).

    CAF (61x61) --G1--> CAF_hat , z1, z1_hat      (stage-2/3 generator, unchanged)
    PDM (27x32) --G2--> PDM_hat , z2, z2_hat      (snn_pdm.build_pdm_generator)

    D( CAF , PDM ):                                (structure of Wang's recognition
        CAF -SCM-> Res1 -> Res2 ----CAFM----> Res3 ----CAFM----> flatten --+
        PDM -SCM-> Res1 -> Res2 ----CAFM----> Res3 ----CAFM----> flatten --+-> concat
                                                                             -> FC-MLIF -> FC-MLIF
                                                                             -> FC -> LIF-IFT -> logit
    Wang (p. 1893): "the two inputs traverse the three spiking ResBlocks in
    sequence as independent channels ... The CAFM is introduced to interact
    and share information after the output of the last two ResBlocks ...
    the spiking maps are flattened and fed into the spiking classifier."
    The discriminator of the detection network "shares the structure" of this
    recognition network. Their classifier is three FC-MLIF layers with six
    output neurons; ours ends in ONE LIF-IFT output (real / fake), like
    snn_stage3.SpikingDiscriminator.

CAFM (eqs. 24-29), for the two spike maps I1 (CAF side) and I2 (PDM side):
    Q_i, K_i, V_i = MLIF(ConvBN_1x1(I_i))                               (24)
    QK_i  = MLIF( BN( SUM_rows( Q_i * K_j ) ) )  i != j                  (25-26)
            (the BN is ours: without it QK almost never fires, see self-test)
    Att_i = MLIF( ConvBN( V_j * QK_i ) )                                (27)
    O_i   = I_i OR Att_i                                                (28-29)
  SUM adds each row (over the height), so QK_i has one value per channel and
  column: (T, B, C, 1, W) - this is what makes it O(H1 W + H2 W) instead of the
  O(H1 H2 W) of ordinary cross-attention. Wang's two maps have the same width W.
  OUR maps differ in BOTH height and width (CAF 15x15 vs PDM 6x8 after Res2),
  so K_j and V_j are first resized to the size of I_i by nearest-neighbour
  interpolation (copies values, spikes stay 0/1). This resize is our choice.

Losses (GANomaly, as stage 3; Wang gives no formula):
    generators   : sum over both modalities of (w_con SMSE + w_lat ||z - z_hat||^2)
                   + w_adv * L_adv,  L_adv = ||f(real pair) - f(fake pair)||^2
                   (feature matching; f = firing rates before the classifier)
                   or BCE(D(fake pair), real)
    discriminator: 0.5 * (BCE(D(CAF, PDM), real) + BCE(D(CAF_hat, PDM_hat), fake))

Score (eqs. 15-17, D is NOT used):
    S_con = lam1 * SMSE_CAF + (1 - lam1) * SMSE_PDM
    S_lat = lam1 * lat_CAF  + (1 - lam1) * lat_PDM
    S     = lam2 * S_con    + (1 - lam2) * S_lat
  Each of the four parts is divided by its median on clean validation data
  first (train_fusion.py, as train2.py's 'combined' score), otherwise the
  part with the biggest numbers decides alone. Wang gives no lam1 / lam2.

Nothing existing is changed. Self-test (python folder):
    python snn_fusion.py                                  random inputs
    python snn_fusion.py --steps 30                       short adversarial test
"""

import argparse
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import functional

from snn_detector import (ConvBNLIF, LIFNoThreshold, conv_bn_pool,
                          count_parameters, firing_rates, mlif, over_time,
                          spike_or, smse_per_sample)
from snn_stage2 import SpikingGANomalyGenerator, latent_per_sample
from snn_stage3 import SpikingResBlock
from snn_pdm import build_pdm_generator

ADV_LOSSES = ("feat", "bce")


# =============================================================================
# CAFM
# =============================================================================
def resize_like(x, like):
    """Nearest-neighbour resize of (T, B, C, H, W) to the H, W of `like`."""
    if x.shape[-2:] == like.shape[-2:]:
        return x
    size = like.shape[-2:]
    return over_time(lambda z: F.interpolate(z, size=size, mode="nearest"), x)


class CAFM(nn.Module):
    """Cross-attention fusion module, Wang eqs. 24-29 (see module docstring).
    Both inputs must have the same number of channels."""

    def __init__(self, channels, tau=2.0):
        super().__init__()
        c = channels
        self.q1, self.k1, self.v1 = (ConvBNLIF(c, c, kernel=1, tau=tau) for _ in range(3))
        self.q2, self.k2, self.v2 = (ConvBNLIF(c, c, kernel=1, tau=tau) for _ in range(3))
        # BN on the row sums before the MLIF (our addition: without it the sum
        # of two sparse spike maps almost never reaches the threshold)
        self.qk1_bn, self.qk2_bn = nn.BatchNorm2d(c), nn.BatchNorm2d(c)
        self.qk1, self.qk2 = mlif(tau), mlif(tau)
        self.att1 = ConvBNLIF(c, c, kernel=1, tau=tau)
        self.att2 = ConvBNLIF(c, c, kernel=1, tau=tau)

    def forward(self, i1, i2):
        q1, k1, v1 = self.q1(i1), self.k1(i1), self.v1(i1)
        q2, k2, v2 = self.q2(i2), self.k2(i2), self.v2(i2)
        # (25)-(26): row sums of Q_i * K_j -> (T, B, C, 1, W_i)
        qk1 = self.qk1(over_time(self.qk1_bn, (q1 * resize_like(k2, q1)).sum(dim=3, keepdim=True)))
        qk2 = self.qk2(over_time(self.qk2_bn, (q2 * resize_like(k1, q2)).sum(dim=3, keepdim=True)))
        # (27): the OTHER modality's values, gated by QK_i
        a1 = self.att1(resize_like(v2, i1) * qk1)
        a2 = self.att2(resize_like(v1, i2) * qk2)
        # (28)-(29): logic-OR residual
        return spike_or(i1, a1), spike_or(i2, a2)


# =============================================================================
# Fusion discriminator
# =============================================================================
class FusionDiscriminator(nn.Module):
    """Two SCM + 3-ResBlock stacks, CAFM after ResBlocks 2 and 3, flatten,
    concat, FC-BN-MLIF, FC-BN-MLIF, FC -> LIF-IFT -> logit (mean over time).

    base        : channels after each SCM (same for both modalities, CAFM needs it)
    caf_size    : (H, W) of the CAF, pdm_size : (H, W) of the PDM
    hidden      : width of the two hidden FC-MLIF layers
    """

    def __init__(self, base=8, T=10, tau=2.0, k3=5, caf_size=(61, 61),
                 pdm_size=(27, 32), hidden=128):
        super().__init__()
        self.config = dict(base=base, T=T, tau=tau, k3=k3, caf_size=tuple(caf_size),
                           pdm_size=tuple(pdm_size), hidden=hidden)
        self.T = T
        c1, c2, c3 = 2 * base, 4 * base, 8 * base
        # CAF stack
        self.scm_c = ConvBNLIF(1, base, kernel=1, tau=tau)
        self.res1_c = SpikingResBlock(base, c1, k3, tau)
        self.res2_c = SpikingResBlock(c1, c2, k3, tau)
        self.res3_c = SpikingResBlock(c2, c3, k3, tau)
        # PDM stack
        self.scm_p = ConvBNLIF(1, base, kernel=1, tau=tau)
        self.res1_p = SpikingResBlock(base, c1, k3, tau)
        self.res2_p = SpikingResBlock(c1, c2, k3, tau)
        self.res3_p = SpikingResBlock(c2, c3, k3, tau)
        # fusion after ResBlocks 2 and 3
        self.cafm2 = CAFM(c2, tau)
        self.cafm3 = CAFM(c3, tau)

        def out_hw(hw):
            return tuple(s // 2 // 2 // 2 for s in hw)
        hc, wc = out_hw(caf_size)
        hp, wp = out_hw(pdm_size)
        self.n_features = c3 * (hc * wc + hp * wp)
        # spiking classifier
        # FC-BN-MLIF: the BN (our addition) keeps the hidden neurons from
        # staying silent at the start of training
        self.fc1 = nn.Sequential(nn.Linear(self.n_features, hidden), nn.BatchNorm1d(hidden))
        self.lif_fc1 = mlif(tau)
        self.fc2 = nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden))
        self.lif_fc2 = mlif(tau)
        self.fc3 = nn.Linear(hidden, 1)
        self.readout = LIFNoThreshold(tau)

    def _seq(self, x):
        return x.unsqueeze(0).expand(self.T, -1, -1, -1, -1) if x.dim() == 4 else x

    def forward(self, caf, pdm):
        """caf : (B, 1, 61, 61) static or (T, B, 1, 61, 61) sequence
           pdm : (B, 1, 27, M)  static or (T, B, 1, 27, M)  sequence
        Returns (logit (B,), features (B, n_features))."""
        functional.reset_net(self)
        a = self.res2_c(self.res1_c(self.scm_c(self._seq(caf))))
        b = self.res2_p(self.res1_p(self.scm_p(self._seq(pdm))))
        a, b = self.cafm2(a, b)
        a, b = self.res3_c(a), self.res3_p(b)
        a, b = self.cafm3(a, b)
        flat = torch.cat([a.flatten(start_dim=2), b.flatten(start_dim=2)], dim=2)  # (T, B, F)
        h = self.lif_fc1(over_time(self.fc1, flat))
        h = self.lif_fc2(over_time(self.fc2, h))
        v = self.readout(over_time(self.fc3, h))
        return v.mean(dim=0)[:, 0], flat.mean(dim=0)


# =============================================================================
# Losses and score
# =============================================================================
def generator_parts(out1, caf, out2, pdm, lat_mode="step"):
    """Per-sample contextual and latent errors of both generators:
    dict of (B,) tensors con_caf, lat_caf, con_pdm, lat_pdm."""
    return {"con_caf": smse_per_sample(out1["recon_seq"], caf[:, -1]),
            "lat_caf": latent_per_sample(out1["latent"], out1["latent_hat"], lat_mode),
            "con_pdm": smse_per_sample(out2["recon_seq"], pdm[:, -1]),
            "lat_pdm": latent_per_sample(out2["latent"], out2["latent_hat"], lat_mode)}


def generator_loss(out1, caf, out2, pdm, disc, w_adv=1.0, w_con=50.0, w_lat=1.0,
                   w_pdm=1.0, lat_mode="step", adv_mode="feat"):
    """Loss of BOTH generators (one optimiser over G1 and G2):
        (w_con con_caf + w_lat lat_caf) + w_pdm (w_con con_pdm + w_lat lat_pdm) + w_adv adv
    Returns (total, parts dict of batch means incl. 'adv')."""
    parts = {k: v.mean() for k, v in generator_parts(out1, caf, out2, pdm, lat_mode).items()}
    total = (w_con * parts["con_caf"] + w_lat * parts["lat_caf"]
             + w_pdm * (w_con * parts["con_pdm"] + w_lat * parts["lat_pdm"]))
    with torch.no_grad():
        _, feat_real = disc(caf[:, -1:], pdm[:, -1:])
    logit_fake, feat_fake = disc(out1["recon_seq"], out2["recon_seq"])
    if adv_mode == "feat":
        adv = (feat_real - feat_fake).pow(2).mean()
    elif adv_mode == "bce":
        adv = F.binary_cross_entropy_with_logits(logit_fake, torch.ones_like(logit_fake))
    else:
        raise ValueError(f"adv_mode must be one of {ADV_LOSSES}")
    parts["adv"] = adv
    return total + w_adv * adv, parts


def discriminator_loss(out1, caf, out2, pdm, disc):
    """0.5 (BCE(D(real pair) -> 1) + BCE(D(fake pair) -> 0)); reconstructions
    detached. Returns (loss, p_real, p_fake)."""
    lr, _ = disc(caf[:, -1:], pdm[:, -1:])
    lf, _ = disc(out1["recon_seq"].detach(), out2["recon_seq"].detach())
    loss = 0.5 * (F.binary_cross_entropy_with_logits(lr, torch.ones_like(lr))
                  + F.binary_cross_entropy_with_logits(lf, torch.zeros_like(lf)))
    return loss, torch.sigmoid(lr).mean(), torch.sigmoid(lf).mean()


def fused_score(parts, lam1=0.5, lam2=0.9, scale=None):
    """Wang eqs. 15-17 from generator_parts() (numpy arrays or tensors).
    scale : dict of the clean-validation medians of the four parts (or None)."""
    s = scale or {k: 1.0 for k in ("con_caf", "lat_caf", "con_pdm", "lat_pdm")}
    con = lam1 * parts["con_caf"] / s["con_caf"] + (1 - lam1) * parts["con_pdm"] / s["con_pdm"]
    lat = lam1 * parts["lat_caf"] / s["lat_caf"] + (1 - lam1) * parts["lat_pdm"] / s["lat_pdm"]
    return lam2 * con + (1 - lam2) * lat


def reinit_discriminator(disc):
    for m in disc.modules():
        if hasattr(m, "reset_parameters") and m is not disc:
            m.reset_parameters()


# =============================================================================
# Self-test
# =============================================================================
def main(argv=None):
    p = argparse.ArgumentParser(description="Self-test of G1 + G2 + fusion discriminator")
    p.add_argument("--adv-loss", choices=ADV_LOSSES, default="feat")
    p.add_argument("--d-base", type=int, default=8)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--m", type=int, default=32, help="PDM width")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--steps", type=int, default=0, help="alternating G/D steps on one random batch")
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args(argv)

    torch.manual_seed(0)
    g1 = SpikingGANomalyGenerator(e_input="bn_mlif", base=16, T=args.T)
    g2 = build_pdm_generator(T=args.T)
    disc = FusionDiscriminator(base=args.d_base, T=args.T, pdm_size=(27, args.m),
                               hidden=args.hidden)
    caf = torch.rand(args.batch, 1, 61, 61)
    pdm = torch.rand(args.batch, 1, 27, args.m)
    print(f"Parameters: G1 {count_parameters(g1):,}  G2 {count_parameters(g2):,}  "
          f"D {count_parameters(disc):,} (CAFMs {count_parameters(disc.cafm2) + count_parameters(disc.cafm3):,})")
    print(f"D features: {disc.n_features}")

    t0 = time.time()
    out1, out2 = g1(caf), g2(pdm)
    g_loss, parts = generator_loss(out1, caf, out2, pdm, disc, adv_mode=args.adv_loss)
    g_loss.backward()
    d_loss, pr, pf = discriminator_loss(out1, caf, out2, pdm, disc)
    d_loss.backward()
    print(f"One G + D forward/backward, batch {args.batch}: {time.time() - t0:.2f} s")
    print("G loss parts: " + "  ".join(f"{k} {v.item():.4f}" for k, v in parts.items()))
    print(f"D loss {d_loss.item():.4f}  D(real) {pr.item():.3f}  D(fake) {pf.item():.3f}")
    for name, net in (("G1", g1), ("G2", g2), ("D", disc)):
        zero = [n for n, q in net.named_parameters() if q.grad is None or q.grad.abs().sum() == 0]
        print(f"{name}: parameter tensors with zero gradient: {len(zero)}" + (f"  {zero}" if zero else ""))
    print("D firing rates (0 = silent, 1 = always):")
    rates, hooks = {}, []
    from spikingjelly.activation_based import neuron
    for name, m in disc.named_modules():
        if isinstance(m, neuron.LIFNode):
            hooks.append(m.register_forward_hook(
                lambda _m, _i, o, name=name: rates.__setitem__(name, o.detach().mean().item())))
    with torch.no_grad():
        disc(caf, pdm)
    for h in hooks:
        h.remove()
    for name, r in rates.items():
        if "cafm" in name or "fc" in name or name.endswith("res3_c.lif1") or name.endswith("res3_p.lif1"):
            print(f"  {name:<22} {r:.3f}")
    sc = fused_score({k: v.detach() for k, v in generator_parts(out1, caf, out2, pdm).items()})
    print(f"Fused score (unscaled, lam1 0.5, lam2 0.9): {sc.numpy().round(4)}")

    if args.steps:
        opt_g = torch.optim.Adam(list(g1.parameters()) + list(g2.parameters()), lr=args.lr, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999))
        print(f"\nAdversarial test: {args.steps} steps (G then D) on one random batch")
        for step in range(1, args.steps + 1):
            opt_g.zero_grad()
            out1, out2 = g1(caf), g2(pdm)
            g_loss, parts = generator_loss(out1, caf, out2, pdm, disc, adv_mode=args.adv_loss)
            g_loss.backward()
            opt_g.step()
            opt_d.zero_grad()
            d_loss, pr, pf = discriminator_loss(out1, caf, out2, pdm, disc)
            d_loss.backward()
            opt_d.step()
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(f"  step {step:>3}  con_caf {parts['con_caf'].item():.4f}  con_pdm {parts['con_pdm'].item():.4f}"
                      f"  adv {parts['adv'].item():.4f}  D loss {d_loss.item():.4f}"
                      f"  D(real) {pr.item():.3f}  D(fake) {pf.item():.3f}")


if __name__ == "__main__":
    sys.exit(main())
