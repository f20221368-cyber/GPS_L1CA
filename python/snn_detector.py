"""
snn_detector.py - Stage 1 of the spoofing detector: the CAF generator G1 of
Wang et al.'s detection network (IEEE/CAA JAS, 2026, Fig. 4), i.e. its
encoder G_E and decoder G_D, as a spiking autoencoder.

It reconstructs the current CAF. Trained on clean CAFs only (train.py, next),
a large reconstruction error means "not normal". The second encoder E (latent
loss, stage 2) and the discriminator (stage 3) are added later.

    CAF (B, 1, 61, 61), normalised to [0, 1]
      | repeat T times
  G_E
    SCM    1x1 Conv-BN-MLIF                  (T, B, 16, 61, 61)  spikes
    enc 1  Conv-BN-Maxpool-MLIF              (T, B, 32, 30, 30)  spikes ---+
    enc 2  Conv-BN-Maxpool-MLIF   = latent z (T, B, 64, 15, 15)  spikes    |
  G_D                                                                      |
    SRC on the bottleneck: z OR Att(z)       (T, B, 64, 15, 15)            |
    dec 1  Upsample-Conv-BN(-Maxpool)-MLIF   (T, B, 32, 30, 30)            |
           (C) skip: SRC(enc 1 output)  <----------------------------------+
    dec 2  Upsample-Conv-BN(-Maxpool)-LIF-IFT (T, B, 1, 61, 61)  real values

    (C) = how the skip joins the decoder (--skip-join):
          'cat' (default) stack along channels, so dec 2 gets 2 x 32 channels
          'or'            logical OR, channel count unchanged

Taken from the paper:
  * eqs. / text: SCM (eq. 10), encoder Conv-BN-Maxpool-MLIF, decoder
    Upsampling-Conv-BN-Maxpool-MLIF with nearest-neighbour upsampling,
    SRC (eqs. 11-13), the non-firing output neuron LIF-IFT (eq. 9),
    per-timestep loss SMSE (eq. 14), T = 10, leak constant 2
  * Fig. 4: 2 encoder blocks and 2 decoder blocks; one self-attention skip
    from the first encoder block to the (C) after the first decoder block;
    a self-attention connection at the bottleneck into the decoder input
    (read here as the SRC applied to z, eq. 13: z OR Att(z)); the second
    decoder block ends directly in the LIF-IFT neuron; (C) = concatenation
    (a different symbol from the OR of Fig. 5(c); Skip-GANomaly, ref. 38,
    also concatenates)

NOT given in the paper, so chosen here (change them if you want to experiment):
  * channel numbers 16/32/64 (--base 16, doubled per encoder block), 3x3
    convolutions in encoder and decoder, 1x1 inside the SRC (as in SAGAN,
    ref. 39)
  * decoder max-pool: 'none', or 'stride1' (3x3, stride 1, size unchanged),
    because a 2x2 max-pool would undo the upsampling
  * --no-skip / --no-bottleneck-src switch the two SRC connections off

Try it (in the python folder, environment snn-spoof-detection):
    python snn_detector.py
    python snn_detector.py --maxpool stride1
    python snn_detector.py --skip-join or
    python snn_detector.py --no-skip --no-bottleneck-src
    python snn_detector.py --mat ../cafResults_cleanStatic_PRN23.mat --steps 50
"""

import argparse
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import functional, neuron, surrogate

MAXPOOL_CHOICES = ("none", "stride1")
SKIP_JOIN_CHOICES = ("cat", "or")


# =============================================================================
# Building blocks. Every tensor between blocks is (T, B, C, H, W).
# =============================================================================
def over_time(module, x):
    """Apply an ordinary image layer (Conv, BN, pool) to (T, B, C, H, W):
    merge T into the batch dimension, apply, split again. The layer has no
    memory, so this equals applying it to every timestep separately."""
    T, B = x.shape[:2]
    y = module(x.flatten(0, 1))
    return y.unflatten(0, (T, B))


def mlif(tau):
    """Multi-step LIF neuron layer: takes (T, ...), returns spikes (T, ...).
    Threshold 1, reset to 0, arctan surrogate gradient for training."""
    return neuron.LIFNode(tau=tau, v_threshold=1.0, v_reset=0.0,
                          surrogate_function=surrogate.ATan(), step_mode="m")


def spike_or(a, b):
    """Logical OR of two spike tensors (values 0 or 1), with gradients."""
    return a + b - a * b


def conv_bn_pool(c_in, c_out, kernel=3, pool=None):
    """Conv -> BN -> (optional max-pool), the image-layer part of a block."""
    layers = [nn.Conv2d(c_in, c_out, kernel, padding=kernel // 2, bias=False),
              nn.BatchNorm2d(c_out)]
    if pool is not None:
        layers.append(pool)
    return nn.Sequential(*layers)


class ConvBNLIF(nn.Module):
    """Conv -> BN -> (optional max-pool) -> MLIF."""

    def __init__(self, c_in, c_out, kernel=3, pool=None, tau=2.0):
        super().__init__()
        self.ann = conv_bn_pool(c_in, c_out, kernel, pool)
        self.lif = mlif(tau)

    def forward(self, x):
        return self.lif(over_time(self.ann, x))


class SRC(nn.Module):
    """Self-attention residual connection (eqs. 11-13).

        Q, K, V = three separate Conv-BN-MLIF of the input spikes
        Att     = MLIF(ConvBN( V * (Q * K) ))      element-wise products
        output  = input OR Att
    """

    def __init__(self, channels, tau=2.0):
        super().__init__()
        self.q = ConvBNLIF(channels, channels, kernel=1, tau=tau)
        self.k = ConvBNLIF(channels, channels, kernel=1, tau=tau)
        self.v = ConvBNLIF(channels, channels, kernel=1, tau=tau)
        self.out = ConvBNLIF(channels, channels, kernel=1, tau=tau)

    def forward(self, x):
        att = self.out(self.v(x) * (self.q(x) * self.k(x)))
        return spike_or(x, att)


class LIFNoThreshold(nn.Module):
    """LIF neuron with an infinite threshold (LIF-IFT, eq. 9): it never fires
    or resets, and its membrane potential is the output.

        v[t] = (1 - 1/tau) * v[t-1] + x[t] / tau,     v[0] = 0
    """

    def __init__(self, tau=2.0):
        super().__init__()
        self.tau = tau

    def forward(self, x):                      # x: (T, ...)
        v = torch.zeros_like(x[0])
        out = []
        for x_t in x:
            v = (1.0 - 1.0 / self.tau) * v + x_t / self.tau
            out.append(v)
        return torch.stack(out)


# =============================================================================
# Stage 1 network: generator G1 = encoder G_E + decoder G_D (Fig. 4)
# =============================================================================
class SpikingAutoencoder(nn.Module):
    """SCM -> 2 encoder blocks -> SRC at the bottleneck -> 2 decoder blocks,
    with one SRC skip from encoder block 1 to after decoder block 1.

    in_channels    : number of CAFs in the input (CAFDataset window K, default 1)
    base           : channels after the SCM; each encoder block doubles them
    T              : number of timesteps
    tau            : membrane time constant of all neurons
    maxpool        : decoder max-pool, 'none' or 'stride1'
    skip           : use the SRC skip from encoder block 1 to after decoder block 1
    skip_join      : how that skip joins the decoder, 'cat' or 'or'
    bottleneck_src : apply an SRC to the latent before the decoder
    """

    def __init__(self, in_channels=1, base=16, T=10, tau=2.0, maxpool="none",
                 skip=True, skip_join="cat", bottleneck_src=True):
        super().__init__()
        if maxpool not in MAXPOOL_CHOICES:
            raise ValueError(f"maxpool must be one of {MAXPOOL_CHOICES}")
        if skip_join not in SKIP_JOIN_CHOICES:
            raise ValueError(f"skip_join must be one of {SKIP_JOIN_CHOICES}")
        # Saved with the weights by train.py, so the same network can be rebuilt
        self.config = dict(in_channels=in_channels, base=base, T=T, tau=tau,
                           maxpool=maxpool, skip=skip, skip_join=skip_join,
                           bottleneck_src=bottleneck_src)
        self.T = T
        self.skip_join = skip_join
        c0, c1, c2 = base, 2 * base, 4 * base

        def dec_pool():
            if maxpool == "stride1":
                return nn.MaxPool2d(3, stride=1, padding=1)
            return None

        # ---- G_E ------------------------------------------------------------
        self.scm = ConvBNLIF(in_channels, c0, kernel=1, tau=tau)          # 61x61
        self.enc1 = ConvBNLIF(c0, c1, pool=nn.MaxPool2d(2), tau=tau)      # 30x30
        self.enc2 = ConvBNLIF(c1, c2, pool=nn.MaxPool2d(2), tau=tau)      # 15x15

        # ---- SRC connections (None = switched off) -------------------------
        self.src_bottleneck = SRC(c2, tau) if bottleneck_src else None    # 15x15
        self.src_skip = SRC(c1, tau) if skip else None                    # 30x30

        # ---- G_D ------------------------------------------------------------
        self.dec1 = ConvBNLIF(c2, c1, pool=dec_pool(), tau=tau)           # 30x30
        c_dec2 = 2 * c1 if (skip and skip_join == "cat") else c1
        # The last block has no MLIF: its neuron is the LIF-IFT readout.
        self.dec2 = conv_bn_pool(c_dec2, 1, pool=dec_pool())             # 61x61
        self.readout = LIFNoThreshold(tau)

    @staticmethod
    def _upsample(x, like):
        """Nearest-neighbour upsampling to the height and width of `like`
        (copies values, so spikes stay 0 or 1)."""
        size = like.shape[-2:]
        return over_time(lambda z: F.interpolate(z, size=size, mode="nearest"), x)

    def _join(self, d, skip):
        """Join the skip (SRC output) to the decoder spikes d, both (T, B, C, H, W)."""
        if self.skip_join == "cat":
            return torch.cat([d, skip], dim=2)     # dim 2 = channels
        return spike_or(d, skip)

    def forward(self, x):
        """x : (B, in_channels, H, W), normalised CAFs.

        Returns a dict:
          recon_seq : (T, B, 1, H, W)  output at every timestep (used by the loss)
          recon     : (B, H, W)        output at the last timestep (to look at)
          latent    : (T, B, 4*base, H/4, W/4)  latent z, bottleneck spikes
        """
        functional.reset_net(self)             # every batch starts from v = 0

        x = x.unsqueeze(0).expand(self.T, -1, -1, -1, -1)   # same CAF T times
        s0 = self.scm(x)                       # (T, B, c0, 61, 61)
        s1 = self.enc1(s0)                     # (T, B, c1, 30, 30)
        z = self.enc2(s1)                      # (T, B, c2, 15, 15)

        d = self.src_bottleneck(z) if self.src_bottleneck is not None else z
        d = self.dec1(self._upsample(d, like=s1))
        if self.src_skip is not None:
            d = self._join(d, self.src_skip(s1))
        d = over_time(self.dec2, self._upsample(d, like=s0))

        recon_seq = self.readout(d)
        return {"recon_seq": recon_seq, "recon": recon_seq[-1, :, 0], "latent": z}


# =============================================================================
# Loss and score (SMSE, eq. 14)
# =============================================================================
def smse_per_sample(recon_seq, target):
    """Squared error against the target at EVERY timestep, averaged over
    timesteps and pixels. One number per CAF: (B,). Used later as the score.

    recon_seq : (T, B, 1, H, W),   target : (B, H, W)
    """
    err = recon_seq[:, :, 0] - target.unsqueeze(0)
    return err.pow(2).mean(dim=(0, 2, 3))


def smse_loss(recon_seq, target):
    """Training loss: mean of smse_per_sample over the batch."""
    return smse_per_sample(recon_seq, target).mean()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# Self-test (command line)
# =============================================================================
def firing_rates(model, x):
    """Fraction of (neuron, timestep) pairs that spike, for every MLIF layer."""
    rates, hooks = {}, []
    for name, m in model.named_modules():
        if isinstance(m, neuron.LIFNode):
            def hook(_m, _inp, out, name=name):
                rates[name] = out.detach().mean().item()
            hooks.append(m.register_forward_hook(hook))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return rates


def load_real_batch(mat_path, norm_path, batch):
    """`batch` CAFs spread evenly over the first 30 s (clean) of the first
    channel in the file, normalised as in training."""
    import numpy as np
    from caf_data import CAFNormalizer, load_caf_file

    channels, _ = load_caf_file(mat_path)
    ch = channels[0]
    norm = CAFNormalizer.load(norm_path)
    noise_ref = norm.calibrate(ch)
    n_clean = int((ch.file_time_s < ch.file_time_s[0] + 30.0).sum())
    idx = np.linspace(0, n_clean - 1, batch).astype(int)
    cafs = norm.transform(ch.caf[idx], noise_ref)
    print(f"Real CAFs: {batch} from PRN {ch.prn}, {mat_path}")
    return torch.from_numpy(cafs).unsqueeze(1)          # (B, 1, H, W)


def main(argv=None):
    p = argparse.ArgumentParser(description="Self-test of the stage 1 spiking autoencoder")
    p.add_argument("--maxpool", choices=MAXPOOL_CHOICES, default="none",
                   help="decoder max-pool")
    p.add_argument("--skip-join", choices=SKIP_JOIN_CHOICES, default="cat",
                   help="how the skip joins the decoder: concatenate or logical OR")
    p.add_argument("--no-skip", action="store_true",
                   help="remove the SRC skip from encoder block 1 to decoder block 1")
    p.add_argument("--no-bottleneck-src", action="store_true",
                   help="remove the SRC at the bottleneck")
    p.add_argument("--base", type=int, default=16, help="channels after the SCM")
    p.add_argument("--T", type=int, default=10, help="timesteps")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--mat", help="cafResults .mat file (default: random input)")
    p.add_argument("--norm", default="normalizer_2dB.json", help="normaliser file")
    p.add_argument("--steps", type=int, default=0,
                   help="train this many steps on the one batch (overfit test)")
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args(argv)

    torch.manual_seed(0)
    model = SpikingAutoencoder(base=args.base, T=args.T, maxpool=args.maxpool,
                               skip=not args.no_skip, skip_join=args.skip_join,
                               bottleneck_src=not args.no_bottleneck_src)
    if args.mat:
        x = load_real_batch(args.mat, args.norm, args.batch)
    else:
        x = torch.rand(args.batch, 1, 61, 61)
    target = x[:, -1]

    print(f"Config     : {model.config}")
    print(f"Parameters : {count_parameters(model):,}")

    model.train()
    t0 = time.time()
    out = model(x)
    loss = smse_loss(out["recon_seq"], target)
    loss.backward()
    dt = time.time() - t0

    for key, val in out.items():
        print(f"  {key:<10} {tuple(val.shape)}")
    print(f"Loss (SMSE): {loss.item():.5f}")
    print(f"One forward + backward, batch {args.batch}: {dt:.2f} s")
    no_grad = [n for n, q in model.named_parameters()
               if q.grad is None or q.grad.abs().sum() == 0]
    print(f"Parameter tensors with zero gradient: {len(no_grad)}"
          + (f"  {no_grad}" if no_grad else ""))

    print("Firing rate of each spiking layer (0 = silent, 1 = always firing):")
    for name, r in firing_rates(model, x).items():
        print(f"  {name:<22} {r:.3f}")

    if args.steps > 0:
        # Error of the best constant image: what "learned nothing useful" gives
        flat = (target - target.mean()).pow(2).mean().item()
        print(f"\nOverfit test: {args.steps} steps on the same batch "
              f"(constant-image error = {flat:.5f})")
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        t0 = time.time()
        for step in range(1, args.steps + 1):
            opt.zero_grad()
            loss = smse_loss(model(x)["recon_seq"], target)
            loss.backward()
            opt.step()
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(f"  step {step:>4}  loss {loss.item():.5f}")
        print(f"  {(time.time() - t0) / args.steps:.2f} s per step")

        # Compare input and reconstruction (batch statistics, as in training)
        with torch.no_grad():
            recon = model(x)["recon"]
        print(f"  input peak {target[0].max().item():.3f},"
              f"  reconstructed peak {recon[0].max().item():.3f}")


if __name__ == "__main__":
    sys.exit(main())
