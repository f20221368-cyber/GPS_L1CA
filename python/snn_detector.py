"""
snn_detector.py - Stage 1 of the spoofing detector: a spiking autoencoder
following the CAF branch of Wang et al.'s detection network (IEEE/CAA JAS, 2026).

It reconstructs the current CAF. Trained on clean CAFs only (train.py, next),
a large reconstruction error means "not normal".

    CAF (B, 1, 61, 61), normalised to [0, 1]
      | repeat T times
    SCM     1x1 Conv-BN-MLIF                  (T, B,  16, 61, 61)  spikes
    enc 1   Conv-BN-Maxpool-MLIF              (T, B,  32, 30, 30)  spikes
    enc 2   Conv-BN-Maxpool-MLIF              (T, B,  64, 15, 15)  spikes
    enc 3   Conv-BN-Maxpool-MLIF   = latent   (T, B, 128,  7,  7)  spikes
    dec 1   Upsample-Conv-BN(-Maxpool)-MLIF   (T, B,  64, 15, 15)  (C)  SRC(enc 2)
    dec 2   Upsample-Conv-BN(-Maxpool)-MLIF   (T, B,  32, 30, 30)  (C)  SRC(enc 1)
    dec 3   Upsample-Conv-BN(-Maxpool)-MLIF   (T, B,  16, 61, 61)  (C)  SRC(SCM)
    output  Conv-BN-LIF with no threshold     (T, B,   1, 61, 61)  real values

    (C) = how a skip joins the decoder (--skip-join):
          'cat' (default) stack along channels, so the next block gets 2x channels
          'or'            logical OR, channel count unchanged
          Both keep the signal binary (0/1).

Taken from the paper: the block order, SCM (eq. 10), SRC (eqs. 11-13), the
non-firing output neuron (eq. 9), nearest-neighbour upsampling, the per-timestep
loss (SMSE, eq. 14), T = 10 and leak constant 2. Fig. 4 draws the skip joining
the decoder with a circled C, a different symbol from the OR (circled +) of
Fig. 5(c), i.e. channel concatenation as in U-Net -> default 'cat'.

NOT given in the paper, so chosen here (change them if you want to experiment):
  * channel numbers 16/32/64/128, 3 encoder blocks, 3x3 convolutions
  * which levels have a skip (--skips, default all 3; Fig. 4 draws one)
  * decoder max-pool: 'none', or 'stride1' (3x3, stride 1, size unchanged)
  * the output block has its own 3x3 Conv-BN and is never max-pooled

Try it (in the python folder, environment snn-spoof-detection):
    python snn_detector.py
    python snn_detector.py --maxpool stride1
    python snn_detector.py --skip-join or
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
    merge T into the batch dimension, apply, split again."""
    T, B = x.shape[:2]
    y = module(x.flatten(0, 1))
    return y.unflatten(0, (T, B))


def mlif(tau):
    """Multi-step LIF neuron layer: takes (T, ...), returns spikes (T, ...).
    Threshold 1, reset to 0, arctan surrogate gradient for training."""
    return neuron.LIFNode(tau=tau, v_threshold=1.0, v_reset=0.0,
                          surrogate_function=surrogate.ATan(), step_mode="m")


def spike_or(a, b):
    """Logical OR of two spike tensors (values 0 or 1)."""
    return a + b - a * b


class ConvBNLIF(nn.Module):
    """Conv -> BN -> (optional max-pool) -> MLIF."""

    def __init__(self, c_in, c_out, kernel=3, pool=None, tau=2.0):
        super().__init__()
        layers = [nn.Conv2d(c_in, c_out, kernel, padding=kernel // 2, bias=False),
                  nn.BatchNorm2d(c_out)]
        if pool is not None:
            layers.append(pool)
        self.ann = nn.Sequential(*layers)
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
# The autoencoder
# =============================================================================
class SpikingAutoencoder(nn.Module):
    """Stage 1 network: SCM -> encoder -> decoder, with SRC skips.

    in_channels : number of CAFs in the input (CAFDataset window K, default 1)
    base        : channels after the SCM; the encoder doubles it 3 times
    T           : number of timesteps
    tau         : membrane time constant of all neurons
    maxpool     : decoder max-pool, 'none' or 'stride1'
    skips       : number of SRC skips, counted from the bottleneck outwards:
                  0 = none, 1 = 15x15, 2 = + 30x30, 3 = + 61x61
    skip_join   : how a skip joins the decoder, 'cat' (channel concatenation,
                  Fig. 4) or 'or' (logical OR)
    """

    def __init__(self, in_channels=1, base=16, T=10, tau=2.0,
                 maxpool="none", skips=3, skip_join="cat"):
        super().__init__()
        if maxpool not in MAXPOOL_CHOICES:
            raise ValueError(f"maxpool must be one of {MAXPOOL_CHOICES}")
        if skips not in (0, 1, 2, 3):
            raise ValueError("skips must be 0, 1, 2 or 3")
        if skip_join not in SKIP_JOIN_CHOICES:
            raise ValueError(f"skip_join must be one of {SKIP_JOIN_CHOICES}")
        # Saved with the weights by train.py, so the same network can be rebuilt
        self.config = dict(in_channels=in_channels, base=base, T=T, tau=tau,
                           maxpool=maxpool, skips=skips, skip_join=skip_join)
        self.T = T
        self.skips = skips
        self.skip_join = skip_join
        c0, c1, c2, c3 = base, 2 * base, 4 * base, 8 * base

        def joined(c, has_skip):
            """Channels after a skip joins a decoder output with c channels:
            concatenation doubles them, OR (or no skip) keeps them."""
            return 2 * c if (has_skip and skip_join == "cat") else c

        self.scm = ConvBNLIF(in_channels, c0, kernel=1, tau=tau)

        def down():
            return nn.MaxPool2d(2)             # halves height and width

        self.enc1 = ConvBNLIF(c0, c1, pool=down(), tau=tau)
        self.enc2 = ConvBNLIF(c1, c2, pool=down(), tau=tau)
        self.enc3 = ConvBNLIF(c2, c3, pool=down(), tau=tau)

        def dec_pool():
            if maxpool == "stride1":
                return nn.MaxPool2d(3, stride=1, padding=1)
            return None

        # The input of each decoder block (and of the head) is the previous
        # decoder output after its skip has joined it.
        self.dec1 = ConvBNLIF(c3, c2, pool=dec_pool(), tau=tau)
        self.dec2 = ConvBNLIF(joined(c2, skips >= 1), c1, pool=dec_pool(), tau=tau)
        self.dec3 = ConvBNLIF(joined(c1, skips >= 2), c0, pool=dec_pool(), tau=tau)

        # One SRC per skip actually used (None = no skip at that level)
        self.src2 = SRC(c2, tau) if skips >= 1 else None    # 15 x 15
        self.src1 = SRC(c1, tau) if skips >= 2 else None    # 30 x 30
        self.src0 = SRC(c0, tau) if skips >= 3 else None    # 61 x 61

        self.head = nn.Sequential(nn.Conv2d(joined(c0, skips >= 3), 1, 3,
                                            padding=1, bias=False),
                                  nn.BatchNorm2d(1))
        self.readout = LIFNoThreshold(tau)

    @staticmethod
    def _upsample(x, like):
        """Nearest-neighbour upsampling to the height and width of `like`
        (copies values, so spikes stay 0 or 1)."""
        size = like.shape[-2:]
        return over_time(lambda z: F.interpolate(z, size=size, mode="nearest"), x)

    def _join(self, d, skip):
        """Join a skip (SRC output) to the decoder spikes d, both (T, B, C, H, W)."""
        if self.skip_join == "cat":
            return torch.cat([d, skip], dim=2)     # dim 2 = channels
        return spike_or(d, skip)

    def forward(self, x):
        """x : (B, in_channels, H, W), normalised CAFs.

        Returns a dict:
          recon_seq : (T, B, 1, H, W)  output at every timestep (used by the loss)
          recon     : (B, H, W)        output at the last timestep (to look at)
          latent    : (T, B, 8*base, H/8, W/8)  bottleneck spikes
        """
        functional.reset_net(self)             # every batch starts from v = 0

        x = x.unsqueeze(0).expand(self.T, -1, -1, -1, -1)   # same CAF T times
        s0 = self.scm(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        z = self.enc3(s2)

        d = self.dec1(self._upsample(z, like=s2))
        if self.src2 is not None:
            d = self._join(d, self.src2(s2))
        d = self.dec2(self._upsample(d, like=s1))
        if self.src1 is not None:
            d = self._join(d, self.src1(s1))
        d = self.dec3(self._upsample(d, like=s0))
        if self.src0 is not None:
            d = self._join(d, self.src0(s0))

        recon_seq = self.readout(over_time(self.head, d))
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
    p.add_argument("--maxpool", choices=MAXPOOL_CHOICES, default="none")
    p.add_argument("--skips", type=int, choices=[0, 1, 2, 3], default=3)
    p.add_argument("--skip-join", choices=SKIP_JOIN_CHOICES, default="cat",
                   help="how a skip joins the decoder: concatenate or logical OR")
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
    model = SpikingAutoencoder(base=args.base, T=args.T,
                               maxpool=args.maxpool, skips=args.skips,
                               skip_join=args.skip_join)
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
        print(f"  {name:<14} {r:.3f}")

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
