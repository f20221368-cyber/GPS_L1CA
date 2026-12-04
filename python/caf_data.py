"""
caf_data.py - read, check and prepare the CAF datasets saved by the MATLAB
receiver (postProcessing.m -> cafResults*.mat) for the SNN spoofing detector.

What it provides
  1. load_caf_file()     read one .mat file (MATLAB v7.3 = HDF5) into Python
  2. check_consistent()  make sure all files used the same CAF/tracking settings
  3. CAFNormalizer       calibrate each recording on its clean noise floor,
                         then normalise as in the SpoofSpike paper (eq. 4)
  4. time_block_split()  split a clean dataset into training / validation blocks
  5. attack_labels()     label test CAFs: 0 = before the attack, 1 = after
  6. CAFDataset          PyTorch dataset: (input CAFs, target CAF) pairs
  7. noise_floor(), calibration_stats()
                         noise floor of each CAF and the clean reference
                         levels of a recording (for gain calibration)

Check your files from a terminal (in the python folder):
  python caf_data.py inspect <file.mat>              show the file's internal layout
  python caf_data.py summary <file1.mat> [more ...]  load files and print a summary
  python caf_data.py fitnorm --train <clean files> [--test <files>] [--margin-db 2]
                                                     fit the normaliser and check it

Notes on MATLAB v7.3 files (they are HDF5 files):
  * Arrays are stored with their dimensions REVERSED, because MATLAB stores
    column-first and HDF5 row-first. A MATLAB 61 x 61 x N array appears in
    Python as N x 61 x 61 with the last two axes swapped (N x Doppler x code).
    This module transposes everything back, so in Python:
        caf[n, i, k] = MATLAB CAF(i, k, n)   (n = CAF number, i = code, k = Doppler)
  * A struct with ONE element stores each field directly. A struct array with
    several elements (e.g. CAFs for several channels) stores each field as a
    list of references. Both cases are handled.
  * Text (char) is stored as 16-bit character codes.
"""

import argparse
import json
import sys
from dataclasses import dataclass

import numpy as np
import h5py

# PyTorch is only needed for CAFDataset. The rest of this module (loading,
# checking, normalising) works without it.
try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:            # pragma: no cover
    torch = None
    _TorchDataset = object


# Settings that change what a CAF looks like. They must be identical for all
# datasets used together (training and testing). Nested fields use dots.
CAF_SETTING_KEYS = [
    "samplingFreq", "dataType", "fileType", "codeFreqBasis",
    "CAF.codeSpan", "CAF.codeStep", "CAF.dopplerSpan", "CAF.dopplerStep",
    "CAF.nonCohMs", "CAF.decimation", "CAF.useSingle",
    "dllNoiseBandwidth", "dllDampingRatio", "dllCorrelatorSpacing",
    "pllNoiseBandwidth", "pllDampingRatio", "intTime",
]


# =============================================================================
# 1) Reading MATLAB v7.3 files
# =============================================================================
def _matlab_class(obj):
    """MATLAB class of an HDF5 object ('double', 'char', 'struct', ...)."""
    c = obj.attrs.get("MATLAB_class")
    if c is None:
        return None
    return c.decode() if isinstance(c, bytes) else str(c)


def _is_empty(obj):
    """MATLAB marks empty arrays ([] or '') with the attribute MATLAB_empty."""
    return bool(obj.attrs.get("MATLAB_empty", 0))


def _read_value(f, obj):
    """Convert one MATLAB variable stored in HDF5 into a Python value.

    struct (one element) -> dict, char -> str, numbers -> float or numpy array
    (with MATLAB's dimension order restored), cell / reference -> list.
    MATLAB 'string' objects (double-quoted text) cannot be decoded -> None.
    """
    if isinstance(obj, h5py.Group):
        return {k: _read_value(f, obj[k]) for k in obj.keys()}

    if _is_empty(obj):
        return None
    cls = _matlab_class(obj)
    data = obj[()]

    if obj.dtype == h5py.ref_dtype:                     # cell array / references
        return [_read_value(f, f[r]) for r in np.ravel(data)]
    if cls == "char":
        return "".join(chr(c) for c in np.ravel(data))
    if cls == "string":                                 # MATLAB string object
        return None

    arr = np.transpose(data)                            # restore MATLAB order
    if cls == "logical":
        arr = arr.astype(bool)
    if arr.size == 1:
        return arr.item()
    return arr


def _get(d, dotted_key):
    """Nested dictionary lookup with dots: _get(settings, 'CAF.codeSpan')."""
    for part in dotted_key.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def _read_caf_array(ds, chunk=2000):
    """Read a MATLAB nTau x nFreq x N CAF array as a float32 (N, nTau, nFreq)
    numpy array. Reads in chunks to avoid holding two full copies in memory."""
    if _is_empty(ds):
        return np.zeros((0, 0, 0), np.float32)
    if ds.ndim == 2:                       # only one CAF: MATLAB drops the 3rd dim
        return np.transpose(ds[()]).astype(np.float32)[None, :, :]
    n, n_freq, n_tau = ds.shape            # HDF5 order: N x Doppler x code
    out = np.empty((n, n_tau, n_freq), np.float32)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        out[s:e] = np.transpose(ds[s:e], (0, 2, 1))
    return out


@dataclass
class ChannelCAF:
    """CAFs of one tracking channel (one satellite) from one file."""
    source: str              # file name
    prn: int                 # satellite PRN
    caf: np.ndarray          # (N, nTau, nFreq) float32, power I^2 + Q^2
    caf_index: np.ndarray    # (N,) tracking ms at the END of each CAF (1-based)
    file_time_s: np.ndarray  # (N,) time in the recording at the END of each CAF [s]
    tau: np.ndarray          # (nTau,) code-delay offsets [chips]
    freq: np.ndarray         # (nFreq,) Doppler offsets [Hz]

    def __len__(self):
        return len(self.caf)


def load_caf_file(path):
    """Read one cafResults .mat file saved by postProcessing.m.

    Returns
        channels : list of ChannelCAF, one per channel that has CAFs
        settings : dict with the receiver settings used for this run

    CAFs that were never filled (CAFIndex = 0, e.g. if tracking stopped early
    because the file ended) are dropped.
    """
    channels = []
    with h5py.File(path, "r") as f:
        if "cafResults" not in f or "settings" not in f:
            raise ValueError(f"{path}: expected variables 'cafResults' and "
                             f"'settings' (found: {list(f.keys())})")
        settings = _read_value(f, f["settings"])
        fs = float(settings["samplingFreq"])
        grp = f["cafResults"]

        # One channel (scalar struct) or several (struct array of references)?
        caf_field = grp["CAF"]
        is_array = isinstance(caf_field, h5py.Dataset) and caf_field.dtype == h5py.ref_dtype
        n_ch = caf_field.size if is_array else 1

        def field(name, i):
            obj = grp[name]
            if is_array:
                return f[np.ravel(obj[()])[i]]
            return obj

        for i in range(n_ch):
            caf = _read_caf_array(field("CAF", i))
            caf_index = np.ravel(_np(_read_value(f, field("CAFIndex", i)))).astype(np.int64)
            abs_samp = np.ravel(_np(_read_value(f, field("absoluteSample", i)))).astype(np.float64)
            tau = np.ravel(_np(_read_value(f, field("CAFtau", i)))).astype(np.float64)
            freq = np.ravel(_np(_read_value(f, field("CAFfreq", i)))).astype(np.float64)
            prn = int(_read_value(f, field("PRN", i)))

            # Drop CAFs that were never filled
            valid = caf_index > 0
            caf, caf_index = caf[valid], caf_index[valid]

            # Time in the recording at the end of each CAF:
            # absoluteSample(ms) = sample number where that ms starts
            # (complex samples, counted from the start of the file).
            file_time_s = abs_samp[caf_index - 1] / fs + 0.001

            channels.append(ChannelCAF(source=str(path), prn=prn, caf=caf,
                                       caf_index=caf_index, file_time_s=file_time_s,
                                       tau=tau, freq=freq))
    return channels, settings


def _np(x):
    """Make sure a value read from the file is a numpy array."""
    return np.asarray(x if x is not None else [])


# =============================================================================
# 2) Settings consistency
# =============================================================================
def check_consistent(settings_list, names=None):
    """Raise ValueError if the files were made with different CAF settings.

    settings_list : list of settings dicts (from load_caf_file)
    names         : optional list of file names, used in the error message
    Returns a dict of the shared values.
    """
    names = names or [f"file {i + 1}" for i in range(len(settings_list))]
    shared, problems = {}, []
    for key in CAF_SETTING_KEYS:
        values = [_get(s, key) for s in settings_list]
        first = values[0]
        if any(not _same(v, first) for v in values[1:]):
            lines = ", ".join(f"{n}: {v}" for n, v in zip(names, values))
            problems.append(f"  {key}:  {lines}")
        shared[key] = first
    if problems:
        raise ValueError("Datasets were made with different CAF settings:\n"
                         + "\n".join(problems))
    return shared


def _same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return np.isclose(a, b)
    return a == b


# =============================================================================
# 3) Normalisation (SpoofSpike, eq. 4)
# =============================================================================
class CAFNormalizer:
    """Calibrate and normalise CAFs in two steps.

    Step 1 - calibration (once per recording)
        noise_ref = median noise floor of the recording's first `calib_seconds`
        (clean in every TEXBAT file). Every CAF of that recording is divided by
        this FIXED value, so CAF power is expressed in "multiples of the clean
        noise floor". This removes gain differences between recordings (the
        TEXBAT spoofing files are about 9 dB lower than the clean files), while
        keeping absolute changes: a spoofer that raises the peak OR the noise
        floor still shows up, because noise_ref is not recomputed afterwards.
        (Principle: absolute power monitoring with calibration, Jafarnia-Jahromi
        et al. 2012; the AGC holds the thermal noise constant, Kaplan & Hegarty.)

    Step 2 - SpoofSpike normalisation (eq. 4) with one fixed limit P, now in
    calibrated units:
        CAF / max(CAF)   if max(CAF) >= P   (stronger than any normal CAF:
                                             keep only its shape, peak = 1)
        CAF / P          otherwise          (keep its absolute level)
    so every normalised value lies in [0, 1].

    P is fitted once on the clean TRAINING recordings: the `percentile` of
    their calibrated peaks, optionally raised by `margin_db` (e.g. 2 dB, the
    measurement margin used by Jafarnia-Jahromi et al. above the maximum
    authentic power). The same P is then used for all data.
    """

    def __init__(self, P=None, percentile=99.5, margin_db=0.0,
                 calib_seconds=30.0, min_abs_tau=2.0):
        self.P = P
        self.percentile = percentile
        self.margin_db = margin_db
        self.calib_seconds = calib_seconds
        self.min_abs_tau = min_abs_tau

    @staticmethod
    def peaks(caf):
        """Maximum power of each CAF: (N, nTau, nFreq) -> (N,)."""
        return caf.reshape(len(caf), -1).max(axis=1)

    def calibrate(self, ch):
        """noise_ref of one recording: median noise floor of its first
        calib_seconds (see calibration_stats)."""
        return calibration_stats(ch, self.calib_seconds, self.min_abs_tau)["noise"]

    def fit(self, train_channels):
        """Fit P on clean training channels (list of ChannelCAF)."""
        cal_peaks = [self.peaks(ch.caf) / self.calibrate(ch) for ch in train_channels]
        p = float(np.percentile(np.concatenate(cal_peaks), self.percentile))
        self.P = p * 10 ** (self.margin_db / 10)
        return self

    def transform(self, caf, noise_ref, inplace=False):
        """Normalise CAFs (N, nTau, nFreq) of a recording with calibration
        value noise_ref. inplace=True overwrites the input array (saves memory)."""
        if self.P is None:
            raise RuntimeError("CAFNormalizer: call fit() or load() first")
        out = caf if inplace else caf.copy()
        out /= np.float32(noise_ref)                            # step 1: calibrate
        pk = self.peaks(out)
        denom = np.where(pk >= self.P, pk, self.P).astype(np.float32)
        out /= denom[:, None, None]                             # step 2: eq. 4
        return out

    def normalize_channel(self, ch, inplace=False):
        """Calibrate on ch's own clean start and normalise all its CAFs.
        Returns (normalised CAFs, noise_ref)."""
        noise_ref = self.calibrate(ch)
        return self.transform(ch.caf, noise_ref, inplace=inplace), noise_ref

    def save(self, path):
        with open(path, "w") as fh:
            json.dump({"P": self.P, "percentile": self.percentile,
                       "margin_db": self.margin_db,
                       "calib_seconds": self.calib_seconds,
                       "min_abs_tau": self.min_abs_tau}, fh, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            return cls(**json.load(fh))


# =============================================================================
# 4) Training / validation split and 5) test labels
# =============================================================================
def time_block_split(n, val_fraction=0.2, gap=100):
    """Split N consecutive CAFs into a training block (start) and a
    validation block (end), with `gap` CAFs left out in between.

    Neighbouring CAFs are almost identical, so a random split would put
    near-copies in both sets and make validation look too good. Default gap:
    100 CAFs = 1 s at one CAF per 10 ms.
    Returns (train_indices, val_indices).
    """
    n_val = int(round(n * val_fraction))
    n_train = n - n_val - gap
    if n_train <= 0:
        raise ValueError("time_block_split: not enough CAFs for this split")
    return np.arange(0, n_train), np.arange(n_train + gap, n)


def attack_labels(file_time_s, attack_start_s):
    """0 for CAFs that end before the attack start, 1 from the attack on.
    attack_start_s = None means a clean file (all 0)."""
    if attack_start_s is None:
        return np.zeros(len(file_time_s), np.int8)
    return (np.asarray(file_time_s) >= attack_start_s).astype(np.int8)


# =============================================================================
# 7) Noise floor and calibration statistics
# =============================================================================
def noise_floor(caf, tau, min_abs_tau=2.0):
    """Noise floor of each CAF: median of all cells whose code offset is at
    least `min_abs_tau` chips from the tracking point (all Doppler columns).

    The correlation peak of a GPS C/A signal only reaches about +-1 chip, so
    cells at |tau| >= 2 chips contain (almost) only noise. The median is used
    instead of the mean so that a few stronger cells (e.g. a weak second
    peak) hardly change the result.

    caf : (N, nTau, nFreq),  tau : (nTau,) code offsets [chips]
    Returns (N,) noise floor per CAF.
    """
    rows = np.abs(tau) >= min_abs_tau
    if not rows.any():
        raise ValueError("noise_floor: no code offsets with |tau| >= %.1f chips" % min_abs_tau)
    cells = caf[:, rows, :].reshape(len(caf), -1)
    return np.median(cells, axis=1)


def calibration_stats(ch, seconds=30.0, min_abs_tau=2.0):
    """Reference levels of a recording, measured over its first `seconds`
    (clean in all TEXBAT files: attacks start at about 100 s or later).

    Returns a dict with the medians over that period of
        peak        : CAF peak power
        noise       : noise floor
        snr_db      : peak / noise in dB
    and n_caf, the number of CAFs used.
    """
    sel = ch.file_time_s < ch.file_time_s[0] + seconds
    caf = ch.caf[sel]
    peak = CAFNormalizer.peaks(caf)
    noise = noise_floor(caf, ch.tau, min_abs_tau)
    return {
        "peak": float(np.median(peak)),
        "noise": float(np.median(noise)),
        "snr_db": float(np.median(10 * np.log10(peak / noise))),
        "n_caf": int(sel.sum()),
    }


# =============================================================================
# 6) PyTorch dataset
# =============================================================================
class CAFDataset(_TorchDataset):
    """(input, target) pairs for training / scoring the network.

    cafs    : NORMALISED CAFs of one channel, (N, nTau, nFreq) float32
    indices : CAF numbers used as targets (e.g. from time_block_split)
    window  : K, number of consecutive CAFs in the input (1 = only the target)
    step    : use every step-th index (neighbouring CAFs are almost identical,
              so step > 1 speeds up training with little loss of information)

    Input  = CAFs i-K+1 ... i, stacked as channels -> (K, nTau, nFreq)
    Target = CAF i (reconstruction: the target is the newest CAF in the input)
    """

    def __init__(self, cafs, indices, window=1, step=1):
        if torch is None:
            raise ImportError("CAFDataset needs PyTorch (pip install torch)")
        idx = np.asarray(indices)[::step]
        self.idx = idx[idx >= window - 1]          # need K CAFs before i
        self.cafs = cafs
        self.window = window

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = int(self.idx[k])
        x = np.ascontiguousarray(self.cafs[i - self.window + 1:i + 1])
        y = np.ascontiguousarray(self.cafs[i])
        return torch.from_numpy(x), torch.from_numpy(y)


# =============================================================================
# Command line: inspect / summary
# =============================================================================
def _inspect(path):
    """Print every object in the file with its shape and MATLAB class."""
    with h5py.File(path, "r") as f:
        def show(name, obj):
            if name.startswith("#refs#") or name.startswith("#subsystem#"):
                return
            cls = _matlab_class(obj)
            if isinstance(obj, h5py.Group):
                print(f"  {name}/   (group, MATLAB class: {cls})")
            else:
                print(f"  {name}   shape {obj.shape}, {obj.dtype}, MATLAB class: {cls}")
        print(f"{path}:")
        f.visititems(show)


def _summary(paths):
    """Load each file, print what is in it, check settings consistency and
    suggest the normalisation limit P from the peaks of all files."""
    all_settings, names, all_peaks, calib_rows = [], [], [], []
    for path in paths:
        channels, settings = load_caf_file(path)
        all_settings.append(settings)
        names.append(path)
        print(f"\n{path}")
        print(f"  sampling {settings.get('samplingFreq', 0) / 1e6:.1f} MHz,"
              f"  msToProcess {_get(settings, 'msToProcess')},"
              f"  skipNumberOfBytes {_get(settings, 'skipNumberOfBytes')}")
        print(f"  CAF: nonCohMs {_get(settings, 'CAF.nonCohMs')},"
              f"  decimation {_get(settings, 'CAF.decimation')},"
              f"  useSingle {_get(settings, 'CAF.useSingle')}")
        for ch in channels:
            pk = CAFNormalizer.peaks(ch.caf)
            all_peaks.append(pk)
            print(f"  PRN {ch.prn}: {len(ch)} CAFs of {ch.caf.shape[1]} x {ch.caf.shape[2]},"
                  f"  file time {ch.file_time_s[0]:.2f} s to {ch.file_time_s[-1]:.2f} s")
            print(f"    code axis {ch.tau[0]:+.1f} to {ch.tau[-1]:+.1f} chips,"
                  f"  Doppler axis {ch.freq[0]:+.0f} to {ch.freq[-1]:+.0f} Hz")
            print(f"    peak power: min {pk.min():.3e}, median {np.median(pk):.3e},"
                  f" max {pk.max():.3e}")
            cal = calibration_stats(ch)
            calib_rows.append((path, ch.prn, cal))
            print(f"    calibration (first 30 s, {cal['n_caf']} CAFs, clean):")
            print(f"      noise floor (median) : {cal['noise']:.3e}")
            print(f"      peak (median)        : {cal['peak']:.3e}")
            print(f"      peak / noise         : {cal['snr_db']:.1f} dB")
        del channels                       # free memory before the next file

    if len(paths) > 1:
        try:
            check_consistent(all_settings, names)
            print("\nSettings check: all files use the same CAF settings.")
        except ValueError as err:
            print(f"\nSettings check FAILED:\n{err}")
    # Side-by-side comparison of the clean reference levels. Levels are in dB
    # relative to the first file's values, so a gain difference between
    # recordings shows up as the same offset in 'peak' and 'noise', while
    # 'peak/noise' should stay about equal if the recording kept the SNR.
    if calib_rows:
        ref = calib_rows[0][2]
        print("\nCalibration comparison (first 30 s of each file, clean):")
        print(f"  {'file':<40} {'PRN':>4} {'peak/noise':>11} {'peak':>10} {'noise':>10}")
        print(f"  {'':<40} {'':>4} {'[dB]':>11} {'[dB rel.]':>10} {'[dB rel.]':>10}")
        for path, prn, cal in calib_rows:
            name = str(path).replace('\\', '/').split('/')[-1]
            d_peak = 10 * np.log10(cal['peak'] / ref['peak'])
            d_noise = 10 * np.log10(cal['noise'] / ref['noise'])
            print(f"  {name:<40} {prn:>4} {cal['snr_db']:>11.1f} {d_peak:>10.1f} {d_noise:>10.1f}")
        print(f"  (dB rel. = relative to {str(calib_rows[0][0]).replace(chr(92), '/').split('/')[-1]})")

    print("\nTo fit the normalisation limit P on the clean training files, use:"
          "\n  python caf_data.py fitnorm --train <clean files> --test <other files>")


def _fitnorm(train_paths, test_paths, margin_db, out_path):
    """Fit the CAFNormalizer on the clean training files, save it, and show
    how the normalised peaks look in every file. After calibration, the
    clean start of every file (training AND test) should give similar
    normalised peaks; only the attacks should push peaks to 1."""
    norm = CAFNormalizer(margin_db=margin_db)

    train_channels = []
    for path in train_paths:
        channels, _ = load_caf_file(path)
        train_channels += channels
    norm.fit(train_channels)
    norm.save(out_path)
    print(f"Fitted on {len(train_paths)} training file(s): "
          f"P = {norm.P:.1f} x noise floor ({10 * np.log10(norm.P):.1f} dB), "
          f"{norm.percentile}th percentile + {norm.margin_db} dB margin")
    print(f"Saved to {out_path}")

    print(f"\n  {'file':<40} {'PRN':>4} {'noise_ref':>10} {'peak, first 30 s':>17}"
          f" {'peak, whole file':>17} {'CAFs >= P':>10}")
    print(f"  {'':<40} {'':>4} {'':>10} {'(median, norm.)':>17} {'(median, norm.)':>17} {'[%]':>10}")

    def report(path, channels):
        name = str(path).replace(chr(92), '/').split('/')[-1]
        for ch in channels:
            noise_ref = norm.calibrate(ch)
            cal_peaks = norm.peaks(ch.caf) / noise_ref
            norm_peaks = np.minimum(cal_peaks / norm.P, 1.0)    # eq. 4 peak value
            first = ch.file_time_s < ch.file_time_s[0] + norm.calib_seconds
            print(f"  {name:<40} {ch.prn:>4} {noise_ref:>10.3e} "
                  f"{np.median(norm_peaks[first]):>17.3f} {np.median(norm_peaks):>17.3f} "
                  f"{100 * np.mean(cal_peaks >= norm.P):>10.1f}")

    for path in train_paths:
        report(path, [c for c in train_channels if c.source == str(path)])
    del train_channels
    for path in test_paths:
        channels, _ = load_caf_file(path)
        report(path, channels)
        del channels


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect / summarise CAF .mat files")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ins = sub.add_parser("inspect", help="show the internal layout of one file")
    p_ins.add_argument("file")
    p_sum = sub.add_parser("summary", help="load files and print a summary")
    p_sum.add_argument("files", nargs="+")
    p_fit = sub.add_parser("fitnorm", help="fit the normaliser on clean files and check it")
    p_fit.add_argument("--train", nargs="+", required=True, help="clean training files")
    p_fit.add_argument("--test", nargs="*", default=[], help="other files to check")
    p_fit.add_argument("--margin-db", type=float, default=0.0,
                       help="extra margin added to P in dB (e.g. 2)")
    p_fit.add_argument("--out", default="normalizer.json", help="where to save P")
    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        _inspect(args.file)
    elif args.cmd == "summary":
        _summary(args.files)
    else:
        _fitnorm(args.train, args.test, args.margin_db, args.out)


if __name__ == "__main__":
    sys.exit(main())
