"""Extract spoofing-detection features from the receiver's tracking output.

Input : trkResults.mat written by postProcessing.m (settings.saveTracking = 1)
Output: features.npz with, for every tracked channel and every window:
        X (n_windows, n_features), channel, prn, start_ms, label (optional)

Features are computed per window of `win_ms` milliseconds, hopping by
`hop_ms`. All are scale-free (ratios, dB-Hz, Hz) so they do not depend on
the absolute ADC level of a particular recording.

Usage:
    python extract_features.py trkResults.mat features.npz --onset-s 100
        --onset-s : second (in the processed segment, i.e. after any skipped
                    samples) at which spoofing starts. Windows starting at or
                    after it are labelled 1 (spoofed), earlier ones 0.
                    Omit for unlabelled data.
"""
import argparse

import numpy as np
from scipy.io import loadmat

FEATURE_NAMES = [
    "cn0_dbhz",        # C/N0 from variance summing method (as in CNoVSM.m)
    "e_over_p",        # mean |E|/|P|  (early side of the correlation peak)
    "l_over_p",        # mean |L|/|P|  (late side of the correlation peak)
    "dll_mean",        # mean (|E|-|L|)/(|E|+|L|)  (peak asymmetry)
    "p_cv",            # std(|P|)/mean(|P|)  (power fluctuation / beating)
    "q_over_p",        # mean |Q_P|/|P|  (residual carrier phase error)
    "dopp_slope_hz",   # change of carrier freq over the window [Hz]
    "code_carr_div_hz",  # (codeFreq-basis) - (carrFreq-IF)/1540  [Hz]
]
L1_OVER_CODE = 1540.0  # f_L1 / f_code


def _vsm_cn0(ip, qp, t_int):
    """Variance summing C/N0 on one window (same maths as Common/CNoVSM.m)."""
    z = ip ** 2 + qp ** 2
    zm, zv = z.mean(), z.var(ddof=1) if z.size > 1 else 0.0
    pav = np.sqrt(max(zm ** 2 - zv, 0.0))
    nv = 0.5 * (zm - pav)
    if nv <= 0 or pav <= 0:
        return np.nan
    return 10.0 * np.log10(abs((1.0 / t_int) * pav / (2.0 * nv)))


def window_features(ch, s, e, code_basis, if_hz, t_int):
    """Feature vector for samples s:e of one channel's tracking results."""
    ip, qp = ch["I_P"][s:e], ch["Q_P"][s:e]
    ie, qe = ch["I_E"][s:e], ch["Q_E"][s:e]
    il, ql = ch["I_L"][s:e], ch["Q_L"][s:e]
    p = np.hypot(ip, qp)
    en = np.hypot(ie, qe)
    ln = np.hypot(il, ql)
    pm = p.mean()
    if pm <= 0:
        return None
    carr = ch["carrFreq"][s:e]
    code = ch["codeFreq"][s:e]
    div = (code - code_basis) - (carr - if_hz) / L1_OVER_CODE
    return np.array([
        _vsm_cn0(ip, qp, t_int),
        np.mean(en / np.maximum(p, 1e-12)),
        np.mean(ln / np.maximum(p, 1e-12)),
        np.mean((en - ln) / np.maximum(en + ln, 1e-12)),
        p.std() / pm,
        np.mean(np.abs(qp) / np.maximum(p, 1e-12)),
        carr[-1] - carr[0],
        div.mean(),
    ])


def load_tracking(path):
    m = loadmat(path, struct_as_record=False, squeeze_me=True)
    trk = np.atleast_1d(m["trkResults"])
    st = m["settings"]
    return trk, st


def extract(path, win_ms=20, hop_ms=10, onset_s=None):
    trk, st = load_tracking(path)
    code_basis = float(st.codeFreqBasis)
    if_hz = float(st.IF)
    t_int = float(st.CNo.accTime)

    X, chan, prn, start, label = [], [], [], [], []
    for ci, ch in enumerate(trk):
        status = str(getattr(ch, "status", "-"))
        if status == "-" or not hasattr(ch, "PRN"):
            continue  # channel never tracked a satellite
        d = {k: np.asarray(getattr(ch, k), dtype=float)
             for k in ("I_P", "Q_P", "I_E", "Q_E", "I_L", "Q_L",
                       "carrFreq", "codeFreq")}
        n = len(d["I_P"])
        # tracking stops early if the file ends: trailing zeros/inf are unused
        valid = np.isfinite(d["carrFreq"]) & np.isfinite(d["codeFreq"]) \
            & ((d["I_P"] != 0) | (d["Q_P"] != 0))
        n = int(np.max(np.nonzero(valid)[0])) + 1 if valid.any() else 0
        for s in range(0, n - win_ms + 1, hop_ms):
            f = window_features(d, s, s + win_ms, code_basis, if_hz, t_int)
            if f is None or not np.all(np.isfinite(f)):
                continue
            X.append(f)
            chan.append(ci)
            prn.append(int(ch.PRN))
            start.append(s)
            if onset_s is not None:
                label.append(int(s >= onset_s * 1000.0))
    out = dict(X=np.array(X), channel=np.array(chan), prn=np.array(prn),
               start_ms=np.array(start), win_ms=win_ms, hop_ms=hop_ms,
               feature_names=np.array(FEATURE_NAMES),
               n_channels=len(trk), n_ms=int(st.msToProcess))
    if onset_s is not None:
        out["label"] = np.array(label)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mat")
    ap.add_argument("out")
    ap.add_argument("--win-ms", type=int, default=20)
    ap.add_argument("--hop-ms", type=int, default=10)
    ap.add_argument("--onset-s", type=float, default=None)
    a = ap.parse_args()
    r = extract(a.mat, a.win_ms, a.hop_ms, a.onset_s)
    np.savez(a.out, **r)
    print(f"{len(r['X'])} windows, {len(set(r['channel'].tolist()))} channels -> {a.out}")
