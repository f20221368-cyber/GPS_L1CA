"""
pdm_features.py - Wang et al.'s 27 detection features (Table IV) for every CAF
epoch of one satellite: the detection vector vd that the PDM (Probability
Density Map) is built from (pdm_vbgmm.py, next step).

Inputs (both written by the MATLAB receiver in the same run):
  detResults_*.mat   include/saveDetectionData.m  (tracking + navigation)
  cafResults_*.mat   postProcessing.m              (CAFs)

One vector is computed per CAF (every settings.CAF.nonCohMs = 10 ms), so vd[n]
belongs to the same moment as the CAF used by the CAF branch. Navigation
features only change at each position fix (settings.navSolPeriod); between
fixes the value of the LAST fix is used (no look-ahead, so it also works
on-line).

The 27 features. Wang gives only their names; the formulas are OUR choices
(Wang's refs [7], [35] and standard SQM / RAIM practice) and are written next
to each one in FEATURE_INFO below. W = moving window (--window-ms).

 Signal domain, discriminator output (tracking loop, per 1 ms, mean over the CAF epoch)
  v1  carrier phase difference      PLL discriminator [cycles]
  v2  code phase difference         DLL discriminator [chips]
 Signal domain, TCAF SQM (tracking correlators E/P/L = TCAF at -d, 0, +d chips)
  v3  Ratio moving average          Ratio = (I_E + I_L) / (2 I_P)   (I_P sign-aligned)
  v4  Ratio moving variance
  v5  Delta moving average          Delta = (I_E - I_L) / I_P
  v6  Delta moving variance
  v7  ELP moving average            ELP = phase(L) - phase(E) [rad]
  v8  ELP moving variance
 Signal domain, TCAF characteristics (CAF zero-Doppler column, power vs code)
  v9  maximum of TCAF               peak power / noise floor of this file [-]
  v10 average power deviation       mean(TCAF) relative to its moving average over W
  v11 code phase distance           |power-weighted centroid of TCAF| [chips]
 Signal domain, FCAF SQM (CAF zero-code row, amplitude at -df, 0, +df)
  v12 Ratio moving average          Ratio = (A(-df) + A(+df)) / (2 A(0))
  v13 Ratio moving variance
  v14 Delta moving average          Delta = (A(-df) - A(+df)) / A(0)
  v15 Delta moving variance
 Signal domain, FCAF characteristics
  v16 average power deviation       as v10, on FCAF
  v17 Doppler distance              |power-weighted centroid of FCAF| [Hz]
 Signal domain, C/N0
  v18 C/N0                          VSM value of the receiver [dB-Hz]
 Observation domain (this satellite, between consecutive fixes, dt = fix step)
  v19 pseudo-range / carrier consistency (code-minus-carrier, CMC):
                                    change of (P - L) between fixes [m],
                                    L = carrier range = -lambda * carrier cycles
  v20 pseudo-range / carrier rate consistency:
                                    dP/dt - (-lambda * mean Doppler)  [m/s]
  v21 carrier / Doppler rate consistency:
                                    carrier-phase rate (NCO phase + PLL error)
                                    - (-lambda * Doppler at the fix)   [m/s]
  v22 pseudo-range deviation        second difference of P   [m]
  v23 pseudo-range rate deviation   change of -lambda*Doppler [m/s]
  v24 carrier phase deviation       second difference of L   [m]
 Position domain (least-squares residuals of all satellites with a fix)
  v25 pseudo-range residual         from MATLAB (prResidual)  [m]
  v26 pseudo-range rate residual    Doppler velocity LS (vx vy vz, clock drift) [m/s]
  v27 carrier phase residual        time-differenced carrier LS (dx dy dz, dclk) [m]

Usage (in the python folder):
  python pdm_features.py summary --det ../detResults_test.mat --caf ../cafResults_test.mat --prn 23
  python pdm_features.py build   --det ../detResults_test.mat --caf ../cafResults_test.mat --prn 23 \
                                 --out runs/vd_test_PRN23.npz [--plot]

The .npz file holds:
  vd        (N, 27) float32   detection vectors (NaN where not available yet)
  names     (27,)             feature names
  caf_index (N,)              tracking ms at the end of each CAF (same as the CAF file)
  file_time_s (N,)            time in the recording [s]
  valid     (N,) bool         True where all 27 features are finite
"""

import argparse
import sys

import numpy as np
import h5py

C = 299792458.0
F_L1 = 1575.42e6
LAMBDA = C / F_L1

FEATURE_INFO = [
    ("v1",  "carrier phase difference (PLL discr.)",          "cycles"),
    ("v2",  "code phase difference (DLL discr.)",              "chips"),
    ("v3",  "TCAF Ratio moving average",                       "-"),
    ("v4",  "TCAF Ratio moving variance",                      "-"),
    ("v5",  "TCAF Delta moving average",                       "-"),
    ("v6",  "TCAF Delta moving variance",                      "-"),
    ("v7",  "TCAF ELP moving average",                         "rad"),
    ("v8",  "TCAF ELP moving variance",                        "rad^2"),
    ("v9",  "maximum of TCAF",                                 "x floor"),
    ("v10", "TCAF average power deviation",                    "-"),
    ("v11", "code phase distance",                             "chips"),
    ("v12", "FCAF Ratio moving average",                       "-"),
    ("v13", "FCAF Ratio moving variance",                      "-"),
    ("v14", "FCAF Delta moving average",                       "-"),
    ("v15", "FCAF Delta moving variance",                      "-"),
    ("v16", "FCAF average power deviation",                    "-"),
    ("v17", "Doppler distance",                                "Hz"),
    ("v18", "C/N0",                                            "dB-Hz"),
    ("v19", "pseudo-range / carrier consistency (dCMC)",       "m"),
    ("v20", "pseudo-range / carrier rate consistency",         "m/s"),
    ("v21", "carrier / Doppler rate consistency",              "m/s"),
    ("v22", "pseudo-range deviation",                          "m"),
    ("v23", "pseudo-range rate deviation",                     "m/s"),
    ("v24", "carrier phase deviation",                         "m"),
    ("v25", "pseudo-range residual",                           "m"),
    ("v26", "pseudo-range rate residual",                      "m/s"),
    ("v27", "carrier phase residual",                          "m"),
]
NAMES = [f"{s} {n}" for s, n, _ in FEATURE_INFO]


# =============================================================================
# 1) Reading detResults_*.mat
# =============================================================================
def load_det_file(path):
    """Read the 'det' struct of saveDetectionData.m into a dict of numpy
    arrays in MATLAB orientation (HDF5 stores dimensions reversed, so every
    array is transposed back here)."""
    out = {}
    with h5py.File(path, "r") as f:
        if "det" not in f:
            raise ValueError(f"{path}: no variable 'det' (found {list(f.keys())})")
        d = f["det"]
        for k in d:
            a = np.array(d[k])
            out[k] = a.T if a.ndim <= 2 else np.transpose(a, tuple(range(a.ndim))[::-1])
        out["PRN"] = out["PRN"].ravel().astype(int)
        out["hasNav"] = bool(np.ravel(out["hasNav"])[0])
        for k in ("measSample", "rxClk"):
            if k in out:
                out[k] = out[k].ravel()
        out["IF"] = 0.0
        if "settings" in f and "IF" in f["settings"]:
            out["IF"] = float(np.ravel(f["settings"]["IF"])[0])
    return out


# =============================================================================
# 2) Small helpers
# =============================================================================
def moving_stats(x, w):
    """Trailing moving average and variance over w samples (NaN-free input).
    The first w-1 values use the samples available so far."""
    x = np.asarray(x, np.float64)
    c1 = np.cumsum(np.r_[0.0, x])
    c2 = np.cumsum(np.r_[0.0, x * x])
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - w, 0)
    n = idx - lo
    mean = (c1[idx] - c1[lo]) / n
    var = np.maximum((c2[idx] - c2[lo]) / n - mean ** 2, 0.0)
    return mean, var


def epoch_mean(x_ms, caf_index, n_ms):
    """Mean of a per-ms signal over the n_ms loops that make each CAF
    (caf_index = 1-based loop number at the END of the CAF)."""
    c = np.cumsum(np.r_[0.0, np.asarray(x_ms, np.float64)])
    end = caf_index
    start = np.maximum(caf_index - n_ms, 0)
    return (c[end] - c[start]) / (end - start)


def hold_last(fix_sample, fix_values, query_sample):
    """Value of the LAST fix at or before each query sample (NaN before the
    first fix)."""
    k = np.searchsorted(fix_sample, query_sample, side="right") - 1
    out = np.full(len(query_sample), np.nan)
    ok = k >= 0
    out[ok] = fix_values[k[ok]]
    return out


def centroid(profile, axis_vals, floor):
    """Power-weighted centroid of the part of a profile above 2 x floor."""
    w = np.clip(profile - 2.0 * floor, 0.0, None)
    s = w.sum(axis=1)
    s[s == 0] = np.nan
    return (w * axis_vals[None, :]).sum(axis=1) / s


# =============================================================================
# 3) Signal domain
# =============================================================================
def signal_features(det, ch, caf_index, n_ms, window_ms):
    """v1-v8 and v18 from the tracking data of channel row ch."""
    I_E, I_P, I_L = (det[k][ch].astype(np.float64) for k in ("I_E", "I_P", "I_L"))
    Q_E, Q_L = det["Q_E"][ch].astype(np.float64), det["Q_L"][ch].astype(np.float64)

    # Align the sign of E and L with the prompt (removes the data bit)
    sgn = np.sign(I_P)
    sgn[sgn == 0] = 1.0
    iP = np.abs(I_P)
    iP[iP == 0] = np.nan
    ratio = (sgn * I_E + sgn * I_L) / (2.0 * iP)
    delta = (sgn * I_E - sgn * I_L) / iP
    elp = np.angle(np.exp(1j * (np.arctan2(sgn * Q_L, sgn * I_L)
                                - np.arctan2(sgn * Q_E, sgn * I_E))))
    for a in (ratio, delta):
        a[~np.isfinite(a)] = 0.0

    w = max(1, int(round(window_ms)))
    feats = {}
    feats["v1"] = epoch_mean(det["pllDiscr"][ch], caf_index, n_ms)
    feats["v2"] = epoch_mean(det["dllDiscr"][ch], caf_index, n_ms)
    for (ma, mv), x in ((("v3", "v4"), ratio), (("v5", "v6"), delta), (("v7", "v8"), elp)):
        m, v = moving_stats(x, w)
        feats[ma] = m[caf_index - 1]
        feats[mv] = v[caf_index - 1]

    # C/N0: last VSM value at or before the end of each CAF
    cno_idx = det["CNoIndex"][ch]
    good = cno_idx > 0
    feats["v18"] = hold_last(cno_idx[good], det["CNo"][ch][good], caf_index)
    return feats


def caf_features(caf, tau, freq, window_epochs, sqm_df_hz=500.0, floor=None):
    """v9-v17 from the CAFs (N, nTau, nFreq) of one channel."""
    caf = caf.astype(np.float64)
    i0 = int(np.argmin(np.abs(tau)))
    k0 = int(np.argmin(np.abs(freq)))
    tcaf = caf[:, :, k0]                           # power vs code (zero Doppler)
    fcaf = caf[:, i0, :]                           # power vs Doppler (zero code)
    if floor is None:                              # noise floor: |tau| >= 2 chips
        far = np.abs(tau) >= 2.0
        floor = float(np.median(caf[:, far, :])) if far.any() else float(np.median(caf))

    feats = {}
    feats["v9"] = tcaf.max(axis=1) / floor

    w = max(1, int(window_epochs))
    for name, prof in (("v10", tcaf), ("v16", fcaf)):
        p = prof.mean(axis=1)
        ma, _ = moving_stats(p, w)
        feats[name] = (p - ma) / ma

    feats["v11"] = np.abs(centroid(tcaf, tau, floor))
    feats["v17"] = np.abs(centroid(fcaf, freq, floor))

    kp = int(np.argmin(np.abs(freq - sqm_df_hz)))
    km = int(np.argmin(np.abs(freq + sqm_df_hz)))
    amp = np.sqrt(np.clip(fcaf, 0.0, None))
    a0 = amp[:, k0]
    a0[a0 == 0] = np.nan
    f_ratio = (amp[:, km] + amp[:, kp]) / (2.0 * a0)
    f_delta = (amp[:, km] - amp[:, kp]) / a0
    for (ma, mv), x in ((("v12", "v13"), f_ratio), (("v14", "v15"), f_delta)):
        x = np.nan_to_num(x)
        m, v = moving_stats(x, w)
        feats[ma], feats[mv] = m, v
    return feats, floor


# =============================================================================
# 4) Observation + position domain (at the position fixes)
# =============================================================================
def carrier_cycles(det):
    """Accumulated carrier phase [cycles] of every channel at the START of
    each 1-ms loop: integral of the NCO Doppler (carrFreq - IF)."""
    dop = det["carrFreq"] - det["IF"]
    cyc = np.zeros_like(dop)
    cyc[:, 1:] = np.cumsum(dop[:, :-1] * 1e-3, axis=1)
    return cyc


def nav_features(det):
    """v19-v27 for EVERY channel at every fix: dict name -> (nCh, nFix)."""
    nCh = len(det["PRN"])
    ms = det["measSample"]
    nFix = len(ms)
    asamp = det["absoluteSample"]
    cyc = carrier_cycles(det)
    dop = det["carrFreq"] - det["IF"]
    pll = det["pllDiscr"].astype(np.float64)

    # Interpolate tracking quantities to the fix sample of each channel
    doppler = np.full((nCh, nFix), np.nan)
    phase = np.full((nCh, nFix), np.nan)       # NCO phase + PLL error [cycles]
    ok_ms = np.isfinite(ms)
    for c in range(nCh):
        doppler[c, ok_ms] = np.interp(ms[ok_ms], asamp[c], dop[c])
        phase[c, ok_ms] = (np.interp(ms[ok_ms], asamp[c], cyc[c])
                           + np.interp(ms[ok_ms], asamp[c], pll[c]))
    P = det["rawP"].astype(np.float64).copy()
    P[P == 0] = np.nan
    # postNavigation.m computes the FIRST fix before it knows the receiver
    # clock (dt(1) = 0, local time not yet corrected), so every pseudo-range
    # of that fix is off by the whole clock bias (~6e5 m). Drop that fix for
    # all pseudo-range based features (v19, v20, v22, v25).
    first_fix_no_clock = np.r_[True, np.zeros(nFix - 1, bool)] & (det["rxClk"] == 0)
    P[:, first_fix_no_clock] = np.nan
    L = -LAMBDA * phase                         # carrier range (+ unknown constant)
    prr = -LAMBDA * doppler                     # pseudo-range rate from Doppler
    dt = np.r_[np.nan, np.diff(ms)] / det["fs"]  # [s] between fixes

    f = {}
    dP = np.diff(P, axis=1, prepend=np.nan)
    dL = np.diff(L, axis=1, prepend=np.nan)
    prr_mean = 0.5 * (prr + np.roll(prr, 1, axis=1))
    prr_mean[:, 0] = np.nan
    f["v19"] = dP - dL
    f["v20"] = dP / dt - prr_mean
    f["v21"] = dL / dt - prr_mean
    f["v22"] = np.diff(P, n=2, axis=1, prepend=[[np.nan, np.nan]] * nCh)
    f["v23"] = np.diff(prr, axis=1, prepend=np.nan)
    f["v24"] = np.diff(L, n=2, axis=1, prepend=[[np.nan, np.nan]] * nCh)

    # ---- position domain -----------------------------------------------------
    res = det["prResidual"].astype(np.float64).copy()
    res[:, first_fix_no_clock] = np.nan         # same first-fix problem
    f["v25"] = res

    satPos, satVel, rx = det["satPos"], det["satVel"], det["rxPos"]
    drift = det["satClkDrift"]
    v26 = np.full((nCh, nFix), np.nan)
    v27 = np.full((nCh, nFix), np.nan)
    for n in range(nFix):
        if not np.all(np.isfinite(rx[:, n])):
            continue
        los = satPos[:, :, n] - rx[:, n]
        rng = np.linalg.norm(los, axis=1)
        e = los / rng[:, None]
        # Doppler velocity LS: prr + c*satDrift - e.v_sat = -e.v_rx + clockDrift
        y = prr[:, n] + C * drift[:, n] - np.sum(e * satVel[:, :, n], axis=1)
        v26[:, n] = _ls_residual(e, y)
        # Time-differenced carrier LS: dL - d(range) = -e.d(rx) + d(clock)
        if n > 0 and np.all(np.isfinite(rx[:, n - 1])):
            rng_prev = np.linalg.norm(satPos[:, :, n - 1] - rx[:, n - 1], axis=1)
            # geometric range change with the receiver held at the old position
            rng_n_oldrx = np.linalg.norm(satPos[:, :, n] - rx[:, n - 1], axis=1)
            y = dL[:, n] - (rng_n_oldrx - rng_prev)
            v27[:, n] = _ls_residual(e, y)
    f["v26"] = v26
    f["v27"] = v27
    return f


def _ls_residual(e, y):
    """Residuals of y = [-e, 1] x (least squares) over the satellites where
    everything is finite; NaN for the others or if fewer than 5 satellites
    (with 4 the residuals are always 0)."""
    out = np.full(len(y), np.nan)
    ok = np.isfinite(y) & np.all(np.isfinite(e), axis=1)
    if ok.sum() < 5:
        return out
    A = np.c_[-e[ok], np.ones(ok.sum())]
    x, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    out[ok] = y[ok] - A @ x
    return out


# =============================================================================
# 5) Everything together
# =============================================================================
def build_vd(det, caf_ch, n_ms=None, window_ms=200.0, sqm_df_hz=500.0):
    """Detection vectors vd (N, 27) for the CAFs of one channel.

    det       : dict from load_det_file()
    caf_ch    : caf_data.ChannelCAF of the same run and satellite
    n_ms      : ms per CAF (settings.CAF.nonCohMs); guessed from CAFIndex if None
    window_ms : moving window W for the SQM moving averages/variances
    """
    prn = caf_ch.prn
    rows = np.flatnonzero(det["PRN"] == prn)
    if len(rows) == 0:
        raise ValueError(f"PRN {prn} is not in the detection file (PRNs {det['PRN']})")
    ch = int(rows[0])
    caf_index = caf_ch.caf_index.astype(np.int64)
    if n_ms is None:
        n_ms = int(np.median(np.diff(caf_index))) if len(caf_index) > 1 else 10

    feats = signal_features(det, ch, caf_index, n_ms, window_ms)
    cf, floor = caf_features(caf_ch.caf, caf_ch.tau, caf_ch.freq,
                             window_epochs=max(1, round(window_ms / n_ms)),
                             sqm_df_hz=sqm_df_hz)
    feats.update(cf)

    if det["hasNav"]:
        nav = nav_features(det)
        # sample where each CAF ends (start of its last loop + 1 ms)
        q = det["absoluteSample"][ch][caf_index - 1] + det["fs"] * 1e-3
        ms = det["measSample"]
        ok = np.isfinite(ms)
        for k, v in nav.items():
            feats[k] = hold_last(ms[ok], v[ch][ok], q)
    else:
        for s, _, _ in FEATURE_INFO[18:]:
            feats[s] = np.full(len(caf_index), np.nan)

    vd = np.stack([feats[s] for s, _, _ in FEATURE_INFO], axis=1).astype(np.float32)
    return vd, floor


def _load_inputs(args):
    sys.path.insert(0, ".")
    from caf_data import load_caf_file
    det = load_det_file(args.det)
    channels, settings = load_caf_file(args.caf)
    det["fs"] = float(settings["samplingFreq"])
    if det["IF"] == 0.0 and "IF" in settings:
        det["IF"] = float(np.ravel(settings["IF"])[0])
    sel = [c for c in channels if c.prn == args.prn]
    if not sel:
        raise SystemExit(f"PRN {args.prn} has no CAFs in {args.caf} "
                         f"(PRNs: {[c.prn for c in channels]})")
    return det, sel[0], settings


def _summary(vd, file_time_s):
    print(f"\n{len(vd)} CAF epochs, {file_time_s[0]:.2f} s to {file_time_s[-1]:.2f} s")
    print(f"{'feature':48s} {'unit':>8s} {'NaN %':>6s} {'p1':>11s} {'median':>11s} {'p99':>11s}")
    for j, (s, name, unit) in enumerate(FEATURE_INFO):
        x = vd[:, j]
        fin = np.isfinite(x)
        if fin.any():
            p1, med, p99 = np.percentile(x[fin], [1, 50, 99])
        else:
            p1 = med = p99 = np.nan
        print(f"{s + ' ' + name:48s} {unit:>8s} {100 * (1 - fin.mean()):6.1f} "
              f"{p1:11.4g} {med:11.4g} {p99:11.4g}")
    valid = np.all(np.isfinite(vd), axis=1)
    print(f"\nall 27 finite: {valid.sum()} of {len(vd)} epochs "
          f"(first at {file_time_s[valid][0]:.2f} s)" if valid.any()
          else "\nno epoch has all 27 features")


def _plot(vd, t, title):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(9, 3, figsize=(15, 18), sharex=True)
    for j, ax in enumerate(axs.T.ravel()):
        ax.plot(t, vd[:, j], lw=0.6)
        s, name, unit = FEATURE_INFO[j]
        ax.set_title(f"{s} {name} [{unit}]", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axs[-1]:
        ax.set_xlabel("time in file [s]")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["summary", "build"])
    ap.add_argument("--det", required=True, help="detResults_*.mat")
    ap.add_argument("--caf", required=True, help="cafResults_*.mat of the same run")
    ap.add_argument("--prn", type=int, required=True)
    ap.add_argument("--window-ms", type=float, default=200.0,
                    help="moving window for the SQM averages/variances [ms] (default 200)")
    ap.add_argument("--sqm-df", type=float, default=500.0,
                    help="Doppler offset of the FCAF Ratio/Delta [Hz] (default 500)")
    ap.add_argument("--out", help="output .npz (build)")
    ap.add_argument("--plot", action="store_true", help="plot all 27 features")
    args = ap.parse_args()

    det, ch, settings = _load_inputs(args)
    print(f"PRN {ch.prn}: {len(ch)} CAFs; detection file has PRNs {det['PRN'].tolist()}, "
          f"navigation {'yes' if det['hasNav'] else 'NO'}"
          + (f" ({len(det['measSample'])} fixes)" if det["hasNav"] else ""))
    vd, floor = build_vd(det, ch, window_ms=args.window_ms, sqm_df_hz=args.sqm_df)
    _summary(vd, ch.file_time_s)

    if args.cmd == "build":
        if not args.out:
            raise SystemExit("build needs --out")
        np.savez_compressed(args.out, vd=vd, names=np.array(NAMES),
                            caf_index=ch.caf_index, file_time_s=ch.file_time_s,
                            valid=np.all(np.isfinite(vd), axis=1), prn=ch.prn,
                            caf_floor=floor, window_ms=args.window_ms,
                            sqm_df=args.sqm_df, source_det=str(args.det),
                            source_caf=str(args.caf))
        print(f"saved {args.out}")
    if args.plot:
        _plot(vd, ch.file_time_s, f"PRN {ch.prn}: {args.det}")


if __name__ == "__main__":
    main()
