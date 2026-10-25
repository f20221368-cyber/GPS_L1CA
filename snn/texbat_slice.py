"""Download a time slice of a TEXBAT recording (HTTP range request) and
optionally decimate it to a lower sample rate for the MATLAB receiver.

TEXBAT files: 25 Msps complex, 16-bit I and Q, interleaved (I0 Q0 I1 Q1 ...),
i.e. 4 bytes per complex sample = 100 MB per second of recording.
(Source: TEXBAT paper, Humphreys et al. 2012 - re-check against your file.)

Step 1 - check the server supports ranges, without downloading anything:
    python texbat_slice.py check URL

Step 2 - download seconds [start, start+dur) into a raw file:
    python texbat_slice.py fetch URL slice.bin --start-s 20 --dur-s 5

Step 3 - low-pass + decimate 25 Msps -> 5 Msps (factor 5), int16 I/Q out:
    python texbat_slice.py decimate slice.bin slice_5M.bin --factor 5

Then in initSettings.m: samplingFreq = 25e6/factor, dataType 'int16',
fileType 2, skipNumberOfBytes 0. The IF must match the recording's centre
(check the TEXBAT paper / XML file); this script does not shift frequency.

A 5 s slice is 500 MB raw and ~100 MB after decimation by 5. Downloads can
be resumed: rerun the same fetch command.
"""
import argparse
import os
import sys
import urllib.request

import numpy as np

FS = 25e6
BYTES_PER_SAMPLE = 4  # int16 I + int16 Q


def _head(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.headers


def check(url):
    h = _head(url)
    size = int(h.get("Content-Length", -1))
    ranges = h.get("Accept-Ranges", "none")
    print(f"size: {size} bytes ({size / 1e9:.2f} GB) ~ {size / BYTES_PER_SAMPLE / FS:.0f} s")
    print(f"Accept-Ranges: {ranges}")
    if ranges.lower() != "bytes":
        print("Server did NOT advertise range support: a slice may not be possible.")
        return False
    # Confirm with a real 8-byte range request
    req = urllib.request.Request(url, headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(req, timeout=60) as r:
        ok = r.status == 206 and len(r.read()) == 8
    print("Range request test:", "OK (206 Partial Content)" if ok else "FAILED")
    return ok


def fetch(url, out, start_s, dur_s, chunk=8 << 20):
    first = int(start_s * FS) * BYTES_PER_SAMPLE          # aligned to a sample
    last = first + int(dur_s * FS) * BYTES_PER_SAMPLE - 1
    have = os.path.getsize(out) if os.path.exists(out) else 0
    have -= have % BYTES_PER_SAMPLE
    pos = first + have
    if have:
        print(f"resuming at {have / 1e6:.0f} MB")
    mode = "r+b" if have else "wb"
    with open(out, mode) as f:
        f.seek(have)
        f.truncate()
        while pos <= last:
            end = min(pos + chunk - 1, last)
            req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    sys.exit("Server ignored the Range header (status %d); "
                             "refusing to download the whole file." % r.status)
                data = r.read()
            f.write(data)
            pos += len(data)
            print(f"\r{(pos - first) / 1e6:.0f} / {(last + 1 - first) / 1e6:.0f} MB",
                  end="", flush=True)
    print("\ndone ->", out)


def decimate(src, dst, factor, taps=129, chunk_samples=5_000_000):
    """Low-pass (FIR, cutoff 0.45 of the output Nyquist) then keep every
    `factor`-th complex sample. Filter state is carried across chunks."""
    from scipy.signal import firwin, lfilter

    h = firwin(taps, 0.9 / factor)  # cutoff = 0.9 * (new Nyquist) in old-Nyquist units
    zi = np.zeros(taps - 1, dtype=complex)
    phase = 0  # position within the decimation cycle, continues across chunks
    n_out = 0
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while True:
            raw = np.fromfile(fi, dtype=np.int16, count=2 * chunk_samples)
            if raw.size < 2:
                break
            raw = raw[: raw.size - (raw.size % 2)]
            x = raw[0::2].astype(np.float64) + 1j * raw[1::2].astype(np.float64)
            y, zi = lfilter(h, 1.0, x, zi=zi)
            y = y[phase::factor]
            phase = (phase - len(x)) % factor
            out = np.empty(2 * y.size, dtype=np.int16)
            out[0::2] = np.clip(np.round(y.real), -32768, 32767)
            out[1::2] = np.clip(np.round(y.imag), -32768, 32767)
            out.tofile(fo)
            n_out += y.size
    print(f"wrote {n_out} complex samples at {FS / factor / 1e6:.3f} Msps -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("url")
    f = sub.add_parser("fetch"); f.add_argument("url"); f.add_argument("out")
    f.add_argument("--start-s", type=float, required=True)
    f.add_argument("--dur-s", type=float, required=True)
    d = sub.add_parser("decimate"); d.add_argument("src"); d.add_argument("dst")
    d.add_argument("--factor", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check(a.url) else 1)
    elif a.cmd == "fetch":
        fetch(a.url, a.out, a.start_s, a.dur_s)
    else:
        decimate(a.src, a.dst, a.factor)
