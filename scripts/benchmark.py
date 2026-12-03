"""Wall-clock benchmark for the loss-distribution inversions (tables 5 and 6).

Usage
-----
    python3 scripts/benchmark.py [--n 10000,1000000] [--quick] [--out DIR]

Writes ``bench.txt`` with the time, in seconds to three decimals, of one
density inversion for each ``m`` and each portfolio size.  Sizes are listed
comma separated; the cost is linear in ``n`` and in ``m``, so the table for
``n = 10^7`` of the paper is obtained with ``--n 10000000`` (slow by design).

The benchmark uses a heterogeneous portfolio (spread ``p_j`` and spread Gamma
parameters), because that is the regime in which one characteristic function
call costs ``O(n)``; with a homogeneous portfolio the sum over names collapses
and the timing measures only the cosine transform.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import credit_model as cm  # noqa: E402

H = 1025
N_SD = 10.0
MS = (8, 16, 32, 64, 128, 256, 512, 1024)


def time_one(port, ms, h=H):
    """(cos_times, fft_times) for the given list of ``m``."""
    b = cm.truncation(port, n_sd=N_SD)
    cos_t, fft_t = [], []
    for m in ms:
        t0 = time.perf_counter()
        cm.cos_invert(port, b, m, h)
        t1 = time.perf_counter()
        cm.fft_invert(port, b, m)
        t2 = time.perf_counter()
        cos_t.append(t1 - t0)
        fft_t.append(t2 - t1)
    return cos_t, fft_t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="10000,1000000")
    ap.add_argument("--ms", default=",".join(str(m) for m in MS))
    ap.add_argument("--quick", action="store_true", help="only m = 8, 32, 128")
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)

    ns = [int(x) for x in a.n.split(",")]
    ms = tuple(int(x) for x in a.ms.split(","))
    if a.quick:
        ms = (8, 32, 128)

    lines = [
        "benchmark: COS and FFT inversion, one core",
        f"machine  : {platform.platform()}",
        f"python   : {platform.python_version()}  numpy {cm.np.__version__}",
        f"truncation: E[X] + {N_SD:g} sqrt(V[X]);  h = {H} nodes",
        "",
    ]
    for n in ns:
        port = cm.Portfolio(n=n, p=0.03, sigma=1.0, z0=1.0, heterogeneous=True)
        cos_t, fft_t = time_one(port, ms)
        lines.append(f"n = {n}")
        lines.append("  m     " + " ".join(f"{m:9d}" for m in ms))
        lines.append("  COS   " + " ".join(f"{t:9.3f}" for t in cos_t))
        lines.append("  FFT   " + " ".join(f"{t:9.3f}" for t in fft_t))
        lines.append("")
    text = "\n".join(lines)
    print(text)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "bench.txt"), "w") as fh:
        fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
