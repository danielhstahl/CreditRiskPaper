"""Regenerate every numerical table of the paper (and the timing benchmark).

Usage
-----
    python3 scripts/gen_tables.py [--out DIR] [--quick]

Writes ``Table7.tex`` ... ``Table10.tex`` (the tables added by the revision), a
timing report ``bench.txt``, and prints a summary of the constants quoted in the
text (truncation points, reference VaR, Monte-Carlo cross-check).

Tables 1-6 of the paper are the original author's measurements and are *not*
overwritten by this script; ``--timings`` regenerates the same quantities on the
current machine so a reviewer can reproduce them.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import credit_model as cm  # noqa: E402

#: the four parameter sets of Tables 1-4 (alpha = .3, Z0 = 1.1, T = 1, t = 0,
#: n = 10000, h = 1024, exposures ~ Gamma(10, 1000))
PARAM_SETS = {
    "T1": dict(p=0.03, sigma=0.5),
    "T2": dict(p=0.03, sigma=1.0),
    "T3": dict(p=0.0005, sigma=0.5),
    "T4": dict(p=0.0005, sigma=1.0),
}
MS = [8, 16, 32, 64, 128, 256, 512, 1024]
H = 1025  # h = 1024 intervals on [0, b]
N_SD = 10.0


def logerr(value, ref):
    """Natural logarithm of the relative error (the paper uses natural logs)."""
    rel = abs(value - ref) / abs(ref)
    return math.log(rel) if rel > 0 else float("inf")


def ref_solution(port, m=4096, h=16385, q=0.0, lam=0.0):
    """Reference (converged) solution used for the density/CDF/VaR comparisons."""
    b = cm.truncation(port, q=q, lam=lam, n_sd=N_SD)
    x, dens = cm.cos_invert(port, b, m, h, q=q, lam=lam)
    return b, x, dens


def sci(v):
    """Print a float in display math style, \\(6.40\\times 10^{6}\\)."""
    if v == 0:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    return f"{v / 10 ** e:.4g}\\times 10^{{{e}}}"


def tabular(header, rows, caption, label, font="\\scriptsize", colsep="4pt"):
    """A framed tabular with a caption, in the style of tables 1-4."""
    out = ["\\begin{minipage}{\\textwidth}", "\\begin{center}", "\\begin{framed}"]
    if font:
        out += ["{" + font,
                "\\setlength{\\tabcolsep}{" + colsep + "}",
                "\\setlength{\\arrayrulewidth}{0.4pt}"]
    out += ["\\begin{tabular}{" + "l" + "c" * len(header) + "}",
            " & " + " & ".join(header) + " \\\\", "\\hline"]
    for name, vals in rows:
        out.append(name + " & " + " & ".join(vals) + " \\\\")
    out += ["\\end{tabular}"]
    if font:
        out += ["}"]
    out += ["\\captionof{table}{" + caption + "} \\label{" + label + "}",
            "\\end{framed}", "\\end{center}", "\\end{minipage}"]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ Table 7
def table7(quick=False):
    """Tables 1-4 re-measured with an explicitly stated mesh and truncation."""
    ms = MS if not quick else [8, 32, 128, 1024]
    rows = []
    bs = {}
    for key in ["T1", "T4"]:
        port = cm.Portfolio(**PARAM_SETS[key])
        an = cm.analytic_moments(port)
        b = cm.truncation(port, n_sd=N_SD)
        bs[key] = b
        cos1, cos2, fft1, fft2 = [], [], [], []
        for m in ms:
            x, f = cm.cos_invert(port, b, m, H)
            M = cm.moments_of_density(x, f, 2)
            cos1.append(f"{logerr(M[0], an['E[X]']):.2f}")
            cos2.append(f"{logerr(M[1], an['E[X^2]']):.2f}")
            x2, f2 = cm.fft_invert(port, b, m)
            M2 = cm.moments_of_density(x2, f2, 2)
            fft1.append(f"{logerr(M2[0], an['E[X]']):.2f}")
            fft2.append(f"{logerr(M2[1], an['E[X^2]']):.2f}")
        tag = {"T1": "\\(p=.03,\\ \\sigma=.5\\)", "T4": "\\(p=.0005,\\ \\sigma=1\\)"}[key]
        rows += [(f"COS \\(M_1\\) {tag}", cos1), (f"FFT \\(M_1\\) {tag}", fft1),
                 (f"COS \\(M_2\\) {tag}", cos2), (f"FFT \\(M_2\\) {tag}", fft2)]
    cap = ("Log relative error (natural logarithm) of the first two moments, "
           "re-measured with the corrected mesh: \\(t=0\\), \\(T=1\\), set \\(A\\): "
           "\\(p=.03,\\sigma=.5\\) (table \\ref{table1}), set \\(B\\): "
           "\\(p=.0005,\\sigma=1\\) (table \\ref{table4}); "
           "\\(n=10^4\\), \\(h=1024\\) intervals, "
           f"truncation \\(b=E[X]+{N_SD:g}\\sqrt{{V[X]}}\\) "
           "(" + r"\(" + sci(bs["T1"]) + r"\) for \(p=.03\), \(" + sci(bs["T4"])
           + r"\) for \(p=.0005\)). With a mesh-consistent FFT the two algorithms "
           "agree to round-off, so the flat FFT columns of Tables "
           "\\ref{table1}-\\ref{table4} are a mesh artefact (see Table "
           "\\ref{table10}), not instability.")
    return tabular([f"\\(m\\)"] + [f"{m}" for m in ms], rows, cap, "table7"), ms


# ------------------------------------------------------------------ Table 8
def table8(ms=None):
    """Sensitivity of the accuracy to the choice of truncation point."""
    ms = ms or [8, 32, 64, 128, 256, 512, 1024]
    rows = []
    info = {}
    for key in ["T1", "T3"]:
        port = cm.Portfolio(**PARAM_SETS[key])
        an = cm.analytic_moments(port)
        b_star = cm.truncation(port, n_sd=N_SD)
        info[key] = b_star
        tag = {"T1": "\\(p=.03\\)", "T3": "\\(p=.0005\\)"}[key]
        for bname, b in [(r"\(b=b^{*}\)", b_star),
                         (r"\(b=x_{\max}\)", port.total_exposure)]:
            vals = []
            for m in ms:
                h = max(m + 1, H)
                x, f = cm.cos_invert(port, b, m, h)
                vals.append(f"{logerr(cm.moments_of_density(x, f)[0], an['E[X]']):.2f}")
            rows.append((f"{tag}, {bname}", vals))
    cap = ("Log relative error (natural log) of \\(M_1\\) from COS as a function "
           "of the inversion range, where \\(b^{*}=\\mathbb{E}[X]+10\\sqrt{V[X]}\\). "
           "The published truncation \\(x_{\\max}\\) "
           "(sum of all exposures, \\(10^8\\) here) sits "
           "\\(117\\sigma\\) above the mean for \\(p=.03\\), so almost every "
           r"mesh node is wasted and the inversion is \emph{worse} at equal cost; "
           "the moment errors even exceed one (positive log error) for the "
           "low-PD portfolio.")
    return tabular(["\\(m\\)"] + [str(m) for m in ms], rows, cap, "table8"), info


# ------------------------------------------------------------------ Table 9
def table9(ms=None, level=0.999):
    """Density, CDF and VaR errors -- the objects the paper actually sells."""
    ms = ms or [8, 16, 32, 64, 128, 1024]
    port = cm.Portfolio(**PARAM_SETS["T1"])
    b, xref, fref = ref_solution(port)
    cref = cm.cdf_of_density(xref, fref)
    cref /= cref[-1]
    var_ref = cm.quantile_of_density(xref, fref, level)
    peak = float(np.max(fref))

    def errors(method, m):
        x, f = (cm.cos_invert(port, b, m, H) if method == "cos"
                else cm.fft_invert(port, b, m))
        dens_err = float(np.max(np.abs(f - np.interp(x, xref, fref)))) / peak
        cdf = cm.cdf_of_density(x, f)
        cdf_err = float(np.max(np.abs(cdf / cdf[-1] - np.interp(x, xref, cref))))
        var_err = abs(cm.quantile_of_density(x, f, level) - var_ref) / var_ref
        return [f"{dens_err:.2e}", f"{cdf_err:.2e}", f"{var_err:.2e}"]

    body = ["\\begin{minipage}{\\textwidth}", "\\begin{center}", "\\begin{framed}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{1.5pt}",
            "\\begin{tabular}{c|ccc|ccc}",
            " & \\multicolumn{3}{c|}{COS} & \\multicolumn{3}{c}{FFT} \\\\",
            "\\(m\\) & dens. & CDF & VaR & dens. & CDF & VaR \\\\",
            "\\hline"]
    for m in ms:
        body.append(f"\\({m}\\) & " + " & ".join(errors("cos", m) + errors("fft", m)) + " \\\\")
    cap = (r"Relative error of the density (sup norm, divided by the peak of the "
           r"density), of the distribution function (sup norm) and of the "
           rf"\({level * 100:.1f}\%\)-quantile, \(p=.03\), \(\sigma=.5\), "
           r"\(b=E[X]+10\sqrt{V[X]}\), \(h=1024\). Reference solution: COS with "
           rf"\(m=4096\), \(h=16385\), \(\mathrm{{VaR}}_{{99.9\%}}="
           + sci(var_ref)
           + r"\). The first two moments of Table \ref{table7} cannot detect tail "
           r"errors: at \(m=8\) the mean is accurate to \(e^{-7.6}\) while the "
           r"99.9\% quantile is wrong by \(57\%\). The floor of about "
           r"\(5\times10^{-6}\) in the CDF and VaR columns is the trapezoid "
           r"resolution of the \(h=1025\) output mesh, not an algorithmic error.")
    body += ["\\end{tabular}",
             "\\captionof{table}{" + cap + "} \\label{table9}",
             "\\end{framed}", "\\end{center}", "\\end{minipage}"]
    return "\n".join(body) + "\n", var_ref


# ----------------------------------------------------------------- Table 10
def table10(ms=None):
    """Diagnostic: plateaus are a mesh artefact, not FFT instability."""
    ms = ms or MS
    port = cm.Portfolio(**PARAM_SETS["T3"])
    an = cm.analytic_moments(port)
    b = cm.truncation(port, n_sd=N_SD)

    def err(x, f):
        return logerr(cm.moments_of_density(x, f)[0], an["E[X]"])

    rows = []
    # (a) correct FFT: du fixed, u-range grows with m
    rows.append((r"(a) \(\Delta u\) fixed (range grows)",
                 [f"{err(*cm.fft_invert(port, b, m)):.2f}" for m in ms]))
    # (b) u-range pinned: du shrinks, dx = pi/u_max stays put -> flat curve
    for c, lab in [(3.0, "(b)"), (6.0, "(c)")]:
        u_max = c * math.pi / b

        def run(m, u_max=u_max):
            du = 2 * u_max / m
            k = np.arange(m)
            u = du * (k - m // 2)
            phi = cm.characteristic_function(u, port)
            dens = np.real(np.fft.fft(phi)) * (du / (2 * math.pi)) * np.where(k % 2 == 0, 1.0, -1.0)
            xd = (math.pi / u_max) * np.arange(m)
            x = np.linspace(0.0, b, H)
            return x, np.interp(x, xd, dens)

        rows.append((f"{lab} range \\({c:g}\\pi/b\\)",
                     [f"{err(*run(m)):.2f}" for m in ms]))
    # (c) x-mesh tied to the published x_max
    rows.append((r"(d) \(\Delta x=x_{\max}/m\)",
                 [f"{err(*cm.fft_invert_aliased(port, port.total_exposure, max(m, 16))):.2f}"
                  for m in ms]))
    cap = ("Log relative error (natural log) of \\(M_1\\) for four FFT meshes, "
           "\\(p=.0005\\), \\(\\sigma=.5\\). Because \\(\\Delta x\\,\\Delta u=2\\pi/m\\), "
           "raising \\(m\\) refines the mesh in \\(u\\) only if \\(\\Delta u\\) (or "
           "\\(\\Delta x\\)) is held fixed; if the range in \\(u\\) is pinned, "
           "\\(\\Delta x\\) coarsens by exactly the amount \\(\\Delta u\\) refines and "
           "the error is flat (rows (b) and (c)).  Row (d) ties \\(\\Delta x\\) to "
           "the published truncation \\(x_{\\max}=10^8\\), and that mesh does not "
           "converge at all: a plateau under mesh refinement is the signature of "
           "a mesh or normalisation bug -- as in the FFT columns of Tables "
           "\\ref{table3} and \\ref{table4} -- not of an unstable algorithm, and "
           "it is the pattern to rule out before one algorithm is called worse "
           "than another.")
    return tabular(["\\(m\\)"] + [str(m) for m in ms], rows, cap, "table10",
                   colsep="1.5pt")


# ------------------------------------------------------------------ timings
def timings(n_list=(10_000, 1_000_000), ms=(8, 16, 32, 64, 128, 256, 512, 1024)):
    """Wall-clock cost of one density inversion on this machine.

    The portfolio is ``heterogeneous`` so that one characteristic function call
    really does cost ``O(n)`` (see ``credit_model.Portfolio``); with the
    homogeneous shortcut the timing measures only the cosine transform.
    """
    out = []
    for n in n_list:
        port = cm.Portfolio(n=n, p=0.03, sigma=1.0, z0=1.0, heterogeneous=True)
        b = cm.truncation(port, n_sd=N_SD)
        row_c, row_f = [], []
        for m in ms:
            t0 = time.perf_counter()
            cm.cos_invert(port, b, m, H)
            t1 = time.perf_counter()
            cm.fft_invert(port, b, m)
            t2 = time.perf_counter()
            row_c.append(f"{t1 - t0:.3f}")
            row_f.append(f"{t2 - t1:.3f}")
        out.append((n, row_c, row_f))
    return ms, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-timings", action="store_true")
    ap.add_argument("--no-tables", action="store_true")
    ap.add_argument("--only", default="",
                    help="comma separated subset of {table7,table8,table9,table10}")
    ap.add_argument("--timing-n", default="10000,1000000")
    ap.add_argument("--timing-ms", default="8,16,32,64,128,256,512,1024")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    only = {x.strip().lower() for x in a.only.split(",") if x.strip()}
    want = (lambda name: (not only) or name in only)
    if not a.no_tables:
        t7, ms = table7(quick=a.quick) if want("table7") else (None, [8, 16, 32, 64, 128])
        t8, info = table8(ms=ms) if want("table8") else (None, {})
        t9, var_ref = table9(ms=ms) if want("table9") else (None, float("nan"))
        t10 = table10(ms=ms) if want("table10") else None
        for name, body in [("Table7", t7), ("Table8", t8), ("Table9", t9), ("Table10", t10)]:
            if body is None:
                continue
            path = os.path.join(a.out, name + ".tex")
            with open(path, "w") as fh:
                fh.write(body)
            print("wrote", path)
        if want("table9"):
            print("reference VaR(99.9%) (p=.03, sigma=.5) =", var_ref)
        if want("table8"):
            print("truncations b* =", info)

        # Monte-Carlo cross-check of the reference solution
        port = cm.Portfolio(**PARAM_SETS["T1"])
        loss = cm.simulate(port, paths=500_000, steps=400, seed=11)
        se = loss.std() / math.sqrt(len(loss))
        print(f"MC (5e5 paths): mean={loss.mean():.6g} (se {se:.3g}) "
              f"sd={loss.std():.6g} VaR999={np.quantile(loss, 0.999):.6g}")

    if not a.no_timings:
        ns = tuple(int(x) for x in a.timing_n.split(","))
        tms = tuple(int(x) for x in a.timing_ms.split(","))
        ms, out = timings(n_list=ns, ms=(tms if not a.quick
                                         else [m for m in tms if m in (8, 32, 128)]))
        lines = ["timing report (seconds, this machine)"]
        for n, rc, rf in out:
            lines.append(f"n={n}: COS " + " ".join(rc))
            lines.append(f"n={n}: FFT " + " ".join(rf))
        txt = "\n".join(lines) + "\n"
        with open(os.path.join(a.out, "bench.txt"), "w") as fh:
            fh.write(txt)
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
