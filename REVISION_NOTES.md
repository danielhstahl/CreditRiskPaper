# Revision notes

Point-by-point record of the changes made in response to the review dated
2026-12-02 (transcript: `.transcripts/session-20261202T114454Z-7-Pi.txt`).
Items are numbered as in the review.

Everything below is in `main.tex`, `Appendix.tex`, the generated `Table*.tex`,
and `scripts/`. The paper now builds from a single command
(`pdflatex main.tex` twice) and now *includes* the appendix, which was a
separate PDF before.

---

## A. Hard mathematical errors

**1. Eq. (1) / `X_0 = 0` / three meanings of "the loss".**
Section 2.1 now defines a single object: the incremental loss
`X = X(t,T] = sum_j l_j 1{t < tau_j <= T}` over a stated horizon, so
`X(0,T]` is the terminal loss and `X(T,T] = 0`. The characteristic function in
section 2.2 is explicitly the transform of that incremental loss, and the
tables state `t = 0`, `T = 1` instead of the ambiguous "`t = 1`". Captions of
tables 1-4 say so explicitly.

**2. Invalid tower property.**
`E[e^{iuX}|G_t] = E[e^{iuX}|G_t vee F_T]` is now written with the enlarged
conditioning, and the reduction to a function of `Z_t` is justified by a stated
hypothesis (H1) (conditional independence of the default times from `G_t` given
`F_infty`), displayed in a boxed paragraph in section 2.1. The `E[e^{v int Z}]`
step is written as an `F_t`-conditional expectation. `E[e^{v int Z}]`'s
affine form and the Feynman-Kac step now say the expectation is under the
physical measure `P` (stated at the top of section 2.1).

**3. `p_j (Y_T - Y_t)` did not follow from Assumption 1.**
With the Cox construction of item 4 the conditional probability of a name alive
at `t` defaulting in `(t,T]` is *exactly* `1 - e^{-p_j (Y_T - Y_t)}`; it is now
assumption (i) of the assumption list rather than a derived line, and the wrong
linear-hazard expression is gone. The horizon-consistency problem disappears
because the default times are now defined as a process, not horizon by horizon.

**4. PD larger than one.**
Default times are Cox times: `P(tau_j > t | F_infty) = e^{-p_j Y_t}`
(eq. `eq:cox`), so `P(tau_j <= T) = 1 - E[e^{-p_j Y_T}] <= 1` for every
parameter set and the Taylor step is gone. Section 2.3 then becomes an exact
statement instead of an approximation, with the size of the residual
(`sum_j p_j^2 E[(Y_T-Y_t)^2]`, about 0.15% at the calibration of table 1) and a
Monte Carlo comparison of the Poissonised and exact Bernoulli counts in
`scripts/credit_model.py::simulate(mode="bernoulli")`.

**5. Section 2.3 "the two models coincide".**
The intensity computation is redone: with `lambda = p_j Z`,
`d lambda = alpha (p_j - lambda) dt + sigma sqrt(p_j) sqrt(lambda) dW`, i.e. the
mapped CIR has mean-reversion level `b = p_j` and volatility `sigma sqrt(p_j)`,
which is what the text now prints. The measure is stated (physical). The text
also says plainly that the coincidence is true by construction.

**6. Appendix A.6, eq. (46) sign.**
Corrected to `-phi''(0)(1+q Lambda)^2 - i phi'(0) q Lambda^2`; the appendix says
in a comment that the published version had `+i` and contradicted (47). Notation:
the fire-sale amount is `\Lambda` everywhere (the published text used `\lambda`
for both the fire-sale amount and the intensity).

**7. Appendix A.7.2, eq. (57).**
Corrected to `+ E[Y_T^2] p_k^2 mu_{l_k}^2`, and the appendix notes that with this
term the expression reduces to (58) exactly, as the review verified.

**8. Diagonal defect in (53) and (62).**
A.7.1 and A.8.1 are now stated for `j != k` and the diagonal is given separately:
`V[X_T^k] = E[Y_T] p_k (-phi''_{l_k}(0)) + p_k^2 mu_{l_k}^2 sigma_Y^2`, with the
combined "all j,k" form. The appendix states and verifies the identity
`sum_{j,k} Cov = V[X_T]` numerically (the corrected form reproduces it to machine
precision; the published off-diagonal-only form misses about 18% at the table 1
calibration). Risk contributions are flagged as requiring the diagonal term.

**9. Appendix A.8.2, eq. (63).**
The last term is now `+ mu_Y q Lambda^2 p_k mu_{l_k}`; summing over `k` reproduces
`(1+qLambda)^2 V[X_T] + q Lambda^2 E[X_T]` exactly. The appendix records that with
the paper's own calibration (`T=1, Z_0=1.1, alpha=.3`) the missing factor is
`mu_Y = 1.0864`, i.e. an 8.6% error in the liquidity part of every name's risk
contribution, and it says explicitly that the "by taking the difference" step is a
proportional allocation convention, not a derived quantity.

**10. The liquidity probability was not a probability.**
Section 3 now writes `Pi(X_T)` as an increasing function with two admissible
forms, the linear `q X_T` (used for the closed form, first order in `q`) and the
bounded `q X_T/(1+qX_T)` or `min{qX_T,1}`; `q` is declared to have units of
one over dollars. Appendix A.6 states that (49) is first order in `q` and gives
the exact Bernoulli variance
`V[X+C] = (1+qLambda)^2 V[X] + q Lambda^2 E[X] - q^2 Lambda^2 E[X^2]`
(also implemented as `V[X_L]_bernoulli`). The `t = 0` restriction of the
`q(X_T-X_t)+qX_t` decomposition is now stated as a restriction.

## B. Rigour / modelling gaps

- *Exposure independence.* Added as assumption (iii) of the list plus hypothesis
  (H2); section 2.2 states that the replacement `e^{uil_j} -> phi_{l_j}(u)` is
  exactly this assumption, and section 2.2 notes that it rules out procyclical
  exposures, which is the price of tractability (with the Basel II statement
  weakened to "the advanced approaches require a model of EAD and LGD").
- *Feller condition.* Section 2.1 states that `sigma = 1 > sqrt(2 alpha) = .775`
  in tables 2 and 4, so `Z` reaches zero and the intensity switches off at random
  times, and notes this is the regime of exactly the tables where the published
  FFT appeared to fail.
- *Support vs truncation.* Section 4.1 has a "Truncation" paragraph: the Cox loss
  is supported on `[0, x_max]` while the Poissonised model that is actually
  inverted is not, so the range is chosen as `b = E[X] + 10 sqrt(V[X])`
  (and `b + Lambda` with liquidity risk); the mass left outside is reported
  (1.000000 to twelve digits for the table 1 calibration). Table 8 quantifies the
  cost of the published `x_max`.
- *No density in general.* Section 4.1 has an "Existence of a density" paragraph:
  there is an atom at zero of mass about `prod_j (1-p_j E[e^{-p_j Y_T}])`
  (`~e^{-sum p_j mu_Y}`), the inversion converges to the mid-value at jumps, and
  the reported "density" is a smoothed surrogate.
- *Overclaimed scope.* The abstract and conclusion now say one systematic factor;
  heterogeneity enters through `p_j` and the exposure law only; sector/geography
  factors are listed as future work (they already were in the conclusion).
- *No LGD/recovery or maturity structure.* Stated in the limitations paragraph of
  the conclusion.
- *Calibration coupling.* Section 2.1 has the caveat that `P(tau_j <= T)` is tied
  to the state process, so stressing `Z_0` moves every PD mechanically and a
  stress must be renormalised to hold PDs fixed; conclusion repeats it as future
  work.

## C. Numerical results versus the text

- *"Within thirty seconds".* Section 4.2 now says that the claim corresponds to
  `m ~= 32` in table 6 (6.9 s at `m=8`, 29 s at `m=32`, 1056 s at `m=1024`), that
  `m=32` is under-resolved by tables 1-4, and that the defensible statement is
  linear cost in `n` and `m` with a one-to-two minute inversion at `m=64-128`.
  The tables also name the hardware and the caption of table 6 explains the
  "`k=1024`" mislabel (`h=1024`).
- *FFT plateau.* New table 10 is the diagnostic: with `dx du = 2 pi/m`, doubling
  `m` at fixed `du` keeps improving the error (row (a)), doubling `m` with the
  `u`-range pinned holds `dx` fixed and the error is flat by construction
  (rows (b),(c)), and tying `dx` to the published `x_max` (row (d)) does not
  converge at all. Section 4.2 states that a plateau is the signature of a mesh or
  normalisation bug, not of an unstable algorithm.
- *Error metric and tail errors.* Section 4.2 states that errors are natural
  logarithms of relative errors. New table 9 reports density error (sup norm,
  scaled by the peak), CDF error (sup norm) and 99.9% VaR error against a
  converged reference inversion, and the text quotes the contrast: at `m=8` the
  mean is right to `e^{-7.6}` while the 99.9% quantile is wrong by 57%. A
  `5e5`-path Monte Carlo (exact CIR transition, 400 steps) checks the reference
  solution: mean `3.2602e6` (se `1.2e3`) versus analytic `3.2592e6`, VaR
  `6.411e6` versus `6.395e6`.
- *Complexity parity.* The abstract and section 4.1 now claim accuracy at equal
  cost, not "precision and speed": `O(m_f (n + log m_f))` versus
  `O(m_c (n + h))` and tables 5-6 agree within a few per cent.
- *Pseudo-code.* Appendix B is rewritten as Algorithm 1: inputs `(u, m, h, b, q,
  Lambda)`, `du = pi/b`, `dx = b/(h-1)` (the undefined `k` is gone), the
  trapezoid end-correction with `(h-1)dx`, the complex argument map
  `u -> u - i q (e^{iu Lambda} - 1)` needed for the liquidity case, and outputs
  the density, the first two moments and quantiles, not just an expected value.
  "Output" is spelled correctly. It is a transcription of
  `scripts/credit_model.py::cos_invert`, and the shipped code reproduces the
  tables.
- *Captions and reproducibility.* Every table caption now states `n`, `m = 2^b`
  (the "`n = 2^b`" typo is gone), `h`, the parameter set, the truncation, and the
  figures' parameter lists are complete on both panels. Section 4.2 points at
  `scripts/gen_tables.py`, which regenerates tables 7-10 and prints the
  truncations and the Monte Carlo cross-check. New table 7 re-measures the
  published moment experiments with a mesh-consistent FFT: the two algorithms then
  agree to round-off, so tables 1-4 remain the published numbers but their FFT
  columns are explained as a mesh artefact.

## D. Minor errata

Fixed: (26) missing `+Z_0`; `vasicek1977` bibitem year (1977, not 1997); Heston
title "Currency Options"; "Zentrum Marhematic" -> "Zentrum Mathematik"; "`p_k$ is
the large $p_j$`"; "at the some fixed time horizon"; the FK PDE now prints
`\partial^2 g/\partial b^2`; the doubly-redundant
`\lim_{n\to\infty}\sum_i^n w_i^2 \to 0` is now a plain condition on
`\sum_j p_j^2 / (\sum_j p_j)^2`; Basel II statement weakened; the appendix is
included from `main.tex` (`\include{Appendix}`) and cross-referenced with
`\ref`/`\eqref` instead of hard-coded equation numbers; table 5's "FFT 0" is
explained as below the reporting precision of the original measurement, and the
regenerated timing output prints three decimals so the fastest entries are not
reported as zero.

One item was not changed: the bibliography still uses the journal's author-date
text rather than `\cite` macros (21 hand-written `\bibitem`s, no natbib).
Introducing `\cite` would restyle every citation in the paper, so instead
`scripts/check_latex.py` fails a build if any bibitem is neither `\cite`-ed nor
mentioned in the text by author and year.

## Priority fixes from the review

1. Cox construction, hypothesis (H), `X_t`/`X_T` convention: done (A1-A4, section 2.1).
2. Corrected (46), (57), (63), diagonal restriction on (53)/(62): done (A6-A9, Appendix A).
3. Bounded liquidity probability and the first-order status of (49): done (A10, section 3 and Appendix A.6).
4. Density/CDF/VaR error tables, stated truncation, log base, "30 seconds"
   reconciliation and an FFT-plateau diagnostic: done (tables 7-10 and section 4.2).

## Repo changes

- `scripts/credit_model.py` - the model: CIR and `Y_T` moments (Dufresne's closed
  form), the exact Cox/Poissonised characteristic function including the complex
  liquidity shift, analytic first two moments (linear and bounded liquidity),
  truncation, COS inversion (DCT-I, `m` and `h` independent), a mesh-consistent
  FFT, the published (aliased) FFT mesh, CDF/quantile helpers and a Monte Carlo
  sampler with the exact CIR transition.
- `scripts/gen_tables.py` - regenerates `Table7.tex`-`Table10.tex`, prints the
  truncations and the Monte Carlo cross-check, and can re-measure timings.
- `scripts/benchmark.py` - wall-clock benchmark of both inversions (`bench.txt`).
- `scripts/check_latex.py` - structural checks that run without TeX: environments,
  braces, `\ref`/`\eqref` targets, `\cite`/bibitem consistency, `\input` and
  `\includegraphics` files, hard-coded equation numbers.
- `scripts/run_ci.sh` - runs the same jobs as `.github/workflows/verify.yml`
  locally or under an act-mcp runner.
- `tests/` - 45 unit tests (96% statement coverage of `scripts/`): the Cox probability bound, the appendix moment
  formulae against an exact CIR sampler and a double integral, the Poisson limit,
  COS/FFT agreement, mass and moment recovery, the aliased-mesh plateau, the
  bounded liquidity factor, and the table/checker plumbing.
- `.github/workflows/verify.yml` - four jobs on every push: LaTeX structure,
  unit tests with coverage (fail under 80%), the benchmark, and the PDF build.
- `Appendix.tex` - the appendix as source, with the corrections above and the
  corrections marked in comments as `% review fix ...` referring to the published
  equation numbers.

## Reproducing

```bash
pip install -r requirements-dev.txt
./scripts/run_ci.sh                            # everything below, as CI runs it
python3 scripts/gen_tables.py --out .          # tables 7-10 (+ MC cross-check)
python3 scripts/benchmark.py --quick --out bench
python3 scripts/check_latex.py --root main.tex --extra Appendix.tex
python3 -m pytest tests -q --cov=scripts
pdflatex main.tex && pdflatex main.tex         # 33 pages
```
