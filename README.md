## Repo for Credit Risk Paper

Link at http://www.risk.net/journal-credit-risk/2436463/loss-distributions-computational-efficiency-extended-framework

PDF in the releases

## Building the paper

    pdflatex main.tex
    pdflatex main.tex        # labels and references

`main.tex` inputs `Appendix.tex` and the generated `Table*.tex` files, so the
appendix is now part of the build instead of a bolted-on PDF.

`Fig1.pdf`/`Fig2.pdf` are the two density charts in vector form (recovered from
the published build in the git history), so `pdflatex` finds them directly and
no `epstopdf`/`ghostscript` pass is needed; the original `Fig1.eps`/`Fig2.eps`
are kept for reference.

## Layout

| path | what it is |
|---|---|
| `main.tex` | the paper |
| `Appendix.tex` | appendix A (moments) and B (algorithm), corrected |
| `Table1.tex` - `Table6.tex` | published tables, with corrected captions |
| `Table7.tex` - `Table10.tex` | new tables (mesh-consistent re-measurement, truncation sensitivity, density/CDF/VaR errors, mesh diagnostic) |
| `scripts/credit_model.py` | the model: CIR/`Y_T` moments, characteristic function, COS and FFT inversions, Monte Carlo reference |
| `scripts/gen_tables.py` | regenerates `Table7`-`Table10` and prints the truncations and Monte Carlo cross-check |
| `scripts/benchmark.py` | wall-clock benchmark of both inversions |
| `scripts/check_latex.py` | structural checks on the sources (no TeX needed) |
| `scripts/run_ci.sh` | runs the CI jobs locally or through act-mcp |
| `tests/` | unit tests for the model, the tables and the checker |
| `REVISION_NOTES.md` | point-by-point response to the review |

## Reproducing the numbers

    pip install -r requirements-dev.txt
    python3 scripts/gen_tables.py --out .      # tables 7-10 + Monte Carlo check
    python3 scripts/benchmark.py --n 10000,1000000 --out bench

## Tests and CI

    ./scripts/run_ci.sh            # structure + tests/coverage + benchmark
    FULL_BENCH=1 WITH_PDF=1 ./scripts/run_ci.sh   # full timing table and the PDF

or directly:

    python3 -m pytest tests -q --cov=scripts --cov-fail-under=80
    python3 scripts/check_latex.py --root main.tex --extra Appendix.tex

`.github/workflows/verify.yml` runs those steps plus the PDF build on every push
and pull request; `deploy.yml` still publishes the PDF on a tag. After a commit,
the same workflow can be executed locally with an act-mcp runner (`mact.log`):
`act-mcp` runs the workflow named `verify`, which includes the coverage and the
benchmark jobs.
