#!/usr/bin/env bash
# Run the same jobs as .github/workflows/verify.yml, locally (or through an
# act-mcp runner: `act-mcp` executes the workflow named "verify").
#
#   ./scripts/run_ci.sh              # everything, benchmark in --quick mode
#   FULL_BENCH=1 ./scripts/run_ci.sh # full timing table (slow, n = 10^4 and 10^6)
#   WITH_PDF=1 ./scripts/run_ci.sh   # also compile main.pdf if pdflatex exists
#
set -uo pipefail
cd "$(dirname "$0")/.."
status=0

step() { printf '\n\033[1m=== %s\033[0m\n' "$1"; }

step "1/4  LaTeX structure (scripts/check_latex.py)"
python3 scripts/check_latex.py --root main.tex --extra Appendix.tex || status=1

step "2/4  unit tests with coverage"
if python3 -c "import pytest, pytest_cov" 2>/dev/null; then
    python3 -m pytest tests -q \
        --cov=scripts --cov-report=term-missing --cov-report=xml \
        --cov-fail-under=80 || status=1
else
    echo "pytest/pytest-cov not installed; falling back to unittest (no coverage)"
    PYTHONPATH=${PYTHONPATH:-} python3 -m unittest discover -s tests -q || status=1
fi

step "3/4  benchmark"
if [ "${FULL_BENCH:-0}" = "1" ]; then
    python3 scripts/benchmark.py --n 10000,1000000 --out bench || status=1
else
    python3 scripts/benchmark.py --quick --n 10000,1000000 --out bench || status=1
fi

step "4/4  PDF build"
if [ "${WITH_PDF:-0}" = "1" ]; then
    if command -v pdflatex >/dev/null; then
        build=$(mktemp -d)
        cp main.tex Appendix.tex Table*.tex Fig1.eps Fig2.eps "$build"/
        # epstopdf needs ghostscript; fall back to pre-converted figures
        if ! command -v gs >/dev/null; then
            for f in Fig1 Fig2; do
                [ -f "$f-eps-converted-to.pdf" ] && cp "$f-eps-converted-to.pdf" "$build"/
            done
        fi
        ( cd "$build" && pdflatex -interaction=nonstopmode main.tex >/dev/null \
          && pdflatex -interaction=nonstopmode main.tex > build.log ) \
            || { echo "PDF build reported problems, see $build/build.log"; }
        echo "built ${build}/main.pdf ($(pdfinfo "${build}/main.pdf" 2>/dev/null | awk '/Pages/{print $2}') pages)"
    else
        echo "pdflatex not on PATH; skipping the PDF build"
    fi
else
    echo "skipped (set WITH_PDF=1 to compile main.pdf)"
fi

printf '\n\033[1m=== %s\033[0m\n' "$([ $status -eq 0 ] && echo 'CI PASSED' || echo 'CI FAILED')"
exit $status
