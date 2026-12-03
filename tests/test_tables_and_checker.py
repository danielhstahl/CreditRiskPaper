"""Tests for the table generator and for the LaTeX structure checker."""

import glob
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "scripts"))
import benchmark  # noqa: E402
import check_latex  # noqa: E402
import gen_tables as gt  # noqa: E402


MS = [8, 32]


class TestGenTables(unittest.TestCase):
    def check_file(self, text, label):
        self.assertIn("\\begin{tabular}", text)
        self.assertIn("\\end{tabular}", text)
        self.assertIn("\\captionof{table}", text)
        self.assertIn("\\label{" + label + "}", text)
        self.assertNotIn("nan", text.lower())
        self.assertNotIn("inf ", text)
        # every row of the body must have the same number of columns
        body = text.split("\\hline")[1:]
        cols = None
        for line in body:
            for row in line.strip().split("\n"):
                if "&" not in row or "captionof" in row:
                    continue
                n = row.count("&")
                cols = n if cols is None else cols
                self.assertEqual(n, cols, msg=row)

    def test_table7(self):
        text, ms = gt.table7(quick=True)
        self.check_file(text, "table7")
        self.assertTrue(all(m2 > m1 for m1, m2 in zip(ms, ms[1:])))

    def test_table8(self):
        text, info = gt.table8(ms=MS)
        self.check_file(text, "table8")
        self.assertEqual(set(info), {"T1", "T3"})
        # the sensible truncation is far below the published x_max = 10^8
        self.assertLess(info["T1"], 5e7)
        self.assertGreater(info["T3"], 0.0)

    def test_table9(self):
        text, var = gt.table9(ms=MS)
        self.check_file(text, "table9")
        self.assertGreater(var, 0.0)

    def test_table10(self):
        text = gt.table10(ms=MS)
        self.check_file(text, "table10")
        self.assertIn("(a)", text)
        self.assertIn("(d)", text)

    def test_sci_and_logerr(self):
        self.assertIn("10^{3}", gt.sci(1234.5))
        self.assertEqual(gt.sci(0), "0")
        self.assertAlmostEqual(gt.logerr(3.0, 1.0), np.log(2.0))
        self.assertEqual(gt.logerr(1.0, 1.0), float("inf"))


class TestCheckLatex(unittest.TestCase):
    def write(self, dirpath, name, text):
        with open(os.path.join(dirpath, name), "w") as fh:
            fh.write(text)

    def test_clean_document(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, "main.tex", "\\documentclass{article}\n"
                       "\\begin{document}\nsee \\eqref{eq:a} and "
                       "\\cite{ref:a}\n"
                       "\\begin{equation}\\label{eq:a}x=y\\end{equation}\n"
                       "\\begin{thebibliography}{9}\\bibitem{ref:a}x"
                       "\\end{thebibliography}\n\\end{document}\n")
            e, w = check_latex.check(os.path.join(d, "main.tex"))
            self.assertEqual(e, [])
            self.assertEqual(w, [])

    def test_missing_label_is_error(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, "main.tex", "\\documentclass{article}\n"
                       "\\begin{document}\\ref{nope}\\end{document}\n")
            e, _ = check_latex.check(os.path.join(d, "main.tex"))
            self.assertTrue(any("unknown label" in x for x in e))

    def test_unbalanced_environment_is_error(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, "main.tex", "\\documentclass{article}\n"
                       "\\begin{document}\\begin{itemize}\\end{document}\n")
            e, _ = check_latex.check(os.path.join(d, "main.tex"))
            self.assertTrue(any("unclosed" in x or "closes" in x for x in e))

    def test_input_must_exist(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, "main.tex", "\\documentclass{article}\n"
                       "\\begin{document}\\input{Table99}\\end{document}\n")
            e, _ = check_latex.check(os.path.join(d, "main.tex"))
            self.assertTrue(any("not found" in x for x in e))

    def test_comments_are_stripped(self):
        self.assertEqual(check_latex.strip_comments("a % b\nc\\%d\n"), "a \nc\\%d\n")


class TestRepository(unittest.TestCase):
    """The shipped sources themselves must pass the structural checks."""

    ROOT = os.path.abspath(os.path.join(HERE, os.pardir))

    def test_main_and_appendix(self):
        errors, warnings = check_latex.check(
            os.path.join(self.ROOT, "main.tex"),
            [os.path.join(self.ROOT, "Appendix.tex")])
        self.assertEqual(errors, [])
        for w in warnings:
            print("warning:", w)

    def test_all_tables_are_referenced(self):
        with open(os.path.join(self.ROOT, "main.tex")) as fh:
            main = fh.read()
        for path in sorted(glob.glob(os.path.join(self.ROOT, "Table*.tex"))):
            name = os.path.basename(path)[:-4]
            self.assertIn("\\input{" + name + "}", main,
                          msg=f"{name}.tex is generated but never included")


if __name__ == "__main__":
    unittest.main()


class TestScriptsAsPrograms(unittest.TestCase):
    """The command line entry points must actually run (this drives main())."""

    def test_gen_tables_main_subset(self):
        with tempfile.TemporaryDirectory() as d:
            rc = gt.main(["--out", d, "--only", "table10", "--quick"])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(os.path.join(d, "Table10.tex")))
            self.assertFalse(os.path.exists(os.path.join(d, "Table7.tex")))

    def test_gen_tables_main_timings(self):
        with tempfile.TemporaryDirectory() as d:
            gt.main(["--out", d, "--no-tables", "--timing-n", "500",
                     "--timing-ms", "8,16"])
            with open(os.path.join(d, "bench.txt")) as fh:
                txt = fh.read()
        self.assertIn("COS", txt)
        # three decimals, so fast entries are not reported as a bare zero
        self.assertRegex(txt, r"COS +0\.\d{3}")

    def test_benchmark_main(self):
        with tempfile.TemporaryDirectory() as d:
            rc = benchmark.main(["--quick", "--n", "500", "--out", d])
            self.assertEqual(rc, 0)
            with open(os.path.join(d, "bench.txt")) as fh:
                txt = fh.read()
        self.assertIn("machine", txt)
        self.assertIn("COS", txt)

    def test_check_latex_main(self):
        self.assertEqual(check_latex.main(["--root",
                           os.path.join(self.ROOT if hasattr(self, "ROOT") else
                                        HERE, os.pardir, "main.tex"),
                           "--extra", "Appendix.tex", "--quiet"]), 0)
