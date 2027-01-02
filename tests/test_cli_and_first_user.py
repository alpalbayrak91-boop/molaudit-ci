from __future__ import annotations

import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import pandas as pd

import molaudit_ci as ma

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestMolAuditFirstUserAndCLI(unittest.TestCase):
    def _run_cli(self, args: list[str]) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            try:
                rc = ma.run_cli(args)
            except SystemExit as exc:
                rc = int(exc.code) if isinstance(exc.code, int) else 0
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_01_cli_help_and_version_work_without_rdkit_subprocess(self):
        code = (
            "import builtins, pathlib, sys, warnings\n"
            "compile(pathlib.Path('molaudit_ci.py').read_text(encoding='utf-8'), 'molaudit_ci.py', 'exec')\n"
            "warnings.filterwarnings('ignore', message='invalid escape sequence', category=DeprecationWarning)\n"
            "warnings.filterwarnings('ignore', message='invalid escape sequence', category=SyntaxWarning)\n"
            "real_import = builtins.__import__\n"
            "def block_rdkit(name, *a, **kw):\n"
            "    if name == 'rdkit' or name.startswith('rdkit.'):\n"
            "        raise ModuleNotFoundError('No module named rdkit')\n"
            "    return real_import(name, *a, **kw)\n"
            "builtins.__import__ = block_rdkit\n"
            "import molaudit_ci\n"
            "rc = molaudit_ci.run_cli(['--help'])\n"
            "raise SystemExit(rc)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-O", "-W", "error", "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--pose-archive", proc.stdout)

    def test_02_cli_no_args_fails_closed_rc2(self):
        rc, out, err = self._run_cli([])
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("select at least one audit gate", err)

    def test_03_cli_gate1_without_rdkit_returns_clean_rc2(self):
        with tempfile.TemporaryDirectory() as td:
            tr = pathlib.Path(td) / "tr.smi"
            te = pathlib.Path(td) / "te.smi"
            tr.write_text("CCO\n", encoding="utf-8")
            te.write_text("CCN\n", encoding="utf-8")
            code = (
                "import builtins\n"
                "real_import = builtins.__import__\n"
                "def block_rdkit(name, *a, **kw):\n"
                "    if name == 'rdkit' or name.startswith('rdkit.'):\n"
                "        raise ModuleNotFoundError('No module named rdkit')\n"
                "    return real_import(name, *a, **kw)\n"
                "builtins.__import__ = block_rdkit\n"
                "import molaudit_ci\n"
                "molaudit_ci._RDKIT_CACHE = None\n"
                f"rc = molaudit_ci.run_cli(['--train-smiles', {str(tr)!r}, '--test-smiles', {str(te)!r}])\n"
                "raise SystemExit(rc)\n"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-O", "-c", code],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("requires rdkit", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)

    def test_04_cli_pose_clash_exits_rc1_and_clean_pose_exits_rc0(self):
        with tempfile.TemporaryDirectory() as td:
            clash = pathlib.Path(td) / "clash.pdb"
            clash.write_text(
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
                "HETATM    2  C1  LIG A 999       0.800   0.000   0.000  1.00 20.00           C\n",
                encoding="utf-8",
            )
            rc_fail, out_fail, _ = self._run_cli(["--pose-archive", str(clash)])
            self.assertEqual(rc_fail, 1)
            payload_fail = json.loads(out_fail)
            self.assertFalse(payload_fail["pose_audit"]["passed"])
            self.assertEqual(payload_fail["pose_audit"]["steric_clash_files"], ["clash.pdb"])

            clean = pathlib.Path(td) / "clean.pdb"
            clean.write_text(
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
                "HETATM    2  C1  LIG A 999       3.400   0.000   0.000  1.00 20.00           C\n",
                encoding="utf-8",
            )
            rc_ok, out_ok, _ = self._run_cli(["--pose-archive", str(clean)])
            self.assertEqual(rc_ok, 0)
            payload_ok = json.loads(out_ok)
            self.assertTrue(payload_ok["pose_audit"]["passed"])

    def test_05_pose_zip_drift_alignment_with_leading_empty_pdb(self):
        with tempfile.TemporaryDirectory() as td:
            zpath = pathlib.Path(td) / "poses.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("00_empty.pdb", "REMARK empty header\n")
                zf.writestr(
                    "01_ok.pdb",
                    "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
                    "HETATM    2  C1  LIG A 999       3.000   0.000   0.000  1.00 20.00           C\n",
                )
                zf.writestr(
                    "02_ok.pdb",
                    "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
                    "HETATM    2  C1  LIG A 999       3.100   0.000   0.000  1.00 20.00           C\n",
                )
                zf.writestr(
                    "03_drifted.pdb",
                    "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
                    "HETATM    2  C1  LIG A 999      20.000   0.000   0.000  1.00 20.00           C\n",
                )
            res = ma.audit_3d_pose_geometry(zpath)
            self.assertFalse(res["passed"])
            self.assertEqual(res["empty_or_invalid_count"], 1)
            self.assertEqual(res["pocket_drift_outlier_count"], 1)
            self.assertEqual(res["drift_outlier_files"], ["03_drifted.pdb"])

    def test_06_pose_malformed_atom_and_nan_protein_coords_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            bad = pathlib.Path(td) / "nan_prot.pdb"
            bad.write_text(
                "ATOM      1      ALA A   1       0.000   0.000   0.000\n"
                "ATOM      2  CA  ALA A   1         nan   0.000   0.000  1.00 20.00           C\n"
                "HETATM    3  C1  LIG A 999       3.500   0.000   0.000  1.00 20.00           C\n",
                encoding="utf-8",
            )
            res = ma.audit_3d_pose_geometry(bad)
            self.assertFalse(res["passed"])
            self.assertEqual(res["empty_or_invalid_count"], 1)

    def test_07_fe_cli_supports_3col_and_4col_and_catches_bad_cycle(self):
        with tempfile.TemporaryDirectory() as td:
            fe3 = pathlib.Path(td) / "fe3.csv"
            fe3.write_text("ligand_id,dg_kcal,unc_kcal\nL1,-8.5,0.4\nL2,-9.4,0.5\n", encoding="utf-8")
            edges_ok = pathlib.Path(td) / "edges_ok.csv"
            edges_ok.write_text("src,dst,ddg\nL1,L2,-0.9\n", encoding="utf-8")
            rc3, out3, err3 = self._run_cli(["--fe-csv", str(fe3), "--edges-csv", str(edges_ok)])
            self.assertEqual(rc3, 0, err3)
            self.assertTrue(json.loads(out3)["fe_audit"]["passed"])

            edges_bad = pathlib.Path(td) / "edges_bad.csv"
            edges_bad.write_text("src,dst,ddg\nL1,L2,+1.5\n", encoding="utf-8")
            rc_bad, out_bad, _ = self._run_cli(["--fe-csv", str(fe3), "--edges-csv", str(edges_bad)])
            self.assertEqual(rc_bad, 1)
            self.assertFalse(json.loads(out_bad)["fe_audit"]["passed"])

    def test_08_fe_empty_missing_edge_id_and_nan_ddg_order_invariant(self):
        empty_df = pd.DataFrame(columns=["id", "dg", "unc"])
        res_empty = ma.audit_free_energy_submission(empty_df, "id", "dg", "unc")
        self.assertFalse(res_empty["passed"])
        self.assertEqual(res_empty["n_rows"], 0)

        pred = pd.DataFrame({"id": ["A", "B"], "dg": [-8.5, -9.2], "unc": [0.4, 0.5]})
        missing_edge = pd.DataFrame({"a": ["A"], "b": ["UNKNOWN"], "ddg": [-0.7]})
        res_missing = ma.audit_free_energy_submission(pred, "id", "dg", "unc", missing_edge, "ddg")
        self.assertFalse(res_missing["passed"])

        for ddgs in ([float("nan"), -0.7], [-0.7, float("nan")]):
            nan_edges = pd.DataFrame({"a": ["A", "A"], "b": ["B", "B"], "ddg": ddgs})
            res_nan = ma.audit_free_energy_submission(pred, "id", "dg", "unc", nan_edges, "ddg")
            self.assertFalse(res_nan["passed"])
            self.assertIsNone(res_nan["cycle_closure_max_err_kcal"])

    def test_09_gate2_and_gate5_cli_and_empty_dataframe_warning_free(self):
        empty_gdf = pd.DataFrame(columns=["env", "yt", "yp"])
        res_empty = ma.audit_grouped_metric_variance(empty_gdf, "env", "yt", "yp")
        self.assertFalse(res_empty["passed"])
        self.assertEqual(res_empty["between_group_variance_share"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            pools_p = pathlib.Path(td) / "pools.json"
            truth_p = pathlib.Path(td) / "truth.json"
            rng = np.random.default_rng(7)
            pools = {}
            truth = {}
            for i in range(25):
                cands = [f"T{i}"] + [f"D{i}_{j}" for j in range(19)]
                rng.shuffle(cands)
                pools[f"Q{i}"] = cands
                truth[f"Q{i}"] = f"T{i}"
            pools_p.write_text(json.dumps(pools), encoding="utf-8")
            truth_p.write_text(json.dumps(truth), encoding="utf-8")
            rc2, out2, err2 = self._run_cli(["--pools-json", str(pools_p), "--truth-json", str(truth_p)])
            self.assertEqual(rc2, 0, err2)
            self.assertTrue(json.loads(out2)["ranking_bias_audit"]["passed"])

            gcsv = pathlib.Path(td) / "grouped.csv"
            gcsv.write_text(
                "env,y_true,y_pred\n"
                "E1,1.0,1.1\nE1,2.0,1.9\nE1,3.0,3.1\n"
                "E2,1.2,1.1\nE2,2.1,2.2\nE2,3.2,3.0\n",
                encoding="utf-8",
            )
            rc5, out5, err5 = self._run_cli(["--grouped-csv", str(gcsv)])
            self.assertEqual(rc5, 0, err5)
            self.assertTrue(json.loads(out5)["grouped_variance_audit"]["passed"])

    def test_10_missing_file_returns_rc2_without_traceback(self):
        rc, out, err = self._run_cli(["--pose-archive", "/nonexistent/path/pose.pdb"])
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("molaudit-ci: error:", err)

    def test_11_fe_blank_nan_and_multiple_empty_or_whitespace_ids_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            csv_cases = [
                ("single_blank.csv", "ligand_id,dg_pred,dg_unc\n,-8.5,0.4\nL2,-7.2,0.5\nL3,-9.1,0.3\n"),
                ("multi_blank.csv", "ligand_id,dg_pred,dg_unc\n,-8.5,0.4\n,-7.2,0.5\nL3,-9.1,0.3\n"),
                ("multi_ws.csv", 'ligand_id,dg_pred,dg_unc\n" ",-8.5,0.4\n"   ",-7.2,0.5\nL3,-9.1,0.3\n'),
                ("literal_nan.csv", "ligand_id,dg_pred,dg_unc\nnan,-8.5,0.4\nNone,-7.2,0.5\nL3,-9.1,0.3\n"),
            ]
            for fname, content in csv_cases:
                fpath = root / fname
                fpath.write_text(content, encoding="utf-8")
                rc, out, err = self._run_cli(["--fe-csv", str(fpath)])
                self.assertEqual(rc, 1, f"{fname} should fail closed with RC=1; err={err}")
                payload = json.loads(out)
                self.assertFalse(payload["fe_audit"]["passed"], f"{fname} must report passed=False")

        # Also test explicit object-dtype Series (pandas 2.x NaN/None behavior)
        for bad_ids in ([np.nan, "L2", "L3"], [np.nan, None, "L3"], [" ", "   ", "L3"]):
            df_obj = pd.DataFrame(
                {
                    "id": pd.Series(bad_ids, dtype=object),
                    "dg": [-8.5, -7.2, -9.1],
                    "unc": [0.4, 0.5, 0.3],
                }
            )
            res = ma.audit_free_energy_submission(df_obj, "id", "dg", "unc")
            self.assertFalse(res["passed"])

    def test_12_gate2_invalid_pools_and_truth_schemas_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pools_p = root / "pools.json"
            truth_p = root / "truth.json"

            bad_schema_cases = [
                ({"q1": [["A", 0.9], ["B", 0.5]]}, {"q1": "A"}, "Invalid pools schema"),
                ({"q1": [{"id": "A", "score": 0.9}]}, {"q1": "A"}, "Invalid pools schema"),
                ({"q1": "ABC"}, {"q1": "A"}, "Invalid pools schema"),
                ({"q1": ["A", ""]}, {"q1": "A"}, "Invalid pools schema"),
                ({"q1": ["A", "B"]}, {"q1": ["A"]}, "Invalid truth schema"),
                ({"q1": ["A", "B"]}, {"other_query": "A"}, "share no common query IDs"),
            ]
            for pools_obj, truth_obj, expected_err in bad_schema_cases:
                pools_p.write_text(json.dumps(pools_obj), encoding="utf-8")
                truth_p.write_text(json.dumps(truth_obj), encoding="utf-8")
                rc, out, err = self._run_cli(["--pools-json", str(pools_p), "--truth-json", str(truth_p)])
                self.assertEqual(rc, 2, f"Expected RC=2 for {pools_obj}; got rc={rc}, out={out}")
                self.assertEqual(out, "")
                self.assertIn(expected_err, err)

            # Valid string schema with zero truth matches across pools must fail audit (passed=False, RC=1)
            pools_p.write_text(json.dumps({"q1": ["cand_x", "cand_y"], "q2": ["cand_z"]}), encoding="utf-8")
            truth_p.write_text(json.dumps({"q1": "cand_a", "q2": "cand_b"}), encoding="utf-8")
            rc_zero, out_zero, _ = self._run_cli(["--pools-json", str(pools_p), "--truth-json", str(truth_p)])
            self.assertEqual(rc_zero, 1)
            self.assertFalse(json.loads(out_zero)["ranking_bias_audit"]["passed"])

    def test_13_pose_overflowed_or_truncated_atom_lines_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            overflow_pdb = root / "overflow.pdb"
            overflow_pdb.write_text(
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
                "HETATM    2  C1  LIG A 999    ********   0.000   0.000  1.00 20.00           C\n"
                "HETATM    3  C2  LIG A 999       3.500   0.000   0.000  1.00 20.00           C\n",
                encoding="utf-8",
            )
            rc_ov, out_ov, _ = self._run_cli(["--pose-archive", str(overflow_pdb)])
            self.assertEqual(rc_ov, 1)
            rep_ov = json.loads(out_ov)["pose_audit"]
            self.assertFalse(rep_ov["passed"])
            self.assertEqual(rep_ov["empty_or_invalid_count"], 1)

            trunc_pdb = root / "truncated.pdb"
            trunc_pdb.write_text(
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
                "HETATM    2  C1  LIG A 999       0.500   0.000\n"
                "HETATM    3  C2  LIG A 999       3.500   0.000   0.000  1.00 20.00           C\n",
                encoding="utf-8",
            )
            rc_tr, out_tr, _ = self._run_cli(["--pose-archive", str(trunc_pdb)])
            self.assertEqual(rc_tr, 1)
            rep_tr = json.loads(out_tr)["pose_audit"]
            self.assertFalse(rep_tr["passed"])
            self.assertEqual(rep_tr["empty_or_invalid_count"], 1)

    def test_14_readme_minimal_examples_execute_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pools_p = root / "pools.json"
            truth_p = root / "truth.json"
            pools_p.write_text(
                json.dumps(
                    {
                        "Q1": ["cand_b", "cand_a", "cand_c"],
                        "Q2": ["cand_d", "cand_e", "cand_f"],
                        "Q3": ["cand_i", "cand_g", "cand_h"],
                    }
                ),
                encoding="utf-8",
            )
            truth_p.write_text(json.dumps({"Q1": "cand_a", "Q2": "cand_f", "Q3": "cand_g"}), encoding="utf-8")

            pose_p = root / "pose.pdb"
            pose_p.write_text(
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
                "HETATM    2  C1  LIG A 999       3.500   0.000   0.000  1.00 20.00           C\n",
                encoding="utf-8",
            )

            fe_p = root / "predictions.csv"
            fe_p.write_text("ligand_id,dg_kcal,unc_kcal\nL1,-8.5,0.4\nL2,-9.2,0.5\nL3,-7.8,0.3\n", encoding="utf-8")
            ed_p = root / "edges.csv"
            ed_p.write_text("src,dst,ddg\nL1,L2,-0.7\nL2,L3,1.4\nL1,L3,0.7\n", encoding="utf-8")

            grp_p = root / "env_predictions.csv"
            grp_p.write_text(
                "env,y_true,y_pred\n"
                "E1,1.0,1.1\nE1,2.0,1.9\nE1,3.0,3.1\n"
                "E2,1.2,1.1\nE2,2.1,2.2\nE2,3.2,3.0\n",
                encoding="utf-8",
            )

            rc, out, err = self._run_cli(
                [
                    "--pools-json",
                    str(pools_p),
                    "--truth-json",
                    str(truth_p),
                    "--pose-archive",
                    str(pose_p),
                    "--fe-csv",
                    str(fe_p),
                    "--edges-csv",
                    str(ed_p),
                    "--grouped-csv",
                    str(grp_p),
                ]
            )
            self.assertEqual(rc, 0, err)
            report = json.loads(out)
            for key in ("ranking_bias_audit", "pose_audit", "fe_audit", "grouped_variance_audit"):
                self.assertTrue(report[key]["passed"], f"{key} failed: {report[key]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
