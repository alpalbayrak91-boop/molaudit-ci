import unittest
import numpy as np
import pandas as pd
import molaudit_ci as ma

class TestMolAuditCI(unittest.TestCase):
    def test_split_leakage(self):
        self.assertFalse(ma.audit_chemical_split_leakage(["CC(=O)CC(=O)C"], ["CC(O)=CC(=O)C"])["passed"])
        self.assertTrue(ma.audit_chemical_split_leakage(["c1ccccc1CCN"], ["CC1CCCCC1C(=O)O"])["passed"])

    def test_ranking_bias(self):
        pools = {f"Q{i}": [f"T{i}"] + [f"D{i}_{j}" for j in range(25)] for i in range(30)}
        truth = {f"Q{i}": f"T{i}" for i in range(30)}
        self.assertFalse(ma.audit_candidate_pool_ranking_bias(pools, truth)["passed"])

    def test_free_energy_cycle_closure(self):
        df = pd.DataFrame({"id": ["A", "B"], "smi": ["C", "CC"], "dg": [-8.5, -9.2], "unc": [0.6, 0.7]})
        ed = pd.DataFrame({"a": ["A"], "b": ["B"], "ddg": [-0.7]})
        self.assertTrue(ma.audit_free_energy_submission(df, "id", "dg", "unc", ed, "ddg")["passed"])

if __name__ == "__main__":
    unittest.main()
