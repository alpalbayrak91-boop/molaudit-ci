import ast
import pathlib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
REQUIRED = [
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    ".github/ISSUE_TEMPLATE.md",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/feature_request.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/workflows/ci.yml",
]


class TestMolAuditCommunityHealthAndCI(unittest.TestCase):
    def test_01_required_files_exist(self):
        missing = [r for r in REQUIRED if not (REPO_ROOT / r).is_file() or (REPO_ROOT / r).stat().st_size < 40]
        self.assertEqual(missing, [], f"Missing community/CI files: {missing}")

    def test_02_new_files_zero_0x24(self):
        offenders = [r for r in REQUIRED[2:] if (REPO_ROOT / r).is_file() and 0x24 in (REPO_ROOT / r).read_bytes()]
        self.assertEqual(offenders, [], f"Forbidden 0x24 byte in: {offenders}")

    def test_03_zero_bare_assert_in_verifier(self):
        for test_file in sorted((REPO_ROOT / "tests").glob("test_*.py")):
            tree = ast.parse(test_file.read_text(encoding="utf-8"))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Bare assert in {test_file.name}: {asserts}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
