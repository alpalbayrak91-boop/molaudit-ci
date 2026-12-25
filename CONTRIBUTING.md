# Contributing to molaudit-ci

Thank you for contributing to `molaudit-ci`.

## Local Verification
```bash
pip install rdkit numpy pandas
python3 -m unittest test_molaudit_ci.py -v
python3 -B -O -W error -m unittest discover -s tests -v
```

## License
All contributions are licensed under the MIT License in `LICENSE`.
