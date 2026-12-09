#!/usr/bin/env python3
"""
Run validation suite for the double-helix model.

Checks:
- Band structure at high-symmetry points
- Hermiticity and symmetries
- Commutation relations
- Current operator comparison
- 60-orbital cell validation
- k-mesh convergence
"""
import sys
sys.path.insert(0, '/home/dcordova/double_helix')

from double_helix.validation import run_all_validations


def main():
    run_all_validations()


if __name__ == '__main__':
    main()