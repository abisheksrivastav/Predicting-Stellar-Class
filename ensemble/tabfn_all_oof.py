#!/usr/bin/env python
"""Compatibility wrapper for the TabPFN all-OOF ensemble.

The main implementation is `tabpfn_all_oof.py`. This wrapper exists because
some notes and commands use the shorter `tabfn` spelling.
"""

from tabpfn_all_oof import main


if __name__ == "__main__":
    main()
