#!/usr/bin/env python
"""Run the named second RealMLP variant."""

import sys

from train_realmlp_pytorch import main


VARIANT_NAME = "realmlp_pytorch_2"


if __name__ == "__main__":
    if "--variants" not in sys.argv:
        sys.argv.extend(["--variants", "2"])
    main()
