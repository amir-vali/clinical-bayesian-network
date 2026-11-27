# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Convert weighted CSV files to CPBayes instances in the first EM stage (without TLC)."""

import argparse
from _external_tools import build_instances


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe_dir", required=True)
    parser.add_argument("--exe_type", choices=("aic", "bic"), default="aic")
    args = parser.parse_args()
    build_instances(args.exe_dir, with_tlc=False, score=args.exe_type)


if __name__ == "__main__":
    main()
