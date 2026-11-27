# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Run the CPBayes solver for all instances in an experiment folder."""

import argparse
from _external_tools import solve_instances


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe_dir", required=True)
    args = parser.parse_args()
    solve_instances(args.exe_dir)


if __name__ == "__main__":
    main()
