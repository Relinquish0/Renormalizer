# -*- coding: utf-8 -*-

import argparse

from holstein1111_g_common import run_multiset, run_singleset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("multiset", "singleset"))
    args = parser.parse_args()

    if args.mode == "multiset":
        run_multiset()
    else:
        run_singleset()


if __name__ == "__main__":
    main()
