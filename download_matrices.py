#!/usr/bin/env python3
"""Download the 7 representative SuiteSparse matrices from the paper.

Usage: python download_matrices.py [--dir <target_dir>]
"""

import os, sys, tarfile, argparse
from urllib.request import urlretrieve

MATRICES = {
    "af_shell10":   "Schenk_AFE",
    "audikw_1":     "Janna",
    "Geo_1438":     "Janna",
    "gsm_106857":   "Dziekonski",
    "Serena":       "Janna",
    "Long_Coup_dt0":"Janna",
    "SiO2":         "PARSEC",
}

BASE_URL = "https://suitesparse-collection-website.herokuapp.com/MM"


def download_one(name, group, target_dir):
    out_dir = os.path.join(target_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    mtx_path = os.path.join(out_dir, f"{name}.mtx")
    if os.path.exists(mtx_path):
        print(f"  {name}: already exists, skip")
        return

    url = f"{BASE_URL}/{group}/{name}.tar.gz"
    tar_path = os.path.join(out_dir, f"{name}.tar.gz")
    print(f"  {name}: downloading {url} ...")
    try:
        urlretrieve(url, tar_path)
    except Exception as e:
        print(f"    ERROR: {e}")
        return

    with tarfile.open(tar_path) as tar:
        # find the .mtx file inside
        mtx_member = None
        for member in tar.getmembers():
            bn = os.path.basename(member.name)
            if bn.endswith(".mtx"):
                mtx_member = member
                break
        if mtx_member is None:
            print(f"    WARNING: no .mtx found in archive")
            os.remove(tar_path)
            return
        tar.extract(mtx_member, out_dir)
        # move to expected location: <out_dir>/<name>/<name>.mtx
        extracted = os.path.join(out_dir, mtx_member.name)
        if extracted != mtx_path:
            os.rename(extracted, mtx_path)

    os.remove(tar_path)
    print(f"    -> {mtx_path}")


def main():
    parser = argparse.ArgumentParser(description="Download 7 representative SuiteSparse matrices")
    parser.add_argument("--dir", default="matrix", help="target directory (default: matrix)")
    args = parser.parse_args()

    print(f"Downloading {len(MATRICES)} matrices to {args.dir}/ ...")
    for name, group in MATRICES.items():
        download_one(name, group, args.dir)
    print("Done.")


if __name__ == "__main__":
    main()
