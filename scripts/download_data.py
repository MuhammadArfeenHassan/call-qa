"""Download ASAPP's ABCD dataset (MIT license, about 42 MB) into data/."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from callqa.data import download  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    download(ap.parse_args().data_dir)
    print("Done.")
