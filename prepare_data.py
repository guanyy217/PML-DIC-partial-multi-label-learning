"""Build the exact Birds examples from the public OpenML source and frozen additions."""
import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import arff

DATA = Path(__file__).parent / "data"
URL = "https://openml.org/data/v1/download/4644181/birds.arff"
SHA256 = "13a6cc4a9ac0f100b607277c06a0d1b79d222f710f2ac1640024301cbd7a900d"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arff", type=Path, help="A local copy of the OpenML Birds ARFF")
    args = p.parse_args()
    if args.arff:
        raw = args.arff.read_bytes()
    else:
        with urlopen(URL, timeout=45) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Birds source file hash mismatch")
    rows, header = arff.loadarff(io.StringIO(raw.decode("utf8")))
    names = header.names()
    locations = {x.encode("ascii"): i for i, x in enumerate(header["location"][1])}
    X = np.column_stack([
        *[rows[k].astype(np.float64) for k in names[:259]],
        [locations[r] for r in rows["location"]],
    ])
    y = np.column_stack([rows[k] == b"TRUE" for k in names[260:]])
    np.save(DATA / "evaluation_labels.npy", y, allow_pickle=False)
    with np.load(DATA / "candidate_additions.npz", allow_pickle=False) as additions:
        for rate in ("100", "200"):
            S = y | additions[rate]
            np.savez_compressed(DATA / f"birds_{rate}.npz", X=X, S=S)
    print("Built the two frozen Birds inputs and separated evaluation labels.")


if __name__ == "__main__":
    main()
