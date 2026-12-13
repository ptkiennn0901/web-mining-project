"""Fetch the benchmark graph YelpChi.mat (CARE-GNN, Dou et al. 2020) into data/benchmark/.

DGL distributes it as FraudYelp.zip (the file dgl.data.FraudYelpDataset downloads).
Checks: 45,954 nodes, 6,677 fake, 32 features, and the three relation edge counts.
"""
import io
import sys
import urllib.request
import zipfile

import numpy as np
from scipy.io import loadmat

from common import DATA, MAT

URL = "https://data.dgl.ai/dataset/FraudYelp.zip"
EXPECTED = {"nodes": 45954, "fake": 6677, "features": 32,
            "net_rur": 49315, "net_rtr": 573616, "net_rsr": 3402743}


def check(path=MAT):
    m = loadmat(path)
    y = m["label"].ravel()
    got = {"nodes": len(y), "fake": int(y.sum()), "features": m["features"].shape[1]}
    for r in ("net_rur", "net_rtr", "net_rsr"):
        A = m[r].tocsr()
        got[r] = int((A.nnz - A.diagonal().astype(bool).sum()) // 2)
    bad = {k: (got[k], v) for k, v in EXPECTED.items() if got[k] != v}
    if bad:
        sys.exit(f"{path} does not match the benchmark graph: {bad}")
    print("YelpChi.mat ok:", got)


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    if not MAT.exists():
        print("downloading", URL, flush=True)
        with urllib.request.urlopen(URL) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        MAT.write_bytes(z.read("YelpChi.mat"))
    check()
