# -*- coding: utf-8 -*-
"""End-to-end runnable demo for the HyperGCL components on Disease-NC.

Trains a plain 2-layer GCN encoder on the Disease node-classification
benchmark (official facebookresearch/hgcn release files, shipped under
``data/disease_nc/``) and compares three heads:

    euclidean      linear classifier on the raw encoder output z
    normclip       HyperGCL implicit-hyperbolic head: z -> proj(z, c)
                   (norm-clip onto the Poincare ball) -> logmap0 -> linear
    normclip_iso   normclip + lambda_iso * isotropy_loss on the tangent
                   features (the Gaussian-isotropy anti-collapse regularizer)

Everything is self-contained: torch + numpy + scipy only, CPU is fine
(~1-2 s per run). Model selection is by validation accuracy; the split is
the HGCN Disease-NC protocol (random 30/10/60 per seed).

    python run_disease_nc.py                 # 3 arms x 5 seeds, summary table
    python run_disease_nc.py --arms normclip_iso --seeds 0
    python run_disease_nc.py --lambda_iso 0.03 --epochs 500
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from hypergcl_components import proj, logmap0, isotropy_loss

ARMS = ["euclidean", "normclip", "normclip_iso"]


# ---------------------------------------------------------------------------
# Data: official HGCN-release disease_nc files, loaded exactly like the
# original load_synthetic_data (node ids mapped in edge-appearance order).
# ---------------------------------------------------------------------------

def load_disease_nc(root):
    root = Path(root)
    object_to_idx, edges = {}, []
    with open(root / "disease_nc.edges.csv", "r") as f:
        for line in f:
            line = line.rstrip()
            if not line:
                continue
            n1, n2 = line.split(",")
            for n in (n1, n2):
                if n not in object_to_idx:
                    object_to_idx[n] = len(object_to_idx)
            edges.append((object_to_idx[n1], object_to_idx[n2]))
    n = len(object_to_idx)

    adj = sp.coo_matrix(
        (np.ones(len(edges)), ([i for i, _ in edges], [j for _, j in edges])),
        shape=(n, n))
    adj = adj + adj.T                      # symmetrize
    adj.data[:] = 1.0
    adj = adj + sp.eye(n)                  # self-loops
    deg = np.asarray(adj.sum(1)).flatten()
    d_inv_sqrt = sp.diags(1.0 / np.sqrt(deg))
    a_hat = d_inv_sqrt @ adj @ d_inv_sqrt  # D^-1/2 (A+I) D^-1/2

    feats = sp.load_npz(root / "disease_nc.feats.npz")
    feats = torch.from_numpy(np.asarray(feats.todense(), dtype=np.float32))
    labels = torch.from_numpy(np.load(root / "disease_nc.labels.npy")).long().squeeze()
    coo = sp.coo_matrix(a_hat)
    a_hat = torch.sparse_coo_tensor(
        np.vstack([coo.row, coo.col]), coo.data.astype(np.float32),
        (n, n)).coalesce()
    return a_hat, feats, labels


def split_30_10_60(n, seed):
    """HGCN Disease-NC protocol: random 30% train / 10% val / 60% test."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_train, n_val = int(0.30 * n), int(0.10 * n)
    tr = torch.from_numpy(perm[:n_train].copy()).long()
    va = torch.from_numpy(perm[n_train:n_train + n_val].copy()).long()
    te = torch.from_numpy(perm[n_train + n_val:].copy()).long()
    return tr, va, te


# ---------------------------------------------------------------------------
# Model: 2-layer GCN encoder + one of the three heads
# ---------------------------------------------------------------------------

class GCNEncoder(nn.Module):
    def __init__(self, d_in, d_hid, d_out, dropout):
        super().__init__()
        self.w1 = nn.Linear(d_in, d_hid)
        self.w2 = nn.Linear(d_hid, d_out)
        self.dropout = dropout

    def forward(self, a_hat, x):
        h = torch.sparse.mm(a_hat, self.w1(x))
        h = F.dropout(F.relu(h), self.dropout, self.training)
        return torch.sparse.mm(a_hat, self.w2(h))


def run_one(arm, a_hat, feats, labels, idx, args, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va, te = idx
    n_cls = int(labels.max()) + 1
    enc = GCNEncoder(feats.shape[1], args.hidden, args.dim, args.dropout).to(device)
    clf = nn.Linear(args.dim, n_cls).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(clf.parameters()),
                           lr=args.lr, weight_decay=args.weight_decay)

    def embed():
        z = enc(a_hat, feats)
        if arm == "euclidean":
            return z, None
        tan = logmap0(proj(z, args.c), args.c)   # the HyperGCL head
        return tan, tan

    best_val, best_test = -1.0, 0.0
    for _ in range(args.epochs):
        enc.train(); clf.train()
        opt.zero_grad()
        rep, tan = embed()
        loss = F.cross_entropy(clf(rep)[tr], labels[tr])
        if arm == "normclip_iso":
            loss = loss + args.lambda_iso * isotropy_loss(tan)
        loss.backward()
        opt.step()

        enc.eval(); clf.eval()
        with torch.no_grad():
            rep, _ = embed()
            pred = clf(rep).argmax(1)
            v = (pred[va] == labels[va]).float().mean().item()
            if v > best_val:
                best_val = v
                best_test = (pred[te] == labels[te]).float().mean().item()
    return best_test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/disease_nc")
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--c", type=float, default=1.0, help="ball curvature")
    p.add_argument("--lambda_iso", type=float, default=0.1,
                   help="weight of the Gaussian-isotropy regularizer")
    p.add_argument("--device", default="cpu", help="cpu or cuda:0")
    p.add_argument("--out_csv", default="", help="optional per-run CSV dump")
    args = p.parse_args()

    device = torch.device(args.device)
    a_hat, feats, labels = load_disease_nc(args.data)
    a_hat, feats, labels = a_hat.to(device), feats.to(device), labels.to(device)
    print(f"disease_nc: N={feats.shape[0]}, p={feats.shape[1]}, "
          f"classes={int(labels.max()) + 1}, device={device}")

    rows = []
    for arm in args.arms:
        accs = []
        for s in args.seeds:
            idx = split_30_10_60(feats.shape[0], s)
            acc = run_one(arm, a_hat, feats, labels,
                          [i.to(device) for i in idx], args, s, device)
            accs.append(acc)
            rows.append({"arm": arm, "seed": s, "test_acc": acc})
            print(f"  {arm:<13} seed {s}: test acc {100 * acc:.2f}")
        a = 100 * np.array(accs)
        std = f"{a.std(ddof=1):.2f}" if len(a) > 1 else "n/a"
        print(f"{arm:<15} {a.mean():.2f} +- {std}  (n={len(accs)} seeds)\n")

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["arm", "seed", "test_acc"])
            w.writeheader(); w.writerows(rows)
        print(f"per-run results -> {args.out_csv}")


if __name__ == "__main__":
    main()
