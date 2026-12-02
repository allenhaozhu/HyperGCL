# HyperGCL components -- runnable package

Component-level re-implementation of two pieces of **HyperGCL**
(Zhang et al., KDD 2025; arXiv:2310.18209), plus an end-to-end demo that
trains them on the Disease node-classification benchmark. Self-contained:
no external codebase, no config system, three pip packages, one command.

## Quick start

```
pip install torch numpy scipy
python run_disease_nc.py
```

Runs in ~30 s on CPU (no GPU needed). Expected output (5 seeds, exact
numbers vary slightly by platform):

```
disease_nc: N=1044, p=1000, classes=2, device=cpu
euclidean       84.31 +- 2.26  (n=5 seeds)
normclip        88.36 +- 1.91  (n=5 seeds)
normclip_iso    86.57 +- 1.75  (n=5 seeds)
```

## What is in here

| file | content |
|---|---|
| `hypergcl_components.py` | the two HyperGCL components + stabilized Poincare ops (torch only). `python hypergcl_components.py` runs a 2-second unit smoke test. |
| `run_disease_nc.py` | end-to-end demo: 2-layer GCN encoder on Disease-NC, three heads compared over 5 seeds. |
| `data/disease_nc/` | official facebookresearch/hgcn release files (edges.csv / feats.npz / labels.npy), loaded with the original node-ordering convention. |

## The two components

1. **Norm-clip implicit-hyperbolic parameterization** (`proj`): the encoder
   stays fully Euclidean; its output z is treated as a Poincare-ball point
   by clipping only at the boundary (identity in the interior, so gradients
   stay clean). Downstream scoring / classification happens in hyperbolic
   geometry via `logmap0` / `dist`.
2. **Gaussian-isotropy anti-collapse regularizer** (`isotropy_loss`): pulls
   the tangent-space feature distribution toward an isotropic zero-mean
   Gaussian, D(Sigma, mu) = -1/2 logdet(Sigma) + 1/2 (tr(Sigma) - d) + ||mu||^2.

Typical wiring (what the demo does):

```python
z_h  = proj(z, c)          # norm-clip onto the ball
tan  = logmap0(z_h, c)     # tangent space at the origin
loss = task_loss + lam * isotropy_loss(tan)
```

## The demo's three arms

| arm | head |
|---|---|
| `euclidean` | linear classifier on raw z (baseline) |
| `normclip` | z -> proj -> logmap0 -> linear (HyperGCL parameterization) |
| `normclip_iso` | normclip + `--lambda_iso` (default 0.1) x isotropy_loss |

Protocol: HGCN Disease-NC split (random 30/10/60 per seed), model selection
by validation accuracy, mean +- std over `--seeds` (default 0-4).

Useful knobs: `--lambda_iso`, `--c` (ball curvature), `--dim`, `--epochs`,
`--device cuda:0`, `--out_csv results.csv`, `--arms normclip_iso`.

## Scope note (please read)

This is a **component-level re-implementation from the paper**, not the
official HyperGCL codebase, and the demo is a *supervised* NC probe chosen
so the package runs anywhere in seconds. In HyperGCL the isotropy term is
an anti-collapse device for *contrastive* training; in a small supervised
demo it demonstrates mechanics rather than a performance win -- as the
numbers above show, `normclip`
helps on Disease while adding `iso` is roughly neutral. Published HyperGCL
numbers (e.g. Disease 88.16 +- 0.76 in their Table 2) come from their own
full pipeline and are not reproduced by this demo.
