The per-image statistics of the slower detectors of Table 2, as they were computed (fp32).

| script | statistics | detectors |
|---|---|---|
| `nll.py` | log-likelihood by the probability flow ODE, 64 steps of Heun's method | NLL, IC, TT |
| `complexity.py` | length of the PNG and of the JPEG2000 file | IC |
| `baselines.py` | six statistics of a deterministic 10-step encoding; the equivariance residual of the score; eigenvalues of the posterior covariance | DiffPath, GEPC, EigenScore |

`dgcore.py` loads the networks and the images for them (`$BELR_ROOT/ckpt`, `$BELR_ROOT/data/npy`, `$BELR_ROOT/ext`). The Gaussian mixtures that turn the statistics into scores, and the MSMA-type detector, are not included. AUROC and FPR95 of every pair and every detector: `../../results/comparison_500.json`.
