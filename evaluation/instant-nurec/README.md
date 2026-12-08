# Evaluation code for Instant NuRec

These files are additions to NVIDIA's [instant-nurec](https://github.com/NVIDIA/instant-nurec)
release at commit `9f2209e`. Nothing upstream is modified — every file here is new, so the
release stays exactly as NVIDIA published it:

```bash
git clone https://github.com/NVIDIA/instant-nurec.git
cd instant-nurec && git checkout 9f2209e
cp -r <this directory>/{instant_nurec,tests,docs,run_eval.py,score_renders.py} .
uv sync --extra render
```

Rendering needs the gsplat CUDA kernels, which the wheel does not ship for a host without
`nvcc`. `pipeline/build_gsplat_kernels.sh` builds them (gsplat 1.5.3).

## What each file does

| | |
|---|---|
| `run_eval.py` | entry point: feed-forward reconstruction, then scoring |
| `score_renders.py` | entry point: scores NuRec's `mode=val` PNGs against the same ground truth |
| `instant_nurec/evaluate/cli.py` | the command line |
| `instant_nurec/evaluate/run.py` | the reconstruct-and-score loop |
| `instant_nurec/evaluate/protocols.py` | frame sampling: held-out, chunk, STORM |
| `instant_nurec/evaluate/metrics.py` | PSNR, SSIM, AbsRel, δ₁, and their dynamic-region variants |
| `instant_nurec/evaluate/ground_truth.py` | dynamic masks, LiDAR depth projection, occlusion and ego masks |
| `instant_nurec/evaluate/dynamic.py` | rebuilds the dynamic layer the release drops |
| `instant_nurec/evaluate/render.py` | colour and depth renders, with the observed-sky cubemap |
| `instant_nurec/evaluate/report.py` | the 784×448 view, CSV/JSON output, paper reference numbers |
| `docs/evaluation.md` | the full documentation |

## Tests

```bash
uv run --no-sync --with scikit-image python -m pytest tests/test_evaluate_metrics.py
```

8 tests. `scikit-image` is not a dependency of the release, and without it the test that
checks this SSIM against `skimage`'s (to within 10⁻⁶, as STORM uses it) is skipped rather
than run — hence `--with scikit-image`.
