# Development experiments

These are the scripts behind the numbers the report quotes as measured "during
development". Their commands and parameters are as they ran, hard-coded data root
(`$HOME/semester-project`, renamed along with the project) included, because their value
is as a record of what was run rather than as something to re-run elsewhere. The pipeline
and evaluation code in the other directories is the maintained version.

| | |
|---|---|
| `run_variant.sh`, `queue_timing_runs.sh` | the 27.60 dB control and the camera-timing variants (`nurec-output/timing_*`) |
| `camera_time_offset_sweep.py` | the abandoned LiDAR-edge latency estimator; its 110 ms is why an earlier draft quoted 28.30 dB instead of the pipeline's 28.39 |
| `run_fisheye.sh`, `run_fisheye2.sh`, `run_fisheye3.sh` | camera mountings (+0.29 dB), LiDAR init (+0.60 dB) and the same on NVIDIA's clip (+2.26 dB) |
| `lens_control.py` | the mounting control on NVIDIA's factory-calibrated rig (below 0.2°) |
| `nvidia.camera_timing.yaml` | `camera_timing.py`'s result on NVIDIA's clip: −9 to +18 ms |
| `config_rs33.yaml`, `run_step2.sh`, `run_percam60k.sh` | the 33 ms readout and per-camera latency tests |
| `rekey_aux.py`, `val_summary.py` | helpers for the above |
| `radial_error.py`, `turn_psnr.py` | peripheral blur and turn ghosting, behind the qualitative remarks in the discussion |
