# Report analyses

One-off analyses behind facts and numbers in the project report that are not part of the evaluation pipeline. They were run on 2 Dec 2026 from session scratch directories and moved here on 4 Dec 2026.
- Scripts that existed as files are byte-for-byte copies.
- `dump_frames.py`, `grab_jpegs.py`, `jpeg_quality.py`, `gop_position.py`, `lidar_metadata.py`, `nvidia_rig_intrinsics.py` and `probe_h264.sh` ran as inline commands; their text is exactly what ran.
- `outputs/*.txt` is what each one printed at the time.
- `mcapsum.py`, `route.py` and `trajcheck2.py` were re-run from here on 4 Dec and reproduce their outputs exactly.

The bag readers parse the MCAP file directly (no ROS or `mcap` package needed) and have the bag path hard-coded. They write their files into the current directory, so run them from a scratch directory.

| Script | Report statement | Run as | Output |
|---|---|---|---|
| `mcapsum.py` | Tab. `sensor-rig`: topics and rates (cameras 30 Hz, GNSS 30 Hz) | `python3 mcapsum.py LongPath8mpsFinal_0.mcap` | `mcapsum.txt` |
| `extract.py` | Tab. `sensor-rig`: "H.264 at 6–9 Mbit/s" | `python3 extract.py <bag> 120 150 /cameras/front/image_compressed,/cameras/left/image_compressed,/cameras/rear/image_compressed,/cameras/right/image_compressed` (writes `<cam>.h264`) | `extract_bitrates.txt` |
| `probe_h264.sh` | 4.2.1: "a keyframe every 250 frames" (P-frames only) | `bash probe_h264.sh` next to `front.h264` from `extract.py` | `probe_h264.txt`, `front_frames.csv` |
| `idr.py` | Same, over the whole bag | `python3 idr.py` | `idr.txt`, `front_idr.json` |
| `gop_position.py` | 6.1: "held-out PSNR does not vary with a frame's position in the 250-frame group of pictures" | `~/anaconda3/bin/python gop_position.py` next to `front_idr.json`; reads `nurec-output/heldout_longpath_*/eval/pa-front/per_frame.csv` | `gop_position.txt` |
| `dump_frames.py` | Input to `codec_floor.sh`: front-camera JPEGs of the 120 s LongPath clip (`lp_frames/`) and NVIDIA's clip (`nv_frames/`) | `python3 dump_frames.py` | |
| `codec_floor.sh` | 6.1: "re-encoding the decoded LongPath frames at the bag's bitrate leaves them at about 46 dB" (45.96 dB at 784×448, 42.64 dB at full resolution) | `./codec_floor.sh lp_frames 8.7M` (and `nv_frames`); needs ffmpeg with libx264 | `codec_floor.txt`, `*_8.7M_{full,small}.log` |
| `grab_jpegs.py`, `jpeg_quality.py` | Tab. `sensor-rig`: JPEG quality 95 (ros2ncore) vs 93 (NVIDIA), estimated from the luma quantisation table | `python3 grab_jpegs.py && python3 jpeg_quality.py` | `jpeg_quality.txt` (`grab_jpegs.txt` withheld, see below) |
| `dump.py` | Raw rig metadata (`/tf_static`, LiDAR metadata, GNSS status, `/rosout`) for the next row | `python3 dump.py /robot_description,/tf_static,/lidar_top/metadata,/lidar_side/metadata,/gnss/esf_status,/vehicle/state,/gnss/fix 4` and `python3 dump.py /rosout 69` | `msg_*.bin`, `schema_*.txt` (not kept; rerun) |
| `lidar_metadata.py` | Tab. `sensor-rig`: OS2-128 with beams from −10.4° to +11.4° at 10 Hz; OS1-16 | `python3 lidar_metadata.py` next to `dump.py`'s output | `lidar_metadata.txt` |
| `nvidia_rig_intrinsics.py` | Tab. `sensor-rig`, NVIDIA column: camera models, LiDAR from −25.0° to +14.5° | `python3 nvidia_rig_intrinsics.py` from `~/semester-project` | `nvidia_rig_intrinsics.txt` |
| `acq.py` | 4.2.2: median speed 4.3 m/s, capped at 8 m/s, 1.5 km (1532 m), path following on from 1.9 s to 330.7 s | `python3 acq.py` | `acq.txt` |
| `route.py` | 4.2.2: turning faster than 10°/s for a quarter of the drive, up to 21°/s | `python3 route.py` | `route.txt` (its first two lines are the recording's start and end in local time, from a `python3 -c` run alongside) |
| `trajcheck.py`, `trajcheck2.py` | 4.3.2: the LiDAR trajectory "differs from the GNSS track by 12–29 cm RMS within a clip and by about 3 m over the whole loop" | `~/anaconda3/bin/python trajcheck2.py` (needs numpy) | `trajcheck2.txt` |
| `clip_turns.py` | 5.3.3: "neither speed nor turning explains the ranking" (corr(PSNR, share of turning) 0.23, corr(PSNR, speed) −0.07) | `ros2ncore/.venv/bin/python clip_turns.py` | `clip_turns.txt` |

Notes:
- `trajcheck.py` compares the trajectory with the GNSS positions directly. `trajcheck2.py` first moves the trajectory to the GNSS antenna (lever arm from `/tf_static`), and the report's numbers come from it. Both shift the GNSS stamps by the 155 ms latency that `lidar_odometry.py` estimated.
- `clip_turns.py` reads NuRec's own val metrics of the LiDAR-initialised held-out runs (full image, no crop), not the scores from `score_renders.py`.
- Two numbers in Tab. `sensor-rig` were worked out by hand from these outputs:
  - **16.6 vs 14.7 px/°.** NVIDIA's front camera has 0.00105 rad/px at the centre, which is 952 px/rad. The NAPlab lens model has 841.45 px/rad.
  - **11 m to the nearest road.** The lowest beam points 10.42° down, and the LiDAR's height above the road comes from `/tf_static`.
- **Licence:** files derived from NVIDIA's clip fall under its licence, so they are **not in this repository**.
  Absent entirely: `nv_frames_8.7M_{full,small}.log`, `nvidia_rig_intrinsics.txt` and `grab_jpegs.txt`
  (an intermediate extraction log; the quality figures it leads to are in `jpeg_quality.txt`). Redacted:
  `codec_floor.txt` and `jpeg_quality.txt` carry a comment line where their NVIDIA rows were. The scripts
  that produce all of them are here, so anyone with the clip can regenerate them, and the values the report
  quotes are in the report itself.

The two Instant NuRec runs that also existed only as manual commands are in the parent directory: `render_figure_inputs.sh` (the Instant NuRec renders in Fig. `renders`) and `nvidia_chunk_eval.sh` (the NVIDIA chunk-protocol row).

---

**Note on paths.** These are one-off analyses, kept with the outputs they produced, so the
commands and parameters are as they ran. The only change is the data root's directory name,
updated to `/home/tryger/semester-project` when the project was renamed. Point them at your
own data root before re-running any of them; the maintained evaluation drivers one directory
up take `$WORK` from the environment instead.
