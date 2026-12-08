#!/usr/bin/env python3
"""Run CARLA's stock NuRec replay example with our runtime adaptations.

The CARLA install stays exactly as shipped (CARLA_0.9.16.tar.gz). Everything
we need to change is applied here, at import time, before calling the stock
example_nurec_replay_save_images.main():

1. nurec_render_service: target nvcr.io/nvidia/nre/nre-ga:26.04 instead of
   CARLA's bundled nvidia-nurec-grpc:0.2.0 (NuRec v25.7.9), which can't load
   'free-pose-calib' scenes from car2sim_6cam.yaml. nre-ga's CLI needs the
   explicit 'serve-grpc' subcommand, NGC_API_KEY in the container, and
   --enable-editing-actors (otherwise it rejects CARLA's DynamicObject updates).
   Its Python bytecode is cached in a per-image Docker volume, which halves
   the server's startup.
2. NurecScenario._read_xodr_from_nurec: our training config produces no
   map.xodr, so synthesize one: a wide road following the recorded ego path
   and its elevation (trajectory_xodr.py). It is the physical ground the ego
   drives on once the example enables physics; camera images still come from
   NuRec. (A bundled town lies elsewhere, so the ego fell through the floor.)
3. Scenario: newer NRE exports use 'sequence_timestamp_interval_us'
   {start, stop} in data_info.json instead of the 'pose-range' schema the
   example expects; normalize it.
4. carla.Client timeout: 60s is too short for generate_opendrive_world() to
   generate the world on a cold CarlaUE4; use at least 180s.
5. PygameDisplay.setImage: the stock display thread shows at most one image
   per ~10 ms and its 10-slot queue blocks when full, which throttled the
   whole replay to the display. Make it non-blocking, dropping the oldest
   queued frame (saving images is unaffected; it happens in the callback).
6. Timing: log replay speed and NuRec render cost every simulated second.
   NUREC_CAMERA_FPS (optional) caps the NuRec camera rate (stock: 30).
7. Cameras: read camera_config.yaml (here, or NUREC_CAMERA_CONFIG) instead of
   the stock carla_example_camera_config.yaml, whose cameras all reference the
   Hyperion rig's camera_front_wide_120fov. Its `recorded: true` entries render
   a recorded camera with the scene's own calibration and mounting.
8. NurecScenario._set_physics_on_actors: it is meant to handle each queued
   actor once, but its trimming keeps the last one queued forever. With no
   object tracks that is the ego, so once trajectory following turns its
   physics on, it is still teleported onto the recorded pose every tick;
   PhysX keeps pushing it out of the road without the velocity ever being
   reset, until it tips nose-up. Drop actors once handled.
9. utils' CARLA <-> scenario pose conversions: mat_to_carla_transform swaps
   pitch and roll, and undo_carla_coordinate_transform inverts both, so a
   nose-up CARLA ego rendered nose-down cameras. Both are the y-mirror
   S @ M @ S (S = diag(1, -1, 1)); identical to stock for yaw-only poses.

Env: CARLA_ROOT (required). Arguments are passed through to the example.
"""

import logging
import math
import os
import subprocess
import queue
import sys
import threading
import time
import types
import zipfile

# Don't drop __pycache__ into the CARLA tree.
sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
CARLA_ROOT = os.environ["CARLA_ROOT"]
NUREC_EXAMPLE_DIR = os.path.join(CARLA_ROOT, "PythonAPI", "examples", "nvidia", "nurec")
GENERATED_DIR = os.path.join(HERE, "_generated")
MIN_CLIENT_TIMEOUT_S = 180.0
CAMERA_CONFIG = os.getenv("NUREC_CAMERA_CONFIG", os.path.join(HERE, "camera_config.yaml"))

if not os.path.isdir(os.path.join(GENERATED_DIR, "nre", "grpc", "protos")):
    sys.exit(f"gRPC stubs missing; run: python {HERE}/build_protos.py {CARLA_ROOT}")

# Generated stubs first so they shadow CARLA's ungenerated nre.grpc.protos.
sys.path[:0] = [GENERATED_DIR, NUREC_EXAMPLE_DIR, HERE]
# The example reads carla_example_camera_config.yaml relative to cwd.
os.chdir(NUREC_EXAMPLE_DIR)

import carla  # noqa: E402
import numpy as np  # noqa: E402
import nurec_render_service  # noqa: E402
import nurec_integration  # noqa: E402
import scenario  # noqa: E402
import simple_trajectory_follower  # noqa: E402
import track  # noqa: E402
import utils  # noqa: E402
import example_nurec_replay_save_images as example  # noqa: E402
import pygame_display  # noqa: E402
from trajectory_xodr import build_xodr  # noqa: E402

logger = logging.getLogger(__name__)


# --- 1. render service docker command ---------------------------------------
def _pycache_volume(image):
    # One volume per image ID, not tag: the image's sources all carry the same
    # fixed Bazel mtime, so bytecode from another image could pass as fresh.
    image_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return f"nurec-pycache-{image_id.split(':')[-1][:12]}"


def _adapt_nurec_server_cmd(cmd):
    if not (isinstance(cmd, list) and cmd[:2] == ["docker", "run"] and "--artifact-glob" in cmd):
        return cmd
    cmd = list(cmd)
    image = cmd[cmd.index("--artifact-glob") - 1]
    cmd.insert(cmd.index("--artifact-glob"), "serve-grpc")
    cmd[2:2] = [
        "--env", f"NGC_API_KEY={os.getenv('NGC_API_KEY', '')}",
        # nre-ga ships no .pyc, so each fresh --rm container byte-compiles
        # ~7000 modules before serving (~12 s -> ~6 s once this volume is warm).
        "--env", "PYTHONPYCACHEPREFIX=/pycache",
        "--volume", f"{_pycache_volume(image)}:/pycache",
    ]
    cmd.append("--enable-editing-actors")
    return cmd


class _Subprocess(types.ModuleType):
    def __getattr__(self, name):
        return getattr(subprocess, name)

    @staticmethod
    def Popen(cmd, *args, **kwargs):
        return subprocess.Popen(_adapt_nurec_server_cmd(cmd), *args, **kwargs)


nurec_render_service.subprocess = _Subprocess("subprocess")

# NurecScenario defaults to reuse_container=True, which leaves the server
# container running after exit and later reattaches to any container serving
# the same USDZ, regardless of the flags it was started with. Always start
# (and stop) our own so the adapted command above is what actually runs.
_orig_nurec_scenario_init = nurec_integration.NurecScenario.__init__
_orig_service_start = nurec_render_service.NuRecRenderService.start


def _nurec_scenario_init(self, *args, **kwargs):
    kwargs["reuse_container"] = False
    _orig_nurec_scenario_init(self, *args, **kwargs)


def _service_start(self):
    # Stock start() only clears leftover NuRec_* containers of this image when
    # reusing; without that, a stale one would still hold the server port.
    self._kill_old_nurec_containers()
    return _orig_service_start(self)


nurec_integration.NurecScenario.__init__ = _nurec_scenario_init
nurec_render_service.NuRecRenderService.start = _service_start


# --- 2. map.xodr fallback ----------------------------------------------------
_orig_read_xodr = nurec_integration.NurecScenario._read_xodr_from_nurec


def _read_xodr_with_fallback(self, nurec_file):
    with zipfile.ZipFile(nurec_file) as zf:
        if "map.xodr" in zf.namelist():
            return _orig_read_xodr(self, nurec_file)
    xodr, length = build_xodr(scenario.Scenario(nurec_file).ego_poses)
    logger.warning(
        f"map.xodr not found in {nurec_file}; using a synthesized {length:.0f} m "
        f"road along the recorded ego path as world/actor-physics ground."
    )
    return xodr


nurec_integration.NurecScenario._read_xodr_from_nurec = _read_xodr_with_fallback


# --- 3. data_info.json schema ------------------------------------------------
# Scenario.__init__ reads metadata["pose-range"] right after loading, so
# normalize at load time (it looks extract_json_from_usdz up as a module global).
_orig_extract_json = scenario.extract_json_from_usdz


def _extract_json_normalized(usdz_file, json_files):
    json_array = _orig_extract_json(usdz_file, json_files)
    md = json_array.get("data_info.json")
    if md is not None and "pose-range" not in md and "sequence_timestamp_interval_us" in md:
        interval = md["sequence_timestamp_interval_us"]
        md["pose-range"] = {
            "start-timestamp_us": interval["start"],
            "end-timestamp_us": interval["stop"],
        }
    return json_array


scenario.extract_json_from_usdz = _extract_json_normalized


# --- 8. physics hand-off -----------------------------------------------------
_orig_set_physics_on_actors = nurec_integration.NurecScenario._set_physics_on_actors


def _set_physics_on_actors_once(self):
    handled = list(self.actors_to_disable_physics)
    _orig_set_physics_on_actors(self)
    self.actors_to_disable_physics = [a for a in self.actors_to_disable_physics if a not in handled]


nurec_integration.NurecScenario._set_physics_on_actors = _set_physics_on_actors_once


# --- 9. pose conversions -----------------------------------------------------
_MIRROR_Y = np.diag([1.0, -1.0, 1.0, 1.0])


def _undo_carla_coordinate_transform(transform):
    return _MIRROR_Y @ np.asarray(transform).reshape(4, 4) @ _MIRROR_Y


def _mat_to_carla_transform(mat):
    m = _MIRROR_Y @ np.asarray(mat) @ _MIRROR_Y
    return carla.Transform(
        carla.Location(x=m[0, 3], y=m[1, 3], z=m[2, 3]),
        carla.Rotation(
            pitch=math.degrees(math.asin(np.clip(m[2, 0], -1.0, 1.0))),
            yaw=math.degrees(math.atan2(m[1, 0], m[0, 0])),
            roll=math.degrees(math.atan2(-m[2, 1], m[2, 2])),
        ),
    )


# Each module bound its own name at import (from utils import ...).
for _mod in (utils, nurec_integration, simple_trajectory_follower, track):
    if hasattr(_mod, "undo_carla_coordinate_transform"):
        _mod.undo_carla_coordinate_transform = _undo_carla_coordinate_transform
    if hasattr(_mod, "mat_to_carla_transform"):
        _mod.mat_to_carla_transform = _mat_to_carla_transform


# --- 4. client timeout -------------------------------------------------------
class _Client(carla.Client):
    def set_timeout(self, seconds):
        super().set_timeout(max(seconds, MIN_CLIENT_TIMEOUT_S))


class _Carla(types.ModuleType):
    Client = _Client

    def __getattr__(self, name):
        return getattr(carla, name)


example.carla = _Carla("carla")


# --- 5. non-blocking display -------------------------------------------------
def _set_image_latest(self, image, dims=(1, 1), pose=(0, 0)):
    while True:
        try:
            self.image_queue.put_nowait((image, dims, pose))
            return
        except queue.Full:
            try:
                self.image_queue.get_nowait()
            except queue.Empty:
                pass


pygame_display.PygameDisplay.setImage = _set_image_latest


# --- 6. timing / camera rate ------------------------------------------------
_stats_lock = threading.Lock()
_stats = {"renders": 0, "render_s": 0.0, "ticks": 0, "tick_s": 0.0, "wall0": None, "sim0": None}
_orig_renderer_render = nurec_integration.NurecRenderer.render
_orig_scenario_tick = nurec_integration.NurecScenario.tick
_orig_add_camera = nurec_integration.NurecScenario.add_camera


def _timed_render(self, *args, **kwargs):
    t0 = time.perf_counter()
    try:
        return _orig_renderer_render(self, *args, **kwargs)
    finally:
        with _stats_lock:
            _stats["renders"] += 1
            _stats["render_s"] += time.perf_counter() - t0


def _timed_tick(self):
    t0 = time.perf_counter()
    _orig_scenario_tick(self)
    now, sim = time.perf_counter(), self.seconds_since_start()
    with _stats_lock:
        if _stats["wall0"] is None:
            _stats["wall0"], _stats["sim0"] = now, sim
            return
        _stats["ticks"] += 1
        _stats["tick_s"] += now - t0
        sim_dt, wall_dt = sim - _stats["sim0"], now - _stats["wall0"]
        if sim_dt < 1.0:
            return
        n = _stats["renders"]
        logger.info(
            f"replay speed {sim_dt / wall_dt:.2f}x real time | "
            f"{_stats['ticks'] / wall_dt:.1f} ticks/s, "
            f"{_stats['tick_s'] / _stats['ticks'] * 1000:.0f} ms/world.tick | "
            f"NuRec {n / wall_dt:.1f} renders/s, "
            f"{(_stats['render_s'] / n * 1000) if n else 0:.0f} ms/render, "
            f"{_stats['render_s'] / wall_dt * 100:.0f}% of wall time in render calls"
        )
        _stats.update(renders=0, render_s=0.0, ticks=0, tick_s=0.0, wall0=now, sim0=sim)


def _add_camera(self, camera_spec, *args, **kwargs):
    # --- 7. a `recorded: true` camera_config.yaml entry: pass add_camera() the
    # logical id instead, so it uses that camera's own intrinsics and T_sensor_rig
    # from the scene (the example always passes a dict plus a transform).
    if isinstance(camera_spec, dict) and camera_spec.get("recorded"):
        kwargs["resolution_ratio"] = camera_spec.get("resolution_ratio", 0.25)
        kwargs.pop("transform", None)
        camera_spec = camera_spec["logical_id"]
    cap = os.getenv("NUREC_CAMERA_FPS")
    if cap:
        kwargs["framerate"] = min(kwargs.get("framerate", 10), float(cap))
    return _orig_add_camera(self, camera_spec, *args, **kwargs)


nurec_integration.NurecRenderer.render = _timed_render
nurec_integration.NurecScenario.tick = _timed_tick
nurec_integration.NurecScenario.add_camera = _add_camera


# --- 7. camera config --------------------------------------------------------
# The example opens carla_example_camera_config.yaml relative to cwd (CARLA's
# example dir, which other relative reads there also need), so redirect just
# that one file via the module's own open().
def _open_camera_config(file, *args, **kwargs):
    if file == "carla_example_camera_config.yaml":
        file = CAMERA_CONFIG
    return open(file, *args, **kwargs)


example.open = _open_camera_config


if __name__ == "__main__":
    sys.argv[0] = example.__file__
    example.main()
    # libcarla aborts ("terminate called without an active exception") while
    # the interpreter tears down its client threads, after the replay is done
    # and the NuRec container is stopped. Skip teardown so the run exits 0.
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
