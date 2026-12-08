"""Context/target frame protocols used by the paper's evaluations.

``storm`` (paper Tab. 1, Waymo): the protocol of STORM that the paper follows.
The clip is cut into non-overlapping 2 s windows of 20 frames at 10 Hz; frames
0, 5, 10 and 15 are the context, the other 16 are the held-out targets, and RGB
metrics are computed at 240x160. Each window is reconstructed on its own.

``chunk`` (paper Tab. 2 / Fig. 7, internal data): the release profile's own
chunking (18 context frames per camera, at most 0.75 s apart), chunks merged
with frustum ownership, and every source frame inside the context time span that
is not a context frame is a held-out target. The paper does not spell this
protocol out; it mirrors how the paper's rendering loss samples "held-out views
uniformly within the context time window".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from instant_nurec.datasets.instantnurec_ncore import NCoreInstantNuRecDataset
from instant_nurec.datasets.samplers import SampledSensorFrameIdxs, get_closest_frame_index
from instant_nurec.utils.types import HalfClosedInterval, RigTrajectories


ProtocolName = Literal["storm", "chunk"]


@dataclass(frozen=True, slots=True)
class StormWindow:
    window_frames: int = 20
    rate_hz: float = 10.0
    context_offsets: tuple[int, ...] = (0, 5, 10, 15)

    @property
    def frame_period_us(self) -> float:
        return 1e6 / self.rate_hz

    @property
    def window_us(self) -> float:
        return self.window_frames * self.frame_period_us

    @property
    def target_offsets(self) -> tuple[int, ...]:
        return tuple(k for k in range(self.window_frames) if k not in self.context_offsets)

    def n_windows(self, start_us: int, end_us: int) -> int:
        """Number of complete windows whose last frame lies inside [start_us, end_us]."""

        last_frame_us = (self.window_frames - 1) * self.frame_period_us
        if end_us - start_us < last_frame_us:
            return 0
        return int((end_us - start_us - last_frame_us) // self.window_us) + 1


def camera_time_span(
    camera_frame_timestamps_us: dict[str, np.ndarray],
    time_intervals: list[HalfClosedInterval],
) -> tuple[int, int]:
    """Span covered by the rig poses and every camera's frames."""

    start = max(
        min(interval.start for interval in time_intervals),
        max(int(ts.min()) for ts in camera_frame_timestamps_us.values()),
    )
    end = min(
        max(interval.end for interval in time_intervals),
        min(int(ts.max()) for ts in camera_frame_timestamps_us.values()),
    )
    return start, end


class StormWindowFrameBatchSampler:
    """Samples the context frames of window ``sample_idx`` (one window per model input)."""

    def __init__(self, window: StormWindow, n_samples_per_sequence: int) -> None:
        self.window = window
        self.n_samples_per_sequence = n_samples_per_sequence
        self.n_frames_per_sample = len(window.context_offsets)

    def sample_frame_batch(
        self,
        sample_idx: int,
        camera_frame_timestamps_us: dict[str, np.ndarray],
        time_intervals: list[HalfClosedInterval],
    ) -> SampledSensorFrameIdxs:
        start, end = camera_time_span(camera_frame_timestamps_us, time_intervals)
        if sample_idx >= self.window.n_windows(start, end):
            return {}
        t0 = start + sample_idx * self.window.window_us
        reference_us = [int(t0 + k * self.window.frame_period_us) for k in self.window.context_offsets]
        return {
            camera_id: [get_closest_frame_index(timestamps, t) for t in reference_us]
            for camera_id, timestamps in camera_frame_timestamps_us.items()
        }


class StormWindowNCoreDataset(NCoreInstantNuRecDataset):
    """NCore dataset whose chunks are STORM windows instead of the adaptive chunks."""

    def __init__(self, *args, window: StormWindow, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.window = window

    def _build_frame_batch_sampler(self) -> StormWindowFrameBatchSampler:  # type: ignore[override]
        return StormWindowFrameBatchSampler(self.window, self.num_samples_per_sequence)


def context_frame_indices(rig: RigTrajectories, camera_id: str, source_end_timestamps_us: np.ndarray) -> list[int]:
    """Source frame indices of a camera's context frames, matched by END timestamp."""

    indices: set[int] = set()
    for trajectory in rig.rig_trajectories:
        stamps = trajectory.cameras_frame_timestamps_us.get(camera_id)
        if stamps is None:
            continue
        for end_us in stamps[:, 1].cpu().numpy().tolist():
            idx = get_closest_frame_index(source_end_timestamps_us, int(end_us))
            if int(source_end_timestamps_us[idx]) != int(end_us):
                raise ValueError(f"Context frame at {end_us} us of {camera_id} is not a source frame")
            indices.add(idx)
    return sorted(indices)


def chunk_target_indices(context_indices: list[int], stride: int = 1) -> list[int]:
    """Every ``stride``-th non-context source frame inside the context span."""

    context = set(context_indices)
    span = range(min(context_indices), max(context_indices) + 1)
    return [idx for idx in span if idx not in context][::stride]


def storm_target_indices(
    window: StormWindow,
    context_indices: list[int],
    source_end_timestamps_us: np.ndarray,
) -> list[int]:
    """The window's non-context frames, anchored at the camera's first context frame."""

    t0 = int(source_end_timestamps_us[min(context_indices)])
    context = set(context_indices)
    targets = {
        get_closest_frame_index(source_end_timestamps_us, int(t0 + k * window.frame_period_us))
        for k in window.target_offsets
    }
    return sorted(targets - context)
