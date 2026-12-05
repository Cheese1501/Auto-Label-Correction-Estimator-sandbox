"""P3-T4: per-image active seconds from the CVAT event log (no CVAT server needed)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from alce.data import schemas
from alce.pilot.export_times import (
    JobFrames,
    TimeMeasurementParameters,
    build_times_table,
    compute_frame_times,
    merge_annotator_times,
    read_events_csv,
)

PARAMETERS = TimeMeasurementParameters(
    pause_limit_seconds=60.0, skimmed_image_seconds=3.0, pass_through_seconds=3.0
)
START = datetime(2026, 12, 7, 9, 0, 0, tzinfo=UTC)


class EventLog:
    """Builds a CVAT-like event table: one client event per call, `seconds` after start."""

    def __init__(self, job_id: int = 7) -> None:
        self.job_id = job_id
        self.rows: list[dict] = []

    def add(self, seconds: float, scope: str, source: str = "client", **fields) -> "EventLog":
        payload = fields.pop("payload", {})
        self.rows.append(
            {
                "scope": scope,
                "source": source,
                "timestamp": START + timedelta(seconds=seconds),
                "job_id": fields.pop("job_id", self.job_id),
                "obj_name": fields.pop("obj_name", None),
                "obj_val": fields.pop("obj_val", None),
                "payload": json.dumps({**payload, "is_active": True}),
            }
        )
        return self

    def frame(self, seconds: float, source_frame: int, target_frame: int) -> "EventLog":
        return self.add(
            seconds,
            "change:frame",
            payload={
                "from": source_frame,
                "to": target_frame,
                "step": target_frame - source_frame,
            },
        )

    def completed(self, seconds: float) -> "EventLog":
        return self.add(
            seconds, "update:job", source="server", obj_name="state", obj_val="completed"
        )

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def _seconds_by_frame(frame_times: pd.DataFrame) -> dict[int, float]:
    return {
        int(frame): round(float(seconds), 3)
        for frame, seconds in zip(frame_times["frame"], frame_times["active_seconds"], strict=True)
    }


def test_time_is_credited_to_the_frame_on_screen_and_pauses_are_dropped():
    log = (
        EventLog()
        .add(0, "load:job")
        .add(4, "draw:object")
        .add(10, "save:job")
        .frame(12, 0, 1)
        .add(20, "resize:object")
        .add(100, "zoom:image")  # 80 s without events: a pause, not work
        .add(105, "save:job")
        .frame(106, 1, 2)
        .add(110, "zoom:image")
    )
    job = JobFrames(job_id=7, start_frame=0, stop_frame=9, is_completed=False)
    frame_times = compute_frame_times(log.table(), [job], PARAMETERS)
    assert _seconds_by_frame(frame_times) == {0: 12.0, 1: 14.0, 2: 4.0}
    frame_1 = frame_times.set_index("frame").loc[1]
    assert frame_1["n_actions"] == 1
    assert frame_1["n_visits"] == 1


def test_returning_to_a_frame_adds_up():
    log = (
        EventLog()
        .add(0, "load:job")
        .add(5, "draw:object")
        .frame(10, 0, 1)
        .add(15, "drag:object")
        .frame(20, 1, 0)  # back to fix something
        .add(25, "delete:object")
        .frame(30, 0, 1)
        .add(36, "save:job")
    )
    job = JobFrames(job_id=7, start_frame=0, stop_frame=9, is_completed=False)
    frame_times = compute_frame_times(log.table(), [job], PARAMETERS).set_index("frame")
    assert frame_times.loc[0, "active_seconds"] == pytest.approx(20.0)
    assert frame_times.loc[1, "active_seconds"] == pytest.approx(16.0)
    assert frame_times.loc[0, "n_visits"] == 2
    assert frame_times.loc[0, "n_actions"] == 2


def test_reopened_job_skips_short_passes_over_finished_frames():
    log = (
        EventLog()
        .add(0, "load:job")
        .add(5, "draw:object")
        .frame(10, 0, 1)
        .add(15, "draw:object")
        .frame(20, 1, 2)
        .add(30, "draw:object")  # stops mid-job; frame 2 is finished, saved
        .add(32, "save:job")
        # next session, an hour later: CVAT opens on frame 0, member steps forward with F
        .add(3600, "load:job")
        .frame(3601, 0, 1)
        .frame(3601.5, 1, 2)
        .frame(3602, 2, 3)
        .add(3610, "draw:object")
        .add(3640, "save:job")
    )
    job = JobFrames(job_id=7, start_frame=0, stop_frame=9, is_completed=False)
    frame_times = compute_frame_times(log.table(), [job], PARAMETERS).set_index("frame")
    assert frame_times.loc[0, "active_seconds"] == pytest.approx(10.0)
    assert frame_times.loc[1, "active_seconds"] == pytest.approx(10.0)
    assert frame_times.loc[2, "active_seconds"] == pytest.approx(12.0)
    assert frame_times.loc[3, "active_seconds"] == pytest.approx(38.0)
    assert frame_times.loc[0, "n_visits"] == 1  # the 1 s pass after reopening is not a visit


def test_reopened_job_resolves_the_opening_frame_from_the_next_frame_change():
    log = (
        EventLog()
        .add(0, "load:job")
        .add(5, "draw:object")
        .frame(10, 0, 1)
        .add(12, "save:job")
        # reopen: CVAT shows frame 1 directly (unknown until the next change:frame)
        .add(1000, "load:job")
        .add(1010, "draw:object")
        .frame(1020, 1, 2)
        .add(1025, "save:job")
    )
    job = JobFrames(job_id=7, start_frame=0, stop_frame=9, is_completed=False)
    frame_times = compute_frame_times(log.table(), [job], PARAMETERS)
    assert _seconds_by_frame(frame_times) == {0: 10.0, 1: 22.0, 2: 5.0}


def test_relative_frame_numbers_are_mapped_into_the_job_range():
    log = EventLog(job_id=8).add(0, "load:job").frame(10, 0, 1).add(15, "draw:object")
    job = JobFrames(job_id=8, start_frame=50, stop_frame=99, is_completed=False)
    frame_times = compute_frame_times(log.table(), [job], PARAMETERS)
    assert _seconds_by_frame(frame_times) == {50: 10.0, 51: 5.0}


def test_events_after_finishing_the_job_are_ignored_until_it_is_reopened():
    log = (
        EventLog()
        .add(0, "load:job")
        .add(5, "draw:object")
        .add(8, "click:element")  # Menu -> Finish the job
        .completed(9)
        .add(20, "zoom:image")  # still on the page after finishing
        .add(40, "zoom:image")
    )
    job = JobFrames(job_id=7, start_frame=0, stop_frame=9, is_completed=True)
    frame_times = compute_frame_times(log.table(), [job], PARAMETERS)
    assert _seconds_by_frame(frame_times) == {0: 9.0}


def test_events_of_other_jobs_do_not_leak_in():
    log = EventLog().add(0, "load:job").add(5, "draw:object").frame(10, 0, 1).add(14, "save:job")
    log.add(2, "draw:object", job_id=99)  # another job
    frame_times = compute_frame_times(
        log.table(),
        [JobFrames(job_id=7, start_frame=0, stop_frame=9, is_completed=False)],
        PARAMETERS,
    )
    assert _seconds_by_frame(frame_times) == {0: 10.0, 1: 4.0}
    assert set(frame_times["job_id"]) == {7}


def _manifest_rows(kind: str) -> pd.DataFrame:
    split = "warmup" if kind == "warmup" else "pilot_train"
    branch = "manual" if kind == "manual" else "correct"
    return pd.DataFrame(
        {
            "image_id": ["image-a", "image-b", "image-c"],
            "branch": branch,
            "annotator": "hieu",
            "order": [1, 2, 3],
            "is_double": False,
            "is_both_branch": False,
            "split": split,
        }
    )


FILE_NAMES = {0: "0001_image-a.jpg", 1: "0002_image-b.jpg", 2: "0003_image-c.jpg"}


def _three_frame_log() -> EventLog:
    return (
        EventLog()
        .add(0, "load:job")
        .add(20, "draw:object")
        .frame(30, 0, 1)  # frame 1: 2 s, nothing changed -> skimmed
        .frame(32, 1, 2)
        .add(33, "delete:object")  # frame 2: short but edited -> kept
        .add(34, "save:job")
    )


def test_times_table_flags_skimmed_and_in_progress_images():
    job = JobFrames(job_id=7, start_frame=0, stop_frame=2, is_completed=False)
    frame_times = compute_frame_times(_three_frame_log().table(), [job], PARAMETERS)
    table = build_times_table(
        frame_times, FILE_NAMES, _manifest_rows("correct"), "hieu", "correct", PARAMETERS
    ).set_index("image_id")
    assert table.loc["image-a", "active_seconds"] == pytest.approx(30.0)
    assert not table.loc["image-a", "excluded"]
    assert table.loc["image-b", "exclude_reason"] == "skimmed"
    # job not finished: the image on screen at export time may be incomplete
    assert table.loc["image-c", "exclude_reason"] == "in_progress"
    assert table["branch"].eq("correct").all()
    assert table["s_hat"].isna().all()


def test_times_table_keeps_short_edited_images_of_finished_jobs():
    job = JobFrames(job_id=7, start_frame=0, stop_frame=2, is_completed=True)
    frame_times = compute_frame_times(_three_frame_log().table(), [job], PARAMETERS)
    table = build_times_table(
        frame_times, FILE_NAMES, _manifest_rows("manual"), "hieu", "manual", PARAMETERS
    ).set_index("image_id")
    assert not table.loc["image-c", "excluded"]
    assert table.loc["image-c", "n_actions"] == 1
    assert table["branch"].eq("manual").all()


def test_warmup_images_are_always_excluded():
    job = JobFrames(job_id=7, start_frame=0, stop_frame=2, is_completed=True)
    frame_times = compute_frame_times(_three_frame_log().table(), [job], PARAMETERS)
    table = build_times_table(
        frame_times, FILE_NAMES, _manifest_rows("warmup"), "hieu", "warmup", PARAMETERS
    )
    assert table["exclude_reason"].eq("warmup").all()


def test_times_table_round_trips_through_the_schema(tmp_path):
    job = JobFrames(job_id=7, start_frame=0, stop_frame=2, is_completed=False)
    frame_times = compute_frame_times(_three_frame_log().table(), [job], PARAMETERS)
    table = build_times_table(
        frame_times, FILE_NAMES, _manifest_rows("correct"), "hieu", "correct", PARAMETERS
    )
    path = tmp_path / "cvat_times.parquet"
    schemas.write_parquet(
        schemas.pandas_to_table(table, schemas.CVAT_TIMES_SCHEMA), path, schemas.CVAT_TIMES_SCHEMA
    )
    read_back = schemas.read_parquet(path, schemas.CVAT_TIMES_SCHEMA).to_pandas()
    assert len(read_back) == 3
    assert read_back["start_ts"].dt.tz is not None


def test_schema_rejects_excluded_without_reason():
    job = JobFrames(job_id=7, start_frame=0, stop_frame=2, is_completed=True)
    frame_times = compute_frame_times(_three_frame_log().table(), [job], PARAMETERS)
    table = build_times_table(
        frame_times, FILE_NAMES, _manifest_rows("correct"), "hieu", "correct", PARAMETERS
    )
    table.loc[0, "excluded"] = True
    with pytest.raises(ValueError, match="exclude_reason"):
        schemas.validate_table(
            schemas.pandas_to_table(table, schemas.CVAT_TIMES_SCHEMA), schemas.CVAT_TIMES_SCHEMA
        )


def test_image_missing_from_the_manifest_is_an_error():
    job = JobFrames(job_id=7, start_frame=0, stop_frame=2, is_completed=True)
    frame_times = compute_frame_times(_three_frame_log().table(), [job], PARAMETERS)
    with pytest.raises(ValueError, match="manifest"):
        build_times_table(
            frame_times,
            {**FILE_NAMES, 2: "0003_unknown.jpg"},
            _manifest_rows("correct"),
            "hieu",
            "correct",
            PARAMETERS,
        )


def test_merge_rejects_the_same_annotator_twice():
    job = JobFrames(job_id=7, start_frame=0, stop_frame=2, is_completed=True)
    frame_times = compute_frame_times(_three_frame_log().table(), [job], PARAMETERS)
    table = build_times_table(
        frame_times, FILE_NAMES, _manifest_rows("correct"), "hieu", "correct", PARAMETERS
    )
    assert len(merge_annotator_times([table])) == 3
    with pytest.raises(ValueError, match="hieu"):
        merge_annotator_times([table, table])


SPIKE_EVENTS = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "spikes"
    / "alce-spike-s4-10-per-job_events.csv"
)


@pytest.mark.slow
def test_spike_job_matches_cvat_working_time():
    """Spike S4 job (10 images, real CVAT 2.74.1 log): per-image sum = CVAT working_time."""
    if not SPIKE_EVENTS.is_file():
        pytest.skip("spike S4 event log not present")
    events = read_events_csv(SPIKE_EVENTS)
    job_ids = sorted({int(job_id) for job_id in events["job_id"].dropna()})
    jobs = [JobFrames(job_id, 0, 9, is_completed=True) for job_id in job_ids]
    frame_times = compute_frame_times(events, jobs, PARAMETERS)
    working_seconds = events.loc[events["scope"] == "send:working_time", "duration"].sum() / 1000
    assert sorted(frame_times["frame"]) == list(range(10))
    assert frame_times["active_seconds"].sum() == pytest.approx(working_seconds, rel=0.02)
