"""Per-image working time from the CVAT event log -> cvat_times.parquet (P3-T4).

Protocol (P0-T5 / P0-T7, I9): 50 images per job; the time of one image is the sum of the
gaps between consecutive client events while that image is on screen. Image boundaries
come from `change:frame` {from, to}; gaps longer than `pause_limit_seconds` are breaks, not
work; going back to an image adds up.

Details settled in P3-T4 (PROJECT_PLAN §13):
  * every `load:job` (job opened or reopened) starts a visit whose frame is unknown until
    the next `change:frame`, whose `from` says which image was on screen; with no later
    frame change the frame is the one shown when the previous session stopped;
  * a revisit (not the first visit of an image) shorter than `pass_through_seconds` with
    no annotation action is navigation, e.g. stepping over finished images right after
    reopening a job: it adds no time and does not count as a visit;
  * events after the job is set to "completed" (Finish the job) are ignored until the job
    is opened again;
  * an image is excluded when it is a warm-up image (`warmup`), when it is the image on
    screen at export time in a job that is not finished (`in_progress`), or when it has
    less than `skimmed_image_seconds` and no annotation action (`skimmed`).

Members run `alce cvat export-times` on their own CVAT (the raw event CSV contains e-mail
addresses and stays in their outputs/); the lead merges the per-annotator files with
`alce pilot merge-times`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd

from alce.configuration import load_configuration
from alce.pilot.package import image_id_from_packaged_file_name

# client event scopes that change annotations (CVAT 2.74.1 cvat-core EventScope)
ACTION_SCOPES = frozenset(
    {
        "draw:object",
        "paste:object",
        "copy:object",
        "propagate:object",
        "drag:object",
        "resize:object",
        "delete:object",
        "merge:objects",
        "split:objects",
        "group:objects",
        "join:objects",
        "slice:object",
        "change:attribute",
        "change:label",
        "action:undo",
        "action:redo",
    }
)
EXCLUDE_REASONS = ("warmup", "in_progress", "skimmed")
TIMES_COLUMNS = (
    "image_id",
    "annotator",
    "branch",
    "job_id",
    "active_seconds",
    "n_events",
    "n_actions",
    "n_visits",
    "start_ts",
    "end_ts",
    "excluded",
    "exclude_reason",
    "s_hat",
    "t_norm",
)
EVENT_COLUMNS = ("scope", "source", "timestamp", "job_id", "obj_name", "obj_val", "payload")


@dataclass(frozen=True)
class TimeMeasurementParameters:
    pause_limit_seconds: float
    skimmed_image_seconds: float
    pass_through_seconds: float

    @classmethod
    def from_configuration(cls) -> TimeMeasurementParameters:
        values = load_configuration("data")["pilot_time_measurement"]
        return cls(**{item.name: float(values[item.name]) for item in fields(cls)})


@dataclass(frozen=True)
class JobFrames:
    job_id: int
    start_frame: int  # task frame numbers, inclusive
    stop_frame: int
    is_completed: bool


@dataclass
class _Visit:
    frame: int | None
    session: int
    start: pd.Timestamp
    end: pd.Timestamp
    seconds: float = 0.0
    event_count: int = 0
    action_count: int = 0
    pause_count: int = 0


# --- events --------------------------------------------------------------------------------------


def read_events_csv(path: Path) -> pd.DataFrame:
    """CVAT `events/export` CSV -> only the columns needed here (drops user e-mail and names)."""
    events = pd.read_csv(path, usecols=lambda name: name in {*EVENT_COLUMNS, "duration"})
    return events


def _prepare_events(events: pd.DataFrame) -> pd.DataFrame:
    events = events.copy()
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True, format="ISO8601")
    events = events[events["job_id"].notna()]
    events["job_id"] = events["job_id"].astype(float).astype(int)
    return events


def _payload(value: object) -> dict:
    if isinstance(value, str) and value:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {}
    return {}


def _job_frame(frame: int, job: JobFrames) -> int:
    """Task frame number of `frame` (absolute, or relative to the job start)."""
    if job.start_frame <= frame <= job.stop_frame:
        return frame
    if 0 <= frame <= job.stop_frame - job.start_frame:
        return frame + job.start_frame
    raise ValueError(f"job {job.job_id}: frame {frame} outside {job.start_frame}-{job.stop_frame}")


def _job_visits(job_events: pd.DataFrame, job: JobFrames, pause_limit: float) -> list[_Visit]:
    """Split one job's events into visits (one per image on screen), crediting each gap
    between consecutive client events to the visit current at the start of the gap."""
    is_completion = (
        job_events["source"].eq("server")
        & job_events["scope"].eq("update:job")
        & job_events["obj_name"].eq("state")
        & job_events["obj_val"].eq("completed")
    )
    stream = job_events[job_events["source"].eq("client") | is_completion].copy()
    stream["is_completion"] = is_completion.loc[stream.index]
    stream = stream.sort_values("timestamp", kind="stable")

    visits: list[_Visit] = []
    current: _Visit | None = None
    session = 0
    rows = list(stream.itertuples(index=False))
    for position, row in enumerate(rows):
        if row.scope == "load:job" and not row.is_completion:
            session += 1
            current = _Visit(None, session, row.timestamp, row.timestamp)
            visits.append(current)
        elif current is None:
            continue  # before the job is opened, or after it was finished
        elif row.is_completion:
            current.end = row.timestamp
            current = None
            continue
        elif row.scope == "change:frame":
            payload = _payload(row.payload)
            if current.frame is None and "from" in payload:
                current.frame = _job_frame(int(payload["from"]), job)
            current.end = row.timestamp
            current = _Visit(
                _job_frame(int(payload["to"]), job), session, row.timestamp, row.timestamp
            )
            visits.append(current)
        elif row.scope in ACTION_SCOPES:
            current.action_count += 1
        current.event_count += 1
        current.end = row.timestamp
        if position + 1 < len(rows):
            gap = (rows[position + 1].timestamp - row.timestamp).total_seconds()
            if gap <= pause_limit:
                current.seconds += gap
                current.end = rows[position + 1].timestamp
            else:
                current.pause_count += 1

    # visits opened by load:job and never followed by a frame change: the image shown
    # when the previous session stopped (or the job's first image)
    last_frame = job.start_frame
    for visit in visits:
        if visit.frame is None:
            visit.frame = last_frame
        last_frame = visit.frame
    return visits


def compute_frame_times(
    events: pd.DataFrame, jobs: Sequence[JobFrames], parameters: TimeMeasurementParameters
) -> pd.DataFrame:
    """One row per (job_id, frame) that was on screen: active_seconds, n_events,
    n_actions, n_visits, start_ts, end_ts, is_on_screen (last image of an unfinished job)."""
    events = _prepare_events(events)
    records = []
    for job in jobs:
        visits = _job_visits(
            events[events["job_id"] == job.job_id], job, parameters.pause_limit_seconds
        )
        seen: set[int] = set()
        kept = []
        for visit in visits:
            is_revisit = visit.frame in seen
            seen.add(visit.frame)
            if (
                is_revisit
                and visit.action_count == 0
                and visit.seconds < parameters.pass_through_seconds
            ):
                continue
            kept.append(visit)
        on_screen_frame = None if job.is_completed or not visits else visits[-1].frame
        for frame in sorted({visit.frame for visit in kept}):
            frame_visits = [visit for visit in kept if visit.frame == frame]
            records.append(
                {
                    "job_id": job.job_id,
                    "frame": frame,
                    "active_seconds": sum(visit.seconds for visit in frame_visits),
                    "n_events": sum(visit.event_count for visit in frame_visits),
                    "n_actions": sum(visit.action_count for visit in frame_visits),
                    "n_visits": len(frame_visits),
                    "n_pauses": sum(visit.pause_count for visit in frame_visits),
                    "start_ts": min(visit.start for visit in frame_visits),
                    "end_ts": max(visit.end for visit in frame_visits),
                    "is_on_screen": frame == on_screen_frame,
                }
            )
    columns = [
        "job_id",
        "frame",
        "active_seconds",
        "n_events",
        "n_actions",
        "n_visits",
        "n_pauses",
        "start_ts",
        "end_ts",
        "is_on_screen",
    ]
    return pd.DataFrame.from_records(records, columns=columns)


# --- per-image table -----------------------------------------------------------------------------


def _exclude_reason(row, task_kind: str, parameters: TimeMeasurementParameters) -> str | None:
    if task_kind == "warmup":
        return "warmup"
    if row.is_on_screen:
        return "in_progress"
    if row.n_actions == 0 and row.active_seconds < parameters.skimmed_image_seconds:
        return "skimmed"
    return None


def build_times_table(
    frame_times: pd.DataFrame,
    frame_file_names: Mapping[int, str],
    manifest_rows: pd.DataFrame,
    annotator: str,
    task_kind: str,
    parameters: TimeMeasurementParameters,
) -> pd.DataFrame:
    """cvat_times rows (§7) for one task. `frame_file_names`: task frame -> packaged file
    name "<order>_<image_id>.jpg"; `manifest_rows`: this annotator's manifest rows."""
    rows = manifest_rows[manifest_rows["annotator"] == annotator]
    if task_kind == "warmup":
        rows = rows[rows["split"] == "warmup"]
    else:
        rows = rows[(rows["split"] != "warmup") & (rows["branch"] == task_kind)]
    branch_by_image = dict(zip(rows["image_id"], rows["branch"], strict=True))

    records = []
    for row in frame_times.itertuples(index=False):
        image_id = image_id_from_packaged_file_name(frame_file_names[int(row.frame)])
        if image_id not in branch_by_image:
            raise ValueError(
                f"{image_id} ({task_kind}) is not in the manifest rows of '{annotator}'"
            )
        reason = _exclude_reason(row, task_kind, parameters)
        records.append(
            {
                "image_id": image_id,
                "annotator": annotator,
                "branch": branch_by_image[image_id],
                "job_id": int(row.job_id),
                "active_seconds": float(row.active_seconds),
                "n_events": int(row.n_events),
                "n_actions": int(row.n_actions),
                "n_visits": int(row.n_visits),
                "start_ts": row.start_ts,
                "end_ts": row.end_ts,
                "excluded": reason is not None,
                "exclude_reason": reason,
                "s_hat": None,  # P3-T6 (normalize.py)
                "t_norm": None,
            }
        )
    table = pd.DataFrame.from_records(records, columns=list(TIMES_COLUMNS))
    for column in ("start_ts", "end_ts"):
        table[column] = pd.to_datetime(table[column], utc=True).dt.floor("ms")
    table["s_hat"] = table["s_hat"].astype("float64")
    table["t_norm"] = table["t_norm"].astype("float64")
    table["exclude_reason"] = table["exclude_reason"].astype("object")
    return table


def merge_annotator_times(tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate per-annotator exports; each annotator may appear in one file only."""
    seen: dict[str, int] = {}
    for position, table in enumerate(tables):
        for annotator in set(table["annotator"]):
            if annotator in seen:
                raise ValueError(
                    f"annotator '{annotator}' appears in files {seen[annotator]} and {position}"
                )
            seen[annotator] = position
    merged = pd.concat(list(tables), ignore_index=True)
    return merged.sort_values(["annotator", "branch", "start_ts"], kind="stable").reset_index(
        drop=True
    )


def summarize_times(table: pd.DataFrame) -> str:
    lines = [
        f"  {'annotator':<10}{'branch':<9}{'images':>7}{'kept':>6}{'skimmed':>9}"
        f"{'in_progress':>13}{'warmup':>8}{'median s':>10}{'total min':>11}"
    ]
    for (annotator, branch), rows in table.groupby(["annotator", "branch"]):
        kept = rows[~rows["excluded"]]
        reasons = rows["exclude_reason"].value_counts()
        median = kept["active_seconds"].median() if len(kept) else float("nan")
        lines.append(
            f"  {annotator:<10}{branch:<9}{len(rows):>7}{len(kept):>6}"
            f"{reasons.get('skimmed', 0):>9}{reasons.get('in_progress', 0):>13}"
            f"{reasons.get('warmup', 0):>8}{median:>10.1f}"
            f"{kept['active_seconds'].sum() / 60:>11.1f}"
        )
    return "\n".join(lines)


# --- CVAT ----------------------------------------------------------------------------------------


def download_task_events(client, task_id: int, destination: Path) -> Path:
    """`POST /api/events/export?task_id=` -> CSV (contains e-mails: keep it local)."""
    from cvat_sdk.core.downloading import Downloader

    request_id = client.api_client.events_api.create_export(task_id=task_id)[0].rq_id
    request, _ = client.wait_for_completion(request_id, status_check_period=2)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    Downloader(client).download_file(request.result_url, destination)
    return destination


def describe_task(task) -> tuple[list[JobFrames], dict[int, str]]:
    jobs = [
        JobFrames(
            job_id=int(job.id),
            start_frame=int(job.start_frame),
            stop_frame=int(job.stop_frame),
            is_completed=str(job.state) == "completed",
        )
        for job in sorted(task.get_jobs(), key=lambda job: job.start_frame)
    ]
    frame_file_names = {
        index: Path(frame.name).name for index, frame in enumerate(task.get_meta().frames)
    }
    return jobs, frame_file_names


def working_seconds_by_job(events: pd.DataFrame) -> dict[int, float]:
    """CVAT's own `send:working_time` per job (seconds), for a cross-check."""
    events = _prepare_events(events)
    working = events[events["scope"] == "send:working_time"]
    return (working.groupby("job_id")["duration"].sum() / 1000.0).to_dict()
