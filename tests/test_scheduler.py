from datetime import UTC, datetime, timedelta

from ppe_detection.jobs import read_json, write_json
from ppe_detection.scheduler import RETRY_SECONDS, Schedule, next_slot, tick


def test_next_slot_respects_the_configured_local_timezone():
    schedule = Schedule()
    expected = datetime(2026, 12, 5, 22, tzinfo=UTC)
    assert next_slot(schedule, datetime(2026, 12, 2, tzinfo=UTC)) == expected
    assert next_slot(schedule, expected) == expected + timedelta(weeks=1)


def test_scheduler_defers_once_when_busy_and_collapses_missed_checks(workspace):
    path = workspace.root / "scheduler.json"
    moment = datetime(2026, 12, 20, tzinfo=UTC)
    tick(workspace, moment)
    state = read_json(path)
    state["next_due"] = (moment - timedelta(weeks=3)).isoformat()
    write_json(path, state)

    with workspace.lock():
        tick(workspace, moment)
        tick(workspace, moment + timedelta(seconds=1))
    state = read_json(path)
    assert [event["event"] for event in state["history"]] == ["busy"]
    assert datetime.fromisoformat(state["retry_at"]) == moment + timedelta(seconds=RETRY_SECONDS)

    retry = datetime.fromisoformat(state["retry_at"])
    tick(workspace, retry)
    state = read_json(path)
    assert [event["event"] for event in state["history"]] == ["insufficient", "busy"]
    assert datetime.fromisoformat(state["next_due"]) > retry
    assert "retry_at" not in state
