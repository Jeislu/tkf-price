"""只使用临时官方文本日志验证战局状态，禁止依赖游戏或网络。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tkf_price.overlay.eft_log_watcher import EftLogMapWatcher, parse_map_from_log_line


def _log(root: Path, text: str = "", *, session: str = "log_2026.12.14_11-00-00") -> Path:
    directory = root / session
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "2026.12.14_11-00-00 application_000.log"
    path.write_text(text, encoding="utf-8")
    return path


def _append(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(text)


def test_history_selects_map_without_authorizing_automatic_actions(tmp_path: Path) -> None:
    path = _log(tmp_path, "info|Location: bigmap, raidId: first\n")
    watcher = EftLogMapWatcher(str(tmp_path))
    assert not watcher.primed and not watcher.in_raid and not watcher.live_raid
    assert watcher.raid_serial == 0 and watcher.last_map is None

    event = watcher.poll()
    assert event is not None and event.spec.category_zh == "海关"
    assert watcher.primed and watcher.in_raid and not watcher.live_raid
    assert watcher.raid_serial == 1 and watcher.last_map == event.spec
    assert watcher.poll() is None and watcher.prime() is None

    # 首次同图加载可选图，只有本次新写入的开局行可以触发定位。
    _append(path, "info|Location: bigmap, raidId: first\n")
    event = watcher.poll()
    assert event is not None and event.spec.category_zh == "海关"
    assert not watcher.live_raid
    _append(path, "application|GameStarting\n")
    assert watcher.poll() is None and not watcher.live_raid
    _append(path, "application|GameStarted\n")
    assert watcher.poll() is None
    assert watcher.live_raid and watcher.raid_serial == 1
    _append(path, "info|scene preset path: maps/bigmap_preset.bundle\n")
    assert watcher.poll() is None
    assert watcher.live_raid and watcher.raid_serial == 1


def test_finished_history_does_not_emit_an_old_raid(tmp_path: Path) -> None:
    _log(tmp_path, "info|Location: Woods\napplication|GameStopped\n")
    watcher = EftLogMapWatcher(str(tmp_path))
    assert watcher.poll() is None
    assert watcher.primed and not watcher.in_raid and not watcher.live_raid
    assert watcher.raid_serial == 0
    assert watcher.last_map is not None and watcher.last_map.category_zh == "森林"


@pytest.mark.parametrize(
    "ending",
    [
        "application|GameStopped",
        "application|GameEnded",
        "application|Network game matching aborted",
        "application|Network game matching cancelled",
        "application|SelectProfile ProfileId:example",
        "application|SelectedProfile ProfileId:example",
        "application|PrepareSelectedProfileLocally ProfileId:example",
        "application|TRACE-NetworkGameStop",
        "application|OnGameSessionEnd()",
        "application|GameWorld.Dispose()",
        "application|GameWorld [session] Dispose",
        "application|LocalGameWorld | Disposed",
    ],
)
def test_exit_and_same_map_reentry_are_distinct_raids(tmp_path: Path, ending: str) -> None:
    path = _log(tmp_path)
    watcher = EftLogMapWatcher(str(tmp_path))
    assert watcher.poll() is None
    _append(path, "info|Location: bigmap\napplication|GameStarted\n")
    assert watcher.poll() is not None and watcher.live_raid
    assert watcher.raid_serial == 1

    _append(path, ending + "\n")
    assert watcher.poll() is None
    assert not watcher.in_raid and not watcher.live_raid
    assert watcher.raid_serial == 1
    _append(path, "info|Location: bigmap\napplication|GameStarted\n")
    assert watcher.poll() is not None
    assert watcher.in_raid and watcher.live_raid and watcher.raid_serial == 2


@pytest.mark.parametrize(
    "line",
    [
        "application|Registered OnGameSessionEnd callback",
        "application|GameWorld is waiting for Dispose",
        "application|Preload GameEnded audio",
        "application|GameStoppedCounter: 1",
        "application|GameWorld.DisposeTimer: 30",
    ],
)
def test_mentions_of_end_events_do_not_end_a_raid(tmp_path: Path, line: str) -> None:
    path = _log(tmp_path)
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(path, "info|Location: bigmap\napplication|GameStarted\n")
    assert watcher.poll() is not None
    _append(path, line + "\n")
    assert watcher.poll() is None
    assert watcher.in_raid and watcher.live_raid and watcher.raid_serial == 1


def test_changed_nonempty_raid_id_starts_a_new_raid(tmp_path: Path) -> None:
    path = _log(tmp_path)
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(path, 'application|{"location":"bigmap","raidId":"alpha"}\n')
    assert watcher.poll() is not None and watcher.raid_serial == 1
    _append(path, 'application|{"Location":"bigmap","raidId":"alpha"}\n')
    assert watcher.poll() is None and watcher.raid_serial == 1
    _append(path, 'application|Location: bigmap, raidId: ""\n')
    assert watcher.poll() is None and watcher.raid_serial == 1
    _append(path, "application|Location: bigmap, raidId: null\n")
    assert watcher.poll() is None and watcher.raid_serial == 1
    _append(path, "application|Location: bigmap, raidId: beta\n")
    assert watcher.poll() is not None and watcher.raid_serial == 2


def test_learning_an_initial_raid_id_does_not_reset_the_raid(tmp_path: Path) -> None:
    path = _log(tmp_path)
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(path, "application|Location: Sandbox\napplication|GameStarted\n")
    assert watcher.poll() is not None and watcher.raid_serial == 1
    _append(path, "application|Location: Sandbox_high, raidId: known\n")
    assert watcher.poll() is None
    assert watcher.raid_serial == 1 and watcher.live_raid


def test_end_at_the_tail_cancels_all_entries_in_the_same_poll(tmp_path: Path) -> None:
    path = _log(tmp_path)
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(path, "application|Location: Woods\napplication|GameEnded\n")
    assert watcher.poll() is None
    assert not watcher.in_raid and not watcher.live_raid
    _append(
        path,
        "application|Location: bigmap\napplication|GameStopped\napplication|Location: RezervBase\napplication|GameStarted\n",
    )
    event = watcher.poll()
    assert event is not None and event.spec.category_zh == "储备站"
    assert watcher.in_raid and watcher.live_raid


def test_backlog_is_not_live_before_its_final_exit_is_read(tmp_path: Path) -> None:
    path = _log(tmp_path)
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(
        path,
        "application|Location: bigmap\napplication|GameStarted\n"
        + "info|heartbeat\n" * 20_000
        + "application|GameStopped\n",
    )
    assert watcher.poll() is None
    assert not watcher.live_raid
    assert watcher.poll() is None
    assert not watcher.in_raid and not watcher.live_raid


def test_new_log_file_starts_a_new_raid_even_on_the_same_map(tmp_path: Path) -> None:
    path = _log(tmp_path)
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(path, "info|Location: bigmap\napplication|GameStarted\n")
    assert watcher.poll() is not None and watcher.raid_serial == 1
    newer = _log(
        tmp_path,
        "info|Location: bigmap\napplication|GameStarted\n",
        session="log_2026.12.14_12-00-00",
    )
    event = watcher.poll()
    assert event is not None and event.log_file == newer.name
    assert watcher.raid_serial == 2 and watcher.live_raid
    assert watcher.poll() is None


@pytest.mark.parametrize("precreated", [False, True])
def test_new_session_with_unchanged_root_timestamp(tmp_path: Path, precreated: bool) -> None:
    first = _log(tmp_path)
    session = "log_2026.12.14_12-00-00"
    if precreated:
        (tmp_path / session).mkdir()
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    start = "info|Location: bigmap\napplication|GameStarted\n"
    _append(first, start)
    assert watcher.poll() and watcher.live_raid and watcher.raid_serial == 1
    before = tmp_path.stat()
    newer = _log(tmp_path, start, session=session)
    os.utime(tmp_path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert tmp_path.stat().st_mtime_ns == before.st_mtime_ns
    event = watcher.poll()
    assert event and event.spec.key == "customs" and watcher.raid_serial == 2 and watcher.live_raid
    assert watcher.poll() is None
    _append(newer, "application|GameStopped\n")
    assert watcher.poll() is None and not watcher.live_raid and not watcher.in_raid


def test_old_touched_sessions_and_rotation_files_do_not_replay(tmp_path: Path) -> None:
    old = _log(tmp_path, "info|Location: Woods\n", session="log_2026.12.13_11-00-00")
    current = _log(tmp_path, "info|Location: bigmap\n")
    os.utime(old, (2_000_000_000, 2_000_000_000))
    watcher = EftLogMapWatcher(str(tmp_path))
    event = watcher.poll()
    assert event is not None and event.spec.category_zh == "海关"
    rotated = current.with_name("2026.12.14_11-00-00 application_001.log")
    rotated.write_text("info|Location: bigmap\napplication|GameStarted\n", encoding="utf-8")
    assert watcher.poll() is None and watcher.raid_serial == 1 and not watcher.live_raid
    _append(current, "info|Location: Woods\n")
    os.utime(current, (2_000_000_001, 2_000_000_001))
    assert watcher.poll() is None
    assert watcher.raid_serial == 1
    rotated.unlink()
    assert watcher.poll() is None
    assert not watcher.live_raid


def test_split_lines_and_crlf_do_not_lose_or_duplicate_events(tmp_path: Path) -> None:
    path = _log(tmp_path)
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(path, "application|Location: TarkovStr")
    assert watcher.poll() is None
    assert not watcher.in_raid and not watcher.live_raid
    _append(path, "eets, raidId: split\r\napplication|GameStarted\r\n")
    event = watcher.poll()
    assert event is not None and event.spec.category_zh == "塔科夫街区"
    assert watcher.raid_serial == 1 and watcher.live_raid
    _append(path, "application|GameStop")
    assert watcher.poll() is None
    _append(path, "ped\r\n")
    assert watcher.poll() is None
    assert not watcher.in_raid and not watcher.live_raid


def test_completing_a_historical_partial_line_does_not_authorize_actions(tmp_path: Path) -> None:
    path = _log(tmp_path, "application|Location: big")
    watcher = EftLogMapWatcher(str(tmp_path))
    assert watcher.poll() is None
    _append(path, "map\n")
    event = watcher.poll()
    assert event is not None and event.spec.category_zh == "海关"
    assert watcher.in_raid and not watcher.live_raid
    _append(path, "application|Location: bigmap\napplication|GameStarted\n")
    assert watcher.poll() is not None and watcher.live_raid
    assert watcher.raid_serial == 1


def test_switching_directories_primes_history_without_reusing_live_state(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    path = _log(first)
    _log(second, "info|Location: Woods\n")
    watcher = EftLogMapWatcher(str(first))
    watcher.poll()
    _append(path, "info|Location: bigmap\napplication|GameStarted\n")
    assert watcher.poll() is not None and watcher.live_raid
    watcher.set_custom_logs_dir(str(second))
    assert not watcher.primed and not watcher.in_raid and not watcher.live_raid
    assert watcher.last_map is None
    event = watcher.poll()
    assert event is not None and event.spec.category_zh == "森林"
    assert watcher.in_raid and not watcher.live_raid and watcher.raid_serial == 2


def test_first_file_found_after_startup_is_still_historical(tmp_path: Path) -> None:
    root = tmp_path / "missing"
    watcher = EftLogMapWatcher(str(root))
    assert watcher.poll() is None and watcher.primed
    _log(root, "info|Location: Woods\n")
    assert watcher.poll() is not None
    assert watcher.in_raid and not watcher.live_raid


def test_truncated_log_restarts_without_joining_the_previous_partial_line(tmp_path: Path) -> None:
    path = _log(tmp_path)
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(path, "info|Location: bigmap\n" + "application|Location: TarkovStr")
    assert watcher.poll() is not None and watcher.raid_serial == 1
    path.write_text("", encoding="utf-8")
    assert watcher.poll() is None
    assert not watcher.live_raid
    _append(path, "info|Location: bigmap\napplication|GameStarted\n")
    assert watcher.poll() is not None
    assert watcher.raid_serial == 2 and watcher.live_raid


def test_named_root_application_log_and_unknown_locations(tmp_path: Path) -> None:
    path = tmp_path / "application.log"
    path.write_text("info|Location: unknown_xyz\n", encoding="utf-8")
    watcher = EftLogMapWatcher(str(tmp_path))
    assert watcher.poll() is None
    assert not watcher.in_raid and watcher.raid_serial == 0
    _append(path, "info|Location: Lighthouse\napplication|GameStarted\n")
    assert watcher.poll() is not None and watcher.live_raid
    assert parse_map_from_log_line("application|Location: unknown_xyz") is None


@pytest.mark.parametrize(
    "sibling,marker",
    [
        ("notifications_000.log", "Got notification | UserMatchOver"),
        ("output.log", "EFT.NetworkGame`1:GameStopping()"),
    ],
)
def test_only_new_auxiliary_end_markers_close_the_raid(tmp_path, sibling, marker):
    path = _log(tmp_path)
    aux = path.with_name("2026.12.14_11-00-00 " + sibling)
    aux.write_text(marker + "\n", encoding="utf-8")
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(path, "application|Location: bigmap\napplication|GameStarted\n")
    assert watcher.poll() is not None and watcher.live_raid
    _append(aux, marker[:8])
    assert watcher.poll() is None and watcher.live_raid
    _append(aux, marker[8:] + "\n")
    assert watcher.poll() is None and not watcher.live_raid
    _append(path, "application|Location: Woods\napplication|GameStarted\n")
    assert watcher.poll() is not None and watcher.live_raid


def test_unknown_location_or_missing_file_never_uses_previous_raid(tmp_path):
    path = _log(tmp_path, "application|Location: bigmap\napplication|GameStarted\n")
    watcher = EftLogMapWatcher(str(tmp_path))
    assert watcher.poll() and not watcher.live_raid
    _append(
        path,
        "application|TRACE-NetworkGameCreate profileStatus Location: unlisted\napplication|GameStarted\n",
    )
    assert watcher.poll() is None and not watcher.live_raid
    _append(
        path,
        "application|TRACE-NetworkGameCreate profileStatus Location: bigmap, shortId: X12345\napplication|GameStarted\n",
    )
    assert watcher.poll() and watcher.live_raid
    _append(
        path,
        "application|TRACE-NetworkGameCreate profileStatus Location: bigmap, shortId: Y12345\n",
    )
    assert watcher.poll() and not watcher.live_raid
    _append(path, "application|GameStarted\n")
    assert watcher.poll() is None and watcher.live_raid
    path.unlink()
    assert watcher.poll() is None and not watcher.live_raid


def test_game_started_needs_a_known_map_and_a_complete_new_line(tmp_path):
    path = _log(tmp_path)
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(path, "application|GameStarted\n")
    assert watcher.poll() is None and not watcher.live_raid
    _append(
        path,
        "application|Location: bigmap\napplication|GameStartedCounter: 1\napplication|GameStar",
    )
    assert watcher.poll() is not None and not watcher.live_raid
    _append(path, "ted\n")
    assert watcher.poll() is None and watcher.live_raid


def test_auxiliary_backlog_blocks_capture_before_end_marker_is_seen(tmp_path):
    path = _log(tmp_path)
    output = path.with_name("output.log")
    output.touch()
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    _append(path, "application|Location: Woods\napplication|GameStarted\n")
    _append(output, "status\n" * 41000 + "EFT.NetworkGame`1:GameStopping()\n")
    assert watcher.poll() is None and not watcher.live_raid
    assert watcher.in_raid
    assert watcher.poll() is None and not watcher.in_raid and not watcher.live_raid
