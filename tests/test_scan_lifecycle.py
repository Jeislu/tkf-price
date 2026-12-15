"""扫描生命周期回归：受控截图和时钟，验证显示、隐藏与源帧关联。"""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from tkf_price.capture.base import FrameGrab, WindowRect
from tkf_price.config import AppConfig
from tkf_price.data.pricing import build_overlay_tag, compute_region_summaries
from tkf_price.main import (
    TarkovPriceApp,
    VisionWorker,
    build_locked_snapshot,
    has_locked_frame_changed,
    scan_complete_status,
)
from tkf_price.models import (
    GridCellBox,
    ItemRecord,
    OverlayTag,
    PriceSource,
    RecognitionResult,
    RegionValueSummary,
    ValueTier,
)
from tkf_price.vision.pipeline import FrameOutput, HybridVisionPipeline


def _scene(*, stackable=False):
    frame = np.full((240, 320, 3), 22, dtype=np.uint8)
    cell = GridCellBox(x=120, y=80, w=63, h=63, cols=1, rows=1)
    frame[94:126, 134:156] = 175
    frame[104:130, 152:172] = 115
    item = ItemRecord(
        uid="item", name="样品", short_name="样品", best_price=100_000,
        stack_max_size=60 if stackable else 1,
    )
    tag = OverlayTag(
        x=120, y=80, w=63, h=63, price=100_000, price_text="10万",
        tier=ValueTier.PURPLE, source=PriceSource.TRADER, badge_text="商",
        is_low_confidence=False, matched_via="icon", uid="item", item_name="样品",
    )
    rec = RecognitionResult(cell, item, 0.99, False, "icon")
    out = FrameOutput(True, 63.0, [tag], [rec], 100.0)
    return frame, out


def _grab(frame, *, foreground=True):
    return FrameGrab(frame, WindowRect(0, 0, 320, 240, foreground))


class _Clock:
    def __init__(self, stop_after=12):
        self.now = 100.0
        self.waits = 0
        self.stop_after = stop_after
        self.stopped = False

    def is_set(self):
        return self.stopped

    def set(self):
        self.stopped = True

    def wait(self, seconds):
        self.now += max(seconds, 0.46)
        self.waits += 1
        if self.waits >= self.stop_after:
            self.set()
        return self.stopped


class _Capture:
    def __init__(self, frame, *, single=None, hotkeys=None):
        self.frame = frame
        self.single = list(single or [_grab(frame), _grab(frame)])
        self.hotkeys = list(hotkeys or [(True, False)])
        self.foreground = True
        self.closed = False

    def poll_hotkeys(self):
        return self.hotkeys.pop(0) if self.hotkeys else (False, False)

    def get_foreground_window_rect(self):
        return WindowRect(0, 0, 320, 240, self.foreground)

    def grab_single_frame(self):
        next_grab = self.single.pop(0) if self.single else _grab(self.frame)
        if isinstance(next_grab, Exception):
            raise next_grab
        return next_grab

    def grab(self):
        return _grab(self.frame, foreground=self.foreground)

    def close(self):
        self.closed = True


def _worker(monkeypatch, capture, out, *, mode="hotkey", stop_after=12, scan=None):
    cfg = AppConfig()
    cfg.vision.trigger_mode = mode
    cfg.maps.enabled = cfg.assistant.enabled = False
    pipeline = SimpleNamespace(
        reset=Mock(),
        scan_snapshot_high_precision=Mock(side_effect=scan or (lambda **kwargs: out)),
        process_frame=Mock(return_value=out),
        state_detector=SimpleNamespace(detect_raw=lambda *args, **kwargs: True),
        ocr=SimpleNamespace(enabled=False),
        refine_locked_output_on_hover=Mock(return_value=False),
    )
    worker = VisionWorker(cfg, capture, pipeline)
    clock = _Clock(stop_after)
    worker._stop_event = clock
    monkeypatch.setattr("tkf_price.main.time.monotonic", lambda: clock.now)
    frames, banners, history = [], [], []
    worker.frame_ready.connect(lambda rect, result, generation: frames.append((result, generation)))
    worker.status_banner.connect(lambda rect, text, duration, generation: banners.append(text))
    worker.scan_recorded.connect(lambda result, generation: history.append(result))
    return worker, pipeline, clock, frames, banners, history


@pytest.mark.parametrize("failure", ["item", "scroll", "empty", "background", "exception"])
def test_snapshot_never_publishes_results_against_a_changed_or_unavailable_source(monkeypatch, failure):
    frame, out = _scene()
    post = frame.copy()
    if failure == "item":
        post[80:143, 120:183] = 22
    elif failure == "scroll":
        post[60:165, 90:210] = 100
    post_grab = {
        "item": _grab(post), "scroll": _grab(post), "empty": None,
        "background": _grab(frame, foreground=False), "exception": RuntimeError("capture"),
    }[failure]
    capture = _Capture(frame, single=[_grab(frame), post_grab])
    worker, _, _, frames, banners, history = _worker(monkeypatch, capture, out, stop_after=2)
    worker.run_loop()
    assert not [result for result, _ in frames if result is not None and result.tags]
    assert history == []
    assert not any("扫描完成" in text for text in banners)
    assert capture.closed


def test_snapshot_stationary_source_is_published_and_recorded_together(monkeypatch):
    frame, out = _scene()
    worker, _, _, frames, banners, history = _worker(monkeypatch, _Capture(frame), out, stop_after=2)
    worker.run_loop()
    nonempty = [(result, generation) for result, generation in frames if result is not None]
    assert len(nonempty) == len(history) == 1
    assert nonempty[0][0] is history[0]
    assert nonempty[0][0].source_frame_id == nonempty[0][1]
    assert any("扫描完成" in text for text in banners)


@pytest.mark.parametrize("cut,missed,notice", [
    ("w1_ocr_cut", True, "时间不足"),
    ("post_deep_cut", True, "时间不足"),
    ("w2_budget_cut", True, "时间不足"),
    ("w3_budget_cut", True, "时间不足"),
    ("stack_budget_cut", False, "数量待核"),
    ("stack_budget_cut", True, "数量待核"),
    ("w1_inv_cut", True, ""),
    ("deep_capped", True, ""),
    ("w1_ocr_cut", False, ""),
    ("post_deep_cut", False, ""),
    ("w2_budget_cut", False, ""),
    ("w3_budget_cut", False, ""),
])
def test_snapshot_warns_about_partial_values_only_when_relevant(cut, missed, notice):
    _, out = _scene()
    if missed:
        out.results.append(RecognitionResult(GridCellBox(8, 8, 63, 63, 1, 1), None, 0, True, "unknown"))
    out.circuit_breakers = {cut: 1}
    banner = scan_complete_status(out, "F8", "F9")
    assert banner.startswith("扫描完成 ·") and "F8重扫 / F9隐藏" in banner
    assert ("1/2格" if missed else "1/1格") in banner
    if notice:
        assert notice in banner and "已标合计 10万" in banner and "总值" not in banner
    else:
        assert "总值 10万" in banner and "时间不足" not in banner and "数量待核" not in banner
    out.circuit_breakers = {cut: 0}
    assert "总值 10万" in scan_complete_status(out, "F8", "F9")


@pytest.mark.parametrize("cuts,timed_out", [
    ({"w1_ocr_cut": 1}, True), ({"post_deep_cut": 1}, True),
    ({"w2_budget_cut": 1}, True), ({"w3_budget_cut": 1}, True),
    ({"w1_inv_cut": 1}, False), ({"w2_budget_cut": 0}, False), ({}, False),
])
def test_empty_scan_distinguishes_timeout_from_no_items(monkeypatch, cuts, timed_out):
    frame, out = _scene()
    out.tags.clear()
    out.results[0] = replace(out.results[0], item=None, is_low_confidence=True, matched_via="unknown")
    out.circuit_breakers = cuts
    worker, _, _, _, banners, history = _worker(monkeypatch, _Capture(frame), out, stop_after=2)
    worker.cfg.vision.scan_hotkey = "f8"
    worker.run_loop()
    assert not history
    assert any("时间不足" in t and "F8重扫" in t for t in banners) == timed_out
    assert any("未检测到可标价物品" in t for t in banners) != timed_out


def test_pause_during_inference_discards_frame_and_history(monkeypatch):
    frame, out = _scene()
    worker = None

    def scan(**kwargs):
        worker.set_paused(True)
        return out

    worker, _, _, frames, banners, history = _worker(
        monkeypatch, _Capture(frame), out, stop_after=2, scan=scan,
    )
    worker.run_loop()
    assert not [result for result, _ in frames if result is not None]
    assert history == []
    assert not any("扫描完成" in text for text in banners)


@pytest.mark.parametrize("failure", [None, RuntimeError("capture")])
def test_locked_capture_failures_clear_within_two_seconds_and_do_not_replay(monkeypatch, failure):
    frame, out = _scene()
    capture = _Capture(frame, single=[_grab(frame), _grab(frame)] + [failure] * 8 + [_grab(frame)] * 3)
    worker, _, clock, frames, banners, _ = _worker(monkeypatch, capture, out, stop_after=12)
    cleared_at = []
    worker.frame_ready.connect(
        lambda rect, result, generation: cleared_at.append(clock.now) if result is None else None
    )
    worker.run_loop()
    first_visible = next(i for i, (result, _) in enumerate(frames) if result is not None)
    after_visible = frames[first_visible + 1:]
    assert after_visible and any(result is None for result, _ in after_visible)
    assert not [result for result, _ in after_visible if result is not None]
    assert any(100.0 < ts <= 102.0 for ts in cleared_at)
    assert sum("画面不可用" in text for text in banners) == 1


@pytest.mark.parametrize("failure_count", [1, 2])
@pytest.mark.parametrize("failure", [None, RuntimeError("capture")])
def test_short_capture_jitter_keeps_locked_tags_after_valid_frame_recovers(monkeypatch, failure_count, failure):
    frame, out = _scene()
    capture = _Capture(
        frame,
        single=[_grab(frame), _grab(frame)] + [failure] * failure_count + [_grab(frame)] * 5,
    )
    capture.grab_single_frame = Mock(wraps=capture.grab_single_frame)
    worker, _, _, frames, banners, _ = _worker(monkeypatch, capture, out, stop_after=6)
    worker.run_loop()
    first_visible = next(i for i, (result, _) in enumerate(frames) if result is not None)
    assert capture.grab_single_frame.call_count >= 3 + failure_count
    assert not [result for result, _ in frames[first_visible + 1:] if result is None]
    assert not any("画面不可用" in text for text in banners)


@pytest.mark.parametrize("mode", ["hotkey", "auto"])
def test_clear_pressed_during_inference_never_briefly_publishes_result(monkeypatch, mode):
    frame, out = _scene()
    capture = _Capture(frame)

    def infer(**kwargs):
        capture.hotkeys = [(False, True)]
        return out

    worker, pipeline, _, frames, banners, history = _worker(
        monkeypatch, capture, out, mode=mode, stop_after=4, scan=infer,
    )
    pipeline.process_frame.side_effect = infer
    worker.run_loop()
    inference = pipeline.process_frame if mode == "auto" else pipeline.scan_snapshot_high_precision
    assert inference.call_count == 1
    assert not [result for result, _ in frames if result is not None]
    assert history == []
    assert not any("扫描完成" in text for text in banners)


@pytest.mark.parametrize("clear_during", ["post_capture", "source_comparison"])
def test_clear_during_source_recheck_cannot_publish_or_record_late_result(monkeypatch, clear_during):
    frame, out = _scene()
    capture = _Capture(frame)
    worker, pipeline, _, frames, banners, history = _worker(
        monkeypatch, capture, out, stop_after=4,
    )
    if clear_during == "post_capture":
        initial_grab = capture.grab_single_frame
        calls = 0

        def grab():
            nonlocal calls
            calls += 1
            if calls == 2:
                capture.hotkeys = [(False, True)]
            return initial_grab()

        capture.grab_single_frame = grab
    else:
        compare = has_locked_frame_changed

        def compare_and_clear(*args, **kwargs):
            result = compare(*args, **kwargs)
            capture.hotkeys = [(False, True)]
            return result

        monkeypatch.setattr("tkf_price.main.has_locked_frame_changed", compare_and_clear)
    worker.run_loop()
    assert pipeline.scan_snapshot_high_precision.call_count == 1
    assert not [result for result, _ in frames if result is not None]
    assert history == []
    assert not any("扫描完成" in text for text in banners)


@pytest.mark.parametrize("mode", ["hotkey", "auto"])
def test_clear_key_hides_until_explicit_scan_key_restores(monkeypatch, mode):
    frame, out = _scene()
    capture = _Capture(frame)
    worker, _, _, frames, _, _ = _worker(monkeypatch, capture, out, mode=mode, stop_after=8)
    state = {"visible": 0, "hidden": 0, "restored": False, "unexpected": False}

    def poll():
        if not state["visible"]:
            return (mode == "hotkey", False)
        if not state["hidden"]:
            return False, True
        if state["hidden"] < 3:
            state["hidden"] += 1
            return False, False
        if not state["restored"]:
            state["restored"] = True
            return True, False
        return False, False

    def observe(rect, result, generation):
        if result is not None:
            if state["hidden"] and not state["restored"]:
                state["unexpected"] = True
            state["visible"] += 1
        elif state["visible"]:
            state["hidden"] = max(1, state["hidden"])

    capture.poll_hotkeys = poll
    worker.frame_ready.connect(observe)
    worker.run_loop()
    first = next(i for i, (result, _) in enumerate(frames) if result is not None)
    hidden = next(i for i in range(first + 1, len(frames)) if frames[i][0] is None)
    assert state["restored"]
    assert not state["unexpected"]
    assert any(result is not None for result, _ in frames[hidden + 1:])


def _ui(worker):
    overlay = SimpleNamespace(
        clear_tags=Mock(), set_status_banner=Mock(), sync_to_window=Mock(),
        set_tags=Mock(), isVisible=Mock(), hide=Mock(), _tags=[], banner="",
    )
    overlay.clear_tags.side_effect = lambda: setattr(overlay, "_tags", [])
    overlay.set_tags.side_effect = lambda tags, **kwargs: setattr(overlay, "_tags", list(tags))
    overlay.set_status_banner.side_effect = lambda text: setattr(overlay, "banner", text)
    overlay.isVisible.side_effect = lambda: bool(overlay._tags or overlay.banner)
    app = SimpleNamespace(
        _paused=False, worker=worker, overlay=overlay, capture=worker.capture,
        map_viewer=SimpleNamespace(set_paused=Mock()), _update_tray_status=Mock(),
        _banner_clear_timer=SimpleNamespace(stop=Mock(), start=Mock()),
        _banner_clear_deadline=0.0,
    )
    return app, overlay


def test_partial_scan_warning_survives_a_quote_refresh_and_delayed_banner(monkeypatch):
    frame, out = _scene()
    out.results.append(RecognitionResult(GridCellBox(8, 8, 63, 63, 1, 1), None, 0, True, "unknown"))
    out.circuit_breakers = {"w1_ocr_cut": 2, "stack_budget_cut": 1}
    worker, _, _, frames, banners, _ = _worker(monkeypatch, _Capture(frame), out, stop_after=2)
    worker.cfg.vision.scan_hotkey, worker.cfg.vision.clear_hotkey = "f8", "f9"
    app, overlay = _ui(worker)
    app.cfg = worker.cfg
    app.market = SimpleNamespace(request=Mock())
    fresh = replace(out.results[0].item, best_price=200_000, best_source=PriceSource.TRADER)
    app.db = SimpleNamespace(read_snapshot=nullcontext, get=lambda uid: fresh)
    worker.run_loop()
    first = next(t for t in banners if t.startswith("扫描完成 ·"))
    assert "已标合计 10万" in first
    result, generation = next((r, g) for r, g in frames if r is not None)
    rect = _grab(frame).window_rect
    TarkovPriceApp._on_frame_ready(app, rect, result, generation)
    TarkovPriceApp._on_status_banner(app, rect, first, 2600, generation)
    assert "已标合计 20万" in overlay.banner and "10万" not in overlay.banner
    for text in (first, overlay.banner):
        assert "时间不足" in text and "数量待核" in text
        assert "F8重扫 / F9隐藏" in text and "1/2格" in text

    # 报价回调也会写横幅。有效期内保留风险提示，过期后仅更新格子。
    app.assistant_window = SimpleNamespace(quote_result=Mock())
    fresh = replace(fresh, best_price=300_000)
    TarkovPriceApp._on_quote_finished(app, fresh.uid, "")
    assert overlay._tags[0].price == 300_000
    assert "挂单已更新" in overlay.banner and "已标合计 30万" in overlay.banner
    assert "时间不足" in overlay.banner and "数量待核" in overlay.banner
    assert "F8重扫 / F9隐藏" in overlay.banner and "20万" not in overlay.banner
    app._banner_clear_deadline = 0
    overlay.set_status_banner("")
    fresh = replace(fresh, best_price=400_000)
    TarkovPriceApp._on_quote_finished(app, fresh.uid, "")
    assert overlay._tags[0].price == 400_000 and not overlay.banner


@pytest.mark.parametrize("action", ["pause", "background", "hide"])
@pytest.mark.parametrize("mode", ["hotkey", "auto"])
def test_exit_and_restore_reject_stale_nonempty_and_clear_callbacks(monkeypatch, action, mode):
    frame, old_out = _scene()
    new_out = replace(old_out, tags=[replace(old_out.tags[0], item_name="新画面")])
    capture = _Capture(frame)
    capture.get_foreground_window_rect = Mock(wraps=capture.get_foreground_window_rect)
    state = {"stage": "initial", "old_generation": None, "restored": False}

    def infer(**kwargs):
        return new_out if state["stage"] == "restoring" else old_out

    worker, pipeline, clock, _, _, _ = _worker(
        monkeypatch, capture, old_out, mode=mode, stop_after=20, scan=infer,
    )
    pipeline.process_frame.side_effect = infer
    app, overlay = _ui(worker)
    source_rect = _grab(frame).window_rect

    def deliver(result, generation, text):
        TarkovPriceApp._on_frame_ready(app, source_rect if result is not None else None, result, generation)
        TarkovPriceApp._on_status_banner(app, source_rect if text else None, text, 1000 if text else 0, generation)

    def reject_old_callbacks():
        tags, banner = list(overlay._tags), overlay.banner
        overlay.set_tags.reset_mock()
        overlay.clear_tags.reset_mock()
        overlay.set_status_banner.reset_mock()
        overlay.sync_to_window.reset_mock()
        deliver(old_out, state["old_generation"], "旧完成")
        deliver(None, state["old_generation"], "")
        assert overlay._tags == tags and overlay.banner == banner
        assert not overlay.set_tags.called and not overlay.clear_tags.called
        assert not overlay.set_status_banner.called and not overlay.sync_to_window.called

    def observe(rect, result, generation):
        if result is not None and state["stage"] == "initial":
            state["old_generation"] = generation
            # 退出前同代次的正常帧与清空都应有效，避免把全部回调禁用当成修复。
            calls = capture.get_foreground_window_rect.call_count
            deliver(old_out, generation, "初次完成")
            assert capture.get_foreground_window_rect.call_count >= calls + 2
            assert overlay._tags == old_out.tags and overlay.banner == "初次完成"
            deliver(None, generation, "")
            assert not overlay._tags and not overlay.banner
            deliver(old_out, generation, "初次完成")
            state["stage"] = "exit_pending"
        elif result is None and state["stage"] == "exiting":
            assert generation != state["old_generation"]
            assert capture.get_foreground_window_rect().is_foreground == (action != "background")
            deliver(None, generation, "")
            assert not overlay._tags and not overlay.banner
            reject_old_callbacks()
            state["stage"] = "restore_pending"
        elif result is not None and state["stage"] == "restoring":
            deliver(result, generation, "最新完成")
            assert overlay._tags == new_out.tags and overlay.banner == "最新完成"
            reject_old_callbacks()
            assert overlay._tags[0].item_name == "新画面"
            state["restored"] = True
            state["stage"] = "done"
            clock.set()

    def poll():
        if state["stage"] == "initial":
            return mode == "hotkey", False
        if state["stage"] == "exit_pending":
            state["stage"] = "exiting"
            if action == "pause":
                TarkovPriceApp._on_toggle_pause(app, True)
            elif action == "background":
                capture.foreground = False
                # 此刻 worker 尚未换代，主线程仍必须按最新前台状态拒绝排队结果。
                overlay.set_tags.reset_mock()
                deliver(old_out, state["old_generation"], "已失去前台的旧完成")
                assert not overlay.set_tags.called
                assert not overlay._tags and not overlay.banner
            return False, action == "hide"
        return state["stage"] == "restoring", False

    original_wait = clock.wait

    def wait(seconds):
        stopped = original_wait(seconds)
        if state["stage"] == "restore_pending":
            capture.foreground = True
            if action == "pause":
                TarkovPriceApp._on_toggle_pause(app, False)
            state["stage"] = "restoring"
        return stopped

    capture.poll_hotkeys = poll
    clock.wait = wait
    callback_errors = []

    def observe_checked(*args):
        # Qt 信号槽异常不会可靠地向发射者传播，必须在主测试体重抛。
        try:
            observe(*args)
        except Exception as exc:
            callback_errors.append(exc)
            clock.set()

    worker.frame_ready.connect(observe_checked)
    worker.run_loop()
    if callback_errors:
        raise callback_errors[0]
    assert state["restored"]


def test_expired_old_timer_does_not_clear_new_banner(monkeypatch):
    frame, _ = _scene()
    worker = VisionWorker(AppConfig(), _Capture(frame), SimpleNamespace())
    app, overlay = _ui(worker)
    monkeypatch.setattr("tkf_price.main.time.monotonic", lambda: 100.0)
    TarkovPriceApp._on_status_banner(app, _grab(frame).window_rect, "较新提示", 2000)
    overlay.set_status_banner.reset_mock()
    TarkovPriceApp._clear_status_banner(app)
    assert not overlay.set_status_banner.called
    monkeypatch.setattr("tkf_price.main.time.monotonic", lambda: 102.1)
    TarkovPriceApp._clear_status_banner(app)
    overlay.set_status_banner.assert_called_once_with("")


def test_initial_tooltip_region_is_rechecked_after_cursor_leaves():
    small, out = _scene()
    frame = np.full((1080, 1920, 3), 22, dtype=np.uint8)
    frame[200:440, 1000:1320] = small
    out.tags = [replace(out.tags[0], x=1120, y=280)]
    out.results[0].cell = GridCellBox(1120, 280, 63, 63, 1, 1)
    snapshot = build_locked_snapshot(frame, out, cursor_pos=(1150, 310))
    assert not has_locked_frame_changed(snapshot, frame, cursor_pos=(100, 900))[0]
    removed = frame.copy()
    removed[280:343, 1120:1183] = 22
    assert has_locked_frame_changed(snapshot, removed, cursor_pos=(100, 900))[0]


def test_stack_count_corner_change_invalidates_without_icon_movement():
    frame, out = _scene(stackable=True)
    cv2.putText(frame, "60", (151, 139), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (250, 250, 250), 1)
    snapshot = build_locked_snapshot(frame, out)
    changed = frame.copy()
    changed[130:143, 149:183] = 22
    cv2.putText(changed, "1", (165, 139), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (250, 250, 250), 1)
    assert has_locked_frame_changed(snapshot, changed)[0]
    assert not has_locked_frame_changed(snapshot, frame.copy())[0]


def _large_scene(*, stackable=False):
    small, out = _scene(stackable=stackable)
    frame = np.full((1080, 1920, 3), 22, dtype=np.uint8)
    frame[200:440, 1000:1320] = small
    out.tags = [replace(out.tags[0], x=1120, y=280)]
    out.results[0].cell = GridCellBox(1120, 280, 63, 63, 1, 1)
    return frame, out


@pytest.mark.parametrize("change", ["removed", "count", "obscured"])
def test_nearby_stationary_cursor_cannot_hide_grid_changes_indefinitely(monkeypatch, change):
    frame, out = _large_scene(stackable=change == "count")
    if change == "count":
        cv2.putText(frame, "60", (1151, 339), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (250, 250, 250), 1)
    current = frame.copy()
    if change == "count":
        current[330:343, 1149:1183] = 22
        cv2.putText(current, "1", (1165, 339), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (250, 250, 250), 1)
    else:
        current[280:343, 1120:1183] = 22 if change == "removed" else 0
    capture = _Capture(frame)
    calls = 0

    def grab():
        nonlocal calls
        calls += 1
        # 光标始终在目标格左侧80px附近小幅移动，仍处于原来的宽候选遮罩内。
        return FrameGrab(
            frame if calls <= 2 else current,
            _grab(frame).window_rect,
            cursor_rel_pos=(1040 + calls % 3, 310),
        )

    capture.grab_single_frame = grab
    worker, pipeline, clock, frames, _, _ = _worker(monkeypatch, capture, out, stop_after=8)
    clear_times = []
    visible = {"value": False}

    def observe(rect, result, generation):
        if result is not None:
            visible["value"] = True
        elif visible["value"]:
            clear_times.append(clock.now)

    worker.frame_ready.connect(observe)
    worker.run_loop()
    assert any(result is not None for result, _ in frames)
    assert clear_times and min(clear_times) <= 101.8
    # 待确认期间不能用悬停精查重建基准，否则移走的格子会成为旧标签的新底图。
    assert not pipeline.refine_locked_output_on_hover.called
    first_clear = next(i for i, (result, _) in enumerate(frames) if result is None and i > 0)
    assert not [result for result, _ in frames[first_clear + 1:] if result is not None]


@pytest.mark.parametrize("control", ["stationary", "highlight", "tooltip_vanish"])
def test_tooltip_disappearance_and_normal_highlight_remain_stable_over_multiple_checks(monkeypatch, control):
    frame, out = _large_scene()
    initial, current = frame.copy(), frame.copy()
    first_cursor, cursor = (1040, 310), (1040, 310)
    if control == "highlight":
        region = current[280:343, 1120:1183].astype(np.int16)
        region[:, :, 1] += 42
        current[280:343, 1120:1183] = np.clip(region, 0, 255).astype(np.uint8)
    elif control == "tooltip_vanish":
        initial[275:315, 1120:1300] = 0
        first_cursor, cursor = (1150, 310), (100, 900)
    now = [100.0]
    monkeypatch.setattr("tkf_price.main.time.monotonic", lambda: now[0])
    snapshot = build_locked_snapshot(initial, out, cursor_pos=first_cursor)
    observed = []
    for step in range(6):
        now[0] = 100.0 + step * 0.46
        observed.append(has_locked_frame_changed(snapshot, current, cursor_pos=cursor))
    assert not any(changed for changed, _ in observed), observed


@pytest.mark.parametrize("mode", ["static", "locked"])
def test_hover_addition_recomputes_region_total_after_active_state_has_been_cleared(mode):
    frame, _ = _scene()
    cfg = AppConfig()
    cfg.display.show_region_totals = True
    cells = [GridCellBox(100 + i * 64, 80, 63, 63, 1, 1) for i in range(3)]
    items = [
        ItemRecord(str(i), f"物品{i}", f"物品{i}", best_price=100_000, best_source=PriceSource.TRADER)
        for i in range(3)
    ]
    results = [RecognitionResult(cells[i], items[i], 0.99, False, "icon") for i in range(2)]
    results.append(RecognitionResult(cells[2], None, 0.0, True, "unknown"))
    tags = [build_overlay_tag(rec, cfg.display) for rec in results[:2]]
    assert all(tag is not None for tag in tags)
    regions = [(90, 60, 210, 126, 3, 2)]
    previous = FrameOutput(True, 63.0, tags, results, 100.0, grid_regions=regions)
    previous.region_summaries = compute_region_summaries(tags, regions, cfg.display)
    assert previous.region_summaries[0].total_price == 200_000
    pipe = object.__new__(HybridVisionPipeline)
    pipe.cfg = cfg
    pipe._active_grid_regions = []

    def refine(*, results, **kwargs):
        results[2].item = items[2]
        results[2].confidence = 0.99
        results[2].is_low_confidence = False
        results[2].matched_via = "hover_ocr"

    pipe._maybe_refine_on_hover = refine
    if mode == "static":
        pipe._last_frame_thumb = cv2.resize(frame, (160, 96), interpolation=cv2.INTER_AREA).astype(np.int16)
        pipe._last_output = previous
        pipe._last_grid_out = SimpleNamespace(regions=[])
        pipe._last_cursor = None
        pipe._has_pending_work = False
        pipe.skip_state_gate = True
        pipe.cache = SimpleNamespace(any_stack_corner_changed=lambda frame: False)
        current = pipe.process_frame(frame, cursor_pos=(250, 100), now_ts=100.0)
    else:
        assert pipe.refine_locked_output_on_hover(frame, previous, (250, 100))
        current = previous
    assert len(current.tags) == 3
    assert current.grid_regions == regions
    assert len(current.region_summaries) == 1
    assert current.region_summaries[0].total_price == 300_000
    assert current.region_summaries[0].item_count == 3
    assert pipe._active_grid_regions == []


def test_static_frame_preserves_regions_and_inspect_identity(monkeypatch):
    frame, out = _scene()
    out.results[0].matched_via = "inspect_item"
    region = RegionValueSummary(90, 60, 126, 126, 100_000, 1, label="总计 10万 · 1件")
    out.region_summaries = [region]
    cfg = AppConfig()
    cfg.vision.trigger_mode = "auto"
    pipe = object.__new__(HybridVisionPipeline)
    pipe.cfg = cfg
    pipe._last_frame_thumb = cv2.resize(frame, (160, 96), interpolation=cv2.INTER_AREA).astype(np.int16)
    pipe._last_output = out
    pipe._last_grid_out = SimpleNamespace(regions=[])
    pipe._last_cursor = None
    pipe._has_pending_work = False
    pipe.skip_state_gate = True
    pipe.cache = SimpleNamespace(any_stack_corner_changed=lambda frame: False)
    monkeypatch.setattr("tkf_price.vision.pipeline.build_overlay_tag", lambda rec, cfg: replace(out.tags[0], matched_via=rec.matched_via))
    current = pipe.process_frame(frame, now_ts=100.0)
    assert current.region_summaries == [region]
    assert current.results[0].matched_via == current.tags[0].matched_via == "inspect_item"
    assert current.tags[0].price == out.tags[0].price
