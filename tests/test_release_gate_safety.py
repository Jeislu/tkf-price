"""自动评测完整性与 Windows 分发门禁的离线契约。"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from auto_gt_scorer import compare_reports, format_scorecard, score_report  # noqa: E402


def _inputs():
    item = {"bbox": [0, 0, 64, 64], "uid": "item", "unit_price": 1000, "total_price": 1000,
            "tier": "white", "acceptable_total_price_range": [900, 1100],
            "acceptable_unit_price_range": [900, 1100]}
    gt = {
        "positive.png": {"is_negative": False, "items": [item]},
        "negative.png": {"is_negative": True, "items": []},
    }
    report = {"run_kind": "regression", "state_gate_mode": "e2e",
              "image_identity_version": "shape-dtype-pixels-v1",
              "cases": {name: {"items": [], "items_e2e": [], "elapsed_ms": 1,
                                "e2e_elapsed_ms": 1, "e2e_inventory_open": False} for name in gt},
              "dataset_image_sha256": {"positive.png": "a" * 64, "negative.png": "b" * 64}}
    report["cases"]["positive.png"].update(
        items_e2e=[{"x": 0, "y": 0, "w": 64, "h": 64, "uid": "item", "tagged": True,
                    "unit_price": 1000, "total_price": 1000, "tier": "white"}],
        e2e_inventory_open=True,
    )
    return report, gt


def test_recorded_reference_can_only_be_used_on_the_baseline_side() -> None:
    report, gt = _inputs()
    current = score_report(report, gt, use_e2e_predictions=True)
    report["provenance"] = {"reference_commit": "b" * 40}
    ref = score_report(report, gt, use_e2e_predictions=True)
    assert ref["reference_commit"] == "b" * 40
    assert compare_reports(ref, current)["passed"]
    assert not compare_reports(current, ref)["passed"]
    assert not compare_reports(ref, ref)["passed"]


@pytest.mark.parametrize(("problem", "reason"), [
    ("catastrophic", "P0 errors must be zero"),
    ("ghost", "ghost tags must be zero"),
    ("empty", "cover at least one"),
    ("no_negative", "no negative frames"),
])
def test_identical_bad_baseline_cannot_excuse_release_errors(problem, reason) -> None:
    report, gt = _inputs()
    clean = score_report(report, gt, use_e2e_predictions=True)
    assert clean["primary"]["coverage"] == 1 and compare_reports(clean, clean)["passed"]
    tags = report["cases"]["positive.png"]["items_e2e"]
    if problem == "catastrophic":
        tags[0].update(unit_price=100_000, total_price=100_000)
    elif problem == "ghost":
        tags.append(dict(tags[0], x=96))
    elif problem == "empty":
        tags.clear()
    else:
        del gt["negative.png"], report["cases"]["negative.png"], report["dataset_image_sha256"]["negative.png"]
    bad = score_report(report, gt, use_e2e_predictions=True)
    assert bad["primary"]["p0_error_count"] == int(problem == "catastrophic")
    assert bad["primary"]["ghost_tags"] == int(problem == "ghost")
    result = compare_reports(bad, bad)
    assert not result["passed"] and any(reason in text for text in result["reasons"])
    if problem != "no_negative":
        assert compare_reports(bad, clean)["passed"]


def test_latency_is_measured_per_resolution_without_first_scan_or_skip_times() -> None:
    report, gt = _inputs()
    report["cold_start"] = {"elapsed_ms": 8000}
    cases = report["cases"]
    cases["positive.png"].update(
        shape=[1920, 1080], elapsed_ms=4321, e2e_elapsed_ms=300,
        stage_ms={"read": 4321}, e2e_stage_ms={"read": 75},
        circuit_breakers={"skip": 21}, e2e_circuit_breakers={"cut": 1},
    )
    cases["negative.png"].update(shape=[1920, 1080], e2e_elapsed_ms=2500)
    for name, size, elapsed, digest in (("second", [1920, 1080], 100, "c"), ("third", [2560, 1440], 900, "d")):
        cases[name] = dict(cases["positive.png"], shape=size, e2e_elapsed_ms=elapsed)
        gt[name] = copy.deepcopy(gt["positive.png"])
        report["dataset_image_sha256"][name] = digest * 64
    score = score_report(report, gt, use_e2e_predictions=True)
    latency = score["latency"]
    assert (latency["samples"], latency["p50_ms"], latency["p95_ms"], latency["max_ms"]) == (3, 300, 840, 900)
    groups = latency["by_resolution"]
    assert groups["1920x1080 positive"] == {"samples": 2, "p50_ms": 200, "p90_ms": 280,
                                          "p95_ms": 290, "max_ms": 300}
    assert groups["1920x1080 negative"]["max_ms"] == 2500
    assert groups["2560x1440 positive"]["samples"] == 1
    assert latency["mean_stage_ms"] == {"read": 75}
    assert latency["circuit_breakers_total"] == {"cut": 3}
    assert "P95=290.0" in format_scorecard(score)
    assert compare_reports(score, score)["passed"]
    del latency["negative"]
    assert "Incomplete negative timing evidence" in compare_reports(score, score)["reasons"]


@pytest.mark.parametrize("group", ["positive", "negative"])
def test_slow_frames_block_release_even_when_price_and_detection_are_correct(group: str) -> None:
    report, gt = _inputs()
    frame = report["cases"][group + ".png"]
    frame["e2e_elapsed_ms"] = 2999.9
    ok = score_report(report, gt, use_e2e_predictions=True)
    assert compare_reports(ok, ok)["passed"]
    frame["e2e_elapsed_ms"] = 3000
    late = score_report(report, gt, use_e2e_predictions=True)
    gate = compare_reports(ok, late)
    assert not gate["passed"] and any(f"{group} latency" in s for s in gate["reasons"])


@pytest.mark.parametrize("removed", ["positive.png", "negative.png"])
def test_scorer_records_omitted_frames_and_gate_rejects_them(removed: str) -> None:
    report, gt = _inputs()
    baseline = score_report(report, gt, use_e2e_predictions=True)
    del report["cases"][removed]
    candidate = score_report(report, gt, use_e2e_predictions=True)
    assert candidate["dataset"]["missing_cases"] == [removed]
    gate = compare_reports(baseline, candidate)
    assert not gate["passed"]
    assert any("missing" in reason.lower() or "mismatch" in reason.lower() for reason in gate["reasons"])


def test_same_count_replacement_and_changed_truth_cannot_pass_gate() -> None:
    report, gt = _inputs()
    baseline = score_report(report, gt, use_e2e_predictions=True)
    changed_gt = copy.deepcopy(gt)
    changed_gt["replacement.png"] = changed_gt.pop("negative.png")
    changed_report = copy.deepcopy(report)
    changed_report["cases"]["replacement.png"] = changed_report["cases"].pop("negative.png")
    images = changed_report["dataset_image_sha256"]
    images["replacement.png"] = images.pop("negative.png")
    replaced = score_report(changed_report, changed_gt, use_e2e_predictions=True)
    assert compare_reports(replaced, replaced)["passed"]
    gate = compare_reports(baseline, replaced)
    assert not gate["passed"] and "Dataset case_ids mismatch" in gate["reasons"]
    changed_gt = copy.deepcopy(gt)
    changed_gt["positive.png"]["scenario"] = "different truth"
    assert not compare_reports(baseline, score_report(report, changed_gt, use_e2e_predictions=True))["passed"]
    changed_report = copy.deepcopy(report)
    changed_report["dataset_image_sha256"]["negative.png"] = "c" * 64
    assert not compare_reports(baseline, score_report(changed_report, gt, use_e2e_predictions=True))["passed"]
    assert compare_reports(baseline, baseline)["passed"]


def test_comparison_rejects_legacy_report_without_complete_dataset_identity() -> None:
    report, gt = _inputs()
    baseline = score_report(report, gt, use_e2e_predictions=True)
    candidate = copy.deepcopy(baseline)
    del candidate["dataset"]
    assert not compare_reports(baseline, candidate)["passed"]


def test_scorer_cli_requires_baseline_unless_explicit_local_run(tmp_path: Path, monkeypatch) -> None:
    import auto_gt_scorer

    report, gt = _inputs()
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(auto_gt_scorer, "load_gt_map", lambda **kw: gt)
    monkeypatch.setattr(sys, "argv", ["scorer", "--report", str(report_path), "--e2e"])
    assert auto_gt_scorer.main() != 0
    monkeypatch.setattr(sys, "argv", ["scorer", "--report", str(report_path), "--e2e", "--local-run"])
    assert auto_gt_scorer.main() == 0
    monkeypatch.setattr(sys, "argv", ["scorer", "--report", str(report_path), "--baseline", str(tmp_path / "missing.json")])
    assert auto_gt_scorer.main() != 0


@pytest.mark.parametrize("invalid", ["local_trial", "skip", "missing_mode", "missing_e2e", "missing_timing", "missing_neg_timing", "missing_images", "image_version"])
def test_scorer_cannot_rebrand_unverified_input_as_regression(tmp_path: Path, monkeypatch, invalid: str) -> None:
    import auto_gt_scorer

    report, gt = _inputs()
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(score_report(report, gt, use_e2e_predictions=True)), encoding="utf-8")
    if invalid == "local_trial":
        report["run_kind"] = "local_trial"
    elif invalid == "skip":
        report["state_gate_mode"] = "skip"
    elif invalid == "missing_mode":
        del report["state_gate_mode"]
    elif invalid == "missing_e2e":
        del report["cases"]["negative.png"]["items_e2e"]
    elif invalid == "missing_timing":
        del report["cases"]["positive.png"]["e2e_elapsed_ms"]
    elif invalid == "missing_neg_timing":
        del report["cases"]["negative.png"]["e2e_elapsed_ms"]
        partial = score_report(report, gt, use_e2e_predictions=True)
        assert partial["latency"]["negative"]["samples"] == 0
        assert "Incomplete negative timing evidence" in compare_reports(partial, partial)["reasons"]
    elif invalid == "missing_images":
        del report["dataset_image_sha256"]["negative.png"]
    elif invalid == "image_version":
        report["image_identity_version"] = "raw-bytes-only"
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(auto_gt_scorer, "load_gt_map", lambda **kw: gt)
    monkeypatch.setattr(sys, "argv", ["scorer", "--report", str(report_path), "--e2e", "--baseline", str(baseline)])
    assert auto_gt_scorer.main() != 0


def test_scorer_accepts_complete_e2e_regression_input(tmp_path: Path, monkeypatch) -> None:
    import auto_gt_scorer

    report, gt = _inputs()
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(score_report(report, gt, use_e2e_predictions=True)), encoding="utf-8")
    monkeypatch.setattr(auto_gt_scorer, "load_gt_map", lambda **kw: gt)
    monkeypatch.setattr(sys, "argv", ["scorer", "--report", str(report_path), "--e2e", "--baseline", str(baseline)])
    assert auto_gt_scorer.main() == 0


@pytest.mark.parametrize("mode", ["no_baseline", "missing_baseline", "missing_truth", "skip_only"])
def test_evaluator_rejects_incomplete_regression_before_loading_runtime(tmp_path: Path, monkeypatch, capsys, mode: str) -> None:
    import eval_all_cases

    manifest = tmp_path / "manifest.json"
    truth = tmp_path / "gt.json"
    truth.write_text(json.dumps(_inputs()[1]["positive.png"]), encoding="utf-8")
    case = {"name": "positive.png", "path": "unused.png"}
    if mode != "missing_truth":
        case["gt_path"] = str(truth)
    manifest.write_text(json.dumps([case]), encoding="utf-8")
    if mode != "missing_truth":
        assert set(eval_all_cases.load_gt_map(manifest_path=manifest, gt_dir=None)) == {"positive.png"}
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")
    arguments = ["eval", "--manifest", str(manifest), "--out-dir", str(tmp_path / "reports")]
    if mode == "missing_baseline":
        arguments += ["--baseline", str(tmp_path / "absent.json")]
    elif mode in ("missing_truth", "skip_only"):
        arguments += ["--baseline", str(baseline)]
    if mode == "skip_only":
        arguments += ["--state-gate-mode", "skip"]
    monkeypatch.setattr(eval_all_cases, "load_config", lambda: pytest.fail("invalid regression loaded runtime"))
    monkeypatch.setattr(sys, "argv", arguments)
    assert eval_all_cases.main() == 2
    message = {
        "no_baseline": "--baseline is required",
        "missing_baseline": "baseline not found",
        "skip_only": "requires E2E state gating",
        "missing_truth": "requires ground truth",
    }[mode]
    assert message in capsys.readouterr().err


def _build_module():
    spec = importlib.util.spec_from_file_location("release_build_safety", SCRIPTS / "build_windows_release.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_packager_keeps_svg_and_requires_configuration_and_notices(tmp_path: Path) -> None:
    module = _build_module()
    assert module.should_drop_artifact(r"onnxruntime\datasets\logreg_iris.onnx")
    assert module.should_drop_artifact("custom/model.ONNX")
    assert not module.should_drop_artifact("onnxruntime/capi/onnxruntime.dll")
    assert not module.should_drop_artifact("PySide6/Qt6Svg.dll")
    assert not module.should_drop_artifact("PySide6/plugins/iconengines/qsvgicon.dll")
    assert not module.should_drop_artifact("PySide6/plugins/imageformats/qwebp.dll")
    spec = module.render_pyinstaller_spec(tmp_path)
    assert 'collect_data_files("tkf_price")' in spec
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name in ("tkf-price.exe", "tkf-sync.exe"):
        (bundle / name).write_bytes(b"executable fixture")
    for name in ("一键启动.bat", "一键更新物价与图标.bat"):
        (bundle / name).write_bytes(b"@echo off\r\n")
    with pytest.raises(RuntimeError, match="config.default.yaml"):
        module.package_utf8_zip(bundle, tmp_path / "release.zip")
    (bundle / "config.default.yaml").write_text("default: true\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="LICENSE|THIRD_PARTY_NOTICES"):
        module.package_utf8_zip(bundle, tmp_path / "release.zip")


@pytest.mark.parametrize("problem", ["missing_source", "missing_entry", "corrupt_copy", "extra_entry", "model"])
def test_invalid_bundles_cannot_replace_previous_zip(tmp_path: Path, monkeypatch, problem: str) -> None:
    module = _build_module()
    source, bundle = tmp_path / "source", tmp_path / "dist"
    source_maps = source / "maps" / "索引"
    bundle_maps = bundle / "maps" / "索引"
    source_maps.mkdir(parents=True)
    bundle_maps.mkdir(parents=True)
    index = "".join(f"- [图{i}](索引/图{i}.png)\n" for i in range(44))
    for maps in (source_maps, bundle_maps):
        (maps.parent / "README.md").write_text(index, encoding="utf-8")
        for i in range(44):
            (maps / f"图{i}.png").write_bytes(bytes([i]))
    for name in ("一键启动.bat", "一键更新物价与图标.bat", "tkf-price.exe", "tkf-sync.exe",
                 "LICENSE", "THIRD_PARTY_NOTICES.md", "config.default.yaml"):
        (bundle / name).write_bytes(b"fixture\r\n")
    monkeypatch.setattr(module, "ROOT_DIR", source)
    output = tmp_path / "release.zip"
    module.package_utf8_zip(bundle, output)
    previous = output.read_bytes()
    if problem == "missing_source":
        (source_maps / "图3.png").unlink()
    elif problem == "missing_entry":
        (bundle_maps / "图3.png").unlink()
    elif problem == "corrupt_copy":
        (bundle_maps / "图3.png").write_bytes(b"x")
    elif problem == "extra_entry":
        (bundle_maps / "个人截图.png").write_bytes(b"private")
    else:
        (bundle / "_internal").mkdir()
        (bundle / "_internal" / "example.ONNX").write_bytes(b"model fixture")
    with pytest.raises(RuntimeError, match="ONNX" if problem == "model" else "随附地图"):
        module.package_utf8_zip(bundle, output)
    assert output.read_bytes() == previous


def test_workflow_reuses_checked_release_builder() -> None:
    workflow = (SCRIPTS.parent / ".github/workflows/build-windows.yml").read_text(encoding="utf-8")
    assert "scripts/build_windows_release.py" in workflow
    assert "--smoke-test" in workflow
    assert "-m pytest -q" in workflow and "ruff.exe check src/ tests/ scripts/" in workflow
    assert "--onefile" not in workflow
    assert "--eval-manifest" in workflow and "--eval-baseline" in workflow and "--eval-data-dir" in workflow
    assert "--local-trial" in workflow and "workflow_dispatch" in workflow and "-trial" in workflow


def test_release_builder_refuses_missing_gate_inputs_before_build(tmp_path: Path, monkeypatch) -> None:
    module = _build_module()
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: pytest.fail("missing evidence started build"))
    with pytest.raises(RuntimeError, match="manifest|baseline|识别"):
        module.build_release(tmp_path / "release.zip", pyinstaller_exe="not-executed")


def test_trial_builder_requires_visible_trial_filename(tmp_path: Path, monkeypatch) -> None:
    module = _build_module()
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: pytest.fail("invalid trial started build"))
    with pytest.raises(RuntimeError, match="trial"):
        module.build_release(tmp_path / "release.zip", pyinstaller_exe="not-executed", local_trial=True)


@pytest.mark.parametrize("missing", ["manifest", "baseline", "sample", "truth", "resources"])
def test_recognition_gate_requires_complete_local_assets(tmp_path: Path, monkeypatch, missing: str) -> None:
    module = _build_module()
    image = tmp_path / "sample.png"
    image.write_bytes(b"image existence fixture")
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"is_negative": False, "items": []}), encoding="utf-8")
    negative = tmp_path / "negative.json"
    negative.write_text(json.dumps({"is_negative": True, "items": []}), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"name": "sample.png", "path": str(image), "gt_path": str(truth)},
                                    {"name": "negative.png", "path": str(image), "gt_path": str(negative)}]), encoding="utf-8")
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")
    {"manifest": manifest, "baseline": baseline, "sample": image, "truth": truth}.get(missing, tmp_path / "unused").unlink(missing_ok=True)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: pytest.fail("missing assets launched evaluation"))
    with pytest.raises(RuntimeError) as error:
        module.run_recognition_gate(manifest, baseline, tmp_path / "data", tmp_path / "report")
    if missing == "resources":
        assert "资源" in str(error.value)


@pytest.mark.parametrize("failure", ["nonzero", "no_gate", "failed_gate", "local_trial", "same_p0"])
def test_recognition_gate_cannot_accept_process_success_without_valid_evidence(tmp_path: Path, monkeypatch, failure: str) -> None:
    import subprocess

    module = _build_module()
    manifest = tmp_path / "manifest.json"
    baseline = tmp_path / "baseline.json"
    manifest.write_text("[]", encoding="utf-8")
    report, gt = _inputs()
    if failure == "same_p0":
        report["cases"]["positive.png"]["items_e2e"][0].update(unit_price=100_000, total_price=100_000)
    score = score_report(report, gt, use_e2e_predictions=True)
    assert score["primary"]["p0_error_count"] == int(failure == "same_p0")
    baseline.write_text(json.dumps(score), encoding="utf-8")
    monkeypatch.setattr(module, "validate_evaluation_assets", lambda *a: None)

    def evaluator(command, **kwargs):
        assert "eval_all_cases.py" in " ".join(command)
        assert command[command.index("--state-gate-mode") + 1] == "e2e"
        assert "--cold-start-check" in command
        output = Path(command[command.index("--out-dir") + 1])
        output.mkdir(parents=True, exist_ok=True)
        if failure not in ("nonzero", "no_gate"):
            (output / "regression_gate.json").write_text(json.dumps({"passed": failure != "failed_gate"}), encoding="utf-8")
            if failure == "local_trial":
                score["run_kind"] = "local_trial"
            (output / "price_score_e2e.json").write_text(json.dumps(score), encoding="utf-8")
        return subprocess.CompletedProcess(command, 2 if failure == "nonzero" else 0)

    monkeypatch.setattr(module.subprocess, "run", evaluator)
    with pytest.raises(RuntimeError, match="P0 errors must be zero" if failure == "same_p0" else None):
        module.run_recognition_gate(manifest, baseline, tmp_path / "data", tmp_path / "reports")


def test_recognition_gate_accepts_fresh_verified_e2e_result(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    module = _build_module()
    report, truth = _inputs()
    score = score_report(report, truth, use_e2e_predictions=True)
    manifest = tmp_path / "manifest.json"
    baseline = tmp_path / "baseline.json"
    manifest.write_text("[]", encoding="utf-8")
    baseline.write_text(json.dumps(score), encoding="utf-8")
    monkeypatch.setattr(module, "validate_evaluation_assets", lambda *a: None)

    def evaluator(command, **kwargs):
        assert "--cold-start-check" in command
        output = Path(command[command.index("--out-dir") + 1])
        (output / "regression_gate.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
        (output / "price_score_e2e.json").write_text(json.dumps(score), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(module.subprocess, "run", evaluator)
    result = module.run_recognition_gate(manifest, baseline, tmp_path / "data", tmp_path / "reports")
    assert result["passed"] is True
    assert Path(result["report_dir"]).parent == tmp_path / "reports"


@pytest.mark.parametrize("local_trial", [False, True])
def test_build_orchestration_gates_release_and_marks_trial_artifact(tmp_path: Path, monkeypatch, local_trial: bool) -> None:
    """隔离 PyInstaller/Qt 外部进程，实际检查 ZIP 及试跑/发布标记；非二进制识别验收。"""
    import subprocess

    module = _build_module()
    calls = []

    def gate(*args):
        calls.append("gate")
        return {"passed": True, "manifest_sha256": "a" * 64, "baseline_sha256": "b" * 64}

    def build(command, **kwargs):
        calls.append("build")
        bundle = Path(command[command.index("--distpath") + 1]) / "tkf-price"
        bundle.mkdir(parents=True)
        for name in ("tkf-price.exe", "tkf-sync.exe"):
            (bundle / name).write_bytes(b"isolated build fixture")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(module, "run_recognition_gate", gate)
    monkeypatch.setattr(module.subprocess, "run", build)
    monkeypatch.setattr(module, "run_smoke_test", lambda path: calls.append("smoke"))
    output = tmp_path / ("application-trial.zip" if local_trial else "application.zip")
    module.build_release(output, pyinstaller_exe="isolated-pyinstaller", local_trial=local_trial,
                         eval_manifest=tmp_path / "manifest", eval_baseline=tmp_path / "baseline",
                         eval_data_dir=tmp_path / "data", smoke_test=local_trial)
    assert calls == (["build", "smoke"] if local_trial else ["gate", "build", "smoke"])
    with zipfile.ZipFile(output) as archive:
        info = json.loads(archive.read("build_info.json"))
        images = {p for p in archive.namelist() if p.startswith("maps/") and p.endswith((".png", ".jpg"))}
        assert len(images) == 44
        for name in images | {"maps/README.md"}:
            assert archive.read(name) == (SCRIPTS.parent / name).read_bytes()
    assert info["run_kind"] == ("local_trial" if local_trial else "verified_release")
    assert info["recognition_gate_passed"] is (not local_trial)


def test_image_identity_distinguishes_same_byte_stream_with_different_shape() -> None:
    import numpy as np
    from eval_all_cases import image_identity

    wide = np.zeros((2, 6, 3), dtype=np.uint8)
    tall = wide.reshape((3, 4, 3))
    assert wide.tobytes() == tall.tobytes()
    assert image_identity(wide) != image_identity(tall)
    assert image_identity(wide.copy()) == image_identity(wide)
    little = np.zeros((2, 2), dtype="<u2")
    big = np.zeros((2, 2), dtype=">u2")
    assert little.tobytes() == big.tobytes()
    assert image_identity(little) != image_identity(big)
