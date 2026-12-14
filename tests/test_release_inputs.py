"""Offline checks for independent reference recording and frozen release inputs."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import eval_all_cases as evaluator  # noqa: E402
import prepare_release_eval as prepare  # noqa: E402


def test_catalog_is_locked_to_verified_public_assets_and_static_trader_amounts():
    items, hashes = prepare.catalog(prepare.CATALOG)
    assert hashlib.sha256(prepare.CATALOG.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == (
        "32287125e1fe6c28a1cd66f69d5bcbc84b0ddb058a180bec8b67cb91863b182a"
    )
    assert len(items) == len(hashes) == 589
    assert all(it.best_price == it.trader_price_rub > 0 and not it.flea_price for it in items)
    assert all(it.base_image_url == f"https://assets.tarkov.dev/{it.uid}-base-image.webp" for it in items)
    spec = json.loads((ROOT / "benchmarks/public_inventory/manifest.json").read_bytes())
    assert all(i["uid"] in hashes for case in (spec["sheet"], *spec["frames"]) for i in case["items"])


@pytest.mark.parametrize("change", [{"uid": "../bad"}, {"trader_price_rub": 0}, {"sha256": "bad"}, {}])
def test_catalog_rejects_unusable_or_duplicate_rows(tmp_path, change):
    row = json.loads(prepare.CATALOG.read_text(encoding="utf-8").splitlines()[0])
    path = tmp_path / "fixture.jsonl"
    rows = [row | change] if change else [row, row]
    path.write_text("\n".join(json.dumps(value) for value in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid or duplicate"):
        prepare.catalog(path)


@pytest.mark.parametrize("damaged", ["font", "model", "icon", None])
def test_cached_inputs_require_exact_hashes_and_never_fetch(tmp_path, monkeypatch, damaged):
    from dataclasses import replace

    digest = hashlib.sha256(b"checked").hexdigest()
    model = replace(prepare.DINOV2_SPEC, min_bytes=1, sha256=digest)
    monkeypatch.setattr(prepare, "MODELS", (model,))
    monkeypatch.setattr(prepare, "FONT_SHA256", digest)
    never = Mock(side_effect=AssertionError("unexpected network operation"))
    monkeypatch.setattr(prepare.httpx, "get", never)
    monkeypatch.setattr(prepare, "ensure_model", never)
    monkeypatch.setattr(prepare.IconIndexBuilder, "download_missing_icons", never)
    for kind, path in {
        "font": tmp_path / prepare.FONT,
        "model": tmp_path / "models" / model.filename,
        "icon": tmp_path / "icons" / "thing.webp",
    }.items():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"wrong" if kind == damaged else b"checked")
    if damaged:
        with pytest.raises(ValueError, match="Missing or changed"):
            prepare.collect_assets(tmp_path, [], {"thing": digest}, fetch=False)
    else:
        prepare.collect_assets(tmp_path, [], {"thing": digest}, fetch=False)
    never.assert_not_called()


def test_prepare_never_reuses_an_application_directory(tmp_path):
    marker = tmp_path / "data" / "tarkov_prices.db"
    marker.parent.mkdir()
    marker.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        prepare.prepare(tmp_path / "cache", tmp_path, fetch=True)
    assert marker.read_bytes() == b"preserve"


@pytest.mark.parametrize("event", ["socket.connect", "socket.sendto", "socket.getaddrinfo"])
def test_offline_replay_refuses_implicit_remote_operations(event):
    with pytest.raises(OSError, match="Offline evaluation"):
        evaluator._offline_evaluation(event, ())
    evaluator._offline_evaluation("open", ())


def test_cli_installs_offline_guard_in_its_own_process():
    # Trigger audit events without opening sockets. Audit hooks cannot be uninstalled.
    script = """
import runpy
import sys
sys.path.insert(0, "scripts")
sys.path.insert(0, "src")
sys.argv = ["eval_all_cases.py", "--help"]
try:
    runpy.run_path("scripts/eval_all_cases.py", run_name="__main__")
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError("CLI did not exit")
for event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
    try:
        sys.audit(event, None, ("localhost", 0))
    except OSError as exc:
        assert "Offline evaluation" in str(exc)
    else:
        raise AssertionError("No offline guard for " + event)
sys.audit("open", "allowed", "r", 0)
"""
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True, timeout=30)


@pytest.mark.parametrize("problem", ["same_checkout", "abbreviated", "wrong_commit", "modified", "override", None])
def test_reference_must_be_a_separate_clean_checkout_of_the_requested_commit(tmp_path, monkeypatch, problem):
    source = ROOT if problem == "same_checkout" else tmp_path
    if source == tmp_path:
        (source / ".git").mkdir()
    sha = "a" * 40
    if problem == "override":
        (source / "config.yaml").touch()
    commands = Mock(side_effect=["b" * 40 if problem == "wrong_commit" else sha,
                                 " M src/tkf_price/main.py" if problem == "modified" else ""])
    monkeypatch.setattr(evaluator.subprocess, "check_output", commands)
    if problem:
        with pytest.raises(ValueError, match="checkout"):
            evaluator.verify_reference_checkout(source, sha[:7] if problem == "abbreviated" else sha)
    else:
        evaluator.verify_reference_checkout(source, sha)
        assert all(call.kwargs["cwd"] == tmp_path for call in commands.call_args_list)
        assert [c.args[0][1] for c in commands.call_args_list] == ["rev-parse", "status"]


@pytest.mark.parametrize("extra", [["--local-run"], ["--state-gate-mode", "skip"], ["--baseline"]])
def test_recording_never_accepts_trial_or_candidate_flags(tmp_path, monkeypatch, extra):
    base = tmp_path / "baseline.json"
    base.write_text("{}", encoding="utf-8")
    if extra == ["--baseline"]:
        extra = [*extra, str(base)]
    monkeypatch.setattr(sys, "argv", [
        "eval", "--manifest", "unused.json", "--out-dir", str(tmp_path), "--record-reference", "a" * 40,
        "--state-gate-mode", "e2e", "--data-dir", str(tmp_path), *extra,
    ])
    check = Mock(side_effect=AssertionError("invalid reference reached source validation"))
    monkeypatch.setattr(evaluator, "verify_reference_checkout", check)
    assert evaluator.main() == 2
    check.assert_not_called()
