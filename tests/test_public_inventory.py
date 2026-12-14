"""Offline contracts for the frozen public inventory diagnostic."""

from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import struct
import subprocess
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_public_inventory as public  # noqa: E402


def _image(seed: int, width: int = 12, height: int = 8) -> np.ndarray:
    values = np.arange(width * height * 3, dtype=np.uint16) + seed
    return (values % 256).astype(np.uint8).reshape(height, width, 3)


def _png(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def _label(image: np.ndarray, box: list[int], uid: str = "a" * 24) -> dict:
    x, y, w, h = box
    digest = hashlib.sha256(struct.pack("<II", w, h) + image[y:y + h, x:x + w].tobytes()).hexdigest()
    return dict(uid=uid, name="synthetic item", bbox=box, pixels=digest, grid=[1, 1],
                template=0.8, margin=0.2, ocr=0.99)


@pytest.fixture
def fixture_data():
    atlas, image = _image(17, height=4), _image(39)
    atlas_raw, image_raw = _png(atlas), _png(image)
    items = []
    for i, origin in enumerate(("barter", "barter", "materials")):
        label = _label(atlas, [i * 4, 0, 4, 4], chr(97 + i) * 24)
        label.update(origin=origin, source=f"valid/source-{i}.jpg",
                     source_sha256=str(i + 1) * 64, source_bbox=[i * 4, 0, 4, 4],
                     category="synthetic", annotation=i)
        items.append(label)
    frame = dict(name="public-1.png", source="公开原图.png", kind="full", size=[12, 8],
                 sha256=hashlib.sha256(image_raw).hexdigest(),
                 items=[_label(image, [0, 0, 4, 4]), _label(image, [8, 0, 4, 4], "b" * 24)])
    spec = dict(version=1, revision="1" * 40,
                sheet=dict(name="cells.png", size=[12, 4],
                           sha256=hashlib.sha256(atlas_raw).hexdigest(), items=items),
                frames=[frame])
    return spec, atlas_raw, image_raw


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An offline test attempted a real HTTP request")
    monkeypatch.setattr(public.httpx, "stream", forbidden)


def test_frozen_manifest_identity_counts_and_bundled_pixels() -> None:
    raw = (public.BENCHMARK / "manifest.json").read_bytes()
    spec = json.loads(raw)
    assert public.manifest_identity(raw) == "e5cee340af3698af8d850ed5427e539dbe2dbd79e73b875a0ff24485c8e1fb27"
    assert public.manifest_identity(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")) == public.manifest_identity(raw)
    assert spec["revision"] == "7d657a12a041ee6f32e92c32f5a2c63aa51c8270"
    assert spec["sheet"]["sha256"] == "89f3e35e7f31beafb4fdf91482e8e140a2f71f07013cd42e2b8ed85e605e1d3d"
    crops = public.verify(spec, (public.BENCHMARK / "cells.png").read_bytes())
    assert len(crops) == 21
    assert [len(f["items"]) for f in spec["frames"]] == [39, 21, 50, 8]
    assert [f["kind"] for f in spec["frames"]] == ["crop", "crop", "full", "full"]
    assert len({i["pixels"] for image in [spec["sheet"], *spec["frames"]] for i in image["items"]}) == 139
    assert sum(i["origin"] == "materials" for i in spec["sheet"]["items"]) == 3


@pytest.mark.parametrize(("path", "value"), [
    (("version",), 2), (("revision",), "main"), (("frames",), []),
    (("sheet", "items"), []), (("frames", 0, "items"), []),
    (("sheet", "name"), "../cells.png"), (("frames", 0, "name"), "C:\\frame.png"),
    (("frames", 0, "source"), "../private.png"), (("frames", 0, "source"), "https://other.test/a.png"),
    (("frames", 0, "source"), "bad\n.png"), (("frames", 0, "kind"), "negative"),
    (("frames", 0, "size"), [True, 8]), (("frames", 0, "size"), [0, 8]),
    (("frames", 0, "sha256"), "bad"),
    (("sheet", "items", 0, "bbox"), [-1, 0, 4, 4]),
    (("sheet", "items", 0, "bbox"), [0, 0, 0, 4]),
    (("sheet", "items", 0, "bbox"), [0, 0, 40, 4]),
    (("sheet", "items", 0, "bbox"), [0.0, 0, 4, 4]),
    (("sheet", "items", 0, "bbox"), [0, 0, 4]),
    (("sheet", "items", 0, "uid"), "unknown"),
    (("sheet", "items", 0, "name"), ""),
    (("sheet", "items", 0, "pixels"), "bad"),
    (("sheet", "items", 0, "grid"), [0, 1]),
    (("sheet", "items", 0, "grid"), [1, 2]),
    (("sheet", "items", 0, "template"), 0.55),
    (("sheet", "items", 0, "margin"), float("nan")),
    (("sheet", "items", 0, "ocr"), True),
    (("sheet", "items", 0, "origin"), "unapproved"),
    (("sheet", "items", 0, "source"), "valid/../source.jpg"),
    (("sheet", "items", 0, "source"), "valid//source.jpg"),
    (("sheet", "items", 0, "source_sha256"), ""),
    (("sheet", "items", 0, "source_bbox"), [0, 0, -1, 4]),
    (("sheet", "items", 0, "category"), ""),
    (("sheet", "items", 0, "annotation"), -1),
])
def test_invalid_metadata_is_rejected(fixture_data, path, value) -> None:
    spec, raw, _ = fixture_data
    target = spec
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        public.verify(spec, raw)


@pytest.mark.parametrize("missing", ["revision", "sheet", "frames"])
def test_missing_manifest_fields_are_rejected(fixture_data, missing) -> None:
    spec, raw, _ = fixture_data
    del spec[missing]
    with pytest.raises(ValueError):
        public.verify(spec, raw)


@pytest.mark.parametrize("missing", ["uid", "bbox", "pixels", "grid", "template", "margin", "ocr",
                                     "source", "source_sha256", "source_bbox", "category", "annotation"])
def test_missing_label_metadata_is_rejected(fixture_data, missing) -> None:
    spec, raw, _ = fixture_data
    del spec["sheet"]["items"][0][missing]
    with pytest.raises(ValueError):
        public.verify(spec, raw)


@pytest.mark.parametrize("kind", ["pixels", "box", "source_label", "frame", "source_path", "source_hash"])
def test_duplicate_labels_and_frames_are_rejected(fixture_data, kind) -> None:
    spec, raw, _ = fixture_data
    first, second = spec["sheet"]["items"][:2]
    if kind == "pixels":
        second["pixels"] = first["pixels"]
    elif kind == "box":
        second["bbox"] = first["bbox"]
    elif kind == "source_label":
        second.update(source=first["source"], source_bbox=first["source_bbox"])
    else:
        extra = copy.deepcopy(spec["frames"][0])
        if kind != "frame":
            extra["name"] = "public-2.png"
        if kind == "source_path":
            extra["sha256"] = "e" * 64
        elif kind == "source_hash":
            extra["source"] = "另一个.png"
        spec["frames"].append(extra)
    with pytest.raises(ValueError):
        public.verify(spec, raw)


def test_corrupt_image_dimensions_and_pixels_fail(fixture_data) -> None:
    spec, raw, _ = fixture_data
    with pytest.raises(ValueError, match="hash"):
        public.verify(spec, raw + b"corrupt")
    bad = copy.deepcopy(spec)
    bad["sheet"]["size"][0] += 1
    with pytest.raises(ValueError, match="dimensions"):
        public.verify(bad, raw)
    bad = copy.deepcopy(spec)
    bad["sheet"]["items"][0]["pixels"] = "f" * 64
    with pytest.raises(ValueError, match="Crop"):
        public.verify(bad, raw)
    garbage = b"not an image"
    with pytest.raises(ValueError):
        public.decode(garbage, dict(sha256=public.sha(garbage), size=[1, 1]))


def _http(monkeypatch, raw: bytes, status: int = 200):
    calls = []

    @contextmanager
    def stream(method, url, **kwargs):
        calls.append((method, url, kwargs))
        response = httpx.Response(status, content=raw, request=httpx.Request(method, url))
        try:
            yield response
        finally:
            response.close()

    monkeypatch.setattr(public.httpx, "stream", stream)
    return calls


def test_fetch_is_explicit_pinned_verified_and_cached(fixture_data, tmp_path, monkeypatch) -> None:
    spec, _, raw = fixture_data
    frame = spec["frames"][0]
    cache = tmp_path / "cache"
    with pytest.raises(FileNotFoundError):
        public.read_frame(frame, spec["revision"], cache, fetch=False)
    assert not cache.exists()
    calls = _http(monkeypatch, raw)
    expected = public.read_frame(frame, spec["revision"], cache, fetch=True)
    assert (cache / frame["name"]).read_bytes() == raw
    assert len(calls) == 1
    method, url, options = calls[0]
    assert method == "GET"
    assert url == public.SOURCE + "/" + spec["revision"] + "/tests/samples/%E5%85%AC%E5%BC%80%E5%8E%9F%E5%9B%BE.png"
    assert options["follow_redirects"] is False
    assert np.array_equal(public.read_frame(frame, spec["revision"], cache, fetch=True), expected)
    assert len(calls) == 1


@pytest.mark.parametrize("problem", ["corrupt", "redirect", "too_large", "pixels"])
def test_failed_fetch_never_saves_unverified_bytes(fixture_data, tmp_path, monkeypatch, problem) -> None:
    spec, _, raw = fixture_data
    frame = spec["frames"][0]
    if problem == "pixels":
        frame["items"][0]["pixels"] = "f" * 64
    if problem == "too_large":
        monkeypatch.setattr(public, "MAX_IMAGE_BYTES", len(raw) - 1)
    _http(monkeypatch, b"corrupt" if problem == "corrupt" else raw, 302 if problem == "redirect" else 200)
    with pytest.raises((ValueError, httpx.HTTPStatusError)):
        public.read_frame(frame, spec["revision"], tmp_path / "cache", fetch=True)
    assert not (tmp_path / "cache").exists()


def test_corrupt_existing_cache_is_not_overwritten_or_refetched(fixture_data, tmp_path) -> None:
    spec, _, _ = fixture_data
    frame = spec["frames"][0]
    path = tmp_path / frame["name"]
    path.write_bytes(b"bad cache")
    with pytest.raises(ValueError, match="hash"):
        public.read_frame(frame, spec["revision"], tmp_path, fetch=True)
    assert path.read_bytes() == b"bad cache"


@pytest.mark.parametrize(("field", "value"), [("name", "../outside.png"), ("source", "../../other.png")])
def test_read_frame_cannot_escape_fixed_source(fixture_data, tmp_path, field, value) -> None:
    spec, _, _ = fixture_data
    spec["frames"][0][field] = value
    with pytest.raises(ValueError):
        public.read_frame(spec["frames"][0], spec["revision"], tmp_path, fetch=True)


def test_default_cli_is_read_only_and_has_no_implicit_network(fixture_data, tmp_path, monkeypatch, capsys) -> None:
    spec, atlas, _ = fixture_data
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    (benchmark / "manifest.json").write_text(json.dumps(spec), encoding="utf-8")
    (benchmark / "cells.png").write_bytes(atlas)
    monkeypatch.setattr(public, "BENCHMARK", benchmark)
    cache = tmp_path / "missing-cache"
    monkeypatch.setattr(sys, "argv", ["public", "--cache-dir", str(cache)])
    assert public.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["release_gate"] is False
    assert result["frames_verified"] == 0
    assert result["bundled_cells"] == 3
    assert result["missing_frames"] == ["public-1.png"]
    assert not cache.exists()
    assert "retrieval" not in result and "partial_uid" not in result


def test_icons_cli_remains_offline_with_all_queries_unmatched(fixture_data, tmp_path, monkeypatch, capsys) -> None:
    from tkf_price.data.icon_index import IconIndex

    spec, atlas, _ = fixture_data
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    (benchmark / "manifest.json").write_text(json.dumps(spec), encoding="utf-8")
    (benchmark / "cells.png").write_bytes(atlas)
    monkeypatch.setattr(public, "BENCHMARK", benchmark)
    fake_index = SimpleNamespace(total_indexed=5, match_batch=lambda queries, top_k: [[] for _ in queries])
    monkeypatch.setattr(IconIndex, "load", lambda path: fake_index)
    monkeypatch.setattr(sys, "argv", ["public", "--icons", "--cache-dir", str(tmp_path / "cache")])
    assert public.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["retrieval"] == {"barter": {"count": 2, "top1": 0, "top5": 0},
                                   "materials": {"count": 1, "top1": 0, "top5": 0}}
    assert result["frames_verified"] == 0 and "partial_uid" not in result


def test_run_without_fetch_stops_at_missing_frame(fixture_data, tmp_path, monkeypatch) -> None:
    spec, atlas, _ = fixture_data
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    (benchmark / "manifest.json").write_text(json.dumps(spec), encoding="utf-8")
    (benchmark / "cells.png").write_bytes(atlas)
    monkeypatch.setattr(public, "BENCHMARK", benchmark)
    monkeypatch.setattr(public, "replay", lambda *a: pytest.fail("Missing frame reached replay"))
    monkeypatch.setattr(sys, "argv", ["public", "--run", "--cache-dir", str(tmp_path / "cache")])
    with pytest.raises(FileNotFoundError):
        public.main()


def test_lookup_groups_all_queries_including_empty_and_top5(fixture_data) -> None:
    spec, raw, _ = fixture_data
    crops = public.verify(spec, raw)
    items = spec["sheet"]["items"]
    expected = [[SimpleNamespace(uid=items[0]["uid"])], [],
                [SimpleNamespace(uid="f" * 24), SimpleNamespace(uid=items[2]["uid"])]]

    class Index:
        def match_batch(self, queries, *, top_k):
            assert top_k == 5 and len(queries) == 3
            assert all(query[1:] == (1, 1) for query in queries)
            return expected

    scores = public.lookup(Index(), crops, items)
    assert scores == {"barter": {"count": 2, "top1": 1, "top5": 1},
                      "materials": {"count": 1, "top1": 0, "top5": 1}}
    expected.pop()
    with pytest.raises(ValueError):
        public.lookup(Index(), crops, items)


def _score_data():
    frames = []
    for name, kind in (("full.png", "full"), ("crop.png", "crop")):
        frames.append(dict(name=name, kind=kind, size=[12, 8], items=[
            dict(bbox=[0, 0, 4, 4], uid="a" * 24),
            dict(bbox=[8, 0, 4, 4], uid="b" * 24),
        ]))
    correct = dict(x=0, y=0, w=4, h=4, uid="a" * 24, tagged=True)
    wrong = dict(correct, x=8, uid="c" * 24)
    unknown = dict(correct, x=4)
    raw_only = dict(wrong, uid="b" * 24, tagged=False)
    cases = {
        "full.png": dict(shape=[12, 8], tier="full", items_e2e=[correct, raw_only],
                         items=[correct, wrong, unknown], e2e_tagged_count=1, tagged_count=3),
        "crop.png": dict(shape=[12, 8], tier="crop", items_e2e=[],
                         items=[correct, dict(correct), raw_only], e2e_tagged_count=0, tagged_count=2),
    }
    identities = {"full.png": "1" * 64, "crop.png": "2" * 64}
    report = dict(run_kind="local_trial", state_gate_mode="both", total_cases=2,
                  image_identity_version=public.IMAGE_IDENTITY_VERSION,
                  dataset_image_sha256=identities.copy(), cases=cases)
    return frames, report, identities


def test_partial_score_uses_display_tags_f2_and_one_to_one_unknown_regions() -> None:
    frames, report, identities = _score_data()
    result = public.partial_score(frames, report, identities)
    groups = result["by_kind"]
    assert groups["full"]["f2"] == dict(known=2, correct=1, wrong=0, missed=1, unscored=0)
    assert groups["full"]["ungated"] == dict(known=2, correct=1, wrong=1, missed=0, unscored=1)
    assert groups["crop"]["f2"] == dict(known=2, correct=0, wrong=0, missed=2, unscored=0)
    assert groups["crop"]["ungated"] == dict(known=2, correct=1, wrong=0, missed=1, unscored=1)
    assert result["by_frame"]["full.png"]["f2"] == groups["full"]["f2"]
    assert result["iou_threshold"] == 0.45


@pytest.mark.parametrize(("width", "matched"), [(20, True), (21, False)])
def test_iou_threshold_is_045_without_containment_fallback(width, matched) -> None:
    frames, report, identities = _score_data()
    for frame in frames:
        frame["size"] = [40, 10]
        frame["items"] = [dict(bbox=[0, 0, 9, 10], uid="a" * 24)]
        case = report["cases"][frame["name"]]
        case["shape"] = [40, 10]
        tag = dict(x=0, y=0, w=width, h=10, uid="a" * 24, tagged=True)
        case.update(items=[tag], items_e2e=[tag], tagged_count=1, e2e_tagged_count=1)
    scored = public.partial_score(frames, report, identities)["by_kind"]["full"]["f2"]
    assert scored["correct"] == int(matched)
    assert scored["missed"] == scored["unscored"] == int(not matched)


@pytest.mark.parametrize("problem", ["identity", "identity_version", "count", "missing", "extra", "mode",
                                     "trial", "shape", "kind", "tag_count", "tag_flag", "tag_box",
                                     "empty_labels", "duplicate_identity"])
def test_report_missing_or_inconsistent_evidence_is_rejected(problem) -> None:
    frames, report, identities = _score_data()
    case = report["cases"]["full.png"]
    if problem == "identity":
        report["dataset_image_sha256"]["full.png"] = "e" * 64
    elif problem == "identity_version":
        report["image_identity_version"] = "old"
    elif problem == "count":
        report["total_cases"] = 3
    elif problem == "missing":
        del report["cases"]["crop.png"]
    elif problem == "extra":
        report["cases"]["extra.png"] = copy.deepcopy(case)
    elif problem == "mode":
        report["state_gate_mode"] = "skip"
    elif problem == "trial":
        report["run_kind"] = "regression"
    elif problem == "shape":
        case["shape"] = [8, 12]
    elif problem == "kind":
        case["tier"] = "crop"
    elif problem == "tag_count":
        case["e2e_tagged_count"] += 1
    elif problem == "tag_flag":
        case["items_e2e"][0]["tagged"] = 1
    elif problem == "tag_box":
        case["items_e2e"][0]["w"] = 0
    elif problem == "empty_labels":
        frames[0]["items"] = []
    else:
        identities["crop.png"] = identities["full.png"]
        report["dataset_image_sha256"] = identities.copy()
    with pytest.raises(ValueError):
        public.partial_score(frames, report, identities)


def _assets(directory: Path, specs) -> None:
    directory.mkdir()
    with closing(sqlite3.connect(directory / "tarkov_prices.db")) as db:
        db.execute("CREATE TABLE marker(value TEXT)")
        db.execute("INSERT INTO marker VALUES ('original')")
        db.commit()
    for name in ("icon_index.npz", "deep_index.npz"):
        (directory / name).write_bytes(name.encode())
    (directory / "icons").mkdir()
    (directory / "icons" / ("a" * 24 + ".webp")).write_bytes(b"synthetic icon fixture")
    (directory / "models").mkdir()
    for spec in specs:
        (directory / "models" / spec.filename).write_bytes(spec.filename.encode())


def test_sqlite_backup_includes_wal_and_cannot_mutate_source(tmp_path) -> None:
    source_dir = tmp_path / "source"
    _assets(source_dir, [])
    with closing(sqlite3.connect(source_dir / "tarkov_prices.db")) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("INSERT INTO marker VALUES ('committed WAL')")
        writer.commit()
        original = (source_dir / "tarkov_prices.db").read_bytes()
        with public.isolated_data(source_dir, []) as local:
            with closing(sqlite3.connect(local / "tarkov_prices.db")) as db:
                assert db.execute("SELECT value FROM marker ORDER BY rowid").fetchall() == [
                    ("original",), ("committed WAL",)]
                db.execute("DELETE FROM marker")
                db.commit()
            (local / "icon_index.npz").write_bytes(b"changed")
        assert not local.exists()
        assert (source_dir / "tarkov_prices.db").read_bytes() == original
        assert writer.execute("SELECT count(*) FROM marker").fetchone() == (2,)
        assert (source_dir / "icon_index.npz").read_bytes() == b"icon_index.npz"


def test_icon_copy_uses_only_uid_webp_files(tmp_path) -> None:
    source = tmp_path / "source"
    _assets(source, [])
    (source / "icons" / "private.txt").write_text("not a model asset")
    (source / "icons" / "unrelated.webp").write_bytes(b"junk")
    with public.isolated_data(source, []) as local:
        files = list((local / "icons").iterdir())
        assert [p.name for p in files] == ["a" * 24 + ".webp"]
        assert files[0].read_bytes() == b"synthetic icon fixture"


@pytest.mark.parametrize("problem", ["missing", "empty", "empty_icon"])
def test_missing_or_empty_local_icons_are_rejected(tmp_path, problem) -> None:
    source = tmp_path / "source"
    _assets(source, [])
    icon = source / "icons" / ("a" * 24 + ".webp")
    if problem == "empty_icon":
        icon.write_bytes(b"")
    else:
        icon.unlink()
        if problem == "missing":
            (source / "icons").rmdir()
    with pytest.raises(ValueError):
        with public.isolated_data(source, []):
            pytest.fail("Invalid icons reached the evaluator")


@pytest.mark.parametrize("directory", [True, False])
def test_symlinked_icon_material_is_rejected(tmp_path, directory) -> None:
    source = tmp_path / "source"
    _assets(source, [])
    icons = source / "icons"
    icon = icons / ("a" * 24 + ".webp")
    icon.unlink()
    target = tmp_path / "external"
    if directory:
        icons.rmdir()
        target.mkdir()
        link = icons
    else:
        target.write_bytes(b"external")
        link = icon
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError:
        pytest.skip("Symlinks unavailable for this Windows account")
    with pytest.raises(ValueError, match="symlink"):
        with public.isolated_data(source, []):
            pytest.fail("Symlinked material reached the evaluator")


@pytest.fixture
def replay_context(tmp_path, monkeypatch):
    from tkf_price.data import model_registry as registry

    specs = (registry.DINOV2_SPEC, registry.RAPIDOCR_DET_V4_SPEC,
             registry.RAPIDOCR_REC_V6_SMALL_SPEC, registry.RTMDET_4CLS_SPEC)
    data = tmp_path / "data"
    _assets(data, specs)
    monkeypatch.setattr(registry, "verify_model_file",
                        lambda path, spec: path.is_file() and path.read_bytes() == spec.filename.encode())
    frames, report, identities = _score_data()
    report["provenance"] = dict(active_detector=f"rtmdet:{registry.RTMDET_4CLS_SPEC.filename}",
                                active_rec_model_type="PP-OCRv6_small", db_mode="pve",
                                icon_indexed=4, deep_indexed=7, deep_enabled=True)
    return data, frames, report, identities


def test_replay_uses_real_script_local_trial_and_isolated_assets(replay_context, tmp_path, monkeypatch) -> None:
    data, frames, report, identities = replay_context
    original = {p.relative_to(data): p.read_bytes() for p in data.rglob("*") if p.is_file()}
    temporary = []

    def run(command, *, check):
        assert check is True
        assert command[:2] == [sys.executable, str(public.ROOT / "scripts/eval_all_cases.py")]
        assert "--local-run" in command and "--baseline" not in command
        assert command[command.index("--state-gate-mode") + 1] == "both"
        local = Path(command[command.index("--data-dir") + 1])
        assert local != data
        temporary.append(local)
        inputs = json.loads(Path(command[command.index("--manifest") + 1]).read_text())
        assert len(inputs) == 2
        assert all("gt_path" not in f and f["is_negative"] is False for f in inputs)
        with closing(sqlite3.connect(local / "tarkov_prices.db")) as db:
            db.execute("CREATE TABLE evaluator_write(value INTEGER)")
            db.commit()
        (local / "deep_index.npz").write_bytes(b"changed")
        output = Path(command[command.index("--out-dir") + 1])
        (output / "all_cases_report.json").write_text(json.dumps(report), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(public.subprocess, "run", run)
    result = public.replay(frames, identities, tmp_path / "cache", data, tmp_path / "output")
    assert result["by_kind"]["full"]["f2"]["correct"] == 1
    assert set(result["data_sha256"]) >= {"tarkov_prices.db", "icon_index.npz", "deep_index.npz"}
    assert {p.relative_to(data): p.read_bytes() for p in data.rglob("*") if p.is_file()} == original
    assert temporary and all(not p.exists() for p in temporary)


@pytest.mark.parametrize(("field", "value"), [
    ("active_detector", "classical"), ("active_rec_model_type", "PP-OCRv4"),
    ("icon_indexed", 0), ("deep_indexed", 0), ("deep_indexed", True),
    ("deep_enabled", False), ("db_mode", "pvp"),
])
def test_model_or_index_fallback_is_not_accepted(replay_context, tmp_path, monkeypatch, field, value) -> None:
    data, frames, report, identities = replay_context
    report["provenance"][field] = value

    def run(command, *, check):
        output = Path(command[command.index("--out-dir") + 1])
        (output / "all_cases_report.json").write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(public.subprocess, "run", run)
    with pytest.raises(ValueError):
        public.replay(frames, identities, tmp_path / "cache", data, tmp_path / "output")


def test_missing_model_fails_before_subprocess(replay_context, tmp_path, monkeypatch) -> None:
    data, frames, _, identities = replay_context
    next((data / "models").iterdir()).unlink()
    monkeypatch.setattr(public.subprocess, "run", lambda *a, **kw: pytest.fail("Missing model was accepted"))
    with pytest.raises(ValueError, match="Missing or invalid"):
        public.replay(frames, identities, tmp_path / "cache", data, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_subprocess_failure_is_propagated_and_temporary_data_removed(replay_context, tmp_path, monkeypatch) -> None:
    data, frames, _, identities = replay_context
    temporary = []

    def run(command, *, check):
        temporary.append(Path(command[command.index("--data-dir") + 1]))
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(public.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        public.replay(frames, identities, tmp_path / "cache", data, tmp_path / "output")
    assert temporary and all(not p.exists() for p in temporary)
