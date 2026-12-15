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


def _community_frame(width: int = 24, height: int = 16):
    ok, encoded = cv2.imencode(".jpg", _image(83, width, height), [cv2.IMWRITE_JPEG_QUALITY, 91])
    assert ok
    raw = encoded.tobytes()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    frame = dict(name="community-001.jpg", kind="community", size=[width, height],
                 source="https://images.steamusercontent.com/ugc/12345/" + "A" * 40 + "/",
                 post="https://steamcommunity.com/sharedfiles/filedetails/?id=12345",
                 sha256=hashlib.sha256(raw).hexdigest(),
                 items=[_label(image, [width - 4, height - 4, 4, 4])])
    return frame, raw


@pytest.fixture
def community_data():
    frame, raw = _community_frame()
    return dict(version=1, frames=[frame]), raw


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An offline test attempted a real HTTP request")
    monkeypatch.setattr(public.httpx, "stream", forbidden)
    monkeypatch.setattr(public.httpx.Client, "stream", forbidden)


def test_frozen_community_sources_and_scene_coverage() -> None:
    """Count independent frames, verified item regions and UI-only controls separately."""
    spec = json.loads((public.BENCHMARK / "manifest.json").read_bytes())
    raw = (public.BENCHMARK / "community.json").read_bytes()
    community = json.loads(raw)
    public.validate_manifest(spec, community)
    assert public.manifest_identity(raw) == "e48917f9f001842f8f97b04065e1160ee00ac5482517db744749ef6e52c4efba"
    marked, screens = community["frames"], community["screens"]
    all_frames = marked + screens
    assert len(all_frames) == len({f["sha256"] for f in all_frames}) == len({f["post"] for f in all_frames}) == 80
    assert len(marked) == 77 and len(screens) == 3
    assert all(len(f["items"]) >= 3 for f in marked) and all(not f["items"] for f in screens)
    rows = [item for f in marked for item in f["items"]]
    assert len(rows) == len({r["pixels"] for r in rows}) == 725
    assert len({r["uid"] for r in rows}) == 209
    assert set(public.SCREEN_SCENES) <= {f["scene"] for f in all_frames}
    assert {"trader_buy", "trader_sell"} <= {f["scene"] for f in screens}
    resolutions = [tuple(f["size"]) for f in all_frames]
    assert len(set(resolutions)) == 9
    assert resolutions.count((1920, 1080)) == 24 and resolutions.count((2560, 1440)) == 41
    assert resolutions.count((3840, 2160)) == 4 and resolutions.count((3440, 1440)) == 3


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


def test_community_manifest_adds_to_the_original_manifest(fixture_data, community_data) -> None:
    spec, atlas, _ = fixture_data
    community, _ = community_data
    assert len(public.verify(spec, atlas, community)) == 3
    assert [f["name"] for f in spec["frames"]] == ["public-1.png"]
    assert community["frames"][0]["kind"] == "community"


@pytest.mark.parametrize(("path", "value"), [
    (("version",), True), (("version",), 2), (("frames",), []),
    (("frames", 0, "name"), "../community-001.jpg"),
    (("frames", 0, "name"), "community-001.png"),
    (("frames", 0, "kind"), "full"), (("frames", 0, "items"), []),
    (("frames", 0, "size"), [True, 16]),
    (("frames", 0, "sha256"), "bad"),
    (("frames", 0, "post"), "https://steamcommunity.com/sharedfiles/filedetails/?id=12345&extra=1"),
    (("frames", 0, "post"), "https://other.test/sharedfiles/filedetails/?id=12345"),
    (("frames", 0, "items", 0, "pixels"), "bad"),
    (("frames", 0, "items", 0, "bbox"), [23, 15, 4, 4]),
    (("frames", 0, "items", 0, "ocr"), 0.5),
])
def test_invalid_community_metadata_is_rejected(fixture_data, community_data, path, value) -> None:
    spec, _, _ = fixture_data
    community, _ = community_data
    target = community
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        public.validate_manifest(spec, community)


@pytest.mark.parametrize(("old", "new"), [
    ("https://", "http://"),
    ("images.steamusercontent.com", "images.steamusercontent.com.other.test"),
    ("images.steamusercontent.com", "user@images.steamusercontent.com"),
    ("images.steamusercontent.com", "images.steamusercontent.com:443"),
    ("/ugc/12345/", "/ugc/../"),
    ("A" * 40, "a" * 40),
    ("A" * 40 + "/", "A" * 40),
    ("A/", "A/?imw=2560&&ima=fit&impolicy=Letterbox&imcolor=%23000000&letterbox=false"),
    ("A/", "A/?other=1"),
    ("A/", "A/#fragment"),
    ("A/", "A/\n"),
])
def test_community_source_requires_original_file_url(community_data, tmp_path, old, new) -> None:
    community, _ = community_data
    frame = community["frames"][0]
    frame["source"] = frame["source"].replace(old, new)
    with pytest.raises(ValueError, match="community source"):
        public.read_frame(frame, "1" * 40, tmp_path, fetch=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["name", "source", "post", "source_hash", "pixels"])
def test_community_deduplicates_within_and_across_manifests(fixture_data, community_data, problem) -> None:
    spec, _, _ = fixture_data
    community, _ = community_data
    frame = community["frames"][0]
    if problem == "source_hash":
        frame["sha256"] = spec["frames"][0]["sha256"]
    elif problem == "pixels":
        frame["items"][0]["pixels"] = spec["sheet"]["items"][0]["pixels"]
    else:
        extra = copy.deepcopy(frame)
        extra.update(name="community-002.jpg", source=frame["source"].replace("A" * 40, "B" * 40),
                     post=frame["post"].replace("12345", "67890"), sha256="e" * 64)
        extra["items"][0]["pixels"] = "f" * 64
        extra[problem] = frame[problem]
        community["frames"].append(extra)
    with pytest.raises(ValueError, match="Duplicate"):
        public.validate_manifest(spec, community)


def test_community_rejects_source_of_bundled_cells(fixture_data, community_data) -> None:
    spec, _, _ = fixture_data
    community, _ = community_data
    community["frames"][0]["sha256"] = spec["sheet"]["items"][0]["source_sha256"]
    with pytest.raises(ValueError, match="Duplicate case or source image"):
        public.validate_manifest(spec, community)


def test_community_jpeg_fetch_is_explicit_verified_and_cached(community_data, tmp_path, monkeypatch) -> None:
    community, raw = community_data
    frame = community["frames"][0]
    cache = tmp_path / "cache"
    with pytest.raises(FileNotFoundError):
        public.read_frame(frame, "1" * 40, cache, fetch=False)
    calls = _http(monkeypatch, raw)
    image = public.read_frame(frame, "1" * 40, cache, fetch=True)
    assert list(image.shape[1::-1]) == frame["size"]
    assert (cache / frame["name"]).read_bytes() == raw
    assert len(calls) == 1 and calls[0][:2] == ("GET", frame["source"])
    assert calls[0][2]["follow_redirects"] is False
    assert np.array_equal(public.read_frame(frame, "1" * 40, cache, fetch=True), image)
    assert len(calls) == 1


@pytest.mark.parametrize("problem", ["redirect", "too_large", "hash", "dimensions", "pixels", "png"])
def test_bad_community_download_never_enters_cache(community_data, tmp_path, monkeypatch, problem) -> None:
    community, raw = community_data
    frame = community["frames"][0]
    if problem == "too_large":
        monkeypatch.setattr(public, "MAX_IMAGE_BYTES", len(raw) - 1)
    elif problem == "hash":
        raw += b"changed"
    elif problem == "dimensions":
        frame["size"][0] += 1
    elif problem == "pixels":
        frame["items"][0]["pixels"] = "f" * 64
    elif problem == "png":
        raw = _png(_image(83, 24, 16))
        frame["sha256"] = public.sha(raw)
    calls = _http(monkeypatch, raw, 302 if problem == "redirect" else 200)
    with pytest.raises((ValueError, httpx.HTTPStatusError)):
        public.read_frame(frame, "1" * 40, tmp_path / "cache", fetch=True)
    assert len(calls) == 1
    assert not (tmp_path / "cache").exists()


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


@pytest.fixture
def community_cli(fixture_data, community_data, tmp_path, monkeypatch):
    spec, atlas, original_raw = fixture_data
    community, community_raw = community_data
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    (benchmark / "manifest.json").write_text(json.dumps(spec), encoding="utf-8")
    (benchmark / "community.json").write_text(json.dumps(community), encoding="utf-8")
    (benchmark / "cells.png").write_bytes(atlas)
    monkeypatch.setattr(public, "BENCHMARK", benchmark)
    return spec, community, original_raw, community_raw


def test_fetch_reuses_client_and_restarts_only_interrupted_file(community_cli, tmp_path, monkeypatch, capsys) -> None:
    _, community, original, jpeg = community_cli
    cache = tmp_path / "cache"
    frame = community["frames"][0]
    seen = []

    class Interrupted(httpx.SyncByteStream):
        def __iter__(self):
            yield jpeg[:20]
            raise httpx.ReadTimeout("broken transfer")

    @contextmanager
    def stream(client, method, url, **kwargs):
        seen.append((client, url))
        assert method == "GET" and kwargs["follow_redirects"] is False
        if len(seen) == 2:
            assert (cache / "public-1.png").read_bytes() == original
            response = httpx.Response(200, stream=Interrupted(), request=httpx.Request(method, url))
        else:
            assert not (cache / frame["name"]).exists()
            response = httpx.Response(200, content=original if len(seen) == 1 else jpeg,
                                      request=httpx.Request(method, url))
        try:
            yield response
        finally:
            response.close()

    monkeypatch.setattr(public.httpx.Client, "stream", stream)
    monkeypatch.setattr(sys, "argv", ["public", "--community", "--fetch", "--cache-dir", str(cache)])
    assert public.main() == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["frames_verified"] == 2
    assert "retrying once" in output.err
    assert len(seen) == 3 and seen[0][1].startswith(public.SOURCE + "/")
    assert all(client is seen[0][0] for client, _ in seen) and seen[0][0].is_closed
    assert seen[1][1] == seen[2][1] == frame["source"]
    assert (cache / frame["name"]).read_bytes() == jpeg
    assert public.main() == 0 and len(seen) == 3


@pytest.mark.parametrize("failure", ["timeout", "slow", "disconnect", "protocol"])
def test_interrupted_fetch_is_bounded_and_does_not_cache(community_data, tmp_path, monkeypatch, failure) -> None:
    community, raw = community_data
    frame = community["frames"][0]
    calls = []
    times = iter([0.0, 61.0, 100.0, 161.0])
    monkeypatch.setattr(public, "monotonic", lambda: next(times))

    @contextmanager
    def stream(method, url, **kwargs):
        calls.append(url)
        if failure != "slow":
            raise {"timeout": httpx.ConnectTimeout, "disconnect": httpx.ReadError,
                   "protocol": httpx.RemoteProtocolError}[failure]("interrupted")
        yield httpx.Response(200, content=raw, request=httpx.Request(method, url))

    monkeypatch.setattr(public.httpx, "stream", stream)
    with pytest.raises(httpx.TransportError):
        public.read_frame(frame, "1" * 40, tmp_path, fetch=True)
    assert calls == [frame["source"]] * 2
    assert not list(tmp_path.iterdir())


def test_community_is_opt_in_even_when_an_invalid_manifest_exists(community_cli, tmp_path, monkeypatch, capsys) -> None:
    spec, _, _, _ = community_cli
    (public.BENCHMARK / "community.json").write_bytes(b"invalid optional manifest")
    monkeypatch.setattr(sys, "argv", ["public", "--cache-dir", str(tmp_path / "cache")])
    assert public.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert "community_manifest_sha256" not in result and "community" not in result["labels_by_kind"]
    assert result["frame_labels"] == len(spec["frames"][0]["items"])


@pytest.mark.parametrize("problem", ["missing", "null", "invalid"])
def test_requested_community_manifest_cannot_silently_fall_back(community_cli, tmp_path, monkeypatch, problem) -> None:
    path = public.BENCHMARK / "community.json"
    if problem == "missing":
        path.unlink()
    else:
        path.write_bytes(b"null" if problem == "null" else b"not JSON")
    monkeypatch.setattr(sys, "argv", ["public", "--community", "--cache-dir", str(tmp_path / "cache")])
    with pytest.raises((ValueError, FileNotFoundError)):
        public.main()
    assert not (tmp_path / "cache").exists()


def test_community_summary_preserves_both_manifests_and_reports_missing(community_cli, tmp_path,
                                                                      monkeypatch, capsys) -> None:
    spec, community, _, _ = community_cli
    monkeypatch.setattr(sys, "argv", ["public", "--community", "--cache-dir", str(tmp_path / "cache")])
    assert public.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["manifest_sha256"] == public.manifest_identity((public.BENCHMARK / "manifest.json").read_bytes())
    assert result["community_manifest_sha256"] == public.manifest_identity(
        (public.BENCHMARK / "community.json").read_bytes())
    assert result["frame_labels"] == sum(len(f["items"]) for f in [*spec["frames"], *community["frames"]])
    assert result["labels_by_kind"] == dict(full=2, crop=0, community=1)
    assert result["frames_by_kind"]["community"] == dict(total=1, verified=0, missing=1)
    assert result["missing_frames"] == ["public-1.png", "community-001.jpg"]
    assert result["frames_complete"] is False and result["release_gate"] is False
    assert "partial_uid" not in result and not (tmp_path / "cache").exists()


def test_community_run_requires_all_images_before_replay(community_cli, tmp_path, monkeypatch) -> None:
    spec, _, original_raw, _ = community_cli
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / spec["frames"][0]["name"]).write_bytes(original_raw)
    monkeypatch.setattr(public, "replay", lambda *a: pytest.fail("Missing community image reached replay"))
    monkeypatch.setattr(sys, "argv", ["public", "--community", "--run", "--cache-dir", str(cache)])
    with pytest.raises(FileNotFoundError, match="community-001.jpg"):
        public.main()


def test_decoded_image_duplicates_across_kinds_are_rejected(community_cli, tmp_path, monkeypatch) -> None:
    spec, community, _, _ = community_cli
    cache = tmp_path / "cache"
    cache.mkdir()
    for frame in [*spec["frames"], *community["frames"]]:
        (cache / frame["name"]).write_bytes(b"source fixture")
    monkeypatch.setattr(public, "read_frame", lambda *a, **kw: _image(39))
    monkeypatch.setattr(sys, "argv", ["public", "--community", "--cache-dir", str(cache)])
    with pytest.raises(ValueError, match="Duplicate source image"):
        public.main()


def test_community_run_keeps_original_frames_and_writes_both_manifest_digests(community_cli, tmp_path,
                                                                          monkeypatch, capsys) -> None:
    from tkf_price.data.icon_index import IconIndex

    spec, community, original_raw, community_raw = community_cli
    cache, output = tmp_path / "cache", tmp_path / "output"
    cache.mkdir()
    for frame, raw in ((spec["frames"][0], original_raw), (community["frames"][0], community_raw)):
        (cache / frame["name"]).write_bytes(raw)
    monkeypatch.setattr(IconIndex, "load", lambda path: SimpleNamespace(
        total_indexed=1, match_batch=lambda queries, top_k: [[] for _ in queries]))

    def replay(frames, identities, source_cache, data, out):
        assert frames == [*spec["frames"], *community["frames"]]
        assert source_cache == cache and out == output
        assert len(identities) == 2 and len(set(identities.values())) == 2
        out.mkdir()
        return {"diagnostic_fixture": True}

    monkeypatch.setattr(public, "replay", replay)
    monkeypatch.setattr(sys, "argv", ["public", "--community", "--run", "--cache-dir", str(cache),
                                      "--out-dir", str(output)])
    assert public.main() == 0
    capsys.readouterr()
    result = json.loads((output / "public_score.json").read_text())
    assert result["manifest_sha256"] == public.manifest_identity((public.BENCHMARK / "manifest.json").read_bytes())
    assert result["community_manifest_sha256"] == public.manifest_identity(
        (public.BENCHMARK / "community.json").read_bytes())
    assert result["frames_verified"] == 2 and result["frames_complete"] is True
    assert result["frames_by_kind"]["community"] == dict(total=1, verified=1, missing=0)
    assert result["release_gate"] is False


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


def test_community_partial_labels_keep_unknown_regions_unscored() -> None:
    frames, report, identities = _score_data()
    community = dict(name="community-001.jpg", kind="community", size=[2560, 1440], items=[
        dict(bbox=[2480, 1360, 40, 40], uid="a" * 24),
        dict(bbox=[2520, 1400, 40, 40], uid="b" * 24),
    ])
    frames.append(community)
    tags = [dict(x=2480, y=1360, w=40, h=40, uid="a" * 24, tagged=True),
            dict(x=2520, y=1400, w=40, h=40, uid="c" * 24, tagged=True),
            dict(x=0, y=0, w=40, h=40, uid="d" * 24, tagged=True)]
    report["cases"][community["name"]] = dict(shape=[2560, 1440], tier="community",
        items_e2e=tags, items=tags, e2e_tagged_count=3, tagged_count=3)
    identities[community["name"]] = "3" * 64
    report.update(total_cases=3, dataset_image_sha256=identities.copy())
    result = public.partial_score(frames, report, identities)
    assert result["by_kind"]["community"]["f2"] == dict(known=2, correct=1, wrong=1, missed=0, unscored=1)
    assert result["by_kind"]["community"]["ungated"] == result["by_kind"]["community"]["f2"]
    assert result["by_frame"][community["name"]]["kind"] == "community"
    assert result["by_frame"][community["name"]]["label_status"] == "partial"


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


def test_widescreen_community_jpeg_keeps_source_path_shape_and_coordinates(replay_context, tmp_path,
                                                                        monkeypatch) -> None:
    data, frames, report, identities = replay_context
    frame, raw = _community_frame(2560, 1440)
    cache = tmp_path / "cache"
    cache.mkdir()
    path = cache / frame["name"]
    path.write_bytes(raw)
    image = public.read_frame(frame, "1" * 40, cache, fetch=False)
    assert image.shape == (1440, 2560, 3)
    assert public.cut(image, frame["items"][0]).shape == (4, 4, 3)
    frames.append(frame)
    identities[frame["name"]] = public.image_identity(image)
    tag = dict(x=2556, y=1436, w=4, h=4, uid=frame["items"][0]["uid"], tagged=True)
    report["cases"][frame["name"]] = dict(shape=[2560, 1440], tier="community", items_e2e=[tag],
        items=[tag], e2e_tagged_count=1, tagged_count=1)
    report.update(total_cases=3, dataset_image_sha256=identities.copy())

    def run(command, *, check):
        entries = json.loads(Path(command[command.index("--manifest") + 1]).read_text())
        assert entries[-1] == dict(name=frame["name"], tier="community", path=str(path.resolve()), is_negative=False)
        assert path.read_bytes() == raw
        output = Path(command[command.index("--out-dir") + 1])
        (output / "all_cases_report.json").write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(public.subprocess, "run", run)
    result = public.replay(frames, identities, cache, data, tmp_path / "output")
    assert result["by_kind"]["community"]["f2"] == dict(known=1, correct=1, wrong=0, missed=0, unscored=0)
    assert path.read_bytes() == raw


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


def _screen_frame(scene="inspection"):
    frame, raw = _community_frame(28, 20)
    frame.update(name="screen-001.jpg", kind="screen", scene=scene, items=[],
                 source=frame["source"].replace("12345", "67890").replace("A" * 40, "C" * 40),
                 post=frame["post"].replace("12345", "67890"))
    return frame, raw


@pytest.mark.parametrize("scene", ["stash", "character", "in_raid", "container", "inspection",
                                   "trader_buy", "trader_sell"])
def test_optional_screens_accept_scene_metadata_without_labels(fixture_data, community_data, scene) -> None:
    spec, _, _ = fixture_data
    community, _ = community_data
    screen, _ = _screen_frame(scene)
    community["screens"] = [screen]
    community["frames"][0]["scene"] = "container"
    public.validate_manifest(spec, community)
    assert community["frames"][0]["items"] and screen["items"] == []


@pytest.mark.parametrize("problem", ["screens_type", "scene_missing", "scene_unknown", "kind", "name",
                                      "items_missing", "items_nonempty", "community_empty", "misplaced_screen",
                                      "community_scene", "source", "duplicate_source", "duplicate_post",
                                      "duplicate_hash", "sheet_source_hash"])
def test_screen_metadata_cannot_bypass_label_or_source_contracts(fixture_data, community_data, problem) -> None:
    spec, _, _ = fixture_data
    community, _ = community_data
    screen, _ = _screen_frame()
    community["screens"] = [screen]
    if problem == "screens_type":
        community["screens"] = None
    elif problem == "scene_missing":
        del screen["scene"]
    elif problem == "scene_unknown":
        screen["scene"] = "unknown"
    elif problem == "kind":
        screen["kind"] = "community"
    elif problem == "name":
        screen["name"] = "../screen-001.jpg"
    elif problem == "items_missing":
        del screen["items"]
    elif problem == "items_nonempty":
        screen["items"] = copy.deepcopy(community["frames"][0]["items"])
    elif problem == "community_empty":
        community["frames"][0]["items"] = []
    elif problem == "misplaced_screen":
        community["frames"].append(screen)
        community["screens"] = []
    elif problem == "community_scene":
        community["frames"][0]["scene"] = "trader_buy"
    elif problem == "source":
        screen["source"] = screen["source"].replace("images.steamusercontent.com", "other.test")
    elif problem == "sheet_source_hash":
        screen["sha256"] = spec["sheet"]["items"][0]["source_sha256"]
    else:
        field = {"duplicate_source": "source", "duplicate_post": "post", "duplicate_hash": "sha256"}[problem]
        screen[field] = community["frames"][0][field]
    with pytest.raises(ValueError):
        public.validate_manifest(spec, community)


def test_screen_jpeg_uses_the_same_explicit_download_and_cache_validation(tmp_path, monkeypatch) -> None:
    screen, raw = _screen_frame()
    with pytest.raises(FileNotFoundError):
        public.read_frame(screen, "1" * 40, tmp_path, fetch=False)
    calls = _http(monkeypatch, raw)
    image = public.read_frame(screen, "1" * 40, tmp_path, fetch=True)
    assert list(image.shape[1::-1]) == screen["size"]
    assert (tmp_path / screen["name"]).read_bytes() == raw
    assert calls[0][1] == screen["source"] and calls[0][2]["follow_redirects"] is False
    assert np.array_equal(public.read_frame(screen, "1" * 40, tmp_path, fetch=True), image)
    assert len(calls) == 1


@pytest.mark.parametrize("problem", ["hash", "dimensions", "png"])
def test_empty_screen_labels_do_not_skip_jpeg_integrity(tmp_path, monkeypatch, problem) -> None:
    screen, raw = _screen_frame()
    if problem == "hash":
        raw += b"changed"
    elif problem == "dimensions":
        screen["size"][0] += 1
    else:
        raw = _png(_image(83, 28, 20))
        screen["sha256"] = public.sha(raw)
    _http(monkeypatch, raw)
    with pytest.raises(ValueError):
        public.read_frame(screen, "1" * 40, tmp_path / "cache", fetch=True)
    assert not (tmp_path / "cache").exists()


def _scene_evidence():
    frames, report, identities = _score_data()
    community = dict(name="community-001.jpg", kind="community", scene="container", size=[12, 8],
                     items=copy.deepcopy(frames[0]["items"]))
    case = copy.deepcopy(report["cases"]["full.png"])
    case.update(tier="community", e2e_inventory_open=True)
    for prediction in case["items_e2e"]:
        prediction["via"] = "icon"
    screen, _ = _screen_frame("trader_buy")
    inspection = dict(name="screen-002.jpg", kind="screen", scene="inspection", size=[32, 24], items=[])
    inspect = dict(x=1, y=1, w=4, h=4, uid="f" * 24, tagged=True, via="inspect_item")
    screen_case = dict(shape=screen["size"], tier="screen", e2e_inventory_open=False,
                       items_e2e=[], e2e_tagged_count=0)
    inspection_case = dict(shape=inspection["size"], tier="screen", e2e_inventory_open=True,
                           items_e2e=[inspect, dict(inspect, tagged=False)], e2e_tagged_count=1)
    frames.extend([community, screen, inspection])
    report["cases"].update({community["name"]: case, screen["name"]: screen_case,
                            inspection["name"]: inspection_case})
    identities.update({community["name"]: "3" * 64, screen["name"]: "4" * 64, inspection["name"]: "5" * 64})
    report.update(total_cases=5, dataset_image_sha256=identities.copy())
    partial = dict(by_frame={community["name"]: dict(f2=dict(known=2, correct=1, wrong=0, missed=1, unscored=0))})
    return frames, report, identities, partial


def test_scene_scoring_separates_unlabeled_screens_from_uid_denominators() -> None:
    frames, report, identities, partial = _scene_evidence()
    result = public.scene_score(frames, report, identities, partial)
    assert result["expectations_checked"] == 3 and result["expectations_met"] is True
    labeled = result["labeled_by_scene"]["container"]
    assert labeled["f2"] == dict(known=2, correct=1, wrong=0, missed=1, unscored=0)
    assert labeled["gate_correct"] == 1 and labeled["gate_wrong"] == 0
    inspection = result["screens_by_scene"]["inspection"]
    assert inspection["inspect_item_results"] == 2 and inspection["inspect_item_tags"] == 1
    assert "f2" not in inspection and "known" not in inspection and "correct" not in inspection
    trader = result["by_frame"]["screen-001.jpg"]
    assert trader["expected_open"] is False and trader["gate_correct"] is True
    assert trader["tagged"] == 0 and trader["trader_zero_tags"] is True


@pytest.mark.parametrize("scene", ["stash", "character", "in_raid", "container", "inspection",
                                   "trader_buy", "trader_sell"])
def test_each_screen_scene_has_an_explicit_gate_expectation(scene) -> None:
    frames, report, identities, partial = _scene_evidence()
    screen = frames[-2]
    screen["scene"] = scene
    expected = scene not in ("trader_buy", "trader_sell")
    report["cases"][screen["name"]]["e2e_inventory_open"] = expected
    detail = public.scene_score(frames, report, identities, partial)["by_frame"][screen["name"]]
    assert detail["expected_open"] is expected and detail["gate_correct"] is True


@pytest.mark.parametrize("problem", ["opened_trader", "tagged_trader", "closed_inventory"])
def test_scene_violations_are_reported_even_when_the_process_completed(problem) -> None:
    frames, report, identities, partial = _scene_evidence()
    if problem == "opened_trader":
        report["cases"]["screen-001.jpg"]["e2e_inventory_open"] = True
    elif problem == "tagged_trader":
        case = report["cases"]["screen-001.jpg"]
        case.update(items_e2e=[dict(x=0, y=0, w=4, h=4, uid="a" * 24, tagged=True, via="icon")],
                    e2e_tagged_count=1)
    else:
        report["cases"]["community-001.jpg"]["e2e_inventory_open"] = False
    result = public.scene_score(frames, report, identities, partial)
    assert result["expectations_met"] is False
    if problem == "tagged_trader":
        assert result["screens_by_scene"]["trader_buy"]["trader_nonzero_tag_frames"] == 1
    else:
        bucket, scene = ("screens_by_scene", "trader_buy") if problem == "opened_trader" else (
            "labeled_by_scene", "container")
        assert result[bucket][scene]["gate_wrong"] == 1


def test_unknown_labeled_scene_records_observations_without_claiming_gate_correctness() -> None:
    frames, report, identities, partial = _scene_evidence()
    del frames[-3]["scene"]
    result = public.scene_score(frames, report, identities, partial)
    unknown = result["labeled_by_scene"]["unknown"]
    assert unknown["frames"] == 1 and unknown["opened"] == 1
    assert unknown["gate_checked"] == unknown["gate_correct"] == unknown["gate_wrong"] == 0
    assert result["by_frame"]["community-001.jpg"]["gate_correct"] is None


@pytest.mark.parametrize("problem", ["case_missing", "case_extra", "count", "identities", "identity_version",
                                      "trial", "mode", "shape", "kind", "open_missing", "open_type",
                                      "items_missing", "tag_count_missing", "tag_count_wrong", "via_missing",
                                      "tagged_type", "tag_box"])
def test_scene_scoring_rejects_missing_or_inconsistent_actual_evidence(problem) -> None:
    frames, report, identities, partial = _scene_evidence()
    case = report["cases"]["screen-002.jpg"]
    if problem == "case_missing":
        del report["cases"]["screen-001.jpg"]
    elif problem == "case_extra":
        report["cases"]["extra.jpg"] = copy.deepcopy(case)
    elif problem == "count":
        report["total_cases"] = 4
    elif problem == "identities":
        report["dataset_image_sha256"]["screen-001.jpg"] = "f" * 64
    elif problem == "identity_version":
        report["image_identity_version"] = "old"
    elif problem == "trial":
        report["run_kind"] = "release"
    elif problem == "mode":
        report["state_gate_mode"] = "skip"
    elif problem == "shape":
        case["shape"] = [20, 28]
    elif problem == "kind":
        case["tier"] = "community"
    elif problem == "open_missing":
        del case["e2e_inventory_open"]
    elif problem == "open_type":
        case["e2e_inventory_open"] = 1
    elif problem == "items_missing":
        del case["items_e2e"]
    elif problem == "tag_count_missing":
        del case["e2e_tagged_count"]
    elif problem == "tag_count_wrong":
        case["e2e_tagged_count"] = 2
    elif problem == "via_missing":
        del case["items_e2e"][1]["via"]
    elif problem == "tagged_type":
        case["items_e2e"][0]["tagged"] = 1
    else:
        case["items_e2e"][0]["w"] = 0
    with pytest.raises(ValueError):
        public.scene_score(frames, report, identities, partial)


def test_screen_cli_summary_counts_frames_without_expanding_item_labels(community_cli, tmp_path, monkeypatch, capsys):
    _, community, _, _ = community_cli
    screen, _ = _screen_frame("trader_sell")
    community["screens"] = [screen]
    community["frames"][0]["scene"] = "character"
    (public.BENCHMARK / "community.json").write_text(json.dumps(community), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["public", "--community", "--cache-dir", str(tmp_path / "cache")])
    assert public.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["frame_labels"] == 3 and result["labels_by_kind"] == dict(full=2, crop=0, community=1)
    assert result["frames_by_kind"]["screen"] == dict(total=1, verified=0, missing=1)
    assert result["scene_frames"] == dict(community={"character": 1}, screen={"trader_sell": 1})
    assert "screen-001.jpg" in result["missing_frames"] and result["frames_complete"] is False
    assert "scene_diagnostics" not in result


def test_screen_run_requires_missing_scene_image_before_replay(community_cli, tmp_path, monkeypatch):
    spec, community, original_raw, community_raw = community_cli
    screen, _ = _screen_frame()
    community["screens"] = [screen]
    (public.BENCHMARK / "community.json").write_text(json.dumps(community), encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    for frame, raw in ((spec["frames"][0], original_raw), (community["frames"][0], community_raw)):
        (cache / frame["name"]).write_bytes(raw)
    monkeypatch.setattr(public, "replay", lambda *a: pytest.fail("Missing screen reached replay"))
    monkeypatch.setattr(sys, "argv", ["public", "--community", "--run", "--cache-dir", str(cache)])
    with pytest.raises(FileNotFoundError, match="screen-001.jpg"):
        public.main()


def test_screen_identity_is_deduplicated_against_labeled_frames(community_cli, tmp_path, monkeypatch):
    spec, community, _, _ = community_cli
    screen, _ = _screen_frame()
    community["screens"] = [screen]
    (public.BENCHMARK / "community.json").write_text(json.dumps(community), encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    for frame in [*spec["frames"], *community["frames"], screen]:
        (cache / frame["name"]).write_bytes(b"source fixture")
    monkeypatch.setattr(public, "read_frame", lambda frame, *a, **kw: _image(39 if frame["kind"] == "full" else 83))
    monkeypatch.setattr(sys, "argv", ["public", "--community", "--cache-dir", str(cache)])
    with pytest.raises(ValueError, match="Duplicate source image"):
        public.main()


def test_screen_cli_writes_scene_failures_separately_from_partial_uid(community_cli, tmp_path, monkeypatch, capsys):
    from tkf_price.data.icon_index import IconIndex

    spec, community, original_raw, community_raw = community_cli
    screen, screen_raw = _screen_frame("trader_sell")
    community["screens"] = [screen]
    (public.BENCHMARK / "community.json").write_text(json.dumps(community), encoding="utf-8")
    cache, out = tmp_path / "cache", tmp_path / "output"
    cache.mkdir()
    for frame, raw in ((spec["frames"][0], original_raw), (community["frames"][0], community_raw), (screen, screen_raw)):
        (cache / frame["name"]).write_bytes(raw)
    monkeypatch.setattr(IconIndex, "load", lambda path: SimpleNamespace(
        total_indexed=1, match_batch=lambda queries, top_k: [[] for _ in queries]))

    def replay(frames, identities, source_cache, data, output):
        assert len(frames) == len(identities) == 3 and frames[-1]["kind"] == "screen"
        output.mkdir()
        return dict(by_kind={"community": {"f2": {"known": 1}}},
                    scene_diagnostics={"expectations_met": False, "expectations_checked": 1})

    monkeypatch.setattr(public, "replay", replay)
    monkeypatch.setattr(sys, "argv", ["public", "--community", "--run", "--cache-dir", str(cache),
                                      "--out-dir", str(out)])
    assert public.main() == 0
    capsys.readouterr()
    result = json.loads((out / "public_score.json").read_text())
    assert result["scene_diagnostics"]["expectations_met"] is False
    assert "scene_diagnostics" not in result["partial_uid"] and "screen" not in result["partial_uid"]["by_kind"]
    assert "screen" not in result["labels_by_kind"] and result["release_gate"] is False


def test_replay_keeps_raw_scene_evidence_and_scores_only_labeled_frames(replay_context, tmp_path, monkeypatch):
    data, original_frames, report, original_ids = replay_context
    scene_frames, scene_report, identities, _ = _scene_evidence()
    frames = [*original_frames, *scene_frames[-3:]]
    report["cases"] = scene_report["cases"]
    report.update(total_cases=5, dataset_image_sha256=identities.copy())
    original_bytes = json.dumps(report, indent=2) + "\n"

    def run(command, *, check):
        assert check is True and "--local-run" in command and "--gt-dir" not in command
        assert command[command.index("--state-gate-mode") + 1] == "both"
        entries = json.loads(Path(command[command.index("--manifest") + 1]).read_text())
        assert len(entries) == 5 and all("gt_path" not in entry for entry in entries)
        assert entries[-2]["tier"] == entries[-1]["tier"] == "screen"
        assert entries[-2]["is_negative"] is True and entries[-1]["is_negative"] is False
        output = Path(command[command.index("--out-dir") + 1])
        (output / "all_cases_report.json").write_text(original_bytes, encoding="utf-8")

    monkeypatch.setattr(public.subprocess, "run", run)
    out = tmp_path / "output"
    result = public.replay(frames, identities, tmp_path / "cache", data, out)
    assert (out / "all_cases_report.json").read_text(encoding="utf-8") == original_bytes
    assert set(result["by_kind"]) == {"full", "crop", "community"}
    assert set(result["by_frame"]) == {"full.png", "crop.png", "community-001.jpg"}
    assert result["by_kind"]["community"]["f2"] == dict(known=2, correct=1, wrong=0, missed=1, unscored=0)
    assert result["scene_diagnostics"]["expectations_met"] is True
    assert result["scene_diagnostics"]["screens_by_scene"]["inspection"]["inspect_item_tags"] == 1
    assert original_ids == {"full.png": "1" * 64, "crop.png": "2" * 64}
