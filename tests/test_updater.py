"""热更新模块单元测试：验证 SHA 检查、离线容错、ZIP 增量覆写代码并严格保留本地 data/.venv/config.yaml。"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from tkf_price.updater import _fetch_remote_head, apply_hot_update, check_for_updates


def _build_fake_release_zip(new_main_body: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("tkf-price-main/src/tkf_price/__init__.py", '__version__ = "0.4.0"\n')
        zf.writestr("tkf-price-main/src/tkf_price/main.py", new_main_body)
        zf.writestr("tkf-price-main/config.default.yaml", "game:\n  lang: zh\n")
        zf.writestr("tkf-price-main/pyproject.toml", '[project]\nname = "tkf-price"\n')
    return buf.getvalue()


def test_check_for_updates_compares_sha_and_handles_offline(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    data_dir = app_dir / "data"
    data_dir.mkdir(parents=True)
    (data_dir / ".installed_commit").write_text("1111111aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", encoding="utf-8")

    # 1) 远端 SHA 相同 -> has_update=False
    with patch(
        "tkf_price.updater._fetch_remote_head",
        return_value=("1111111aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "same commit", "2026-12-02T00:00:00Z"),
    ):
        r1 = check_for_updates(app_dir=app_dir, data_dir=data_dir)
        assert r1.has_update is False and r1.error == ""

    # 2) 远端有新提交 -> has_update=True
    with patch(
        "tkf_price.updater._fetch_remote_head",
        return_value=("2222222bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "fix flicker", "2026-12-02T01:00:00Z"),
    ):
        r2 = check_for_updates(app_dir=app_dir, data_dir=data_dir)
        assert r2.has_update is True and r2.short_remote == "2222222"

    # 3) 断网异常 -> 安全返回 has_update=False，不抛异常阻塞启动
    with patch("tkf_price.updater._fetch_remote_head", side_effect=RuntimeError("offline")):
        r3 = check_for_updates(app_dir=app_dir, data_dir=data_dir)
        assert r3.has_update is False and "offline" in r3.error


def test_apply_hot_update_zip_replaces_src_and_preserves_user_data(tmp_path: Path) -> None:
    app_dir = tmp_path / "tkf-price-main"
    src_pkg = app_dir / "src" / "tkf_price"
    data_dir = app_dir / "data"
    venv_dir = app_dir / ".venv"
    src_pkg.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    venv_dir.mkdir(parents=True)

    # 构造旧代码、废弃文件、以及严禁破坏的用户本地数据
    (src_pkg / "main.py").write_text("# old main\n", encoding="utf-8")
    (src_pkg / "obsolete_mod.py").write_text("# should be deleted\n", encoding="utf-8")
    (app_dir / "pyproject.toml").write_text('[project]\nname = "tkf-price"\n', encoding="utf-8")
    (app_dir / "config.yaml").write_text("user_custom: true\n", encoding="utf-8")
    (data_dir / "tarkov_prices.db").write_bytes(b"SQLITE_USER_DB")
    (data_dir / "deep_index.npz").write_bytes(b"USER_DEEP_INDEX")
    (venv_dir / "keep.txt").write_text("KEEP_VENV", encoding="utf-8")

    fake_zip = _build_fake_release_zip("# updated main v2\n")
    target_sha = "abcdef1234567890abcdef1234567890abcdef12"

    from tkf_price.updater import write_source_manifest

    write_source_manifest(app_dir, "1" * 40, published=True)
    with (
        patch("tkf_price.updater._download_archive_zip", return_value=fake_zip),
        patch("tkf_price.updater._run_source_self_check", return_value=True),
    ):
        res = apply_hot_update(app_dir=app_dir, data_dir=data_dir, target_sha=target_sha)

    assert res.updated is True
    assert res.new_sha == target_sha
    assert (src_pkg / "main.py").read_text(encoding="utf-8") == "# updated main v2\n"
    assert not (src_pkg / "obsolete_mod.py").exists()
    assert (data_dir / ".installed_commit").read_text(encoding="utf-8") == target_sha
    # 严格核验本地用户配置、数据库、视觉索引与虚拟环境毫发无损！
    assert (app_dir / "config.yaml").read_text(encoding="utf-8") == "user_custom: true\n"
    assert (data_dir / "tarkov_prices.db").read_bytes() == b"SQLITE_USER_DB"
    assert (data_dir / "deep_index.npz").read_bytes() == b"USER_DEEP_INDEX"
    assert (venv_dir / "keep.txt").read_text(encoding="utf-8") == "KEEP_VENV"


def test_fetch_remote_head_never_sends_github_token_to_mirror_hosts() -> None:
    """P1 安全回归测试：api.github.com 失败回退第三方镜像时，严禁附带 Authorization 头。"""
    seen_calls: list[tuple[str, dict[str, str]]] = []
    valid_sha = "abcdef1234567890abcdef1234567890abcdef12"
    atom_xml = (
        f"<feed><entry><id>tag:github.com,2008:Grit::Commit/{valid_sha}</id>"
        f"<title>public update</title><updated>2026-12-03T00:00:00Z</updated></entry></feed>"
    )

    class _FakeResp:
        def __init__(self, status_code: int, text: str = "") -> None:
            self.status_code = status_code
            self.text = text

        def json(self) -> dict:
            return {}

    class _FakeClient:
        def __init__(self, *args, headers=None, **kwargs) -> None:
            self._default_headers = dict(headers or {})

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def get(self, url: str, headers: dict[str, str] | None = None) -> _FakeResp:
            merged = {**self._default_headers, **(headers or {})}
            seen_calls.append((url, merged))
            if "api.github.com" in url:
                return _FakeResp(403)
            if "ghfast.top" in url:
                return _FakeResp(200, atom_xml)
            return _FakeResp(502)

    with patch("tkf_price.updater.httpx.Client", _FakeClient):
        sha, msg, dt = _fetch_remote_head(
            repo="Jeislu/tkf-price",
            branch="main",
            github_token="test-token-do-not-leak",
        )

    assert sha == valid_sha
    assert msg == "public update"
    assert dt == "2026-12-03T00:00:00Z"
    assert len(seen_calls) == 3  # api.github.com -> github.com atom -> ghfast.top atom
    assert seen_calls[0][0].startswith("https://api.github.com/")
    assert seen_calls[0][1].get("Authorization") == "Bearer test-token-do-not-leak"
    for url, hdrs in seen_calls[1:]:
        assert "Authorization" not in hdrs, f"Token leaked to non-API host: {url}"


def test_download_archive_zip_uses_only_official_github_and_scopes_token() -> None:
    """供应链安全回归：热更新代码包仅允许官方 GitHub 域名，绝不走无校验第三方代理，且 Token 仅发给 api.github.com。"""
    import pytest

    from tkf_price.updater import _download_archive_zip

    seen_calls: list[tuple[str, dict[str, str]]] = []
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("tkf-price-main/src/tkf_price/main.py", "# clean\n" * 2000)
    fake_zip = buf.getvalue()

    class _FakeResp:
        def __init__(self, status_code: int, content: bytes = b"") -> None:
            self.status_code = status_code
            self.content = content

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def get(self, url: str, headers: dict[str, str] | None = None) -> _FakeResp:
            seen_calls.append((url, dict(headers or {})))
            if "api.github.com" in url:
                return _FakeResp(403)
            return _FakeResp(200, fake_zip)

    with patch("tkf_price.updater.httpx.Client", _FakeClient):
        out = _download_archive_zip(
            repo="Jeislu/tkf-price",
            branch="main",
            github_token="test-token-do-not-leak",
        )

    assert out == fake_zip
    assert len(seen_calls) == 2
    assert seen_calls[0][0].startswith("https://api.github.com/")
    assert seen_calls[0][1].get("Authorization") == "Bearer test-token-do-not-leak"
    assert seen_calls[1][0].startswith("https://github.com/")
    assert "Authorization" not in seen_calls[1][1]
    assert all("ghfast" not in u and "gh-proxy" not in u for u, _ in seen_calls)

    with pytest.raises(ValueError):
        _download_archive_zip(repo="bad/repo/inject")


def test_model_registry_verifies_sha256_and_rejects_tampered_mirror(tmp_path: Path) -> None:
    """Tier S-1 回归：镜像文件若 SHA-256 不匹配必须立即拒绝并继续下一源，合法文件校验通过后原子落盘。"""
    import hashlib

    from tkf_price.data.model_registry import ModelSpec, ensure_model, verify_model_file

    good_bytes = b"ONNX_GOOD_PAYLOAD" * 100
    bad_bytes = b"TAMPERED_PAYLOAD!" * 100
    good_sha = hashlib.sha256(good_bytes).hexdigest()

    spec = ModelSpec(
        key="test_model",
        filename="test_model.onnx",
        sha256=good_sha,
        min_bytes=100,
        urls=("https://mirror-bad.example/m.onnx", "https://mirror-good.example/m.onnx"),
        description="test",
    )

    class _StreamResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def __enter__(self) -> _StreamResp:
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self, chunk_size: int = 131072):
            yield self._payload

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def stream(self, method: str, url: str) -> _StreamResp:
            return _StreamResp(bad_bytes if "mirror-bad" in url else good_bytes)

    with patch("tkf_price.data.model_registry.httpx.Client", _FakeClient):
        out = ensure_model(spec, tmp_path)

    assert out is not None
    assert out.read_bytes() == good_bytes
    assert verify_model_file(out, spec) is True


def test_frozen_check_for_updates_compares_release_semver_and_parses_sha256() -> None:
    """v0.4.2 回归：独立打包版 (.exe) 严格按 GitHub Releases 语义版本号比对，并提取 SHA-256 摘要。"""
    from tkf_price.updater import _extract_release_sha256, _is_newer_version

    assert _is_newer_version("v0.4.2", "0.4.1") is True
    assert _is_newer_version("v0.4.2", "0.4.2") is False
    assert _is_newer_version("v0.4.1", "0.4.2") is False
    assert _is_newer_version("v0.10.0", "0.4.9") is True

    sha = "a" * 64
    assert _extract_release_sha256({"digest": f"sha256:{sha}"}, "") == sha
    assert _extract_release_sha256(None, f"- SHA-256：`{sha}`") == sha

    with patch(
        "tkf_price.updater._fetch_latest_release",
        return_value=(
            "v0.4.2",
            "tkf-price v0.4.2",
            "2026-12-04T15:00:00Z",
            "https://github.com/Jeislu/tkf-price/releases/download/v0.4.2/tkf-price-windows-x64.zip",
            sha,
        ),
    ):
        r_new = check_for_updates(is_frozen=True, current_version="0.4.1")
        assert r_new.has_update is True
        assert r_new.is_release_update is True
        assert r_new.short_remote == "v0.4.2"
        assert r_new.asset_sha256 == sha

        r_same = check_for_updates(is_frozen=True, current_version="0.4.2")
        assert r_same.has_update is False


def test_download_frozen_release_zip_enforces_official_host_and_sha256(tmp_path: Path) -> None:
    """v0.4.2 安全回归：独立更新包拒绝非官方域名，校验 SHA-256 拦截被篡改的回退镜像。"""
    import hashlib

    import pytest

    from tkf_price.updater import _download_frozen_release_zip

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("tkf-price.exe", b"MZ_NEW_EXE" * 200)
    good_zip = buf.getvalue()
    good_sha = hashlib.sha256(good_zip).hexdigest()

    # 1) 非官方域名直接拒绝
    with pytest.raises(ValueError):
        _download_frozen_release_zip(
            "https://evil.example/tkf-price-windows-x64.zip",
            tmp_path / "evil.zip",
            expected_sha256=good_sha,
            min_bytes=100,
        )

    # 2) 官方直连失败 + 镜像 SHA-256 被篡改 -> 必须拒绝并清理 .part
    class _StreamResp:
        def __init__(self, status: int, data: bytes) -> None:
            self._status = status
            self._data = data

        def __enter__(self) -> _StreamResp:
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def raise_for_status(self) -> None:
            if self._status >= 400:
                raise RuntimeError(f"HTTP {self._status}")

        def iter_bytes(self, chunk_size: int = 131072):
            yield self._data

    seen_urls: list[str] = []

    class _FakeTamperedClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self) -> _FakeTamperedClient:
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def stream(self, method: str, url: str) -> _StreamResp:
            seen_urls.append(url)
            if url.startswith("https://github.com/"):
                return _StreamResp(502, b"")
            return _StreamResp(200, b"TAMPERED_DATA" * 200)

    with patch("tkf_price.updater.httpx.Client", _FakeTamperedClient):
        with pytest.raises(RuntimeError, match="SHA-256"):
            _download_frozen_release_zip(
                "https://github.com/Jeislu/tkf-price/releases/download/v0.4.2/tkf-price-windows-x64.zip",
                tmp_path / "bad.zip",
                expected_sha256=good_sha,
                min_bytes=100,
            )
    assert len(seen_urls) == 2
    assert not (tmp_path / "bad.zip").exists()
    assert not (tmp_path / "bad.zip.part").exists()

    # 3) 镜像 SHA-256 一致 -> 校验通过落盘
    class _FakeGoodMirrorClient(_FakeTamperedClient):
        def stream(self, method: str, url: str) -> _StreamResp:
            if url.startswith("https://github.com/"):
                return _StreamResp(502, b"")
            return _StreamResp(200, good_zip)

    with patch("tkf_price.updater.httpx.Client", _FakeGoodMirrorClient):
        out_sha = _download_frozen_release_zip(
            "https://github.com/Jeislu/tkf-price/releases/download/v0.4.2/tkf-price-windows-x64.zip",
            tmp_path / "good.zip",
            expected_sha256=good_sha,
            min_bytes=100,
        )
    assert out_sha == good_sha
    assert (tmp_path / "good.zip").read_bytes() == good_zip


@pytest.mark.parametrize("self_check_exit", [0, 17])
def test_frozen_exe_self_update_powershell_swap_preserves_data_and_config(tmp_path: Path, self_check_exit: int) -> None:
    """真实 PowerShell 文件事务与最小可执行替身；不代表真实打包应用验收。"""
    import shutil
    import subprocess
    import sys

    from tkf_price.updater import _prepare_frozen_exe_update

    if sys.platform != "win32":
        pytest.skip("PowerShell 文件事务仅在 Windows 执行")

    ps_exe = shutil.which("powershell.exe") or "powershell.exe"
    fixture_exe = tmp_path / "fixture.exe"
    fixture_path = str(fixture_exe).replace("'", "''")
    compile_result = subprocess.run(
        [ps_exe, "-NoProfile", "-NonInteractive", "-Command",
         f"Add-Type -TypeDefinition 'public class Probe {{ public static int Main(string[] args) {{ return {self_check_exit}; }} }}' -OutputAssembly '{fixture_path}' -OutputType ConsoleApplication"],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert compile_result.returncode == 0, compile_result.stderr
    new_exe_bytes = fixture_exe.read_bytes()

    app_dir = tmp_path / "逃离塔科夫 tkf-price"
    (app_dir / "_internal").mkdir(parents=True)
    (app_dir / "data").mkdir(parents=True)
    (app_dir / "tkf-price.exe").write_bytes(b"OLD_EXE_V041")
    (app_dir / "tkf-sync.exe").write_bytes(b"OLD_SYNC_V041")
    (app_dir / "_internal" / "old_lib.dll").write_bytes(b"OLD_DLL")
    (app_dir / "config.yaml").write_text("user_hotkey: F4\n", encoding="utf-8")
    (app_dir / "data" / "tarkov_prices.db").write_bytes(b"USER_PRICES_DB")

    # 构造模拟新版 Release ZIP（含新 exe、新 _internal、默认 config.yaml 与 config.default.yaml）
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("tkf-price.exe", new_exe_bytes)
        zf.writestr("tkf-sync.exe", b"NEW_SYNC_V042")
        zf.writestr("_internal/new_lib.dll", b"NEW_DLL_V042")
        zf.writestr("config.yaml", "default_should_not_overwrite: true\n")
        zf.writestr("config.default.yaml", "default_template: v042\n")
        zf.writestr("LICENSE", "MIT fixture\n")
        zf.writestr("THIRD_PARTY_NOTICES.md", "Fixture notices\n")
    fake_zip_bytes = zip_buf.getvalue()

    def _fake_dl(asset_url: str, dest_zip: Path, expected_sha256: str = "", min_bytes: int = 0) -> str:
        dest_zip.write_bytes(fake_zip_bytes)
        return "0" * 64

    with patch("tkf_price.updater._download_frozen_release_zip", side_effect=_fake_dl):
        res = _prepare_frozen_exe_update(
            app_dir=app_dir,
            target_tag="v0.4.2",
            asset_url="https://github.com/Jeislu/tkf-price/releases/download/v0.4.2/tkf-price-windows-x64.zip",
            min_bytes=10,
        )

    assert res.updated is True
    assert res.new_sha == "v0.4.2"
    helper = Path(res.helper_script)
    assert helper.exists()
    stage_root = helper.parent

    proc = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(helper),
            "-ParentPid",
            "0",
            "-SkipRelaunch",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if self_check_exit != 0:
        assert proc.returncode != 0
        assert (app_dir / "tkf-price.exe").read_bytes() == b"OLD_EXE_V041"
        assert (app_dir / "tkf-sync.exe").read_bytes() == b"OLD_SYNC_V041"
        assert (app_dir / "_internal/old_lib.dll").read_bytes() == b"OLD_DLL"
        assert not (app_dir / "_internal/new_lib.dll").exists()
        assert not (app_dir / "config.default.yaml").exists()
        assert not (app_dir / "LICENSE").exists()
        assert (app_dir / "config.yaml").read_text(encoding="utf-8") == "user_hotkey: F4\n"
        assert (app_dir / "data/tarkov_prices.db").read_bytes() == b"USER_PRICES_DB"
        assert not stage_root.exists()
        return
    assert proc.returncode == 0, f"Helper failed: stdout={proc.stdout} stderr={proc.stderr}"

    # 校验程序与 _internal 已完整替换、旧目录已清理、用户配置与数据库毫发无损！
    assert (app_dir / "tkf-price.exe").read_bytes() == new_exe_bytes
    assert (app_dir / "tkf-sync.exe").read_bytes() == b"NEW_SYNC_V042"
    assert (app_dir / "_internal" / "new_lib.dll").read_bytes() == b"NEW_DLL_V042"
    assert not (app_dir / "_internal" / "old_lib.dll").exists()
    assert not (app_dir / "_internal.old_update").exists()
    assert (app_dir / "config.default.yaml").read_text(encoding="utf-8") == "default_template: v042\n"
    assert (app_dir / "config.yaml").read_text(encoding="utf-8") == "user_hotkey: F4\n"
    assert (app_dir / "data" / "tarkov_prices.db").read_bytes() == b"USER_PRICES_DB"
    assert (app_dir / "data" / "update_helper.log").exists()
    assert not stage_root.exists()
