"""热更新模块单元测试：验证 SHA 检查、离线容错、ZIP 增量覆写代码并严格保留本地 data/.venv/config.yaml。"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from unittest.mock import patch

from tkf_price.updater import _fetch_remote_head, apply_hot_update, check_for_updates


def _build_fake_release_zip(new_main_body: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("tkf-price-main/src/tkf_price/__init__.py", '__version__ = "0.4.0"\n')
        zf.writestr("tkf-price-main/src/tkf_price/main.py", new_main_body)
        zf.writestr("tkf-price-main/config.default.yaml", "game:\n  mode: pve\n")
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

    with patch("tkf_price.updater._download_archive_zip", return_value=fake_zip):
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
