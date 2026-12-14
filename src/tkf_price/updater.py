"""自动热更新模块：支持 Git 仓库（含私有库免密 SSH/GCM）与 GitHub ZIP 解压目录一键增量热更新，严格保留本地物价库、模型与配置。"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from urllib.parse import urlparse

from tkf_price import _SOURCE_BOOTSTRAP, _source_import_guard

with _source_import_guard():
    import httpx

    from tkf_price import __version__ as _LOCAL_APP_VERSION
    from tkf_price.config import _runtime_app_dir, load_config


def _exclusive_source_operation(function):
    @wraps(function)
    def protected(*args, **kwargs):
        frozen = kwargs.get("is_frozen")
        if frozen is True or (frozen is None and getattr(sys, "frozen", False)):
            return function(*args, **kwargs)
        app_dir = kwargs.get("app_dir") or (args[0] if args else None) or _runtime_app_dir()
        if _SOURCE_BOOTSTRAP is None:
            return function(*args, **kwargs)
        with _SOURCE_BOOTSTRAP.source_guard(Path(app_dir).resolve()):
            return function(*args, **kwargs)
    return protected


logger = logging.getLogger(__name__)

GITHUB_REPO = "Jeislu/tkf-price"
GITHUB_BRANCH = "main"
FROZEN_ASSET_NAME = "tkf-price-windows-x64.zip"
_OFFICIAL_RELEASE_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "api.github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)
_SHA256_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")
SOURCE_MANIFEST_NAME = ".source_manifest.json"
_SOURCE_TRANSACTION_DIR = ".source_update"
_SOURCE_TRANSACTION_OWNER = b"tkf-price-source-update-v1\n"

_SYNC_ROOT_FILES: tuple[str, ...] = (
    "config.default.yaml",
    "pyproject.toml",
    "README.md",
    "一键启动.bat",
    "一键更新物价与图标.bat",
)


@dataclass
class UpdateCheckResult:
    has_update: bool
    local_sha: str
    remote_sha: str
    remote_message: str = ""
    remote_date: str = ""
    error: str = ""
    asset_url: str = ""
    asset_sha256: str = ""
    is_release_update: bool = False

    @property
    def short_remote(self) -> str:
        if not self.remote_sha:
            return ""
        if self.is_release_update or self.remote_sha.lower().startswith("v"):
            return self.remote_sha
        return self.remote_sha[:7]

    @property
    def short_local(self) -> str:
        if not self.local_sha:
            return "unknown"
        if self.is_release_update or self.local_sha.lower().startswith("v"):
            return self.local_sha
        return self.local_sha[:7]


@dataclass
class UpdateApplyResult:
    updated: bool
    new_sha: str = ""
    deps_changed: bool = False
    message: str = ""
    helper_script: str = ""


def _parse_semver(version_text: str) -> tuple[int, ...]:
    """解析语义化版本号（如 'v0.4.2' / '0.4.2' -> (0, 4, 2)），无法解析时返回空元组。"""
    cleaned = (version_text or "").strip().lstrip("vV")
    m = re.match(r"^(\d+(?:\.\d+)*)", cleaned)
    if not m:
        return ()
    return tuple(int(p) for p in m.group(1).split("."))


def _is_newer_version(remote_ver: str, local_ver: str) -> bool:
    rv = _parse_semver(remote_ver)
    lv = _parse_semver(local_ver)
    if not rv or not lv:
        return False
    max_len = max(len(rv), len(lv))
    rv_pad = rv + (0,) * (max_len - len(rv))
    lv_pad = lv + (0,) * (max_len - len(lv))
    return rv_pad > lv_pad


def _extract_release_sha256(asset_obj: dict | None, release_body: str = "") -> str:
    """优先读取 GitHub Asset 原生 digest 字段，其次从 Release 说明中的 SHA-256 校验行提取 64 位摘要。"""
    if isinstance(asset_obj, dict):
        digest = str(asset_obj.get("digest") or "").strip().lower()
        if digest.startswith("sha256:") and re.fullmatch(r"[0-9a-f]{64}", digest[7:]):
            return digest[7:]
    if release_body:
        for line in release_body.splitlines():
            if "sha-256" in line.lower() or "sha256" in line.lower():
                m = _SHA256_RE.search(line)
                if m:
                    return m.group(1).lower()
    return ""


def _fetch_latest_release(
    repo: str = GITHUB_REPO,
    github_token: str = "",
    timeout_sec: float = 6.0,
    asset_name: str = FROZEN_ASSET_NAME,
) -> tuple[str, str, str, str, str]:
    """查询 GitHub Releases 最新正式版本，返回 (tag, title, published_at, asset_url, asset_sha256)。"""
    repo = _validate_repo_slug(repo)
    token = _resolve_token(github_token)
    base_headers = {"User-Agent": f"tkf-price-updater/{_LOCAL_APP_VERSION}"}
    api_headers = {"Accept": "application/vnd.github+json"}
    if token:
        api_headers["Authorization"] = f"Bearer {token}"

    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    with httpx.Client(timeout=timeout_sec, follow_redirects=True, headers=base_headers) as client:
        # 1. 官方 Releases API（仅对 api.github.com 携带可选 Token）
        try:
            resp = client.get(api_url, headers=api_headers)
            if resp.status_code == 200:
                payload = resp.json()
                tag = str(payload.get("tag_name") or "").strip()
                title = str(payload.get("name") or tag).strip()
                pub = str(payload.get("published_at") or "").strip()
                body = str(payload.get("body") or "")
                assets = payload.get("assets") or []
                matched_asset: dict | None = None
                for a in assets:
                    if isinstance(a, dict) and str(a.get("name") or "") == asset_name:
                        matched_asset = a
                        break
                asset_url = str((matched_asset or {}).get("browser_download_url") or "").strip()
                if tag and not asset_url:
                    asset_url = f"https://github.com/{repo}/releases/download/{tag}/{asset_name}"
                sha256 = _extract_release_sha256(matched_asset, body)
                if tag and _parse_semver(tag):
                    return tag, title, pub, asset_url, sha256
        except Exception:
            pass

        # 2. 免 API 限流兜底：跟随 github.com/releases/latest 302 跳转解析最新 Tag（绝不发 Token）
        try:
            latest_web = f"https://github.com/{repo}/releases/latest"
            resp = client.get(latest_web)
            final_url = str(resp.url)
            m_tag = re.search(r"/releases/tag/([^/?#]+)", final_url)
            if m_tag:
                tag = m_tag.group(1).strip()
                if _parse_semver(tag):
                    asset_url = f"https://github.com/{repo}/releases/download/{tag}/{asset_name}"
                    return tag, f"tkf-price {tag}", "", asset_url, ""
        except Exception:
            pass

    raise RuntimeError("无法连接 GitHub Releases 查询最新打包版本（请检查网络或稍后重试）")


def _resolve_token(github_token: str = "") -> str:
    return (
        github_token.strip()
        or os.environ.get("TKF_GITHUB_TOKEN", "").strip()
        or os.environ.get("GITHUB_TOKEN", "").strip()
    )


def _marker_path(data_dir: Path) -> Path:
    return data_dir / ".installed_commit"


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    # 禁止后台 git 命令阻塞等待交互式密码输入
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def get_local_commit(app_dir: Path, data_dir: Path) -> str:
    """获取当前运行代码对应的 commit SHA（优先读取 git HEAD 或本地标记文件）。"""
    if (app_dir / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(app_dir),
                env=_git_env(),
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
            sha = proc.stdout.strip()
            if proc.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
                return sha.lower()
        except Exception:
            pass
    mp = _marker_path(data_dir)
    if mp.exists():
        try:
            sha = mp.read_text(encoding="utf-8").strip()
            if re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
                return sha.lower()
        except OSError:
            pass
    return ""


def _save_local_commit(data_dir: Path, sha: str) -> None:
    if not sha:
        return
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        _marker_path(data_dir).write_text(sha.strip().lower(), encoding="utf-8")
    except OSError as exc:
        logger.warning("写入版本标记文件失败: %s", exc)


def _source_file_hashes(app_dir: Path) -> dict[str, str]:
    """只记录升级会替换的代码和根文件；用户配置、缓存和模型不参与。"""
    source = app_dir / "src"
    if source.is_symlink() or not (source / "tkf_price" / "main.py").is_file():
        raise RuntimeError("源码目录不完整或包含符号链接，已停止自动更新")
    paths = list(source.rglob("*")) + [app_dir / name for name in _SYNC_ROOT_FILES]
    files: dict[str, str] = {}
    for path in paths:
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise RuntimeError("源码包含符号链接，已停止自动更新")
        if path.is_file():
            files[path.relative_to(app_dir).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(files.items()))


def write_source_manifest(app_dir: Path, commit: str, *, published: bool = False) -> Path:
    """分发打包入口；只有发布流程确认的完整上游源码才可显式标为 published。"""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError("源码分发基线必须使用完整的 40 位提交 SHA")
    path = app_dir / SOURCE_MANIFEST_NAME
    if path.is_symlink():
        raise RuntimeError("源码清单不能是符号链接")
    temp_dir = app_dir / _SOURCE_TRANSACTION_DIR / "staged" if (app_dir / _SOURCE_TRANSACTION_DIR / "journal.json").is_file() else None
    _write_bytes_atomic(path, _source_manifest_bytes(commit.lower(), bool(published), _source_file_hashes(app_dir)), temp_dir=temp_dir)
    return path


def _validate_source_baseline(app_dir: Path, data_dir: Path) -> None:
    path = app_dir / SOURCE_MANIFEST_NAME
    try:
        if path.is_symlink():
            raise ValueError("清单为符号链接")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (manifest.get("schema_version") != 1 or manifest.get("published") is not True
                or not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("commit", "")))):
            raise ValueError("基线未知或属于未发布源码包")
        if not manifest.get("files") or manifest["files"] != _source_file_hashes(app_dir):
            raise ValueError("源码或清单存在本地变动")
        marker = _marker_path(data_dir)
        if marker.is_symlink():
            raise ValueError("版本标记为符号链接")
        if marker.exists() and marker.read_text(encoding="utf-8").strip() != manifest["commit"]:
            raise ValueError("版本标记与源码基线不一致")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise RuntimeError(f"已保护本地源码，停止自动更新：{exc}。请使用新目录安装，或保留修改后手动升级。") from exc


def _git_remote_head(app_dir: Path, branch: str, timeout_sec: float = 4.5) -> str:
    """若为 Git 仓库，直接用 git ls-remote 查询远端 HEAD（兼容私有仓库 SSH / Windows 凭据管理器，零限流）。"""
    if not (app_dir / ".git").exists():
        return ""
    try:
        proc = subprocess.run(
            ["git", "ls-remote", "--heads", "origin", branch],
            cwd=str(app_dir),
            env=_git_env(),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            return ""
        for line in proc.stdout.splitlines():
            parts = line.strip().split()
            if parts and re.fullmatch(r"[0-9a-fA-F]{40}", parts[0]):
                return parts[0].lower()
    except Exception:
        pass
    return ""


def _fetch_remote_head(
    repo: str = GITHUB_REPO,
    branch: str = GITHUB_BRANCH,
    github_token: str = "",
    timeout_sec: float = 4.5,
    app_dir: Path | None = None,
) -> tuple[str, str, str]:
    """查询远端最新 commit (sha, message, iso_date)：依次尝试 git ls-remote -> GitHub API(含 Token) -> 公开 Atom 镜像。"""
    repo = _validate_repo_slug(repo)
    branch = (branch or "").strip()
    if not branch or not re.fullmatch(r"[A-Za-z0-9._/-]+", branch) or ".." in branch:
        raise ValueError(f"非法 Git 分支名: {branch!r}")
    if app_dir is not None:
        git_sha = _git_remote_head(app_dir, branch=branch, timeout_sec=max(12.0, timeout_sec))
        if git_sha:
            return git_sha, "", ""

    token = _resolve_token(github_token)
    api_url = f"https://api.github.com/repos/{repo}/commits/{branch}"
    base_headers = {"User-Agent": f"tkf-price-updater/{_LOCAL_APP_VERSION}"}
    api_headers = {"Accept": "application/vnd.github+json"}
    if token:
        api_headers["Authorization"] = f"Bearer {token}"

    saw_404 = False
    with httpx.Client(timeout=timeout_sec, follow_redirects=True, headers=base_headers) as client:
        # 1. GitHub Commits API（仅向官方 api.github.com 附带 Token，绝不透传给第三方镜像）
        try:
            resp = client.get(api_url, headers=api_headers)
            if resp.status_code == 200:
                payload = resp.json()
                sha = str(payload.get("sha", "")).strip().lower()
                commit_obj = payload.get("commit", {}) or {}
                msg = str(commit_obj.get("message", "")).splitlines()[0].strip()
                dt = str((commit_obj.get("committer") or {}).get("date", "")).strip()
                if re.fullmatch(r"[0-9a-f]{40}", sha):
                    return sha, msg, dt
            elif resp.status_code == 404:
                saw_404 = True
        except Exception:
            pass

        # 2. 免限流 Atom Feed（公开仓库支持直连与国内镜像，严格不携带任何认证头）
        atom_urls = (
            f"https://github.com/{repo}/commits/{branch}.atom",
            f"https://ghfast.top/https://github.com/{repo}/commits/{branch}.atom",
            f"https://gh-proxy.com/https://github.com/{repo}/commits/{branch}.atom",
        )
        for url in atom_urls:
            try:
                resp = client.get(url)
                if resp.status_code == 404:
                    saw_404 = True
                    continue
                if resp.status_code != 200:
                    continue
                xml_text = resp.text
                m_sha = re.search(r"Commit/([0-9a-fA-F]{40})", xml_text)
                if not m_sha:
                    continue
                sha = m_sha.group(1).lower()
                entry_part = xml_text.split("<entry>", 1)[1] if "<entry>" in xml_text else xml_text
                m_title = re.search(r"<title[^>]*>(.*?)</title>", entry_part, re.DOTALL)
                m_upd = re.search(r"<updated>(.*?)</updated>", entry_part)
                msg = (m_title.group(1).strip() if m_title else "")[:120]
                dt = m_upd.group(1).strip() if m_upd else ""
                return sha, msg, dt
            except Exception:
                continue

    if saw_404 and not token:
        raise RuntimeError(
            f"仓库 {repo} 当前为私有仓库：请使用 git clone（支持免密热更新）、在 config.yaml 填写 update.github_token，或将仓库设为公开"
        )
    raise RuntimeError("无法连接 GitHub 查询最新版本（请检查网络或稍后重试）")


def _parse_iso_timestamp(iso_str: str) -> float | None:
    if not iso_str:
        return None
    try:
        s = iso_str.replace("Z", "+00:00")
        return datetime.fromisoformat(s).astimezone(UTC).timestamp()
    except ValueError:
        return None


@_exclusive_source_operation
def check_for_updates(
    app_dir: Path | None = None,
    data_dir: Path | None = None,
    timeout_sec: float = 4.5,
    force_if_unknown: bool = False,
    repo: str = GITHUB_REPO,
    branch: str = GITHUB_BRANCH,
    github_token: str = "",
    *,
    is_frozen: bool | None = None,
    current_version: str | None = None,
) -> UpdateCheckResult:
    """检查远端是否有更新。独立打包版 (.exe) 对比 GitHub Releases 版本号；源码版对比分支 Commit SHA。"""
    frozen = getattr(sys, "frozen", False) if is_frozen is None else bool(is_frozen)
    if frozen:
        local_ver = (current_version or _LOCAL_APP_VERSION).strip()
        local_tag = local_ver if local_ver.lower().startswith("v") else f"v{local_ver}"
        try:
            tag, title, pub, asset_url, asset_sha = _fetch_latest_release(
                repo=repo,
                github_token=github_token,
                timeout_sec=max(timeout_sec, 6.0),
            )
        except Exception as exc:
            return UpdateCheckResult(
                has_update=False,
                local_sha=local_tag,
                remote_sha="",
                error=str(exc),
                is_release_update=True,
            )
        has_upd = _is_newer_version(tag, local_ver)
        return UpdateCheckResult(
            has_update=has_upd,
            local_sha=local_tag,
            remote_sha=tag,
            remote_message=title,
            remote_date=pub,
            asset_url=asset_url,
            asset_sha256=asset_sha,
            is_release_update=True,
        )

    root = (app_dir or _runtime_app_dir()).resolve()
    ddir = (data_dir or (root / "data")).resolve()
    recover_source_update(root, ddir)
    local_sha = get_local_commit(root, ddir)

    try:
        remote_sha, remote_msg, remote_date = _fetch_remote_head(
            repo=repo,
            branch=branch,
            github_token=github_token,
            timeout_sec=timeout_sec,
            app_dir=root,
        )
    except Exception as exc:
        return UpdateCheckResult(
            has_update=False,
            local_sha=local_sha,
            remote_sha="",
            error=str(exc),
        )

    if local_sha:
        has_upd = not remote_sha.startswith(local_sha) and not local_sha.startswith(remote_sha)
        return UpdateCheckResult(
            has_update=has_upd,
            local_sha=local_sha,
            remote_sha=remote_sha,
            remote_message=remote_msg,
            remote_date=remote_date,
        )

    if force_if_unknown:
        return UpdateCheckResult(
            has_update=True,
            local_sha="",
            remote_sha=remote_sha,
            remote_message=remote_msg,
            remote_date=remote_date,
        )

    return UpdateCheckResult(
        has_update=True,
        local_sha="",
        remote_sha=remote_sha,
        remote_message=remote_msg,
        remote_date=remote_date,
    )


def _copy_file_retry(src: Path, dst: Path, retries: int = 4, *, temp_dir: Path | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            _write_bytes_atomic(dst, src.read_bytes(), temp_dir=temp_dir)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.12 * (attempt + 1))


def _write_bytes_atomic(path: Path, body: bytes, *, temp_dir: Path | None = None) -> None:
    _SOURCE_BOOTSTRAP._write_bytes_atomic(path, body, temp_dir=temp_dir)


def _source_manifest_bytes(commit: str, published: bool, files: dict[str, str]) -> bytes:
    return (json.dumps({"schema_version": 1, "commit": commit, "published": published,
                        "files": files}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _checked_managed_path(root: Path, name: str) -> Path:
    return _SOURCE_BOOTSTRAP._checked_managed_path(root, name)


def _begin_source_transaction(root: Path, data_dir: Path, package_root: Path, new_sha: str) -> Path:
    transaction = root / _SOURCE_TRANSACTION_DIR
    transaction.mkdir(exist_ok=False)
    _write_bytes_atomic(transaction / "owner", _SOURCE_TRANSACTION_OWNER)
    old_files = _source_file_hashes(root)
    old_files[SOURCE_MANIFEST_NAME] = hashlib.sha256((root / SOURCE_MANIFEST_NAME).read_bytes()).hexdigest()
    new_files = _source_file_hashes(package_root)
    for name in _SYNC_ROOT_FILES:
        if name not in new_files and name in old_files:
            new_files[name] = old_files[name]
    new_manifest = _source_manifest_bytes(new_sha, True, dict(sorted(new_files.items())))
    new_files[SOURCE_MANIFEST_NAME] = hashlib.sha256(new_manifest).hexdigest()
    for name in old_files:
        _write_bytes_atomic(transaction / "backup" / name, _checked_managed_path(root, name).read_bytes())
    marker = _marker_path(data_dir)
    journal = {"schema_version": 1, "state": "pending", "commit": new_sha,
               "old_files": old_files, "new_files": new_files,
               "dependencies_may_have_changed": False,
               "old_marker": marker.read_bytes().hex() if marker.exists() else None,
               "data_dir_sha256": hashlib.sha256(str(data_dir.resolve()).encode("utf-8")).hexdigest()}
    _write_bytes_atomic(transaction / "journal.json", json.dumps(journal, sort_keys=True).encode("utf-8"))
    return transaction


def recover_source_update(app_dir: Path, data_dir: Path | None = None) -> bool:
    if _SOURCE_BOOTSTRAP is None:
        return False
    return _SOURCE_BOOTSTRAP.recover_source_update(app_dir, data_dir or app_dir / "data")


def _sync_source_tree(src_root: Path, dst_root: Path, *, temp_dir: Path | None = None) -> None:
    """安全同步 src/ 目录：覆盖新增/变更代码文件、清理已废弃 .py 文件，绝不触碰用户数据。"""
    expected_rel: set[Path] = set()
    for path in src_root.rglob("*"):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        rel = path.relative_to(src_root)
        if path.is_dir():
            (dst_root / rel).mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            expected_rel.add(rel)
            _copy_file_retry(path, dst_root / rel, temp_dir=temp_dir)

    if dst_root.exists():
        for existing in list(dst_root.rglob("*")):
            if "__pycache__" in existing.parts:
                continue
            if not existing.is_file():
                continue
            rel = existing.relative_to(dst_root)
            if rel not in expected_rel:
                existing.unlink()


def _redact_url_query(text: str) -> str:
    """脱敏错误日志中的查询参数（避免短时预签名 token 落盘）。"""
    return re.sub(r"(https?://[^\s?]+)\?[^\s'\"]+", r"\1?<redacted>", text)


def _validate_repo_slug(repo: str) -> str:
    slug = (repo or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", slug):
        raise ValueError(f"非法 GitHub 仓库名: {repo!r}")
    return slug


def _safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    """安全解压 ZIP：拒绝路径穿越 (Zip-Slip) 与符号链接成员。"""
    dest_root = dest_dir.resolve()
    for info in zf.infolist():
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise RuntimeError(f"拒绝解压包含符号链接的热更新包成员: {info.filename}")
        target = (dest_root / info.filename).resolve()
        if target != dest_root and dest_root not in target.parents:
            raise RuntimeError(f"拒绝路径穿越热更新包成员: {info.filename}")
    zf.extractall(dest_root)


def _download_archive_zip(
    repo: str = GITHUB_REPO,
    branch: str = GITHUB_BRANCH,
    github_token: str = "",
    timeout_sec: float = 30.0,
) -> bytes:
    """仅从 GitHub 官方域名下载代码压缩包（严禁经无完整性校验的第三方反代拉取可执行代码）。"""
    repo = _validate_repo_slug(repo)
    token = _resolve_token(github_token)
    headers = {"User-Agent": f"tkf-price-updater/{_LOCAL_APP_VERSION}"}
    urls: list[tuple[str, dict[str, str]]] = []
    if token:
        auth_headers = {
            **headers,
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        }
        urls.append((f"https://api.github.com/repos/{repo}/zipball/{branch}", auth_headers))
    archive_ref = branch if re.fullmatch(r"[0-9a-fA-F]{40}", branch) else f"refs/heads/{branch}"
    urls.append((f"https://github.com/{repo}/archive/{archive_ref}.zip", headers))

    last_err: Exception | None = None
    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        for url, req_headers in urls:
            try:
                logger.info("正在从 GitHub 官方源下载最新热更新代码包: %s", url)
                resp = client.get(url, headers=req_headers)
                resp.raise_for_status()
                content = resp.content
                if len(content) < 10_000:
                    raise RuntimeError(f"下载包体积异常 ({len(content)} bytes)")
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    if zf.testzip() is not None:
                        raise RuntimeError("ZIP 校验失败")
                return content
            except Exception as exc:
                last_err = exc
                logger.warning("热更新源不可用 (%s): %s", url, _redact_url_query(str(exc)))
    raise RuntimeError(f"GitHub 官方热更新下载失败: {_redact_url_query(str(last_err))}")


def _try_git_fast_forward(app_dir: Path, branch: str = GITHUB_BRANCH) -> tuple[bool, str]:
    """Git 检出只接受同分支干净快进；任何失败都不得回落为 ZIP 覆盖。"""
    if not (app_dir / ".git").exists():
        return False, ""
    try:
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(app_dir),
            env=_git_env(),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode != 0:
            raise RuntimeError("无法检查 Git 工作区，已停止更新")
        if st.stdout.strip():
            raise RuntimeError("Git 工作区存在本地修改或未跟踪文件，已保护源码并停止更新")
        current_branch = subprocess.run(
            ["git", "symbolic-ref", "--short", "HEAD"], cwd=str(app_dir), env=_git_env(),
            capture_output=True, text=True, timeout=5, check=False,
        )
        if current_branch.returncode != 0 or current_branch.stdout.strip() != branch:
            raise RuntimeError("当前 Git 分支与更新分支不同，已停止更新")
        pull = subprocess.run(
            ["git", "pull", "--ff-only", "origin", branch],
            cwd=str(app_dir),
            env=_git_env(),
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        if pull.returncode != 0:
            raise RuntimeError("Git 无法安全快进更新（分支分叉、认证或网络失败），已停止更新")
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(app_dir),
            env=_git_env(),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        sha = head.stdout.strip().lower()
        if head.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise RuntimeError("无法验证 Git 更新后的版本，已停止更新")
        return True, sha
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Git 更新不可用，已停止更新并保护本地源码：{exc}") from exc


def _download_frozen_release_zip(
    asset_url: str,
    dest_zip: Path,
    expected_sha256: str = "",
    min_bytes: int = 10_000_000,
    timeout_sec: float = 300.0,
) -> str:
    """流式下载独立打包版 Release ZIP 并执行完整性/SHA-256 校验（无已验证摘要时严禁走第三方代理）。"""
    parsed = urlparse(asset_url)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in _OFFICIAL_RELEASE_HOSTS:
        raise ValueError(f"拒绝从非官方域名下载独立更新包: {asset_url}")

    exp_sha = (expected_sha256 or "").strip().lower()
    if exp_sha and not re.fullmatch(r"[0-9a-f]{64}", exp_sha):
        exp_sha = ""

    candidate_urls: list[str] = [asset_url]
    # 仅在官方 API 已提供 64 位 SHA-256 强校验摘要时，允许直连失败后回退国内镜像（校验不通过立即删除拒收！）
    if exp_sha and asset_url.startswith("https://github.com/"):
        candidate_urls.append(f"https://ghfast.top/{asset_url}")

    headers = {"User-Agent": f"tkf-price-updater/{_LOCAL_APP_VERSION}"}
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None

    with httpx.Client(timeout=timeout_sec, follow_redirects=True, headers=headers) as client:
        for url in candidate_urls:
            part_path = dest_zip.with_suffix(".zip.part")
            try:
                logger.info("正在流式下载独立版更新包: %s", url)
                hasher = hashlib.sha256()
                total_bytes = 0
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with part_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=131072):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            hasher.update(chunk)
                            total_bytes += len(chunk)
                if total_bytes < min_bytes:
                    raise RuntimeError(f"更新包体积异常 ({total_bytes} bytes < {min_bytes})")
                actual_sha = hasher.hexdigest().lower()
                if exp_sha and actual_sha != exp_sha:
                    raise RuntimeError(
                        f"更新包 SHA-256 校验失败: got {actual_sha[:12]} != expected {exp_sha[:12]}"
                    )
                with zipfile.ZipFile(part_path, "r") as zf:
                    if zf.testzip() is not None:
                        raise RuntimeError("ZIP 压缩包 CRC 校验损坏")
                os.replace(part_path, dest_zip)
                return actual_sha
            except Exception as exc:
                last_err = exc
                logger.warning("独立更新包下载/校验失败 (%s): %s", url, _redact_url_query(str(exc)))
                try:
                    if part_path.exists():
                        part_path.unlink()
                except OSError:
                    pass

    raise RuntimeError(f"独立版更新包下载失败: {_redact_url_query(str(last_err))}")


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _write_frozen_swap_helper_script(
    stage_root: Path,
    payload_dir: Path,
    target_dir: Path,
    exe_name: str = "tkf-price.exe",
) -> Path:
    """生成独立静默 PowerShell 替换脚本：等待旧进程退出解锁 -> 原子备份替换 _internal 与 exe -> 保留 data/config.yaml -> 重启新版。"""
    script_path = stage_root / "_apply_update.ps1"
    log_path = target_dir / "data" / "update_helper.log"
    ps_script = f"""param(
    [int]$ParentPid = 0,
    [switch]$SkipRelaunch
)
$ErrorActionPreference = 'Stop'
$StageRoot = {_ps_quote(str(stage_root))}
$PayloadDir = {_ps_quote(str(payload_dir))}
$TargetDir = {_ps_quote(str(target_dir))}
$ExeName = {_ps_quote(exe_name)}
$LogPath = {_ps_quote(str(log_path))}

function Write-UpdateLog([string]$Msg) {{
    try {{
        $logDir = Split-Path -Parent $LogPath
        if (-not (Test-Path -LiteralPath $logDir)) {{ New-Item -ItemType Directory -Path $logDir -Force | Out-Null }}
        $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
        Add-Content -LiteralPath $LogPath -Value "[$ts] $Msg" -Encoding UTF8
    }} catch {{}}
}}

Write-UpdateLog "开始执行独立版自动更新 (ParentPid=$ParentPid, TargetDir=$TargetDir)"

if ($ParentPid -gt 0) {{
    for ($i = 0; $i -lt 100; $i++) {{
        $p = Get-Process -Id $ParentPid -ErrorAction SilentlyContinue
        if ($null -eq $p) {{ break }}
        Start-Sleep -Milliseconds 250
    }}
}}
Start-Sleep -Milliseconds 700

$targetExe = Join-Path $TargetDir $ExeName
for ($w = 0; $w -lt 30; $w++) {{
    if (-not (Test-Path -LiteralPath $targetExe)) {{ break }}
    try {{
        $fs = [System.IO.File]::Open($targetExe, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
        $fs.Close()
        break
    }} catch {{
        Start-Sleep -Milliseconds 300
    }}
}}

$curInternal = Join-Path $TargetDir '_internal'
$bakInternal = Join-Path $TargetDir '_internal.old_update'
$newInternal = Join-Path $PayloadDir '_internal'
$swappedInternal = $false
$copiedInternal = $false
$rootBackup = Join-Path $StageRoot 'previous_root_files'
$rootEntries = @()
$removeStage = $true

try {{
    New-Item -ItemType Directory -Path $rootBackup -Force | Out-Null
    $existingCfg = Test-Path -LiteralPath (Join-Path $TargetDir 'config.yaml')
    $skipNames = @('_internal', 'data', '.venv', 'maps')
    foreach ($entry in Get-ChildItem -LiteralPath $PayloadDir) {{
        if ($skipNames -contains $entry.Name.ToLower()) {{ continue }}
        if ($entry.Name.ToLower() -eq 'config.yaml' -and $existingCfg) {{ continue }}
        $dst = Join-Path $TargetDir $entry.Name
        $existed = Test-Path -LiteralPath $dst
        if ($existed) {{ Copy-Item -LiteralPath $dst -Destination (Join-Path $rootBackup $entry.Name) -Recurse -Force }}
        $rootEntries += @{{ Name = $entry.Name; Existed = $existed }}
    }}
    if (Test-Path -LiteralPath $newInternal) {{
        if (Test-Path -LiteralPath $bakInternal) {{
            throw "发现上次升级备份 $bakInternal，请先恢复或保留该备份"
        }}
        if (Test-Path -LiteralPath $curInternal) {{
            Move-Item -LiteralPath $curInternal -Destination $bakInternal -Force
            $swappedInternal = $true
        }}
        $copiedInternal = $true
        Copy-Item -LiteralPath $newInternal -Destination $curInternal -Recurse -Force
    }}

    foreach ($entry in Get-ChildItem -LiteralPath $PayloadDir) {{
        if ($skipNames -contains $entry.Name.ToLower()) {{ continue }}
        if ($entry.Name.ToLower() -eq 'config.yaml' -and $existingCfg) {{ continue }}
        $dst = Join-Path $TargetDir $entry.Name
        for ($retry = 0; $retry -lt 8; $retry++) {{
            try {{
                Copy-Item -LiteralPath $entry.FullName -Destination $dst -Recurse -Force
                break
            }} catch {{
                if ($retry -eq 7) {{ throw }}
                Start-Sleep -Milliseconds 350
            }}
        }}
    }}

    $oldQtPlatform = $env:QT_QPA_PLATFORM
    try {{
        $env:QT_QPA_PLATFORM = 'offscreen'
        $probe = Start-Process -FilePath $targetExe -ArgumentList '--self-check' -WorkingDirectory $TargetDir -WindowStyle Hidden -PassThru
        if (-not $probe.WaitForExit(45000)) {{
            Stop-Process -Id $probe.Id -Force -ErrorAction SilentlyContinue
            throw "新版自检超时"
        }}
        if ($probe.ExitCode -ne 0) {{ throw "新版自检失败 (rc=$($probe.ExitCode))" }}
    }} finally {{ $env:QT_QPA_PLATFORM = $oldQtPlatform }}
    Write-UpdateLog "新版自检通过，准备拉起 $targetExe"
    if ((-not $SkipRelaunch) -and (Test-Path -LiteralPath $targetExe)) {{
        Start-Process -FilePath $targetExe -WorkingDirectory $TargetDir
    }}
    if (Test-Path -LiteralPath $bakInternal) {{ Remove-Item -LiteralPath $bakInternal -Recurse -Force }}
}} catch {{
    $errMsg = $_.Exception.Message
    Write-UpdateLog "更新失败，尝试回滚: $errMsg"
    if ($swappedInternal -and (Test-Path -LiteralPath $bakInternal)) {{
        try {{
            if (Test-Path -LiteralPath $curInternal) {{
                Remove-Item -LiteralPath $curInternal -Recurse -Force -ErrorAction SilentlyContinue
            }}
            Move-Item -LiteralPath $bakInternal -Destination $curInternal -Force
            Write-UpdateLog "已回滚 _internal 目录"
        }} catch {{
            $removeStage = $false
            Write-UpdateLog "回滚失败: $($_.Exception.Message)"
        }}
    }} elseif ($copiedInternal) {{
        try {{ Remove-Item -LiteralPath $curInternal -Recurse -Force }} catch {{ $removeStage = $false }}
    }}
    foreach ($entry in $rootEntries) {{
        try {{
            $dst = Join-Path $TargetDir $entry.Name
            if (Test-Path -LiteralPath $dst) {{ Remove-Item -LiteralPath $dst -Recurse -Force }}
            if ($entry.Existed) {{ Copy-Item -LiteralPath (Join-Path $rootBackup $entry.Name) -Destination $dst -Recurse -Force }}
        }} catch {{
            $removeStage = $false
            Write-UpdateLog "根文件恢复失败 ($($entry.Name)): $($_.Exception.Message)，备份保留于 $rootBackup"
        }}
    }}
    Write-UpdateLog "自动更新未完成，已尝试恢复旧版本，请检查日志后重新启动"
    exit 1
}} finally {{
    Start-Sleep -Seconds 1
    if ($removeStage) {{ Remove-Item -LiteralPath $StageRoot -Recurse -Force -ErrorAction SilentlyContinue }}
}}
"""
    script_path.write_text(ps_script, encoding="utf-8-sig")
    return script_path


def launch_frozen_update_helper(helper_script: str | Path, parent_pid: int | None = None) -> None:
    """无黑框后台拉起独立版文件替换与重启助手（调用前应先停止工作线程并释放单实例互斥锁）。"""
    script = Path(helper_script)
    if not script.exists():
        raise FileNotFoundError(f"更新助手脚本不存在: {script}")
    pid = int(parent_pid if parent_pid is not None else os.getpid())
    ps_exe = shutil.which("powershell.exe") or shutil.which("powershell") or "powershell.exe"
    cmd = [
        ps_exe,
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-File",
        str(script),
        "-ParentPid",
        str(pid),
    ]
    kwargs: dict = {"cwd": str(script.parent)}
    if sys.platform == "win32":
        # CREATE_NO_WINDOW | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        kwargs["creationflags"] = 0x08000000 | 0x00000008 | 0x00000200
        kwargs["close_fds"] = True
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)


def _prepare_frozen_exe_update(
    app_dir: Path,
    target_tag: str = "",
    asset_url: str = "",
    asset_sha256: str = "",
    repo: str = GITHUB_REPO,
    github_token: str = "",
    min_bytes: int = 10_000_000,
) -> UpdateApplyResult:
    """独立打包版 (.exe) 自更新：下载 Release ZIP -> 安全解压校验 -> 生成后台静默替换重启脚本。"""
    if sys.platform != "win32":
        return UpdateApplyResult(
            updated=False,
            message="独立打包版自动更新仅支持 Windows 平台。",
        )

    tag = target_tag.strip()
    url = asset_url.strip()
    sha = asset_sha256.strip()
    if not url or not tag:
        fetched_tag, _title, _pub, fetched_url, fetched_sha = _fetch_latest_release(
            repo=repo,
            github_token=github_token,
            timeout_sec=10.0,
        )
        tag = tag or fetched_tag
        url = url or fetched_url
        sha = sha or fetched_sha
    if not url:
        raise RuntimeError(f"Release {tag} 缺少 {FROZEN_ASSET_NAME} 安装包资产")

    stage_root = Path(tempfile.mkdtemp(prefix="tkf_exe_update_"))
    zip_path = stage_root / FROZEN_ASSET_NAME
    extract_dir = stage_root / "extracted"
    try:
        _download_frozen_release_zip(
            asset_url=url,
            dest_zip=zip_path,
            expected_sha256=sha,
            min_bytes=min_bytes,
        )
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            _safe_extract_zip(zf, extract_dir)

        payload_dir = extract_dir
        if not (payload_dir / "tkf-price.exe").exists():
            sub_dirs = [p for p in extract_dir.iterdir() if p.is_dir()]
            if len(sub_dirs) == 1 and (sub_dirs[0] / "tkf-price.exe").exists():
                payload_dir = sub_dirs[0]
            else:
                raise RuntimeError("更新包结构异常，缺少 tkf-price.exe")

        for required in ("tkf-sync.exe", "config.default.yaml", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            if not (payload_dir / required).is_file():
                raise RuntimeError(f"更新包缺少必要资源: {required}")
        if not (payload_dir / "_internal").is_dir():
            raise RuntimeError("更新包缺少 _internal 运行时")

        # 若本地已存在用户自定义 config.yaml，从暂存包中移除避免覆盖用户配置
        staged_cfg = payload_dir / "config.yaml"
        if staged_cfg.exists() and (app_dir / "config.yaml").exists():
            staged_cfg.unlink()

        exe_name = Path(sys.executable).name if getattr(sys, "frozen", False) else "tkf-price.exe"
        if not exe_name.lower().endswith(".exe"):
            exe_name = "tkf-price.exe"
        helper_script = _write_frozen_swap_helper_script(
            stage_root=stage_root,
            payload_dir=payload_dir,
            target_dir=app_dir,
            exe_name=exe_name,
        )
        try:
            zip_path.unlink()
        except OSError:
            pass
        return UpdateApplyResult(
            updated=True,
            new_sha=tag,
            message=f"独立版 {tag} 已下载校验就绪，正在退出并自动替换重启...",
            helper_script=str(helper_script),
        )
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise


@_exclusive_source_operation
def apply_hot_update(
    app_dir: Path | None = None,
    data_dir: Path | None = None,
    target_sha: str = "",
    repo: str = GITHUB_REPO,
    branch: str = GITHUB_BRANCH,
    github_token: str = "",
    *,
    is_frozen: bool | None = None,
    asset_url: str = "",
    asset_sha256: str = "",
) -> UpdateApplyResult:
    """下载并热替换程序（源码版增量更新 src/；独立打包版 .exe 下载 Release 并在退出后自动替换重启，严格保留 data/ 与 config.yaml）。"""
    root = (app_dir or _runtime_app_dir()).resolve()
    ddir = (data_dir or (root / "data")).resolve()
    frozen = getattr(sys, "frozen", False) if is_frozen is None else bool(is_frozen)
    if frozen:
        return _prepare_frozen_exe_update(
            app_dir=root,
            target_tag=target_sha,
            asset_url=asset_url,
            asset_sha256=asset_sha256,
            repo=repo,
            github_token=github_token,
        )
    if _SOURCE_BOOTSTRAP is None:
        raise RuntimeError("当前安装缺少固定源码恢复入口，不能执行源码热更新；请使用完整源码包或独立版更新")
    recover_source_update(root, ddir)
    _SOURCE_BOOTSTRAP.require_verified_dependencies(root)
    pyproject_path = root / "pyproject.toml"
    old_pyproject = pyproject_path.read_text(encoding="utf-8") if pyproject_path.exists() else ""
    if not branch or branch.startswith("-") or not re.fullmatch(r"[A-Za-z0-9._/-]+", branch) or ".." in branch:
        raise ValueError("更新分支名无效")

    if (root / ".git").exists():
        old_sha = get_local_commit(root, ddir)
        if not re.fullmatch(r"[0-9a-f]{40}", old_sha):
            raise RuntimeError("无法确认当前 Git 版本，已停止更新")
        _git_ok, new_sha = _try_git_fast_forward(root, branch=branch)
        if new_sha == old_sha:
            if target_sha and target_sha != new_sha:
                raise RuntimeError("本地 Git 未快进到目标版本（本地可能包含未发布提交），已保留本地源码")
            return UpdateApplyResult(False, new_sha=new_sha, message="Git 当前没有可快进的更新")
        new_pyproject = pyproject_path.read_text(encoding="utf-8") if pyproject_path.exists() else ""
        deps_changed = old_pyproject != new_pyproject
        failure = ""
        if target_sha and target_sha != new_sha:
            failure = "Git 更新结果与已检查的目标提交不同"
        else:
            if deps_changed:
                _SOURCE_BOOTSTRAP.mark_dependency_change(root)
                if not _refresh_editable_deps(root):
                    failure = "新版依赖安装失败"
            if not failure and not _run_source_self_check(root):
                failure = "新版离线自检失败"
        if failure:
            rollback = subprocess.run(
                ["git", "reset", "--keep", old_sha], cwd=str(root), env=_git_env(),
                capture_output=True, text=True, timeout=15, check=False,
            )
            if rollback.returncode != 0:
                return UpdateApplyResult(False, message=f"{failure}；自动恢复失败，请保留目录并手动恢复 Git {old_sha[:7]}。")
            dependency_note = ""
            if deps_changed:
                if _refresh_editable_deps(root) and _run_source_self_check(root):
                    _SOURCE_BOOTSTRAP.clear_dependency_repair(root)
                else:
                    dependency_note = "；依赖恢复未验证，请修复后运行 python tkf_source_bootstrap.py --verify-recovery"
            return UpdateApplyResult(False, message=f"{failure}，已恢复旧版源码和版本标记{dependency_note}")
        _SOURCE_BOOTSTRAP.clear_dependency_repair(root)
        _save_local_commit(ddir, new_sha)
        return UpdateApplyResult(
            updated=True,
            new_sha=new_sha,
            deps_changed=deps_changed,
            message=f"已通过 Git 热更新至 {new_sha[:7]}",
        )

    _validate_source_baseline(root, ddir)
    new_sha = target_sha.strip().lower()
    if not new_sha:
        new_sha, _, _ = _fetch_remote_head(repo=repo, branch=branch, github_token=github_token, app_dir=root)
    if not re.fullmatch(r"[0-9a-f]{40}", new_sha):
        raise RuntimeError("无法确认目标提交，已停止源码更新")
    zip_bytes = _download_archive_zip(repo=repo, branch=new_sha, github_token=github_token)
    with tempfile.TemporaryDirectory(prefix="tkf_hotupdate_") as td:
        tmp_dir = Path(td)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            _safe_extract_zip(zf, tmp_dir)
        extracted_roots = [p for p in tmp_dir.iterdir() if p.is_dir()]
        if len(extracted_roots) != 1:
            raise RuntimeError("热更新包必须只有一个源码根目录")
        pkg_root = extracted_roots[0]
        new_src = pkg_root / "src"
        if not (new_src / "tkf_price" / "main.py").is_file() or not (pkg_root / "pyproject.toml").is_file():
            raise RuntimeError("热更新包结构异常，缺少程序或依赖声明")
        _validate_source_baseline(root, ddir)  # 下载期间的本地编辑同样需要保全。
        transaction = _begin_source_transaction(root, ddir, pkg_root, new_sha)
        marker = _marker_path(ddir)
        deps_changed = False
        try:
            _sync_source_tree(new_src, root / "src", temp_dir=transaction / "staged")
            for fname in _SYNC_ROOT_FILES:
                src_f = pkg_root / fname
                if src_f.is_file():
                    _copy_file_retry(src_f, root / fname, temp_dir=transaction / "staged")
            deps_changed = old_pyproject != pyproject_path.read_text(encoding="utf-8")
            if deps_changed:
                _SOURCE_BOOTSTRAP.mark_dependency_change(root)
                if not _refresh_editable_deps(root):
                    raise RuntimeError("新版依赖安装失败")
            if not _run_source_self_check(root):
                raise RuntimeError("新版离线自检失败")
            write_source_manifest(root, new_sha, published=True)
            _write_bytes_atomic(marker, new_sha.encode("ascii"))
            journal_path = transaction / "journal.json"
            journal = json.loads(journal_path.read_text(encoding="utf-8"))
            journal["state"] = "committed"
            _write_bytes_atomic(journal_path, json.dumps(journal, sort_keys=True).encode("utf-8"))
            shutil.rmtree(transaction, ignore_errors=True)
        except Exception as exc:
            try:
                recover_source_update(root, ddir)
            except RuntimeError as rollback_error:
                return UpdateApplyResult(False, message=f"更新失败：{exc}；自动恢复未完成：{rollback_error}。磁盘备份：{transaction}")
            dependency_note = ""
            if deps_changed:
                if _refresh_editable_deps(root) and _run_source_self_check(root):
                    _SOURCE_BOOTSTRAP.clear_dependency_repair(root)
                else:
                    dependency_note = "；依赖恢复未验证，请修复后运行 python tkf_source_bootstrap.py --verify-recovery"
            return UpdateApplyResult(False, message=f"更新失败：{exc}；已恢复旧版源码和版本标记{dependency_note}")

    return UpdateApplyResult(
        updated=True,
        new_sha=new_sha,
        deps_changed=deps_changed,
        message=f"已热更新至最新版本 {new_sha[:7] if new_sha else ''}".strip(),
    )


def _refresh_editable_deps(app_dir: Path) -> bool:
    """pyproject.toml 变更时静默增量补齐依赖（自动检测 uv 或当前 venv pip）。"""
    try:
        uv_bin = shutil.which("uv")
        if uv_bin:
            extra = ".[windows]" if sys.platform == "win32" else "."
            proc = subprocess.run(
                [uv_bin, "pip", "install", "--python", sys.executable, "-e", extra],
                cwd=str(app_dir),
                timeout=120,
                check=False,
            )
            return proc.returncode == 0
        extra = ".[windows]" if sys.platform == "win32" else "."
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-e", extra],
            cwd=str(app_dir),
            timeout=60,
            check=False,
        )
        return proc.returncode == 0
    except Exception as exc:
        logger.warning("刷新依赖失败: %s", exc)
        return False


def _run_source_self_check(app_dir: Path) -> bool:
    """用新进程加载磁盘上的新版源码，避免旧进程模块缓存掩盖导入错误。"""
    env = {**os.environ, "PYTHONPATH": str(app_dir / "src"), "QT_QPA_PLATFORM": "offscreen", "TKF_UPDATE_SELF_CHECK": "1"}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "tkf_price.main", "--self-check"], cwd=str(app_dir), env=env,
            capture_output=True, text=True, timeout=45, check=False,
        )
        if proc.returncode != 0:
            logger.warning("新版自检失败 (rc=%s): %s", proc.returncode, proc.stderr[-1500:] if proc.stderr else "")
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("新版自检无法完成: %s", exc)
        return False


def relaunch_current_process(extra_args: list[str] | None = None) -> None:
    """拉起新版 tkf-price 进程（调用前须先释放单实例互斥锁）。"""
    args = list(extra_args) if extra_args is not None else list(sys.argv[1:])
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, *args]
    else:
        cmd = [sys.executable, "-m", "tkf_price.main", *args]

    kwargs: dict = {"cwd": str(_runtime_app_dir())}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x00000008 | 0x00000200
        kwargs["close_fds"] = True
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)


def main(argv: list[str] | None = None) -> int:
    """命令行热更新入口（供 一键启动.bat 启动前快速静默热更新调用）。"""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
    )
    parser = argparse.ArgumentParser(description="tkf-price 热更新工具")
    parser.add_argument("--check", action="store_true", help="仅检查是否有新版本")
    parser.add_argument("--auto", action="store_true", help="有新版本则静默热更新，断网自动跳过不阻塞")
    parser.add_argument("--force", action="store_true", help="立即尝试更新（仍保护本地修改与未知源码基线）")
    parser.add_argument("--config", type=Path, help="显式指定配置，按该配置完成自定义数据目录的恢复")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.auto and not cfg.update.enabled:
        return 0

    app_dir = _runtime_app_dir()
    data_dir = cfg.data.resolved_data_dir()
    recover_source_update(app_dir, data_dir)
    if args.force:
        res = apply_hot_update(
            app_dir=app_dir,
            data_dir=data_dir,
            repo=cfg.update.repo,
            branch=cfg.update.branch,
            github_token=cfg.update.github_token,
        )
        print(res.message)
        return 0 if res.updated else 1

    chk = check_for_updates(
        app_dir=app_dir,
        data_dir=data_dir,
        timeout_sec=3.5 if args.auto else 6.0,
        force_if_unknown=not args.auto,
        repo=cfg.update.repo,
        branch=cfg.update.branch,
        github_token=cfg.update.github_token,
    )
    if chk.error:
        if not args.auto:
            print(f"[跳过] 检查更新失败: {chk.error}")
        return 0 if args.auto else 1

    if not chk.has_update:
        if not args.auto:
            print(f"当前已是最新版本 ({chk.short_remote})")
        return 0

    if args.check:
        print(f"发现新版本: {chk.short_local} -> {chk.short_remote} ({chk.remote_message})")
        return 0

    print(f"[热更新] 发现新版本 {chk.short_remote}，正在增量更新代码...")
    try:
        res = apply_hot_update(
            app_dir=app_dir,
            data_dir=data_dir,
            target_sha=chk.remote_sha,
            repo=cfg.update.repo,
            branch=cfg.update.branch,
            github_token=cfg.update.github_token,
        )
        print(f"[热更新] {res.message}")
        return 0 if res.updated or args.auto else 1
    except Exception as exc:
        if _SOURCE_BOOTSTRAP is not None and isinstance(exc, _SOURCE_BOOTSTRAP.SourceUpdateBusy):
            raise
        print(f"[热更新] 更新失败（已跳过，继续使用当前版本）: {exc}")
        return 0 if args.auto else 1


if __name__ == "__main__":
    sys.exit(main())
