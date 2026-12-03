"""自动热更新模块：支持 Git 仓库（含私有库免密 SSH/GCM）与 GitHub ZIP 解压目录一键增量热更新，严格保留本地物价库、模型与配置。"""

from __future__ import annotations

import argparse
import io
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
from pathlib import Path

import httpx

from tkf_price.config import _runtime_app_dir, load_config

logger = logging.getLogger(__name__)

GITHUB_REPO = "Jeislu/tkf-price"
GITHUB_BRANCH = "main"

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

    @property
    def short_remote(self) -> str:
        return self.remote_sha[:7] if self.remote_sha else ""

    @property
    def short_local(self) -> str:
        return self.local_sha[:7] if self.local_sha else "unknown"


@dataclass
class UpdateApplyResult:
    updated: bool
    new_sha: str = ""
    deps_changed: bool = False
    message: str = ""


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
    base_headers = {"User-Agent": "tkf-price-updater/0.3"}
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


def check_for_updates(
    app_dir: Path | None = None,
    data_dir: Path | None = None,
    timeout_sec: float = 4.5,
    force_if_unknown: bool = False,
    repo: str = GITHUB_REPO,
    branch: str = GITHUB_BRANCH,
    github_token: str = "",
) -> UpdateCheckResult:
    """检查远端是否有更新。断网或超时安全返回 has_update=False，绝不抛错阻塞启动。"""
    root = (app_dir or _runtime_app_dir()).resolve()
    ddir = (data_dir or (root / "data")).resolve()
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

    remote_ts = _parse_iso_timestamp(remote_date)
    probe_file = root / "src" / "tkf_price" / "main.py"
    local_ts = probe_file.stat().st_mtime if probe_file.exists() else 0.0
    if remote_ts is not None and local_ts > 0.0 and remote_ts <= local_ts + 60.0:
        _save_local_commit(ddir, remote_sha)
        return UpdateCheckResult(
            has_update=False,
            local_sha=remote_sha,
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


def _copy_file_retry(src: Path, dst: Path, retries: int = 4) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            shutil.copy2(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.12 * (attempt + 1))


def _sync_source_tree(src_root: Path, dst_root: Path) -> None:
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
            _copy_file_retry(path, dst_root / rel)

    if dst_root.exists():
        for existing in list(dst_root.rglob("*.py")):
            if "__pycache__" in existing.parts:
                continue
            rel = existing.relative_to(dst_root)
            if rel not in expected_rel:
                try:
                    existing.unlink()
                except OSError:
                    pass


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
    headers = {"User-Agent": "tkf-price-updater/0.4"}
    urls: list[tuple[str, dict[str, str]]] = []
    if token:
        auth_headers = {
            **headers,
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        }
        urls.append((f"https://api.github.com/repos/{repo}/zipball/{branch}", auth_headers))
    urls.append((f"https://github.com/{repo}/archive/refs/heads/{branch}.zip", headers))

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
    """若为干净的 Git 仓库，优先执行 git pull --ff-only。"""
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
        if st.returncode != 0 or st.stdout.strip():
            return False, ""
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
            return False, ""
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(app_dir),
            env=_git_env(),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return True, head.stdout.strip().lower()
    except Exception:
        return False, ""


def apply_hot_update(
    app_dir: Path | None = None,
    data_dir: Path | None = None,
    target_sha: str = "",
    repo: str = GITHUB_REPO,
    branch: str = GITHUB_BRANCH,
    github_token: str = "",
) -> UpdateApplyResult:
    """下载并热替换代码文件（绝对保留 data/、.venv/ 与 config.yaml）。"""
    if getattr(sys, "frozen", False):
        return UpdateApplyResult(
            updated=False,
            message="当前为独立打包版 (.exe)，请从 GitHub Releases 下载新版覆盖（保留 data 文件夹即可）。",
        )

    root = (app_dir or _runtime_app_dir()).resolve()
    ddir = (data_dir or (root / "data")).resolve()
    pyproject_path = root / "pyproject.toml"
    old_pyproject = pyproject_path.read_text(encoding="utf-8") if pyproject_path.exists() else ""

    git_ok, git_sha = _try_git_fast_forward(root, branch=branch)
    if git_ok:
        new_sha = git_sha or target_sha
        _save_local_commit(ddir, new_sha)
        new_pyproject = pyproject_path.read_text(encoding="utf-8") if pyproject_path.exists() else ""
        deps_changed = old_pyproject != new_pyproject
        if deps_changed:
            _refresh_editable_deps(root)
        return UpdateApplyResult(
            updated=True,
            new_sha=new_sha,
            deps_changed=deps_changed,
            message=f"已通过 Git 热更新至 {new_sha[:7]}",
        )

    zip_bytes = _download_archive_zip(repo=repo, branch=branch, github_token=github_token)
    with tempfile.TemporaryDirectory(prefix="tkf_hotupdate_") as td:
        tmp_dir = Path(td)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            _safe_extract_zip(zf, tmp_dir)
        extracted_roots = [p for p in tmp_dir.iterdir() if p.is_dir()]
        if not extracted_roots:
            raise RuntimeError("解压后的热更新包缺少根目录")
        pkg_root = extracted_roots[0]
        new_src = pkg_root / "src"
        if not (new_src / "tkf_price" / "main.py").exists():
            raise RuntimeError("热更新包结构异常，缺少 src/tkf_price/main.py")

        _sync_source_tree(new_src, root / "src")
        for fname in _SYNC_ROOT_FILES:
            src_f = pkg_root / fname
            if src_f.is_file():
                try:
                    _copy_file_retry(src_f, root / fname)
                except PermissionError:
                    logger.info("跳过正在占用的脚本文件: %s", fname)

    new_sha = target_sha
    if not new_sha:
        try:
            new_sha, _, _ = _fetch_remote_head(
                repo=repo, branch=branch, github_token=github_token, timeout_sec=4.0, app_dir=root
            )
        except Exception:
            pass
    if new_sha:
        _save_local_commit(ddir, new_sha)

    new_pyproject = pyproject_path.read_text(encoding="utf-8") if pyproject_path.exists() else ""
    deps_changed = old_pyproject != new_pyproject
    if deps_changed:
        _refresh_editable_deps(root)

    return UpdateApplyResult(
        updated=True,
        new_sha=new_sha,
        deps_changed=deps_changed,
        message=f"已热更新至最新版本 {new_sha[:7] if new_sha else ''}".strip(),
    )


def _refresh_editable_deps(app_dir: Path) -> None:
    """pyproject.toml 变更时静默增量补齐依赖（自动检测 uv 或当前 venv pip）。"""
    try:
        uv_bin = shutil.which("uv")
        if uv_bin:
            extra = ".[windows]" if sys.platform == "win32" else "."
            subprocess.run(
                [uv_bin, "pip", "install", "--python", sys.executable, "-e", extra],
                cwd=str(app_dir),
                timeout=120,
                check=False,
            )
            return
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "-e", "."],
            cwd=str(app_dir),
            timeout=60,
            check=False,
        )
    except Exception as exc:
        logger.warning("增量刷新依赖时出现非致命提示: %s", exc)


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
    parser.add_argument("--force", action="store_true", help="强制从 GitHub 最新 main 覆写代码")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.auto and not cfg.update.enabled:
        return 0

    app_dir = _runtime_app_dir()
    data_dir = cfg.data.resolved_data_dir()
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
        return 0
    except Exception as exc:
        print(f"[热更新] 更新失败（已跳过，继续使用当前版本）: {exc}")
        return 0 if args.auto else 1


if __name__ == "__main__":
    sys.exit(main())
