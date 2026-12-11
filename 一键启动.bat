@echo off
chcp 65001 >nul
setlocal EnableExtensions
title 逃离塔科夫物品价值显示插件 (tkf-price) - 一键启动
cd /d "%~dp0"

echo ========================================================
echo   逃离塔科夫物品价值显示插件 (tkf-price)
echo   纯视觉识别 · 零内存读取 · 零进程注入 · 默认 PvE 物价
echo ========================================================
echo.

if exist "%~dp0tkf-price.exe" goto :release_mode
if exist "%~dp0pyproject.toml" goto :source_mode

echo [错误] 未在当前目录找到 tkf-price.exe 或 pyproject.toml。
echo 请确保在解压后的完整目录或项目根目录中双击运行本脚本。
goto :fail

:release_mode
if not exist "%~dp0config.yaml" if exist "%~dp0config.default.yaml" copy /y "%~dp0config.default.yaml" "%~dp0config.yaml" >nul
if exist "%~dp0data\icon_index.npz" if exist "%~dp0data\tarkov_prices.db" goto :release_launch

echo [首次启动] 正在同步最新 PvE 中文物价与物品图标索引...
echo 首次需要下载全量物品图标，预计耗时 1~3 分钟，完成后以后启动均为秒开。
echo.
"%~dp0tkf-sync.exe" --mode pve
if errorlevel 1 goto :sync_fail

:release_launch
echo.
echo [正在启动] 悬浮窗已启动到后台运行...
echo.
echo 使用提示：
echo   1. 请将《逃离塔科夫》画面模式设为「无边框窗口」
echo   2. 程序运行在右下角系统托盘（若被折叠请点折叠小箭头），右键托盘图标可：
echo      打开设置 / 切换 PvE 与 PvP / 刷新物价 / 悬浮地图 / 一键热更新 / 退出程序
echo   3. 打开背包/仓库后按 F2 一键高精度扫描（约 1 秒出价），F3 隐藏，F4 中文地图，F5 查价与扫描记录
echo   4. 如需排查问题，运行日志位于：data\tkf_price.log
echo.
start "" /D "%~dp0" "%~dp0tkf-price.exe"
timeout /t 3 >nul
exit /b 0

:source_mode
set "VENV_DIR=%~dp0.venv"
set "APP_EXE=%VENV_DIR%\Scripts\tkf-price.exe"
set "SYNC_EXE=%VENV_DIR%\Scripts\tkf-sync.exe"
set "PY_EXE=%VENV_DIR%\Scripts\python.exe"
set "PYW_EXE=%VENV_DIR%\Scripts\pythonw.exe"
set "UV_VENV_CLEAR=1"

if not exist "%~dp0config.yaml" if exist "%~dp0config.default.yaml" copy /y "%~dp0config.default.yaml" "%~dp0config.yaml" >nul
if exist "%APP_EXE%" goto :source_check_data

echo [首次运行] 未检测到完整虚拟环境，开始全自动傻瓜式安装...
echo.

set "UV_EXE="
for /f "delims=" %%I in ('where uv 2^>nul') do if not defined UV_EXE set "UV_EXE=%%I"
if not defined UV_EXE if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_EXE if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.cargo\bin\uv.exe"
if not defined UV_EXE if exist "%LOCALAPPDATA%\uv\uv.exe" set "UV_EXE=%LOCALAPPDATA%\uv\uv.exe"
if defined UV_EXE goto :install_with_uv

echo [1/3] 未检测到 uv，正在自动安装极速环境工具 uv（无需提前安装 Python）...
powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_EXE if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.cargo\bin\uv.exe"
if not defined UV_EXE for /f "delims=" %%I in ('where uv 2^>nul') do if not defined UV_EXE set "UV_EXE=%%I"
if defined UV_EXE goto :install_with_uv

echo [提示] 自动安装 uv 未成功，正在尝试使用本机已安装的 Python 3.11+ ...
goto :install_with_python

:install_with_uv
echo [2/3] 正在使用 uv 创建 Python 3.12 独立环境 (.venv)...
"%UV_EXE%" venv --clear --python ">=3.11,<3.14" "%VENV_DIR%"
if not errorlevel 1 goto :uv_verify_py

echo [提示] 直接下载 Python 较慢或受限，尝试国内镜像加速拉取 Python 3.12...
set "UV_PYTHON_INSTALL_MIRROR=https://ghfast.top/https://github.com/astral-sh/python-build-standalone/releases/download"
"%UV_EXE%" venv --clear --python 3.12 "%VENV_DIR%"
if not errorlevel 1 goto :uv_verify_py
echo [提示] uv 自动拉取 Python 失败，尝试回退到本机 Python 3.11+ ...
goto :install_with_python

:uv_verify_py
if not exist "%PY_EXE%" goto :install_with_python
"%PY_EXE%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if errorlevel 1 goto :install_with_python

:uv_pip_install
echo.
echo [3/3] 正在安装运行依赖（首次下载约需 1~2 分钟，请耐心等待）...
"%UV_EXE%" pip install --python "%PY_EXE%" -e ".[windows]"
if not errorlevel 1 goto :install_verify

echo.
echo [提示] 官方源下载失败或较慢，自动切换清华镜像源重试...
"%UV_EXE%" pip install --python "%PY_EXE%" -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[windows]"
if not errorlevel 1 goto :install_verify

echo.
echo [提示] dxcam 扩展安装失败，降级安装通用版本（内置 mss 截屏同样可用）...
"%UV_EXE%" pip install --python "%PY_EXE%" -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
if errorlevel 1 goto :fail
goto :install_verify

:install_with_python
set "SYS_PY="
py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3.12"
if defined SYS_PY goto :py_create_venv
py -3.11 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3.11"
if defined SYS_PY goto :py_create_venv
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=python"
if defined SYS_PY goto :py_create_venv

echo.
echo [错误] 本机未检测到可用 uv 环境，且未找到 Python 3.11+。
echo 请任选以下一种方式解决后再次双击本脚本：
echo   方式 A（最省心）：前往 GitHub Releases 直接下载免安装 Windows 压缩包
echo   方式 B：安装 Python 3.12（安装时务必勾选 Add python.exe to PATH）
goto :fail

:py_create_venv
echo [2/3] 正在使用 %SYS_PY% 创建独立虚拟环境 (.venv)...
%SYS_PY% -m venv --clear "%VENV_DIR%"
if errorlevel 1 goto :fail

echo.
echo [3/3] 正在安装运行依赖（首次下载约需 1~2 分钟，请耐心等待）...
"%PY_EXE%" -m pip install --upgrade pip >nul 2>&1
"%PY_EXE%" -m pip install -e ".[windows]"
if not errorlevel 1 goto :install_verify

echo.
echo [提示] 官方源下载失败或较慢，自动切换清华镜像源重试...
"%PY_EXE%" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[windows]"
if not errorlevel 1 goto :install_verify

echo.
echo [提示] dxcam 扩展安装失败，降级安装通用版本（内置 mss 截屏同样可用）...
"%PY_EXE%" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
if errorlevel 1 goto :fail

:install_verify
if not exist "%APP_EXE%" goto :install_missing_exe
echo.
echo [安装完成] 本地环境已就绪！
echo.

:source_check_data
if exist "%PY_EXE%" "%PY_EXE%" -m tkf_price.updater --auto
if exist "%~dp0data\icon_index.npz" if exist "%~dp0data\tarkov_prices.db" goto :source_launch

echo [首次同步] 正在同步最新 PvE 中文物价与物品图标索引...
echo 首次需要下载全量物品图标，预计耗时 1~3 分钟，完成后以后启动均为秒开。
echo.
"%SYNC_EXE%" --mode pve
if errorlevel 1 goto :sync_fail

:source_launch
echo.
echo [正在启动] 悬浮窗已启动到后台运行...
echo.
echo 使用提示：
echo   1. 请将《逃离塔科夫》画面模式设为「无边框窗口」
echo   2. 程序运行在右下角系统托盘（若被折叠请点折叠小箭头），右键托盘图标可：
echo      打开设置 / 切换 PvE 与 PvP / 刷新物价 / 悬浮地图 / 一键热更新 / 退出程序
echo   3. 打开背包/仓库后按 F2 一键高精度扫描（约 1 秒出价），F3 隐藏，F4 中文地图，F5 查价与扫描记录
echo   4. 如需排查问题，运行日志位于：data\tkf_price.log
echo.
if exist "%PYW_EXE%" goto :launch_pyw
start "" /D "%~dp0" "%APP_EXE%"
timeout /t 3 >nul
exit /b 0

:launch_pyw
start "" /D "%~dp0" "%PYW_EXE%" -m tkf_price.main
timeout /t 3 >nul
exit /b 0

:install_missing_exe
echo [错误] 依赖安装未生成 tkf-price.exe，请检查上方报错信息。
goto :fail

:sync_fail
echo.
echo [同步失败] 请检查网络连接（如无法直连 tarkov.dev，请开启代理或加速器后重试）。
goto :fail

:fail
echo.
echo ========================================================
echo   启动未完成，请查看上方提示信息。按任意键关闭窗口...
echo ========================================================
pause >nul
exit /b 1
