@echo off
chcp 65001 >nul
setlocal EnableExtensions
title 逃离塔科夫物品价值显示插件 - 一键更新物价与图标
cd /d "%~dp0"

echo ========================================================
echo   逃离塔科夫物品价值显示插件 - 一键更新物价与图标
echo ========================================================
echo.

set "SYNC_EXE=%~dp0tkf-sync.exe"
set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if exist "%SYNC_EXE%" goto :choose
if not exist "%PY_EXE%" goto :not_installed
if not exist "%~dp0tkf_source_bootstrap.py" goto :not_installed

:choose
echo   [1] 同步 PvE 物品资料，检查图标和识别模型
echo   [2] 仅更新 PvE 物品资料，跳过图标和模型
echo   两种方式都会按设置预取少量挂单分布，其他物品在查阅时更新。
set "CHOICE="
set /p "CHOICE=请选择 [1/2，回车默认 1]: "
if not defined CHOICE goto :sync_pve
set CHOICE 2>nul | findstr /x /c:"CHOICE=2" >nul
if not errorlevel 1 goto :sync_pve_fast
set CHOICE 2>nul | findstr /x /c:"CHOICE=1" >nul
if not errorlevel 1 goto :sync_pve
echo [提示] 无效选项，未执行同步。
goto :cancelled

:sync_pve
set "SYNC_ARGS=--force"
goto :run_sync

:sync_pve_fast
set "SYNC_ARGS=--prices-only --force"

:run_sync
if exist "%SYNC_EXE%" goto :run_release
"%PY_EXE%" "%~dp0tkf_source_bootstrap.py" --module tkf_price.cli.sync -- %SYNC_ARGS%
set "SYNC_RC=%ERRORLEVEL%"
goto :done

:run_release
"%SYNC_EXE%" %SYNC_ARGS%
set "SYNC_RC=%ERRORLEVEL%"

:done
if "%SYNC_RC%"=="4" goto :partial
if "%SYNC_RC%"=="2" goto :text_only
if "%SYNC_RC%"=="75" goto :recovery
if not "%SYNC_RC%"=="0" goto :sync_error
echo [同步完成] 所选资料已更新。正在运行时可在托盘刷新物品资料或重启。
goto :finish

:partial
echo [部分可用] 物品资料已保存。图标或识别模型有缺失，请到「设置 → 检查与维护」补齐。
goto :finish

:text_only
echo [文字查价] 未生成可用图标索引。请先按 F5 查价，再到「检查与维护」补全图标。
goto :finish

:recovery
echo [需要恢复] 未执行同步。请保留原始目录，按上面的恢复提示处理。
goto :finish

:sync_error
echo [同步失败] 请检查上方错误信息、网络连接和数据目录。
goto :finish

:not_installed
echo [提示] 请确认使用完整源码或独立包，先运行「一键启动.bat」。
set "SYNC_RC=1"

:finish
pause
exit /b %SYNC_RC%

:cancelled
exit /b 1
