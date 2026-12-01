@echo off
chcp 65001 >nul
setlocal EnableExtensions
title 逃离塔科夫物品价值显示插件 - 一键更新物价与图标
cd /d "%~dp0"

echo ========================================================
echo   逃离塔科夫物品价值显示插件 - 一键更新物价与图标
echo ========================================================
echo.

set "SYNC_EXE="
if exist "%~dp0tkf-sync.exe" set "SYNC_EXE=%~dp0tkf-sync.exe"
if not defined SYNC_EXE if exist "%~dp0.venv\Scripts\tkf-sync.exe" set "SYNC_EXE=%~dp0.venv\Scripts\tkf-sync.exe"
if not defined SYNC_EXE goto :not_installed

echo 请选择要执行的同步方式（直接按回车默认选 1）：
echo   [1] 同步 PvE 最新物价与缺失图标（默认推荐）
echo   [2] 同步 PvP 最新物价与缺失图标
echo   [3] 同时同步 PvE + PvP 全部物价与图标
echo   [4] 仅快速刷新 PvE 价格（跳过图标检查，几秒完成）
echo.
set "CHOICE="
set /p "CHOICE=请输入序号 [1/2/3/4，默认 1]: "
if not defined CHOICE set "CHOICE=1"
set "CHOICE=%CHOICE:"=%"
set "CHOICE=%CHOICE: =%"

if "%CHOICE%"=="1" goto :sync_pve
if "%CHOICE%"=="2" goto :sync_pvp
if "%CHOICE%"=="3" goto :sync_both
if "%CHOICE%"=="4" goto :sync_pve_fast

echo.
echo [提示] 输入无效，按默认选项 [1] 执行 PvE 同步...

:sync_pve
echo.
echo [执行中] 正在强制同步 PvE 中文物价并补齐物品图标...
"%SYNC_EXE%" --mode pve --force
set "SYNC_RC=%ERRORLEVEL%"
goto :done

:sync_pvp
echo.
echo [执行中] 正在强制同步 PvP 中文物价并补齐物品图标...
"%SYNC_EXE%" --mode pvp --force
set "SYNC_RC=%ERRORLEVEL%"
goto :done

:sync_both
echo.
echo [执行中] 正在强制同步 PvE + PvP 全部中文物价并补齐物品图标...
"%SYNC_EXE%" --mode both --force
set "SYNC_RC=%ERRORLEVEL%"
goto :done

:sync_pve_fast
echo.
echo [执行中] 正在快速刷新 PvE 最新物价（不检查图标）...
"%SYNC_EXE%" --mode pve --prices-only --force
set "SYNC_RC=%ERRORLEVEL%"
goto :done

:not_installed
echo [提示] 尚未完成首次安装，请先双击运行「一键启动.bat」。
echo.
pause
exit /b 1

:done
echo.
if not "%SYNC_RC%"=="0" goto :sync_error
echo ========================================================
echo   [同步完成] 最新物价与图标索引已保存至 data 目录！
echo   如果悬浮窗正在运行，可直接右键托盘刷新或重启生效。
echo ========================================================
echo.
pause
exit /b 0

:sync_error
echo ========================================================
echo   [同步失败] 请检查网络连接或代理设置后重试。
echo ========================================================
echo.
pause
exit /b 1
