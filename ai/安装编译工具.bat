@echo off
chcp 65001 >nul
cd /d "%~dp0"

net session >nul 2>&1
if %errorlevel% neq 0 (
    echo 安装编译工具需要管理员权限，正在申请提权，请在弹窗里点“是”...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

set "BOOT=%TEMP%\vs_BuildTools.exe"
if not exist "%BOOT%" (
    echo 正在下载 Visual Studio Build Tools 引导程序...
    powershell -NoProfile -Command "Invoke-WebRequest -UseBasicParsing -Uri 'https://aka.ms/vs/17/release/vs_BuildTools.exe' -OutFile '%BOOT%'"
    if not exist "%BOOT%" (
        echo 下载失败，请检查网络或代理后重试。
        pause
        exit /b 1
    )
)

echo.
echo 开始安装 C++ 编译工具（Visual Studio Build Tools + VCTools 工作负载）。
echo 需要下载约 3-4 GB，视网速可能要 10-30 分钟，安装过程中请勿关闭此窗口。
echo.
"%BOOT%" --quiet --wait --norestart --nocache --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended
echo.
echo 安装程序退出码：%errorlevel%

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    echo 已安装的编译工具路径：
    "%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
) else (
    echo 未找到 vswhere，安装可能未成功。
)
echo.
echo 完成后请回到 Codex 告诉我一声。
pause
