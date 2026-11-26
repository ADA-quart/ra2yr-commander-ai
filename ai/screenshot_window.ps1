<#
  screenshot_window.ps1 - capture a window (by process name) to a PNG file.
  Works without any UI automation stack, so it can be used to inspect the
  game's current screen from a script.

  Usage:
    powershell -NoProfile -ExecutionPolicy Bypass -File screenshot_window.ps1
    powershell ... -ProcName gamemd-spawn-ra2yrcpp -Out C:\path\shot.png
#>
param(
    [string]$ProcName = "gamemd-spawn-ra2yrcpp",
    [string]$Out = "C:\Projects\hsjj\ai\logs\game_window.png"
)

Add-Type @"
using System;
using System.Runtime.InteropServices;
public class WinShot {
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);
    [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hWnd);
    [StructLayout(LayoutKind.Sequential)]
    public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }
}
"@

Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms

$p = Get-Process -Name $ProcName -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne 0 } | Select-Object -First 1
if (-not $p) { Write-Host "no window found for $ProcName"; exit 1 }

$h = $p.MainWindowHandle
if ([WinShot]::IsIconic($h)) { Write-Host "window is minimized"; exit 2 }

$r = New-Object WinShot+RECT
[WinShot]::GetWindowRect($h, [ref]$r) | Out-Null
$w = $r.Right - $r.Left
$ht = $r.Bottom - $r.Top
if ($w -le 0 -or $ht -le 0) { Write-Host "bad window rect"; exit 3 }

$bmp = New-Object System.Drawing.Bitmap($w, $ht)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($r.Left, $r.Top, 0, 0, $bmp.Size)
New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose()
$bmp.Dispose()
Write-Host "saved $Out ($w x $ht) title=$($p.MainWindowTitle)"
