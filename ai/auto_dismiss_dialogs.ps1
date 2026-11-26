<#
  auto_dismiss_dialogs.ps1
  Watches the AI game process and clicks OK on any modal dialog it pops
  (the CnCNet spawner shows an informational "only supports online play
  using CnCNet 5" box at start AND when entering a match).

  Usage (run detached):
    powershell -NoProfile -ExecutionPolicy Bypass -File auto_dismiss_dialogs.ps1
  Options: -ProcName <name> -IntervalSec <n> -MaxMinutes <n>
#>
param(
    [string]$ProcName = "gamemd-spawn-ra2yrcpp",
    [int]$IntervalSec = 2,
    [int]$MaxMinutes = 240
)

Add-Type @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
public class DlgWatch {
    public delegate bool EnumProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool EnumChildWindows(IntPtr parent, EnumProc cb, IntPtr lParam);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint pid);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetClassName(IntPtr hWnd, StringBuilder sb, int max);
    [DllImport("user32.dll")] public static extern IntPtr SendMessage(IntPtr hWnd, uint msg, IntPtr wp, IntPtr lp);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern IntPtr GetDlgItem(IntPtr hDlg, int nIDDlgItem);

    public static List<IntPtr> FindDialogs(uint targetPid) {
        var res = new List<IntPtr>();
        EnumWindows((h, l) => {
            uint pid; GetWindowThreadProcessId(h, out pid);
            if (pid != targetPid || !IsWindowVisible(h)) return true;
            var sb = new StringBuilder(64);
            GetClassName(h, sb, 64);
            if (sb.ToString() == "#32770") res.Add(h);
            return true;
        }, IntPtr.Zero);
        return res;
    }

    public static IntPtr OkButton(IntPtr dlg) {
        IntPtr ok = GetDlgItem(dlg, 1);     // IDOK
        if (ok != IntPtr.Zero) return ok;
        IntPtr found = IntPtr.Zero;
        EnumChildWindows(dlg, (h, l) => {
            var sb = new StringBuilder(128);
            GetClassName(h, sb, 128);
            if (sb.ToString().Contains("Button") && found == IntPtr.Zero) found = h;
            return true;
        }, IntPtr.Zero);
        return found;
    }
}
"@

$deadline = (Get-Date).AddMinutes($MaxMinutes)
$clickedTotal = 0
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds $IntervalSec
    $p = Get-Process -Name $ProcName -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $p) { break }
    foreach ($d in [DlgWatch]::FindDialogs([uint32]$p.Id)) {
        $btn = [DlgWatch]::OkButton($d)
        if ($btn -ne [IntPtr]::Zero) {
            [DlgWatch]::SendMessage($btn, 0x00F5, [IntPtr]::Zero, [IntPtr]::Zero) | Out-Null
            $clickedTotal++
        }
    }
}
