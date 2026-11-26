<#
  dismiss_dialog.ps1 - click OK on any modal dialog (#32770) belonging to a process.
  Used to clear the CnCNet spawner's informational popup ("only supports online
  play using CnCNet 5") without touching the mouse.

  Usage:
    powershell -NoProfile -ExecutionPolicy Bypass -File dismiss_dialog.ps1
    powershell ... -ProcName gamemd-spawn-ra2yrcpp
#>
param([string]$ProcName = "gamemd-spawn-ra2yrcpp")

Add-Type @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
public class DlgUtil {
    public delegate bool EnumProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool EnumChildWindows(IntPtr parent, EnumProc cb, IntPtr lParam);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint pid);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetClassName(IntPtr hWnd, StringBuilder sb, int max);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetWindowText(IntPtr hWnd, StringBuilder sb, int max);
    [DllImport("user32.dll")] public static extern IntPtr SendMessage(IntPtr hWnd, uint msg, IntPtr wp, IntPtr lp);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr hWnd, uint msg, IntPtr wp, IntPtr lp);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern IntPtr GetDlgItem(IntPtr hDlg, int nIDDlgItem);

    public static List<IntPtr> FindDialogWindows(uint targetPid) {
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

    // Prefer the standard IDOK (1); fall back to the first button found.
    public static IntPtr FindOkButton(IntPtr dlg) {
        IntPtr ok = GetDlgItem(dlg, 1);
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

$p = Get-Process -Name $ProcName -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $p) { Write-Host "process $ProcName not found"; exit 1 }

$dlgs = [DlgUtil]::FindDialogWindows([uint32]$p.Id)
if ($dlgs.Count -eq 0) { Write-Host "no dialog windows"; exit 0 }

foreach ($d in $dlgs) {
    $btn = [DlgUtil]::FindOkButton($d)
    if ($btn -ne [IntPtr]::Zero) {
        # BM_CLICK on the button is the most reliable way
        [DlgUtil]::SendMessage($btn, 0x00F5, [IntPtr]::Zero, [IntPtr]::Zero) | Out-Null
        Write-Host "clicked OK on dialog $d (button $btn)"
    } else {
        # fall back: WM_COMMAND(IDOK) to the dialog itself
        [DlgUtil]::PostMessage($d, 0x0111, [IntPtr]1, [IntPtr]::Zero) | Out-Null
        Write-Host "sent WM_COMMAND(IDOK) to $d"
    }
}
