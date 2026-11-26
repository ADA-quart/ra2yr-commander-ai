# Hide all RA2 instance game windows ("headless" mode).
# The game re-centers its window during loading; SW_HIDE sticks because the
# game only re-positions (never re-shows) a hidden window.
Add-Type @"
using System; using System.Runtime.InteropServices;
public class RA2Hide {
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
}
"@
$n = 0
foreach ($g in Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue) {
  $h = $g.MainWindowHandle
  if ($h -eq 0) { continue }
  if ([RA2Hide]::IsWindowVisible($h)) { [RA2Hide]::ShowWindow($h, 0) | Out-Null; $n++ }
}
if ($n -gt 0) { "hid $n window(s)" }
