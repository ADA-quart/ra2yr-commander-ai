# Move each gamemd window to a visible spot (top-most) and screenshot it.
param([string]$Out = "C:\Projects\hsjj\ai\logs")
Add-Type -AssemblyName System.Drawing
Add-Type -Namespace U -Name W -MemberDefinition @"
[DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint flags);
"@
$ps = Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Sort-Object Id
$i = 0
foreach ($p in $ps) {
    $h = $p.MainWindowHandle
    if ($h -eq 0) { continue }
    $x = 20 + ($i * 860)
    [U.W]::SetWindowPos($h, [IntPtr](-1), $x, 20, 830, 660, 0x0040) | Out-Null
    Start-Sleep -Milliseconds 900
    $bmp = New-Object System.Drawing.Bitmap 830, 660
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.CopyFromScreen($x, 20, 0, 0, (New-Object System.Drawing.Size(830, 660)))
    $f = Join-Path $Out ("game_" + $p.Id + ".png")
    $bmp.Save($f)
    $g.Dispose(); $bmp.Dispose()
    Write-Host ("saved " + $f + " (pid " + $p.Id + ")")
    $i++
}
