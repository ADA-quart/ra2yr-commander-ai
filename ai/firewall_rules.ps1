# One-shot (elevated): allow all RA2 farm instance executables + python
# through Windows Firewall, so new instances stop popping "Windows Security
# Alert" dialogs on their first UDP packet.
$ErrorActionPreference = "SilentlyContinue"
$added = 0
foreach ($i in 0..127) {
    $p = "C:\Projects\hsjj\ai\instances\env$i\gamemd-spawn-ra2yrcpp.exe"
    New-NetFirewallRule -DisplayName "RA2 Farm env$i in"  -Direction Inbound  -Program $p -Action Allow -Profile Any | Out-Null
    New-NetFirewallRule -DisplayName "RA2 Farm env$i out" -Direction Outbound -Program $p -Action Allow -Profile Any | Out-Null
    $added++
}
$py = "C:\Users\Alpha\.conda\envs\ra2ai\python.exe"
New-NetFirewallRule -DisplayName "RA2 Farm python in"  -Direction Inbound  -Program $py -Action Allow -Profile Any | Out-Null
New-NetFirewallRule -DisplayName "RA2 Farm python out" -Direction Outbound -Program $py -Action Allow -Profile Any | Out-Null
Write-Output "RA2 firewall rules added: $added exe paths + python"
