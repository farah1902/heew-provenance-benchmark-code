# Reference copy of the launchers data/interim/nb3_forecast/launch.ps1 and data/interim/nb6_bdg2/forecast_launch.ps1
# (git-ignored there; <repo> = this repository). Runs one run.sh in Git Bash, records the PIDs, keeps the PC awake
# while it runs. Started through WMI (Invoke-CimMethod Win32_Process Create), not tied to the agent session.
param([string]$Dir, [string]$Script)
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$p = Start-Process -FilePath "C:\Program Files\Git\bin\bash.exe" -ArgumentList $Script -WindowStyle Hidden -PassThru
"launcher $PID bash $($p.Id) started $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$Dir\launch.log"
[void][W.P]::SetThreadExecutionState([uint32]2147483649)
while (-not $p.HasExited) { Start-Sleep -Seconds 60; [void][W.P]::SetThreadExecutionState([uint32]2147483649) }
"bash $($p.Id) exited $($p.ExitCode) $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$Dir\launch.log"
