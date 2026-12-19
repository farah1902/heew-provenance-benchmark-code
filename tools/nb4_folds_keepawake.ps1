# Reference copy of data/interim/nb4_folds/keepawake.ps1 (git-ignored there). Placeholders: <repo> = this repository.
# Keep the PC awake while a given process runs (SetThreadExecutionState: ES_CONTINUOUS | ES_SYSTEM_REQUIRED).
# Used when the launcher has gone but its chain still runs. Started through WMI, not tied to the agent session.
param([int]$Target)
$dir = "<repo>\data\interim\nb4_folds"
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
"keepawake $PID watching $Target started $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$dir\launch.log"
while (Get-Process -Id $Target -ErrorAction SilentlyContinue) {
    [void][W.P]::SetThreadExecutionState([uint32]2147483649)
    Start-Sleep -Seconds 60
}
"keepawake $PID target $Target gone $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$dir\launch.log"
