# Reference copy of data/interim/nb4_folds/launch.ps1 (the copy the D51 run uses; git-ignored there).
# Placeholders: <repo> = this repository.
# D51 chain launcher: runs chain.sh in Git Bash, keeps the PC from sleeping while it runs (SetThreadExecutionState:
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED), records the PIDs. Started through WMI so that it is not tied to the agent session.
$dir = "<repo>\data\interim\nb4_folds"
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$p = Start-Process -FilePath "C:\Program Files\Git\bin\bash.exe" -ArgumentList "<repo>/data/interim/nb4_folds/chain.sh" -WindowStyle Hidden -PassThru
"launcher $PID bash $($p.Id) started $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$dir\launch.log"
[void][W.P]::SetThreadExecutionState([uint32]2147483649)
while (-not $p.HasExited) { Start-Sleep -Seconds 60; [void][W.P]::SetThreadExecutionState([uint32]2147483649) }
"bash $($p.Id) exited $($p.ExitCode) $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$dir\launch.log"
