# Reference copy of data/interim/nb6_bdg2/launch.ps1 (git-ignored there; <repo> = this repository, as a Windows path
# and, in the bash argument, as a Git Bash path; local paths replaced by placeholders, D75).
# NB6 part (i) launcher: runs run.sh in Git Bash, records the PIDs. Started through WMI (not tied to the agent session).
# The PC is kept awake by the NB4 launcher; this one also sets the flag while it runs.
$dir = "<repo>\data\interim\nb6_bdg2"
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$p = Start-Process -FilePath "C:\Program Files\Git\bin\bash.exe" -ArgumentList "<repo>/data/interim/nb6_bdg2/run.sh" -WindowStyle Hidden -PassThru
"launcher $PID bash $($p.Id) started $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$dir\launch.log"
[void][W.P]::SetThreadExecutionState([uint32]2147483649)
while (-not $p.HasExited) { Start-Sleep -Seconds 60; [void][W.P]::SetThreadExecutionState([uint32]2147483649) }
"bash $($p.Id) exited $($p.ExitCode) $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$dir\launch.log"
