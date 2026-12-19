"""Suspend or resume a Windows process by PID (all its threads; its memory stays committed and Windows may page it out).
Used to run the CPU jobs one after the other when their peak RAM together exceeds the free RAM (D68), without losing
the work done. Only for processes this project started.
Usage: python -E -P -X utf8 tools/proc_suspend.py --suspend <pid> | --resume <pid>
"""
import argparse
import ctypes
from ctypes import wintypes

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--suspend", type=int)
g.add_argument("--resume", type=int)
a = ap.parse_args()
PROCESS_SUSPEND_RESUME = 0x0800
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
nt = ctypes.WinDLL("ntdll")
k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
k32.CloseHandle.argtypes = (wintypes.HANDLE,)
nt.NtSuspendProcess.argtypes = nt.NtResumeProcess.argtypes = (wintypes.HANDLE,)
pid = a.suspend or a.resume
h = k32.OpenProcess(PROCESS_SUSPEND_RESUME, False, pid)
if not h:
    raise SystemExit(f"OpenProcess({pid}) failed: {ctypes.get_last_error()}")
st = (nt.NtSuspendProcess if a.suspend else nt.NtResumeProcess)(h)
k32.CloseHandle(h)
if st != 0:
    raise SystemExit(f"{'suspend' if a.suspend else 'resume'} {pid}: NTSTATUS {st:#x}")
print(f"{'suspended' if a.suspend else 'resumed'} {pid}")
