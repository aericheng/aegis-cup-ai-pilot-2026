"""Run a command inside a Windows Job Object with hard, kernel-enforced limits.

    python safe_run.py [--mem-gb 4] [--job-mem-gb 0] [--timeout 300] [--label NAME] -- <command> [args...]

Why: on 2026-10-05 mutation tests ran without any limit and single python
processes grew to 50-93 GB (machine RAM 61.7 GB). Rules since then: every
child of a mutation/fuzz run gets a memory cap (4 GB) and a timeout (5 min).

What it does
  * creates a Job Object and puts THIS runner into it BEFORE starting the
    command, so every descendant is in the job from its first instruction
    (the venv python.exe is a launcher that starts the real interpreter as a
    child; "start then assign" would let that child escape);
  * --mem-gb     : committed-memory limit PER PROCESS (JOB_OBJECT_LIMIT_PROCESS_MEMORY).
                   The kernel refuses allocations beyond it (Python sees MemoryError);
  * --job-mem-gb : limit for the WHOLE tree (JOB_OBJECT_LIMIT_JOB_MEMORY); 0 = 2 x --mem-gb;
  * --timeout    : wall-clock seconds; afterwards every process in the job except
                   the runner is terminated;
  * the tree cannot outlive the runner (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE).

Exit code: the command's own exit code; 124 = timeout; 125 = could not set up the job
(nothing is started in that case).
One summary line goes to stderr:
  [safe_run] label=... exit=... wall=...s peak_process=...GB peak_job=...GB limit=...GB timeout=...s verdict=ok|timeout
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes

GB = 1 << 30

JobObjectBasicProcessIdList = 3
JobObjectExtendedLimitInformation = 9
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
PROCESS_TERMINATE = 0x0001


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _pid_list_type(n: int):
    class JOBOBJECT_BASIC_PROCESS_ID_LIST(ctypes.Structure):
        _fields_ = [
            ("NumberOfAssignedProcesses", wintypes.DWORD),
            ("NumberOfProcessIdsInList", wintypes.DWORD),
            ("ProcessIdList", ctypes.c_size_t * n),
        ]
    return JOBOBJECT_BASIC_PROCESS_ID_LIST


k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateJobObjectW.restype = wintypes.HANDLE
k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
k32.SetInformationJobObject.restype = wintypes.BOOL
k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
k32.QueryInformationJobObject.restype = wintypes.BOOL
k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID]
k32.AssignProcessToJobObject.restype = wintypes.BOOL
k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
k32.GetCurrentProcess.restype = wintypes.HANDLE
k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.TerminateProcess.restype = wintypes.BOOL
k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
k32.CloseHandle.argtypes = [wintypes.HANDLE]


def _job_pids(job) -> list:
    n = 256
    while True:
        T = _pid_list_type(n)
        info = T()
        ok = k32.QueryInformationJobObject(job, JobObjectBasicProcessIdList, ctypes.byref(info), ctypes.sizeof(info), None)
        if ok or info.NumberOfAssignedProcesses <= n:
            return [int(info.ProcessIdList[i]) for i in range(min(info.NumberOfProcessIdsInList, n))]
        n = int(info.NumberOfAssignedProcesses) + 64


def _kill_others(job) -> int:
    """Terminate every process in the job except this runner. Returns how many were killed."""
    me = os.getpid()
    killed = 0
    for _ in range(50):
        others = [p for p in _job_pids(job) if p != me]
        if not others:
            break
        for pid in others:
            h = k32.OpenProcess(PROCESS_TERMINATE, False, pid)
            if h:
                if k32.TerminateProcess(h, 124):
                    killed += 1
                k32.CloseHandle(h)
        time.sleep(0.1)
    return killed


def _peaks(job):
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    if k32.QueryInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info), None):
        return info.PeakProcessMemoryUsed / GB, info.PeakJobMemoryUsed / GB
    return float("nan"), float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mem-gb", type=float, default=4.0)
    ap.add_argument("--job-mem-gb", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--label", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        print("[safe_run] no command given", file=sys.stderr)
        return 125
    # CreateProcess does not resolve a relative path written with forward slashes.
    if not os.path.isabs(cmd[0]) and ("/" in cmd[0] or os.sep in cmd[0]) and os.path.exists(cmd[0]):
        cmd[0] = os.path.abspath(cmd[0])
    if not (0 < a.mem_gb <= 16 and 0 < a.timeout <= 3600):
        print("[safe_run] refusing: --mem-gb must be in (0, 16] and --timeout in (0, 3600]", file=sys.stderr)
        return 125
    job_gb = a.job_mem_gb if a.job_mem_gb > 0 else 2.0 * a.mem_gb

    job = k32.CreateJobObjectW(None, None)
    if not job:
        print(f"[safe_run] CreateJobObject failed: {ctypes.get_last_error()}", file=sys.stderr)
        return 125
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = (
        JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY
        | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
    )
    info.ProcessMemoryLimit = int(a.mem_gb * GB)
    info.JobMemoryLimit = int(job_gb * GB)
    if not k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)):
        print(f"[safe_run] SetInformationJobObject failed: {ctypes.get_last_error()}", file=sys.stderr)
        return 125
    if not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
        print(f"[safe_run] AssignProcessToJobObject(self) failed: {ctypes.get_last_error()}", file=sys.stderr)
        return 125

    t0 = time.perf_counter()
    verdict = "ok"
    try:
        proc = subprocess.Popen(cmd)
    except OSError as exc:
        print(f"[safe_run] could not start command: {exc}", file=sys.stderr)
        return 125
    try:
        code = proc.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        verdict = "timeout"
        _kill_others(job)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        code = 124
    stragglers = _kill_others(job)  # nothing of the tree survives the run
    peak_proc, peak_job = _peaks(job)
    wall = time.perf_counter() - t0
    print(
        f"[safe_run] label={a.label or '-'} exit={code} wall={wall:.1f}s peak_process={peak_proc:.2f}GB "
        f"peak_job={peak_job:.2f}GB limit={a.mem_gb:g}GB job_limit={job_gb:g}GB timeout={a.timeout:g}s "
        f"verdict={verdict} stragglers_killed={stragglers}",
        file=sys.stderr, flush=True,
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
