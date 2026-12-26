# Copyright 2026 Sandflow. Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may obtain a copy of the
# License at http://www.apache.org/licenses/LICENSE-2.0. Distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#
# Adapted for Graft from Sandflow-ai/comfyui-dust @ f8e4e27d0223bf06ceb3b13ec54a0f1e89e71abe, execute/winjob.py (Apache-2.0). Unchanged.
"""Windows Job Object limits for the executor process, through ctypes (no pywin32 needed).

The job caps each process's committed memory and user CPU time, limits the number of active
processes (1, or 2 when the interpreter is a venv launcher that starts the real python.exe as its
child: either way the worker cannot start a process of its own), restricts UI access (desktop, clipboard, global atoms, other
processes' handles, system settings), holds its threads to a few logical CPUs (affinity) and kills the
process when the job handle is closed.
"""
import ctypes
from ctypes import wintypes

JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JOB_OBJECT_LIMIT_AFFINITY = 0x00000010
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JobObjectBasicAccountingInformation = 1
JobObjectBasicUIRestrictions = 4
JobObjectExtendedLimitInformation = 9
JOB_OBJECT_UILIMIT_ALL = 0x000000FF  # handles, read/write clipboard, system parameters,
#                                      display settings, global atoms, desktop, exit windows.


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
        ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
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


class JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", wintypes.LARGE_INTEGER),
        ("TotalKernelTime", wintypes.LARGE_INTEGER),
        ("ThisPeriodTotalUserTime", wintypes.LARGE_INTEGER),
        ("ThisPeriodTotalKernelTime", wintypes.LARGE_INTEGER),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


class JOBOBJECT_BASIC_UI_RESTRICTIONS(ctypes.Structure):
    _fields_ = [("UIRestrictionsClass", wintypes.DWORD)]


def _kernel32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    k.SetInformationJobObject.restype = wintypes.BOOL
    k.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    k.QueryInformationJobObject.restype = wintypes.BOOL
    k.QueryInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
                                            wintypes.LPVOID)
    k.AssignProcessToJobObject.restype = wintypes.BOOL
    k.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    k.TerminateJobObject.restype = wintypes.BOOL
    k.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    k.CloseHandle.restype = wintypes.BOOL
    k.CloseHandle.argtypes = (wintypes.HANDLE,)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetProcessAffinityMask.restype = wintypes.BOOL
    k.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                         ctypes.POINTER(ctypes.c_size_t))
    return k


def process_cpus():
    """Logical CPUs (ids, in this process's processor group) this process may run on."""
    k = _kernel32()
    mine, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not k.GetProcessAffinityMask(k.GetCurrentProcess(), ctypes.byref(mine), ctypes.byref(system)):
        return []
    return [i for i in range(ctypes.sizeof(ctypes.c_size_t) * 8) if mine.value >> i & 1]


class Job:
    """A kill-on-close Job Object holding one process."""

    def __init__(self, memory_mb, cpu_seconds, processes=1, cpus=None):
        self.k = _kernel32()
        self.handle = self.k.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        basic = info.BasicLimitInformation
        basic.LimitFlags = (JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_PROCESS_TIME
                            | JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                            | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION)
        basic.PerProcessUserTimeLimit = int(cpu_seconds * 10_000_000)  # 100 ns units
        basic.ActiveProcessLimit = processes
        if cpus:  # The process's threads may only run on these logical CPUs (sandbox.pick_cpus).
            basic.LimitFlags |= JOB_OBJECT_LIMIT_AFFINITY
            basic.Affinity = sum(1 << cpu for cpu in cpus)
        info.ProcessMemoryLimit = int(memory_mb) * 1024 * 1024
        self._set(JobObjectExtendedLimitInformation, info)
        self._set(JobObjectBasicUIRestrictions, JOBOBJECT_BASIC_UI_RESTRICTIONS(JOB_OBJECT_UILIMIT_ALL))

    def _set(self, kind, struct):
        if not self.k.SetInformationJobObject(self.handle, kind, ctypes.byref(struct), ctypes.sizeof(struct)):
            raise ctypes.WinError(ctypes.get_last_error())

    def _query(self, kind, struct):
        if not self.k.QueryInformationJobObject(self.handle, kind, ctypes.byref(struct), ctypes.sizeof(struct),
                                                None):
            raise ctypes.WinError(ctypes.get_last_error())
        return struct

    def usage(self):
        """{"user_cpu_s": user CPU time of the job's processes (what PerProcessUserTimeLimit counts),
        "cpu_s": user + kernel, "peak_mb": peak committed memory of one process (what
        ProcessMemoryLimit caps)}."""
        acct = self._query(JobObjectBasicAccountingInformation, JOBOBJECT_BASIC_ACCOUNTING_INFORMATION())
        ext = self._query(JobObjectExtendedLimitInformation, JOBOBJECT_EXTENDED_LIMIT_INFORMATION())
        return {"user_cpu_s": round(acct.TotalUserTime / 1e7, 2),
                "cpu_s": round((acct.TotalUserTime + acct.TotalKernelTime) / 1e7, 2),
                "peak_mb": round(ext.PeakProcessMemoryUsed / 2**20)}

    def assign(self, process_handle):
        if not self.k.AssignProcessToJobObject(self.handle, wintypes.HANDLE(int(process_handle))):
            raise ctypes.WinError(ctypes.get_last_error())

    def terminate(self):
        if self.handle:
            self.k.TerminateJobObject(self.handle, 1)

    def close(self):
        if self.handle:
            self.k.CloseHandle(self.handle)  # KILL_ON_JOB_CLOSE ends anything left.
            self.handle = None
