"""Keep CPU work off the unstable performance cores of the analysis PC (Intel i9-13900 / 14900: the 8 P-cores give
random crashes and impossible Python errors). Only that CPU is pinned to its 16 E-cores; other machines are left
alone. BIBIM_ALL_CORES=1 turns the pinning off.
"""
import ctypes
import os
import re
import sys

E_CORE_MASK = 0xFFFF0000      # logical CPUs 16-31; the P-cores are 0-15


def _cpu_name():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0]
    except OSError:
        return ""


def pin_to_efficiency_cores():
    """Call before the heavy imports. Returns True if the process was pinned."""
    if (sys.platform != "win32" or os.environ.get("BIBIM_ALL_CORES") == "1" or os.cpu_count() != 32
            or not re.search(r"i9-1[34]900", _cpu_name())):
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    pinned = bool(kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), E_CORE_MASK))
    if pinned:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):      # keep the thread pools inside the 16 E-cores
            os.environ.setdefault(name, "8")
    return pinned
