"""Record the exact hardware and library versions; every report embeds this."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path

import psutil

from lio.domain import HardwareInfo

TRACKED_LIBS = (
    "torch",
    "transformers",
    "accelerate",
    "llama-cpp-python",
    "onnxruntime",
    "vllm",
    "bitsandbytes",
    "numpy",
    "psutil",
    "pydantic",
    "llm-inference-optimization-lab",
)


def _cpu_model() -> str:
    system = platform.system()
    try:
        if sys.platform == "win32":  # sys.platform (not platform.system) so mypy skips this on Linux
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(name).strip()
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if out.stdout.strip():
                return out.stdout.strip()
    except Exception:  # noqa: BLE001 - best effort, never fail a benchmark over a label
        pass
    return platform.processor() or "unknown"


def _gpu() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    except Exception:  # noqa: BLE001
        pass
    return "none"


def library_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for lib in TRACKED_LIBS:
        try:
            out[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


def torch_threads() -> int | None:
    try:
        import torch

        return int(torch.get_num_threads())
    except Exception:  # noqa: BLE001
        return None


_IMAGE_FILE_MACHINE = {0x8664: "AMD64", 0xAA64: "ARM64", 0x014C: "X86"}


def native_machine() -> str:
    """The host CPU architecture, even when this process runs under emulation (Windows-on-ARM)."""
    if sys.platform == "win32":  # lets mypy skip the Windows-only ctypes API on Linux
        try:
            import ctypes
            from ctypes import wintypes

            proc, native = wintypes.USHORT(), wintypes.USHORT()
            k32 = ctypes.WinDLL("kernel32")
            if k32.IsWow64Process2(k32.GetCurrentProcess(), ctypes.byref(proc), ctypes.byref(native)):
                return _IMAGE_FILE_MACHINE.get(native.value, hex(native.value))
        except (AttributeError, OSError):
            pass
    return platform.machine().upper()


def python_build(machine: str | None = None, version: str | None = None) -> str:
    """Interpreter build architecture. An x64 Python on a Windows-on-ARM laptop runs emulated."""
    machine = (machine or native_machine()).upper()
    version = version or sys.version
    build = "AMD64" if "AMD64" in version else "ARM64" if "ARM64" in version else machine
    if machine == "ARM64" and build == "AMD64":
        return "AMD64 build on ARM64 host (x64 emulation - expect slower numbers than native)"
    return f"{build} (native)"


def collect() -> HardwareInfo:
    return HardwareInfo(
        cpu_model=_cpu_model(),
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(logical=True),
        ram_total_gb=round(psutil.virtual_memory().total / 2**30, 1),
        os=f"{platform.system()} {platform.release()} ({platform.version()})",
        python=sys.version.split()[0],
        machine=native_machine(),
        python_build=python_build(),
        gpu=_gpu(),
        torch_threads=torch_threads(),
        libraries=library_versions(),
    )


def describe(hw: HardwareInfo) -> str:
    """One-line label used in README tables and chart titles."""
    return (
        f"{hw.cpu_model} | {hw.physical_cores}C/{hw.logical_cores}T | {hw.ram_total_gb} GB RAM | "
        f"{hw.os.split(' (')[0]} | Python {hw.python} {hw.python_build.split(' (')[0]} | GPU: {hw.gpu}"
    )
