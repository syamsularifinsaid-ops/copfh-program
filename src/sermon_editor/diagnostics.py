"""Runtime diagnostics for the local Windows media/AI environment.

The diagnostic code deliberately treats GPU fallback as an explicit state. A
missing CUDA/NVENC capability is reported to the user rather than silently
switching a production analysis job to CPU.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


SUPPORTED_PYTHON_MIN = (3, 11)
SUPPORTED_PYTHON_MAX_EXCLUSIVE = (3, 14)
NVENC_ENCODERS = ("h264_nvenc", "hevc_nvenc", "av1_nvenc")


@dataclass(frozen=True)
class CommandResult:
    """Safe result of an external command invocation."""

    argv: tuple[str, ...]
    returncode: int | None
    stdout: str = ""
    stderr: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and self.error is None


@dataclass(frozen=True)
class GpuDevice:
    name: str
    compute_capability: str | None = None
    driver_version: str | None = None
    memory_total_mib: str | None = None


@dataclass
class DoctorReport:
    generated_at_utc: str
    python: dict[str, Any]
    platform: dict[str, str]
    ffmpeg: dict[str, Any]
    ffprobe: dict[str, Any]
    nvidia_smi: dict[str, Any]
    gpu: dict[str, Any]
    pytorch: dict[str, Any]
    ctranslate2: dict[str, Any]
    nvenc: dict[str, Any]
    execution_mode: str
    overall_status: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)


def _run_command(argv: Sequence[str], timeout: float = 20.0) -> CommandResult:
    """Run a trusted executable with an argument list and no shell expansion."""

    normalized = tuple(str(item) for item in argv)
    try:
        completed = subprocess.run(
            normalized,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CommandResult(normalized, None, error=f"{type(exc).__name__}: {exc}")
    return CommandResult(
        normalized,
        completed.returncode,
        completed.stdout.strip(),
        completed.stderr.strip(),
    )


def _executable_status(name: str) -> dict[str, Any]:
    path = shutil.which(name)
    return {"available": path is not None, "path": path, "version": None, "error": None}


def _first_line(value: str) -> str | None:
    for line in value.splitlines():
        if line.strip():
            return line.strip()
    return None


def inspect_ffmpeg(name: str = "ffmpeg") -> dict[str, Any]:
    result = _executable_status(name)
    path = result["path"]
    if not path:
        result["error"] = f"{name} was not found on PATH."
        return result
    version = _run_command((path, "-hide_banner", "-version"))
    result["version"] = _first_line(version.stdout or version.stderr)
    if not version.ok:
        result["error"] = version.error or version.stderr or f"exit code {version.returncode}"
    return result


def parse_nvenc_encoders(output: str) -> list[str]:
    """Extract known NVENC encoder names from `ffmpeg -encoders` output."""

    return [encoder for encoder in NVENC_ENCODERS if re.search(rf"\b{re.escape(encoder)}\b", output)]


def inspect_nvenc(ffmpeg_status: dict[str, Any]) -> dict[str, Any]:
    path = ffmpeg_status.get("path")
    if not path:
        return {
            "available": False,
            "encoders": [],
            "verified_by": "ffmpeg -encoders",
            "error": "FFmpeg is unavailable; NVENC cannot be inspected.",
        }
    result = _run_command((path, "-hide_banner", "-encoders"))
    combined = "\n".join(part for part in (result.stdout, result.stderr) if part)
    encoders = parse_nvenc_encoders(combined)
    return {
        "available": bool(encoders),
        "encoders": encoders,
        "verified_by": "ffmpeg -encoders",
        "error": None if result.ok else result.error or result.stderr or f"exit code {result.returncode}",
    }


def nvenc_encoder_available(status: dict[str, Any], codec: str) -> bool:
    """Return whether the specifically requested NVENC encoder was detected."""

    requested = str(codec).strip().lower()
    return requested in {
        str(encoder).strip().lower() for encoder in status.get("encoders", ())
    }


def parse_nvidia_smi_csv(output: str) -> list[GpuDevice]:
    """Parse the stable CSV form emitted by the nvidia-smi query used here."""

    devices: list[GpuDevice] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("NVIDIA-SMI"):
            continue
        fields = [field.strip() for field in line.split(",")]
        if not fields or not fields[0]:
            continue
        while len(fields) < 4:
            fields.append("")
        devices.append(
            GpuDevice(
                name=fields[0],
                compute_capability=fields[1] or None,
                driver_version=fields[2] or None,
                memory_total_mib=fields[3] or None,
            )
        )
    return devices


def inspect_nvidia_smi(name: str = "nvidia-smi") -> dict[str, Any]:
    result = _executable_status(name)
    path = result["path"]
    devices: list[GpuDevice] = []
    if path:
        query = (
            "--query-gpu=name,compute_cap,driver_version,memory.total"
            " --format=csv,noheader,nounits"
        )
        command = _run_command((path, *query.split()))
        if command.ok:
            devices = parse_nvidia_smi_csv(command.stdout)
        else:
            result["error"] = command.error or command.stderr or f"exit code {command.returncode}"
    else:
        result["error"] = f"{name} was not found on PATH."
    result["devices"] = [asdict(device) for device in devices]
    result["device_count"] = len(devices)
    return result


def inspect_torch(run_smoke: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inspect PyTorch CUDA and optionally perform a small FP16 operation."""

    status: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_count": 0,
        "devices": [],
        "error": None,
    }
    smoke: dict[str, Any] = {"requested": run_smoke, "status": "NOT_RUN", "error": None}
    if importlib.util.find_spec("torch") is None:
        status["error"] = "PyTorch is not installed."
        smoke["status"] = "BLOCKED"
        smoke["error"] = status["error"]
        return status, smoke

    try:
        torch = importlib.import_module("torch")
        status["installed"] = True
        status["version"] = getattr(torch, "__version__", None)
        status["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
        cuda = getattr(torch, "cuda", None)
        status["cuda_available"] = bool(cuda is not None and cuda.is_available())
        status["device_count"] = int(cuda.device_count()) if cuda is not None else 0
        for index in range(status["device_count"]):
            capability = cuda.get_device_capability(index)
            status["devices"].append(
                {
                    "index": index,
                    "name": cuda.get_device_name(index),
                    "compute_capability": f"{capability[0]}.{capability[1]}",
                }
            )
    except Exception as exc:  # diagnostics must report import/runtime failures, not hide them
        status["error"] = f"{type(exc).__name__}: {exc}"
        smoke["status"] = "BLOCKED"
        smoke["error"] = status["error"]
        return status, smoke

    if not run_smoke:
        return status, smoke
    if not status["cuda_available"]:
        smoke["status"] = "BLOCKED"
        smoke["error"] = "torch.cuda.is_available() returned false."
        return status, smoke

    try:
        started = time.perf_counter()
        # Keep the probe small and deterministic; it verifies allocation, FP16
        # math, kernel launch, and synchronization without stressing the GPU.
        left = torch.ones((128, 128), device="cuda", dtype=torch.float16)
        right = torch.eye(128, device="cuda", dtype=torch.float16)
        output = left @ right
        torch.cuda.synchronize()
        smoke["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        smoke["sample"] = float(output[0, 0].item())
        smoke["status"] = "PASS"
    except Exception as exc:  # CUDA errors are important evidence for the user
        smoke["status"] = "FAIL"
        smoke["error"] = f"{type(exc).__name__}: {exc}"
    return status, smoke


def inspect_ctranslate2() -> dict[str, Any]:
    status: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_device_count": None,
        "error": None,
    }
    if importlib.util.find_spec("ctranslate2") is None:
        status["error"] = "CTranslate2 is not installed."
        return status
    try:
        module = importlib.import_module("ctranslate2")
        status["installed"] = True
        status["version"] = getattr(module, "__version__", None)
        get_count = getattr(module, "get_cuda_device_count", None)
        if callable(get_count):
            status["cuda_device_count"] = int(get_count())
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def _python_status() -> dict[str, Any]:
    version = sys.version_info
    supported = SUPPORTED_PYTHON_MIN <= (version.major, version.minor) < SUPPORTED_PYTHON_MAX_EXCLUSIVE
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
        "supported": supported,
        "required": ">=3.11,<3.14",
    }


def run_doctor(
    run_smoke: bool = True,
    *,
    expected_gpu_name_contains: str = "RTX 5060 Ti",
    required_compute_capability_major: int | None = 12,
) -> DoctorReport:
    """Collect environment evidence and classify execution readiness."""

    python_status = _python_status()
    ffmpeg_status = inspect_ffmpeg("ffmpeg")
    ffprobe_status = inspect_ffmpeg("ffprobe")
    nvidia_status = inspect_nvidia_smi()
    pytorch_status, smoke_status = inspect_torch(run_smoke=run_smoke)
    pytorch_status["fp16_smoke"] = smoke_status
    ctranslate_status = inspect_ctranslate2()
    nvenc_status = inspect_nvenc(ffmpeg_status)

    warnings: list[str] = []
    gpu_visible = bool(nvidia_status.get("device_count", 0) or pytorch_status.get("device_count", 0))
    observed_devices = [
        item
        for item in (*nvidia_status.get("devices", []), *pytorch_status.get("devices", []))
        if isinstance(item, dict)
    ]
    expected_name = str(expected_gpu_name_contains or "").strip().lower()
    target_name_match = not expected_name or any(
        expected_name in str(item.get("name", "")).lower() for item in observed_devices
    )
    target_compute_match = required_compute_capability_major is None or any(
        str(item.get("compute_capability", "")).split(".", 1)[0]
        == str(required_compute_capability_major)
        for item in observed_devices
    )
    cuda_ready = bool(
        pytorch_status.get("cuda_available") and smoke_status.get("status") == "PASS"
    )
    ctranslate_ready = bool(
        ctranslate_status.get("installed")
        and int(ctranslate_status.get("cuda_device_count") or 0) >= 1
    )
    required_ok = all(
        (
            python_status["supported"],
            ffmpeg_status["available"],
            ffprobe_status["available"],
            gpu_visible,
            target_name_match,
            target_compute_match,
            cuda_ready,
            ctranslate_ready,
            nvenc_status["available"],
        )
    )

    if not gpu_visible:
        warnings.append("No GPU was visible to nvidia-smi or PyTorch; CPU fallback is not implicit.")
    elif not target_name_match:
        warnings.append(
            f"Expected GPU name containing '{expected_gpu_name_contains}' was not observed."
        )
    if required_compute_capability_major is not None and not target_compute_match:
        warnings.append(
            f"Expected compute capability major {required_compute_capability_major} was not observed."
        )
    if not cuda_ready:
        warnings.append("A GPU is visible, but the CUDA FP16 smoke test is not passing.")
    if not ctranslate_status["installed"]:
        warnings.append("CTranslate2 is missing; faster-whisper GPU ASR cannot be considered ready.")
    elif not ctranslate_ready:
        warnings.append("CTranslate2 is installed but reports no CUDA device for GPU ASR.")
    if not nvidia_status.get("available"):
        warnings.append("nvidia-smi is unavailable; GPU inventory is based only on PyTorch if present.")

    return DoctorReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        python=python_status,
        platform={"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        ffmpeg=ffmpeg_status,
        ffprobe=ffprobe_status,
        nvidia_smi=nvidia_status,
        gpu={
            "visible": gpu_visible,
            "device_count": max(
                int(nvidia_status.get("device_count", 0)), int(pytorch_status.get("device_count", 0))
            ),
            "expected_name_contains": expected_gpu_name_contains,
            "required_compute_capability_major": required_compute_capability_major,
            "target_name_match": target_name_match,
            "target_compute_capability_match": target_compute_match,
        },
        pytorch=pytorch_status,
        ctranslate2=ctranslate_status,
        nvenc=nvenc_status,
        execution_mode="GPU_READY" if required_ok else "CPU_FALLBACK_EXPLICIT",
        overall_status="PASS" if required_ok else "BLOCKED",
        warnings=warnings,
    )


def format_human_report(report: DoctorReport) -> str:
    """Render concise evidence for a terminal user."""

    lines = [
        "Sermon Auto Editor - Environment Doctor",
        f"Overall: {report.overall_status}",
        f"Execution mode: {report.execution_mode}",
        f"Python: {report.python['version']} ({'supported' if report.python['supported'] else 'unsupported'})",
        f"FFmpeg: {'available' if report.ffmpeg['available'] else 'missing'}"
        f"{(' - ' + str(report.ffmpeg['version'])) if report.ffmpeg.get('version') else ''}",
        f"ffprobe: {'available' if report.ffprobe['available'] else 'missing'}"
        f"{(' - ' + str(report.ffprobe['version'])) if report.ffprobe.get('version') else ''}",
        f"GPU visible: {'yes' if report.gpu['visible'] else 'no'} ({report.gpu['device_count']})",
        f"Target GPU: {'match' if report.gpu.get('target_name_match') and report.gpu.get('target_compute_capability_match') else 'mismatch'}",
        f"PyTorch: {report.pytorch.get('version') or 'missing'}; CUDA available={report.pytorch.get('cuda_available')}",
        f"CUDA FP16 smoke: {report.pytorch.get('fp16_smoke', {}).get('status')}",
        f"CTranslate2: {report.ctranslate2.get('version') or 'missing'}",
        f"NVENC: {', '.join(report.nvenc.get('encoders', [])) or 'not detected'}",
    ]
    if report.warnings:
        lines.append("Warnings:")
        lines.extend(f"- {warning}" for warning in report.warnings)
    return "\n".join(lines)


def doctor_exit_code(report: DoctorReport, allow_cpu: bool = False) -> int:
    """Return a strict gate code while allowing explicit CPU diagnostics."""

    if report.overall_status == "PASS" or allow_cpu:
        return 0
    return 2
