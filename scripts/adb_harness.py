#!/usr/bin/env python3
"""ADB harness and artifact verifier for Inkling-2-Mini Android Gate G0a & G0b probes."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SDK_ROOT = Path(os.environ.get("INKLING_ANDROID_SDK") or os.environ.get("ANDROID_SDK_ROOT") or str(Path.home() / "Android" / "Sdk"))
ADB_BIN = os.environ.get("INKLING_ADB", "adb")
AAPT2_BIN = str(SDK_ROOT / "build-tools" / "36.0.0" / "aapt2")
ARM64_BUILD_DIR = REPO_ROOT / "native" / "build-android-arm64"
HOST_BUILD_DIR = REPO_ROOT / "native" / "build-host"
PROBE_APK = (
    REPO_ROOT
    / "android"
    / "probe-app"
    / "build"
    / "outputs"
    / "apk"
    / "debug"
    / "probe-app-debug.apk"
)
PKG = "com.atlas3d.inkling.probe"
DEVICE_SHELL_DIR = "/data/local/tmp/inkling_g0a"


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def check_self_test() -> dict:
    errors: list[str] = []
    report: dict = {"repo_root": str(REPO_ROOT), "checks": {}}

    # 1. Verify arm64-v8a binaries and shared-library dependencies.
    arm_bins = [
        "inkling_galaxy_probe",
        "test_memory_budget",
        "test_staging_ring",
        "test_kv_checkpoint",
    ]
    arm_info: dict = {}
    for b in arm_bins:
        p = ARM64_BUILD_DIR / b
        if not p.is_file():
            errors.append(f"Missing arm64 binary: {p}")
            continue
        f_out = run_cmd(["file", str(p)]).stdout.strip()
        if "ARM aarch64" not in f_out:
            errors.append(f"Unexpected arch for {p}: {f_out}")
        needed = []
        readelf = run_cmd(["readelf", "-d", str(p)]).stdout
        for line in readelf.splitlines():
            m = re.search(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", line)
            if m:
                needed.append(m.group(1))
        for forbidden in ("libvulkan.so", "libc++_shared.so"):
            if forbidden in needed:
                errors.append(f"{p} hard-links forbidden shared library {forbidden}")
        arm_info[b] = {"path": str(p), "size_bytes": p.stat().st_size, "needed": needed}
    report["checks"]["arm64_binaries"] = arm_info

    # 2. Verify host probe binary exists & runs safely without opening GPU.
    host_probe = HOST_BUILD_DIR / "inkling_galaxy_probe"
    if not host_probe.is_file():
        errors.append(f"Missing host probe binary: {host_probe}")
    else:
        hp = run_cmd([str(host_probe), "--work-dir", "/tmp", "--ufs-mb", "1"]).stdout
        parsed = json.loads(hp)
        if not parsed.get("vulkan", {}).get("vulkan_probe_skipped_host_safety", False):
            errors.append("Host probe did not skip host GPU safety check")
        report["checks"]["host_probe_smoke"] = {
            "path": str(host_probe),
            "vulkan_skipped": parsed["vulkan"]["vulkan_probe_skipped_host_safety"],
            "ufs_cases": len(parsed.get("ufs", {}).get("cases", [])),
        }

    # 3. Verify G0b probe APK structure, JNI library, and eligible specialUse FGS manifest.
    if not PROBE_APK.is_file():
        errors.append(f"Missing G0b probe APK: {PROBE_APK}")
    else:
        with zipfile.ZipFile(PROBE_APK, "r") as zf:
            names = zf.namelist()
        if "lib/arm64-v8a/libinkling_probe_jni.so" not in names:
            errors.append("APK missing lib/arm64-v8a/libinkling_probe_jni.so")
        manifest_dump = run_cmd(
            [AAPT2_BIN, "dump", "xmltree", "--file", "AndroidManifest.xml", str(PROBE_APK)]
        ).stdout
        for forbidden_perm_or_type in ("shortService", "dataSync"):
            if forbidden_perm_or_type in manifest_dump:
                errors.append(f"APK manifest contains disallowed FGS token: {forbidden_perm_or_type}")
        if "FOREGROUND_SERVICE_SPECIAL_USE" not in manifest_dump:
            errors.append("APK manifest missing FOREGROUND_SERVICE_SPECIAL_USE permission")
        if "PROPERTY_SPECIAL_USE_FGS_SUBTYPE" not in manifest_dump:
            errors.append("APK manifest missing PROPERTY_SPECIAL_USE_FGS_SUBTYPE property")
        badging = run_cmd([AAPT2_BIN, "dump", "badging", str(PROBE_APK)]).stdout
        report["checks"]["probe_apk"] = {
            "path": str(PROBE_APK),
            "size_bytes": PROBE_APK.stat().st_size,
            "has_jni_arm64": "lib/arm64-v8a/libinkling_probe_jni.so" in names,
            "package_line": badging.splitlines()[0] if badging else "",
        }

    report["passed"] = len(errors) == 0
    report["errors"] = errors
    print(json.dumps(report, indent=2))
    return report


def pick_adb_device(explicit_serial: str | None) -> str:
    if explicit_serial:
        return explicit_serial
    out = run_cmd([ADB_BIN, "devices", "-l"]).stdout
    online = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            online.append(parts[0])
    if not online:
        raise RuntimeError(f"No online ADB device attached. `adb devices -l`:\n{out}")
    return online[0]


def adb_cmd(serial: str, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run_cmd([ADB_BIN, "-s", serial, *args], check=check)


def run_g0a(serial: str, out_dir: Path, ufs_mb: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    adb_cmd(serial, "shell", f"mkdir -p {DEVICE_SHELL_DIR}")
    try:
        bins = [
            "inkling_galaxy_probe",
            "test_memory_budget",
            "test_staging_ring",
            "test_kv_checkpoint",
        ]
        for b in bins:
            adb_cmd(serial, "push", str(ARM64_BUILD_DIR / b), f"{DEVICE_SHELL_DIR}/{b}")
            adb_cmd(serial, "shell", f"chmod 0755 {DEVICE_SHELL_DIR}/{b}")

        probe_json = adb_cmd(
            serial,
            "shell",
            f"{DEVICE_SHELL_DIR}/inkling_galaxy_probe --work-dir {DEVICE_SHELL_DIR} --ufs-mb {ufs_mb}",
        ).stdout
        probe_data = json.loads(probe_json)

        test_results = {}
        for t in bins[1:]:
            res = adb_cmd(
                serial,
                "shell",
                f"TMPDIR={DEVICE_SHELL_DIR} {DEVICE_SHELL_DIR}/{t}",
                check=False,
            )
            test_results[t] = {
                "exit_code": res.returncode,
                "stdout": res.stdout.strip(),
                "stderr": res.stderr.strip(),
            }

        model = probe_data.get("android", {}).get("ro_product_model", "galaxy").replace(" ", "_")
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"device_profile_g0a_{model}_{stamp}.json"
        out_path.write_text(
            json.dumps({"probe": probe_data, "native_tests": test_results}, indent=2)
        )
        print(f"Wrote G0a profile: {out_path}")
        return out_path
    finally:
        adb_cmd(serial, "shell", f"rm -rf {DEVICE_SHELL_DIR}", check=False)


def wait_logcat_done(serial: str, timeout_s: int) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        logs = adb_cmd(serial, "logcat", "-d", "-s", "InklingProbe:I", check=False).stdout
        for line in reversed(logs.splitlines()):
            if "INKLING_PROBE_G0B_DONE" in line:
                return line
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for INKLING_PROBE_G0B_DONE after {timeout_s}s")


def run_g0b(serial: str, out_dir: Path, mode: str, thermal_sec: int, ufs_mb: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    adb_cmd(serial, "install", "-r", "-t", str(PROBE_APK))

    def launch_mode(m: str, sec: int, timeout_s: int) -> str:
        adb_cmd(serial, "logcat", "-c", check=False)
        adb_cmd(
            serial,
            "shell",
            "am",
            "start",
            "-W",
            "-n",
            f"{PKG}/.ProbeActivity",
            "--es",
            "mode",
            m,
            "--ei",
            "thermal_sec",
            str(sec),
            "--ei",
            "ufs_mb",
            str(ufs_mb),
        )
        return wait_logcat_done(serial, timeout_s)

    launch_mode(mode, thermal_sec, max(120, thermal_sec + 120))
    meminfo = adb_cmd(serial, "shell", "dumpsys", "meminfo", PKG, check=False).stdout
    battery = adb_cmd(serial, "shell", "dumpsys", "battery", check=False).stdout
    thermal_svc = adb_cmd(serial, "shell", "dumpsys", "thermalservice", check=False).stdout
    report_raw = adb_cmd(
        serial, "exec-out", "run-as", PKG, "cat", "files/probe_g0b_report.json"
    ).stdout
    report_json = json.loads(report_raw)

    # Bound-service cancellation test.
    launch_mode("cancel_test", 60, 60)
    cancel_raw = adb_cmd(
        serial, "exec-out", "run-as", PKG, "cat", "files/probe_g0b_report.json"
    ).stdout
    cancel_json = json.loads(cancel_raw)

    # Abrupt SIGKILL / am kill process-death recovery test (no onDestroy callback).
    launch_mode("death_prepare", 1, 60)
    adb_cmd(serial, "shell", "am", "kill", PKG, check=False)
    adb_cmd(serial, "shell", "am", "force-stop", PKG, check=False)
    launch_mode("death_verify", 1, 60)
    death_raw = adb_cmd(
        serial, "exec-out", "run-as", PKG, "cat", "files/probe_g0b_report.json"
    ).stdout
    death_json = json.loads(death_raw)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"device_profile_g0b_{mode}_{stamp}.json"
    out_path.write_text(
        json.dumps(
            {
                "g0b_report": report_json,
                "cancel_test_report": cancel_json,
                "death_recovery_report": death_json,
                "dumpsys_meminfo": meminfo,
                "dumpsys_battery": battery,
                "dumpsys_thermalservice": thermal_svc,
            },
            indent=2,
        )
    )
    print(f"Wrote G0b profile: {out_path}")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Inkling Android Gate G0a/G0b ADB harness")
    ap.add_argument("--self-test", action="store_true", help="Verify local artifacts without a phone")
    ap.add_argument("action", nargs="?", choices=["g0a", "g0b"], help="Device probe gate to run")
    ap.add_argument("--serial", help="ADB device serial")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "reports"), help="Output directory")
    ap.add_argument("--mode", default="quick", choices=["quick", "full"], help="G0b run mode")
    ap.add_argument("--thermal-sec", type=int, default=0, help="Override thermal loop seconds")
    ap.add_argument("--ufs-mb", type=int, default=16, help="UFS microbench file size in MiB")
    args = ap.parse_args()

    if args.self_test:
        res = check_self_test()
        return 0 if res["passed"] else 1

    if not args.action:
        ap.print_help()
        return 2

    serial = pick_adb_device(args.serial)
    out_dir = Path(args.out_dir)
    if args.action == "g0a":
        run_g0a(serial, out_dir, args.ufs_mb)
    else:
        sec = args.thermal_sec if args.thermal_sec > 0 else (900 if args.mode == "full" else 5)
        run_g0b(serial, out_dir, args.mode, sec, args.ufs_mb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
