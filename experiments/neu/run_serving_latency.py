"""The served model's latency on this machine (``docs/protocols/serving.md``,
*Latency*).

    python experiments/neu/run_serving_latency.py --model steeldefect_serving/outputs/neu/model
    python experiments/neu/run_serving_latency.py --model ... --pytorch   # the lock's environment: + PyTorch

It needs the runtime only (ONNX Runtime, NumPy, Pillow, FastAPI, uvicorn), at the lock's
versions; ``--pytorch`` also needs torch, timm and the DINOv2 weights. The folder must hold the
model that ``experiments/neu/run_serving_neu.py`` packaged (its id in ``results/neu/outputs_serving_neu_summary.json``). The
power supply is checked before every cell, and the run refuses to time on battery. The cells,
the number of runs and the statistics are the protocol's; every raw timing is written to
``results/neu/outputs_serving_latency_<platform>.json`` with the machine's state, the interpreter's build,
the session configurations, the protocol's SHA-256 and the commit. The images are NEU-DET pool
images (their SHA-256 checked against the manifest) and one synthetic 2-megapixel JPEG; no test
image is scored.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import importlib
import io
import json
import os
import platform
import socket
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import urllib.request
from importlib import metadata

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

from steeldefect_serving import images  # noqa: E402
from steeldefect_serving.runtime import (ServedModel, SessionConfig,  # noqa: E402
                                         available_cores)
from steeldefect_serving.smoke import SmokeFailed, multipart, wait_healthy  # noqa: E402

PROTOCOL_FILE = "docs/protocols/serving.md"
PROTOCOL = os.path.join(HERE, *PROTOCOL_FILE.split("/"))
NOTES_MARK = b"\n## Notes after the run\n"
MANIFEST_CSV = os.path.join(HERE, "steeldefect_simulator", "manifest", "neu_images.csv")
NEU_ROOT = os.path.join(HERE, "steeldefect_ssl", "data", "neu_det", "raw")
NEU_SUMMARY = os.path.join(HERE, "results/neu/outputs_serving_neu_summary.json")
#: (warm-up runs, timed runs) per batch size.
RUNS = {1: (10, 200), 32: (3, 50)}
COLD_STARTS = 5
PREPROCESS_NEU, PREPROCESS_2MP = 200, 50
HTTP_REQUESTS, HTTP_WARMUP = 200, 10
#: The untimed pause before every timed run of the PyTorch comparison: PyTorch's OpenMP
#: threads keep spinning for up to 200 ms after an operation (KMP_BLOCKTIME), which would slow
#: an ONNX Runtime run that started at once; both runtimes get the same pause.
PAUSE_SECONDS = 0.3
#: The served path's packages, held to the lock's versions.
SERVED = ("onnxruntime", "numpy", "pillow", "fastapi", "starlette", "uvicorn", "python-multipart")
PACKAGES = SERVED + ("torch", "timm")


class Stop(Exception):
    """The run cannot measure what the protocol asks."""


# The machine ---------------------------------------------------------------------------------

def _win():
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    return wintypes, kernel32, psapi


def power_state() -> dict:
    """On Windows, ``GetSystemPowerStatus``: on mains or on battery (or unknown), the charge."""
    if sys.platform != "win32":
        return {"known": False}

    class Status(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

    _, kernel32, _ = _win()
    status = Status()
    if not kernel32.GetSystemPowerStatus(ctypes.byref(status)) or status.ACLineStatus == 255:
        return {"known": False}
    return {"known": True, "on_mains": status.ACLineStatus == 1,
            "battery_percent": None if status.BatteryLifePercent == 255
            else int(status.BatteryLifePercent)}


def system_load(seconds: float = 1.0):
    """The share of the machine's CPU time spent busy over ``seconds`` (Windows: GetSystemTimes);
    elsewhere the one-minute load average per core, which can exceed 1."""
    if sys.platform != "win32":
        try:
            return round(os.getloadavg()[0] / (os.cpu_count() or 1), 3)
        except (OSError, AttributeError):
            return None
    _, kernel32, _ = _win()

    def times():
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return idle.value, kernel.value, user.value

    i0, k0, u0 = times()
    time.sleep(seconds)
    i1, k1, u1 = times()
    total = (k1 - k0) + (u1 - u0)                  # kernel time includes idle time
    return None if total <= 0 else round(1 - (i1 - i0) / total, 3)


def processor() -> dict:
    """The CPU's name, cores and clocks (Windows: Win32_Processor through PowerShell)."""
    out = {"name": platform.processor() or None, "logical_cores": os.cpu_count()}
    if sys.platform == "win32":
        command = ("Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, "
                   "NumberOfLogicalProcessors, CurrentClockSpeed, MaxClockSpeed | ConvertTo-Json")
        try:
            found = json.loads(subprocess.run(["powershell", "-NoProfile", "-Command", command],
                                              capture_output=True, text=True, timeout=60,
                                              check=True).stdout)
            found = found[0] if isinstance(found, list) else found
            out.update({"name": found["Name"].strip(), "cores": found["NumberOfCores"],
                        "logical_cores": found["NumberOfLogicalProcessors"],
                        "current_clock_mhz": found["CurrentClockSpeed"],
                        "max_clock_mhz": found["MaxClockSpeed"]})
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            pass
    return out


def peak_memory_bytes(pid=None) -> int:
    """The peak working set (Windows) or resident set (elsewhere) of process ``pid`` (this one
    by default)."""
    if sys.platform == "win32":
        wintypes, kernel32, psapi = _win()

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters),
                                               wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if pid is None:
            handle, close = kernel32.GetCurrentProcess(), False
        else:      # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ
            handle, close = kernel32.OpenProcess(0x1000 | 0x0010, False, int(pid)), True
            if not handle:
                raise OSError(ctypes.get_last_error(), f"OpenProcess({pid}) failed")
        try:
            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
            return int(counters.PeakWorkingSetSize)
        finally:
            if close:
                kernel32.CloseHandle(handle)
    if pid is not None:
        with open(f"/proc/{int(pid)}/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        raise OSError(f"no VmHWM for process {pid}")
    import resource

    scale = 1 if sys.platform == "darwin" else 1024
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale)


def serving_process(pid: int) -> dict:
    """The process that runs a server started as ``pid``. On Windows, a virtual environment's
    python.exe is a launcher that starts the base interpreter as its child, which does the work;
    elsewhere, or without a child, ``pid`` itself."""
    if sys.platform != "win32":
        return {"pid": int(pid), "launcher": False}
    command = (f"Get-CimInstance Win32_Process -Filter 'ParentProcessId={int(pid)}' | "
               f"Select-Object -ExpandProperty ProcessId")
    found = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True,
                           text=True, timeout=60).stdout.split()
    children = [int(x) for x in found if x.isdigit()]
    if len(children) > 1:
        raise Stop(f"process {pid} has {len(children)} children: which one serves is unclear")
    return ({"pid": children[0], "launcher": True} if children
            else {"pid": int(pid), "launcher": False})


def versions() -> dict:
    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    return {name: version(name) for name in PACKAGES}


def environment() -> dict:
    return {"python": platform.python_version(), "build": sysconfig.get_platform(),
            "machine": platform.machine(),
            "emulated": sysconfig.get_platform().endswith("amd64")
            and platform.machine().upper() == "ARM64",
            "os": platform.platform(), "packages": versions(),
            "KMP_BLOCKTIME": os.environ.get("KMP_BLOCKTIME"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}


def check_versions(installed=None, lock=None) -> dict:
    """The served path's packages at the lock's versions (local labels aside), or Stop."""
    with open(lock or os.path.join(HERE, "requirements-lock.txt"), encoding="utf-8") as fh:
        pins = {line.split("==")[0].strip().lower(): line.split("==")[1].strip()
                for line in fh if "==" in line and not line.lstrip().startswith("#")}
    installed = installed or versions()
    wrong = {name: (installed.get(name), pins.get(name)) for name in SERVED
             if (installed.get(name) or "").split("+", 1)[0] != pins.get(name)}
    if wrong:
        raise Stop(f"the served path's packages are not the lock's: {wrong} (installed, locked)")
    return {name: installed[name] for name in SERVED}


def check_power(power: dict, allow_battery: bool = False) -> None:
    """On battery, a laptop lowers its clocks: the run refuses, unless told otherwise (and the
    file then says so)."""
    if power.get("known") and not power["on_mains"] and not allow_battery:
        raise Stop("on battery: plug the machine in (or pass --allow-battery, which flags the "
                   "file)")


def provenance() -> dict:
    """The protocol's SHA-256 (the text above its notes after the run), the commit, and whether
    a tracked file differs from it."""
    with open(PROTOCOL, "rb") as fh:
        parts = fh.read().split(NOTES_MARK)
    if len(parts) != 2:
        raise Stop(f"{PROTOCOL_FILE} must hold its heading of notes after the run exactly once")

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"protocol_sha256": hashlib.sha256(parts[0]).hexdigest(),
            "commit": git("rev-parse", "HEAD"),
            "clean": None if status is None else status == ""}


# Statistics ----------------------------------------------------------------------------------

def summary(values_ms) -> dict:
    """Median, 90th percentile and minimum; the 99th percentile only from 200 values on."""
    v = np.asarray(values_ms, dtype=float)
    out = {"n": int(len(v)), "p50_ms": round(float(np.percentile(v, 50)), 3),
           "p90_ms": round(float(np.percentile(v, 90)), 3), "min_ms": round(float(v.min()), 3)}
    if len(v) >= 200:
        out["p99_ms"] = round(float(np.percentile(v, 99)), 3)
    return out


def _ms(seconds) -> float:
    return round(1000 * seconds, 4)


# Inputs --------------------------------------------------------------------------------------

def pool_images(limit: int, manifest_csv=None, neu_root=None) -> list:
    """The first ``limit`` pool images of the manifest (by id): their bytes, SHA-256 checked."""
    with open(manifest_csv or MANIFEST_CSV, newline="", encoding="utf-8") as fh:
        rows = sorted((r for r in csv.DictReader(fh) if r["subset"] == "pool"),
                      key=lambda r: r["image_id"])
    out = []
    for row in rows[:limit]:
        with open(os.path.join(neu_root or NEU_ROOT, *row["file"].split("/")), "rb") as fh:
            data = fh.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise Stop(f"{row['file']} is not the file the manifest records")
        out.append(data)
    if len(out) != limit:
        raise Stop(f"{len(out)} pool images, {limit} needed")
    return out


def two_megapixel_jpeg() -> bytes:
    """A 1632 x 1224 RGB texture (2.0 megapixels), JPEG quality 90; deterministic."""
    from PIL import Image

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:1224, 0:1632] / 1632
    channels = [127 + 60 * np.sin(2 * np.pi * (f * xx + g * yy)) + rng.normal(0, 20, xx.shape)
                for f, g in ((9, 4), (3, 11), (14, 7))]
    array = np.clip(np.stack(channels, axis=-1), 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


# Cells ---------------------------------------------------------------------------------------

def cold_starts(model_dir: str, config: SessionConfig, times: int = COLD_STARTS) -> list:
    """``ServedModel.load`` timed ``times`` times (ONNX Runtime imported before: its import is
    not a cold start of the model). From the second load on, the files are in the OS cache."""
    importlib.import_module("onnxruntime")
    out = []
    for _ in range(times):
        started = time.perf_counter()
        model = ServedModel.load(model_dir, config)
        out.append(_ms(time.perf_counter() - started))
        del model
    return out


def preprocessing(datas, repeat: int = 1) -> list:
    out = []
    for _ in range(repeat):
        for data in datas:
            started = time.perf_counter()
            images.load(data)
            out.append(_ms(time.perf_counter() - started))
    return out


def inference(model: ServedModel, batch: np.ndarray, warmup: int, runs: int) -> list:
    for _ in range(warmup):
        model.predict_arrays(batch)
    out = []
    for _ in range(runs):
        started = time.perf_counter()
        model.predict_arrays(batch)
        out.append(_ms(time.perf_counter() - started))
    return out


def pytorch_alternating(model: ServedModel, batch: np.ndarray, threads: int, warmup: int,
                        runs: int, pause: float = PAUSE_SECONDS) -> dict:
    """ONNX Runtime (backbone and head) and PyTorch (the backbone, eager, then the L2
    normalisation), run by run in turn, ``threads`` threads each, each timed run after an untimed
    pause of ``pause`` seconds."""
    import torch

    from steeldefect_perception.backbones import Dinov2Backbone, fetch_dinov2_weights
    from steeldefect_serving.export import torch_embeddings

    backbone = Dinov2Backbone(fetch_dinov2_weights(download=False))
    before = torch.get_num_threads()
    torch.set_num_threads(threads)

    def timed(function):
        time.sleep(pause)
        started = time.perf_counter()
        function()
        return _ms(time.perf_counter() - started)

    try:
        for _ in range(warmup):
            model.predict_arrays(batch)
            torch_embeddings(backbone.model, batch)
        ort, eager = [], []
        for _ in range(runs):
            ort.append(timed(lambda: model.predict_arrays(batch)))
            eager.append(timed(lambda: torch_embeddings(backbone.model, batch)))
        parallel = torch.__config__.parallel_info().splitlines()[:6]
    finally:
        torch.set_num_threads(before)
    return {"onnxruntime": ort, "pytorch": eager, "torch_threads": threads,
            "pause_seconds": pause, "torch_parallel_info": parallel}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_cell(model_dir: str, threads: int, concurrency: int, clients: int, payloads,
              requests: int = HTTP_REQUESTS, warmup: int = HTTP_WARMUP) -> dict:
    """uvicorn in a separate process (``serve --threads --concurrency``), and ``clients``
    threads posting one image per request: ``warmup`` requests, then ``requests`` timed ones,
    both at the cell's concurrency. Each timed request's time, the throughput, and the server's
    peak working set."""
    port = _free_port()
    command = [sys.executable, "-m", "steeldefect_serving", "serve", "--model", model_dir,
               "--port", str(port), "--threads", str(threads), "--concurrency",
               str(concurrency), "--queue", str(max(8, clients)), "--limit-concurrency", "64"]
    errors = tempfile.TemporaryFile()
    server = subprocess.Popen(command, cwd=HERE, stdout=subprocess.DEVNULL, stderr=errors)
    url = f"http://127.0.0.1:{port}"

    def server_said():
        errors.seek(0)
        return errors.read()[-2000:].decode("utf-8", "replace")

    def post(data):
        body, headers = multipart([("image.jpg", data)])
        request = urllib.request.Request(url + "/predict", data=body, headers=headers,
                                         method="POST")
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=120) as response:   # raises unless 2xx
            response.read()
        return _ms(time.perf_counter() - started)

    def burst(count):
        """``count`` requests from ``clients`` threads; their times, the wall time, failures."""
        times, lock, failures = [], threading.Lock(), []
        counter = iter(range(count))

        def client():
            while True:
                with lock:
                    k = next(counter, None)
                if k is None:
                    return
                try:
                    elapsed = post(payloads[k % len(payloads)])
                except Exception as exc:          # recorded, and the cell stops below
                    failures.append(f"{type(exc).__name__}: {exc}")
                    return
                with lock:
                    times.append(elapsed)

        started = time.perf_counter()
        workers = [threading.Thread(target=client) for _ in range(clients)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        return times, time.perf_counter() - started, failures

    try:
        deadline = time.monotonic() + 300
        while True:
            if server.poll() is not None:
                raise Stop(f"the server stopped (status {server.returncode}): {server_said()}")
            try:
                wait_healthy(url, timeout=2)
                break
            except SmokeFailed:
                if time.monotonic() > deadline:
                    raise Stop(f"the server did not answer within 300 s: {server_said()}")
        _, _, failures = burst(warmup)
        times, wall, more = burst(requests)
        failures += more
        if failures or len(times) != requests:
            raise Stop(f"HTTP cell: {len(times)} of {requests} answers, {failures[:3]}")
        serving = serving_process(server.pid)
        return {"threads": threads, "concurrency": concurrency, "clients": clients,
                "warmup_requests": warmup, "requests": requests,
                "images_per_second": round(requests / wall, 3), "summary": summary(times),
                "server_peak_memory_bytes": peak_memory_bytes(serving["pid"]),
                "server_started_by_a_launcher": serving["launcher"], "raw_ms": times}
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        errors.close()


# The run -------------------------------------------------------------------------------------

def run(args) -> dict:
    record = provenance()
    served_versions = check_versions()
    state = {"power": power_state(), "processor": processor(), "load_before": system_load()}
    check_power(state["power"], args.allow_battery)
    model_dir = os.path.abspath(args.model)
    with open(os.path.join(model_dir, "model.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    if os.path.exists(NEU_SUMMARY):
        with open(NEU_SUMMARY, encoding="utf-8") as fh:
            packaged = json.load(fh)["package"]["model_id"]
    elif args.any_model:
        packaged = manifest["model_id"]
    else:
        raise Stop(f"{os.path.relpath(NEU_SUMMARY, HERE)} is absent: the timed model would be "
                   f"no packaged one (--any-model times another, and the file says so)")
    if packaged != manifest["model_id"]:
        raise Stop(f"the folder holds {manifest['model_id']}, the NEU-DET summary {packaged}")
    cores = available_cores()
    configs = {"cores": SessionConfig(intra_op_threads=cores),
               "one_thread": SessionConfig(intra_op_threads=1)}
    neu_images = pool_images(PREPROCESS_NEU)
    large = two_megapixel_jpeg()
    cells_state = {}

    def before_cell(name):
        power = power_state()
        check_power(power, args.allow_battery)
        clock = processor().get("current_clock_mhz")
        cells_state[name] = {"power": power, "current_clock_mhz": clock}

    out = {"protocol": {"file": PROTOCOL_FILE, **record}, "model_id": manifest["model_id"],
           "any_model": bool(args.any_model), "environment": environment(),
           "served_versions_locked": served_versions, "machine_state": state,
           "allow_battery": bool(args.allow_battery), "cores_available": cores,
           "sessions": {k: c.as_dict() for k, c in configs.items()}}
    before_cell("cold_start")
    raw = cold_starts(model_dir, configs["cores"])
    out["cold_start"] = {"summary": summary(raw), "raw_ms": raw}
    before_cell("preprocessing")
    out["preprocessing"] = {
        "neu_200x200_jpeg": {"raw_ms": preprocessing(neu_images)},
        "synthetic_2mp_jpeg": {"raw_ms": preprocessing([large], repeat=PREPROCESS_2MP),
                               "bytes": len(large)}}
    for cell in out["preprocessing"].values():
        cell["summary"] = summary(cell["raw_ms"])
    tensors = np.stack([images.load(d) for d in neu_images[:32]])
    out["inference"] = {}
    for name, config in configs.items():
        model = ServedModel.load(model_dir, config)
        for size, (warmup, runs) in RUNS.items():
            before_cell(f"{name}_batch{size}")
            raw = inference(model, tensors[:size], warmup, runs)
            out["inference"][f"{name}_batch{size}"] = {
                "threads": config.intra_op_threads, "batch": size, "summary": summary(raw),
                "images_per_second": round(size * 1000 / float(np.median(raw)), 3),
                "raw_ms": raw}
        if name == "cores":
            out["peak_memory_bytes"] = peak_memory_bytes()
        if args.pytorch and name == "cores":
            out["pytorch_alternating"] = {}
            for size, (warmup, runs) in RUNS.items():
                before_cell(f"pytorch_batch{size}")
                cell = pytorch_alternating(model, tensors[:size], config.intra_op_threads,
                                           warmup, runs)
                cell["summary"] = {k: summary(cell[k]) for k in ("onnxruntime", "pytorch")}
                out["pytorch_alternating"][f"batch{size}"] = cell
        del model
    out["http"] = {}
    for label, threads, concurrency in (("default", cores, 1), ("per_core", 1, cores)):
        for clients in (1, 4):
            before_cell(f"http_{label}_clients{clients}")
            out["http"][f"{label}_clients{clients}"] = http_cell(model_dir, threads, concurrency,
                                                                 clients, neu_images)
    out["cells_state"] = cells_state
    out["machine_state"]["load_after"] = system_load()
    out["machine_state"]["power_after"] = power_state()
    return out


def output_path() -> str:
    return os.path.join(HERE, f"results/neu/outputs_serving_latency_{sysconfig.get_platform()}.json")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The served model's latency on this machine.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--pytorch", action="store_true",
                        help="also PyTorch's backbone, alternating with ONNX Runtime")
    parser.add_argument("--allow-battery", action="store_true")
    parser.add_argument("--any-model", action="store_true",
                        help="time a folder that is not the packaged NEU-DET model")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except Stop as exc:
        sys.exit(f"stopped: {exc}")
    data = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with open(args.output or output_path(), "wb") as fh:
        fh.write(data)
    for name, cell in result["inference"].items():
        print(f"{name}: p50 {cell['summary']['p50_ms']} ms")
    for name, cell in result["http"].items():
        print(f"http {name}: p50 {cell['summary']['p50_ms']} ms, "
              f"{cell['images_per_second']} images/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
