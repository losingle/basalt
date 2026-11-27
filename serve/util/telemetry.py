"""Hardware readings for GET /metrics, sampled once a second on a background thread.

GPU readings come from NVML through ctypes or, on Linux AMD GPUs, from amdgpu/KFD sysfs;
CPU, RAM and disk come from psutil, falling back to /proc (no disk rate).
Unreadable values are None and never stop the server.
"""
from __future__ import annotations

import collections
import ctypes
import glob
import os
import platform
import re
import sys
import threading
import time

HISTORY = 60


# ------------------------------------------------------------------------------------------------ NVML
_nvml_lock = threading.Lock()
_nvml_lib = None
_nvml_ready = False


def _load_nvml():
    """Load and initialize the NVML shared library once per process; None when unavailable."""
    global _nvml_lib, _nvml_ready
    with _nvml_lock:
        if _nvml_ready:
            return _nvml_lib
        names = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        if sys.platform == "win32":
            # Windows ships NVML as nvml.dll (System32); the .so names never load there, which left
            # /metrics with an empty gpus list and the dashboard showing "No GPU readings".
            names = ["nvml.dll"]
            nvml_dll = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "nvml.dll")
            if os.path.exists(nvml_dll):
                names.insert(0, nvml_dll)
        lib = None
        for n in names:
            try:
                lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        if lib is None:
            _nvml_ready = True
            return None
        try:
            init = getattr(lib, "nvmlInit_v2", None) or lib.nvmlInit
            if init() != 0:
                return None                             # transient init failure: may retry later
        except (AttributeError, OSError):
            _nvml_ready = True
            return None
        _nvml_lib = lib
        _nvml_ready = True
        return lib


class _Nvml:
    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self, index=0):
        self.lib = _load_nvml()
        self.dev = None
        if self.lib is None:
            return
        try:
            h = ctypes.c_void_p()
            get = getattr(self.lib, "nvmlDeviceGetHandleByIndex_v2", None) or self.lib.nvmlDeviceGetHandleByIndex
            if get(ctypes.c_uint(index), ctypes.byref(h)) != 0:
                self.lib = None
                return
            self.dev = h
        except (AttributeError, OSError):
            self.lib = None

    class Pci(ctypes.Structure):
        _fields_ = [("bus_id_legacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                    ("device", ctypes.c_uint), ("pci_device_id", ctypes.c_uint), ("pci_subsystem_id", ctypes.c_uint),
                    ("bus_id", ctypes.c_char * 32)]

    def ok(self):
        return self.lib is not None and self.dev is not None

    def bus_id(self):
        """The card's PCI address as "domain:bus:device.0" in hex, what the engine's facts name it by."""
        p = self.Pci()
        try:
            fn = getattr(self.lib, "nvmlDeviceGetPciInfo_v3", None) or self.lib.nvmlDeviceGetPciInfo
            if fn(self.dev, ctypes.byref(p)) == 0:
                return f"{p.domain:04x}:{p.bus:02x}:{p.device:02x}.0"
        except (AttributeError, OSError):
            pass
        return None

    def _ull(self, fn, *args):
        v = ctypes.c_ulonglong()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def throttle(self):
        """Why the clocks are held down now, in words ("" when nothing holds them; None when NVML cannot say)."""
        bits = self._ull("nvmlDeviceGetCurrentClocksEventReasons")
        if bits is None:
            bits = self._ull("nvmlDeviceGetCurrentClocksThrottleReasons")
        if bits is None:
            return None
        return ", ".join(name for bit, name in THROTTLE_REASONS if bits & bit)

    def _uint(self, fn, *args):
        v = ctypes.c_uint()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def name(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlDeviceGetName(self.dev, buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def driver_version(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def cuda_version(self):
        """The newest CUDA the driver supports, as "13.3"."""
        v = ctypes.c_int()
        for fn in ("nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion"):
            try:
                if getattr(self.lib, fn)(ctypes.byref(v)) == 0:
                    return f"{v.value // 1000}.{v.value % 1000 // 10}"
            except (AttributeError, OSError):
                continue
        return None

    def read(self):
        out = {}
        u = self.Util()
        try:
            if self.lib.nvmlDeviceGetUtilizationRates(self.dev, ctypes.byref(u)) == 0:
                out["util"] = u.gpu
        except (AttributeError, OSError):
            pass
        m = self.Mem()
        try:
            if self.lib.nvmlDeviceGetMemoryInfo(self.dev, ctypes.byref(m)) == 0:
                out["mem_used"], out["mem_total"] = m.used, m.total
        except (AttributeError, OSError):
            pass
        out["temp"] = self._uint("nvmlDeviceGetTemperature", ctypes.c_uint(0))          # NVML_TEMPERATURE_GPU
        mw = self._uint("nvmlDeviceGetPowerUsage")
        out["power"] = mw / 1000.0 if mw is not None else None
        lim = self._uint("nvmlDeviceGetEnforcedPowerLimit")
        out["power_limit"] = lim / 1000.0 if lim is not None else None
        out["pcie_gen"] = self._uint("nvmlDeviceGetCurrPcieLinkGeneration")        # drops at idle
        out["pcie_gen_max"] = self._uint("nvmlDeviceGetMaxPcieLinkGeneration")
        out["pcie_width"] = self._uint("nvmlDeviceGetCurrPcieLinkWidth")
        rx = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(1))                 # NVML_PCIE_UTIL_RX_BYTES, KB/s
        tx = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(0))
        out["pcie_rx_mb"] = rx / 1024.0 if rx is not None else None
        out["pcie_tx_mb"] = tx / 1024.0 if tx is not None else None
        out["sm_clock"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(1))           # NVML_CLOCK_SM, MHz
        out["mem_clock"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(2))          # NVML_CLOCK_MEM
        out["throttle"] = self.throttle()
        return out


# NVML's clock event reasons that hold the clocks down (an idle card's low clocks and a set application clock are not)
THROTTLE_REASONS = ((0x4, "power cap"), (0x8, "hardware slowdown"), (0x10, "sync boost"), (0x20, "thermal"),
                    (0x40, "hardware thermal"), (0x80, "power brake"))


# ------------------------------------------------------------------------------------------------ AMD sysfs
_PCIE_SPEED_GEN = {"2.5": 1, "5.0": 2, "8.0": 3, "16.0": 4, "32.0": 5, "64.0": 6}


def _read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def _read_int(path):
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return int(txt, 0)
    except ValueError:
        return None


def _pcie_gen(text):
    if not text:
        return None
    m = re.match(r"([0-9]+(?:\.[0-9]+)?)\s*GT/s", text.strip())
    if not m:
        return None
    val = m.group(1)
    if val in _PCIE_SPEED_GEN:
        return _PCIE_SPEED_GEN[val]
    try:
        return _PCIE_SPEED_GEN.get(f"{float(val):.1f}")
    except ValueError:
        return None


def _dpm_active_mhz(text):
    if not text:
        return None
    for line in text.splitlines():
        if "*" in line:
            m = re.search(r"(\d+)\s*Mhz", line, re.IGNORECASE)
            if m:
                return int(m.group(1))
    return None


class _AmdSysfs:
    """AMD GPU readings from KFD topology + DRM/hwmon sysfs."""

    def __init__(self, index=0, *, kfd_root="/sys/class/kfd/kfd/topology/nodes", drm_root="/sys/class/drm",
                 amdgpu_ids="/usr/share/libdrm/amdgpu.ids", rocm_version_file="/opt/rocm/.info/version"):
        self.amdgpu_ids = amdgpu_ids
        self.rocm_version_file = rocm_version_file
        devs = self._discover(kfd_root, drm_root)
        self.dev = devs[index] if 0 <= index < len(devs) else None
        self.hwmon = self._find_hwmon(self.dev) if self.dev else None

    @staticmethod
    def _is_amd(dev_dir):
        return _read_text(os.path.join(dev_dir, "vendor")) == "0x1002"

    @classmethod
    def _discover(cls, kfd_root, drm_root):
        devs = []
        seen = set()
        if os.path.isdir(kfd_root):
            nodes = []
            for entry in os.listdir(kfd_root):
                if entry.isdigit():
                    nodes.append((int(entry), os.path.join(kfd_root, entry)))
            for _, node_dir in sorted(nodes):
                props = _read_text(os.path.join(node_dir, "properties"))
                if not props:
                    continue
                kv = {}
                for line in props.splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            kv[parts[0]] = int(parts[1], 0)
                        except ValueError:
                            pass
                if kv.get("simd_count", 0) <= 0 or kv.get("drm_render_minor", 0) <= 0:
                    continue
                dev_dir = os.path.join(drm_root, f"renderD{kv['drm_render_minor']}", "device")
                real = os.path.realpath(dev_dir)
                if os.path.isdir(real) and cls._is_amd(real) and real not in seen:
                    seen.add(real)
                    devs.append(real)
        if not devs and os.path.isdir(drm_root):
            renders = []
            for entry in os.listdir(drm_root):
                m = re.fullmatch(r"renderD(\d+)", entry)
                if m:
                    renders.append((int(m.group(1)), os.path.join(drm_root, entry, "device")))
            for _, dev_dir in sorted(renders):
                real = os.path.realpath(dev_dir)
                if os.path.isdir(real) and cls._is_amd(real) and real not in seen:
                    seen.add(real)
                    devs.append(real)
        return devs

    @staticmethod
    def _find_hwmon(dev_dir):
        if not dev_dir:
            return None
        matches = sorted(glob.glob(os.path.join(dev_dir, "hwmon", "hwmon*")))
        return matches[0] if matches else None

    def ok(self):
        return self.dev is not None

    def bus_id(self):
        return os.path.basename(self.dev) if self.dev else None

    def name(self):
        if not self.dev:
            return None
        prod = _read_text(os.path.join(self.dev, "product_name"))
        if prod:
            return prod
        did = _read_int(os.path.join(self.dev, "device"))
        rev = _read_int(os.path.join(self.dev, "revision"))
        if did is not None and self.amdgpu_ids and os.path.exists(self.amdgpu_ids):
            fallback = None
            try:
                with open(self.amdgpu_ids, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.split("#", 1)[0].strip()
                        if not line:
                            continue
                        parts = [p.strip() for p in line.split(",", 2)]
                        if len(parts) < 3:
                            continue
                        try:
                            d = int(parts[0], 16)
                            r = int(parts[1], 16)
                        except ValueError:
                            continue
                        if d == did:
                            if rev is not None and r == rev:
                                return parts[2]
                            if fallback is None:
                                fallback = parts[2]
            except OSError:
                pass
            if fallback:
                return fallback
        return f"AMD GPU 0x{did:04x}" if did is not None else "AMD GPU"

    def driver_version(self):
        if not self.dev:
            return None
        return f"amdgpu {platform.release().split('-')[0]}"

    def cuda_version(self):
        if not self.dev or not self.rocm_version_file:
            return None
        ver = _read_text(self.rocm_version_file)
        if not ver:
            return None
        return f"ROCm {ver.splitlines()[0].strip()}"

    def read(self):
        if not self.dev:
            return {}
        out = {}
        out["util"] = _read_int(os.path.join(self.dev, "gpu_busy_percent"))
        out["mem_used"] = _read_int(os.path.join(self.dev, "mem_info_vram_used"))
        out["mem_total"] = _read_int(os.path.join(self.dev, "mem_info_vram_total"))
        hw = self.hwmon
        t = _read_int(os.path.join(hw, "temp1_input")) if hw else None
        if t is None and hw:
            t = _read_int(os.path.join(hw, "temp2_input"))
        out["temp"] = t // 1000 if t is not None else None
        pw = _read_int(os.path.join(hw, "power1_average")) if hw else None
        if pw is None and hw:
            pw = _read_int(os.path.join(hw, "power1_input"))
        out["power"] = pw / 1_000_000.0 if pw is not None else None
        cap = _read_int(os.path.join(hw, "power1_cap")) if hw else None
        out["power_limit"] = cap / 1_000_000.0 if cap is not None else None
        out["pcie_gen"] = _pcie_gen(_read_text(os.path.join(self.dev, "current_link_speed")))
        out["pcie_gen_max"] = _pcie_gen(_read_text(os.path.join(self.dev, "max_link_speed")))
        out["pcie_width"] = _read_int(os.path.join(self.dev, "current_link_width"))
        out["pcie_rx_mb"] = None
        out["pcie_tx_mb"] = None
        f1 = _read_int(os.path.join(hw, "freq1_input")) if hw else None
        f2 = _read_int(os.path.join(hw, "freq2_input")) if hw else None
        out["sm_clock"] = f1 // 1_000_000 if f1 is not None else _dpm_active_mhz(_read_text(os.path.join(self.dev, "pp_dpm_sclk")))
        out["mem_clock"] = f2 // 1_000_000 if f2 is not None else _dpm_active_mhz(_read_text(os.path.join(self.dev, "pp_dpm_mclk")))
        out["throttle"] = ""
        return out


def gpu_reader(index=0):
    """The card's readings, from NVML or (on Linux AMD GPUs) amdgpu/KFD sysfs."""
    nv = _Nvml(index)
    if nv.ok():
        return nv
    if sys.platform.startswith("linux"):
        amd = _AmdSysfs(index)
        if amd.ok():
            return amd
    return nv


# ------------------------------------------------------------------------------------------------ CPU / RAM
def _cpu_name():
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fp:
                for line in fp:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or None


class _CpuRamFallback:
    """CPU load and RAM without psutil."""

    def __init__(self):
        self.prev = self._times()

    def _times(self):
        try:
            with open("/proc/stat", encoding="ascii", errors="replace") as fp:
                f = [int(x) for x in fp.readline().split()[1:]]
            return f[3] + f[4], sum(f)
        except (OSError, ValueError, IndexError):
            return None

    def cpu(self):
        cur = self._times()
        prev, self.prev = self.prev, cur
        if not cur or not prev or cur[1] == prev[1]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

    @staticmethod
    def ram():
        try:
            with open("/proc/meminfo", encoding="ascii", errors="replace") as fp:
                info = dict(line.split(":", 1) for line in fp if ":" in line)
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info["MemAvailable"].split()[0]) * 1024
            return total - avail, total
        except (OSError, KeyError, ValueError, IndexError):
            return None, None


# ------------------------------------------------------------------------------------------------ the sampler
GPU_KEYS = ("util", "mem_used", "mem_total", "temp", "power", "power_limit", "pcie_gen", "pcie_gen_max", "pcie_width",
            "pcie_rx_mb", "pcie_tx_mb", "sm_clock", "mem_clock", "throttle")
SERIES = ("tok_s", "prefill_tok_s_mean", "disk_read_mb")      # series kept as history
GPU_SERIES = ("util", "power", "temp")         # per-card series kept as history


def _r2(v):
    return round(v, 2) if isinstance(v, float) else v


class Telemetry:
    def __init__(self, extra=None, gpu_indices=None, gpu_factory=gpu_reader):
        """`extra()` returns the server's own speeds, recorded each second. `gpu_indices`: the engine's cards
        (NVML numbering); `gpu_factory(index)` returns a reader with ok(), read(), name() and optionally
        driver_version(), cuda_version()."""
        self.extra = extra
        self.lock = threading.Lock()
        self.now: dict = {"gpus": [], "cpu": None, "cpu_cores": None, "ram_used": None, "ram_total": None, "ram_cached": None,
                          "disk_read_mb": None}       # a sample's keys, before the first sample
        self.hist = {k: collections.deque(maxlen=HISTORY) for k in SERIES}
        self.slot_hist = collections.deque(maxlen=HISTORY)     # per sample: each slot's tok/s
        self.gpus = [(i, g) for i, g in ((i, gpu_factory(i)) for i in dict.fromkeys(gpu_indices or [0])) if g.ok()]
        self.gpu_hist = {i: {k: collections.deque(maxlen=HISTORY) for k in GPU_SERIES} for i, _ in self.gpus}
        try:
            import psutil  # noqa: F401
            self.ps = sys.modules["psutil"]
        except ImportError:
            self.ps = None
        self.fallback = _CpuRamFallback()
        first = self.gpus[0][1] if self.gpus else None
        self.static = {
            "gpus": [{"index": i, "name": g.name(), "bus": g.bus_id() if hasattr(g, "bus_id") else None}
                     for i, g in self.gpus],
            "cpu_name": _cpu_name(),
            "cores": (self.ps.cpu_count(logical=False) if self.ps else None) or None,
            "threads": os.cpu_count(),
            "driver": first.driver_version() if hasattr(first, "driver_version") else None,
            "cuda": first.cuda_version() if hasattr(first, "cuda_version") else None,
        }
        self._disk_prev = None
        self._stopped = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        """End the sampling thread; the readings taken so far stay readable."""
        self._stopped.set()

    def stopped(self) -> bool:
        return self._stopped.is_set()

    def _disk(self):
        """Disk read MB/s since the last call; None without psutil or on the first call."""
        if not self.ps:
            return None
        try:
            c = self.ps.disk_io_counters()
        except (OSError, RuntimeError):
            return None
        if c is None:
            return None
        t = time.monotonic()
        prev, self._disk_prev = self._disk_prev, (t, c.read_bytes)
        if prev is None or t <= prev[0]:
            return None
        return max(0.0, (c.read_bytes - prev[1]) / (t - prev[0]) / 2**20)

    def sample(self):
        s = {"gpus": []}
        for i, g in self.gpus:
            try:
                r = g.read()
            except Exception:  # noqa: BLE001 - telemetry must never take the server down
                r = {}
            s["gpus"].append({"index": i, **{k: r.get(k) for k in GPU_KEYS}})
        s["cpu"] = s["ram_used"] = s["ram_total"] = None
        s["cpu_cores"] = s["ram_cached"] = None
        if self.ps:
            try:
                s["cpu"] = self.ps.cpu_percent(interval=None)
                s["cpu_cores"] = self.ps.cpu_percent(interval=None, percpu=True)    # by logical processor
                vm = self.ps.virtual_memory()
                s["ram_used"], s["ram_total"] = vm.total - vm.available, vm.total
                s["ram_cached"] = getattr(vm, "cached", None)                         # the page cache (Linux)
            except (OSError, RuntimeError):
                pass
        else:
            s["cpu"] = self.fallback.cpu()
            s["ram_used"], s["ram_total"] = self.fallback.ram()
        s["disk_read_mb"] = self._disk()
        if self.extra:
            try:
                s.update(self.extra())
            except Exception:  # noqa: BLE001
                pass
        return s

    def record(self, s: dict) -> None:
        """Make sample `s` the current reading and add it to the history."""
        with self.lock:
            self.now = s
            for k in SERIES:
                self.hist[k].append(_r2(s.get(k)))
            if "slot_tok_s" in s:
                self.slot_hist.append([_r2(v) for v in s.get("slot_tok_s") or []])
            for g in s["gpus"]:
                h = self.gpu_hist.get(g["index"])
                if h:
                    for k in GPU_SERIES:
                        h[k].append(_r2(g.get(k)))

    def _loop(self):
        while not self._stopped.is_set():
            self.record(self.sample())
            self._stopped.wait(1.0)

    def snapshot(self):
        with self.lock:
            now = {k: v for k, v in self.now.items() if k not in SERIES and k != "slot_tok_s"}
            now["disk_read_mb"] = self.now.get("disk_read_mb")
            hist = {k: list(v) for k, v in self.hist.items()}
            now["disk_hist"] = hist.pop("disk_read_mb")             # the read rate's last 60 s, beside its reading
            # one series per slot, oldest first; a sample from before a slot existed is None
            n = max((len(x) for x in self.slot_hist), default=0)
            hist["slot_tok_s"] = [[x[j] if j < len(x) else None for x in self.slot_hist] for j in range(n)]
            hist["gpus"] = [{"index": i, **{k: list(v) for k, v in h.items()}} for i, h in self.gpu_hist.items()]
            return {"now": now, "history": hist, "static": dict(self.static)}
