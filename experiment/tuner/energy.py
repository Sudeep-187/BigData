"""Read only the CPU package. All failures leave joules missing."""
from dataclasses import dataclass, asdict
from pathlib import Path
import os
import socket
import struct
import threading
import time
from .common import CFG, WORK, utc

DOMAIN = Path("/sys/class/powercap/intel-rapl:0")
SOCKET = WORK / "energy/package.sock"


@dataclass(frozen=True)
class Reading:
    mono_ns: int
    time_utc: str
    uj: int


def delta_joules(samples, limit, max_gap_s, max_w):
    if not samples or len(samples) < 2 or limit <= 0 or max_gap_s <= 0 or max_w <= 0:
        raise ValueError("Need a valid range, power bound and two or more timestamps")
    if max_gap_s * max_w * 1e6 >= limit:
        raise ValueError("Sampling permits multiple wraps")
    energy = wraps = 0
    for prior, current in zip(samples, samples[1:]):
        if not (0 <= prior.uj <= limit and 0 <= current.uj <= limit):
            raise ValueError("Counter outside the device range")
        gap = (current.mono_ns - prior.mono_ns) / 1e9
        if not 0 < gap <= max_gap_s:
            raise ValueError("Lost sample or invalid timestamps")
        diff = current.uj - prior.uj
        if diff < 0:
            diff += limit
            wraps += 1
        if diff > 1e6 * max_w * (gap + 0.002):
            raise ValueError("Counter reset or implausible power")
        if diff == 0 and gap > 0.1:
            raise ValueError("Counter failed to advance")
        energy += diff
    if energy <= 0:
        raise ValueError("Counter failed to advance")
    return energy / 1_000_000, wraps


class Package:
    def __init__(self):
        packages = [p for p in DOMAIN.parent.glob("intel-rapl:[0-9]*")
                    if p.name.count(":") == 1 and (p/"name").read_text().strip().startswith("package-")]
        if packages != [DOMAIN] or (DOMAIN / "name").read_text().strip() != "package-0":
            raise OSError("Expected a single package-0 RAPL domain at intel-rapl:0")
        self.path = DOMAIN / "energy_uj"
        self.limit = int((DOMAIN / "max_energy_range_uj").read_text())
        self.direct = os.access(self.path, os.R_OK)
        if not self.direct and not SOCKET.exists():
            raise PermissionError(f"Access denied to {self.path}. Run bash scripts/energy-access.sh in a terminal.")

    def sample(self):
        before = time.monotonic_ns()
        if self.direct:
            val = self.path.read_text().strip()
        else:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
                peer.settimeout(.5)
                peer.connect(str(SOCKET))
                _, uid, _ = struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                if uid != os.getuid():
                    raise PermissionError("Unexpected package reader owner")
                val = peer.makefile("rb").readline(64).strip()
        after = time.monotonic_ns()
        if not val.isdigit() or after - before > 50_000_000:
            raise ValueError("Invalid or late RAPL read")
        return Reading((before + after)//2, utc(), int(val))

    def info(self):
        return dict(device=str(self.path), domain="package-0", range_uj=self.limit, unit="microjoules",
                    access="powercap" if self.direct else "authorized local read-only descriptor")


def check():
    p = Package()
    samples = [p.sample()]
    time.sleep(2)
    samples.append(p.sample())
    joules, wraps = delta_joules(samples, p.limit, 3, CFG["limits"]["max_package_w"])
    return dict(**p.info(), samples=[asdict(v) for v in samples], joules=joules, wraps=wraps,
                purpose="access check only")


class Meter:
    def __init__(self, required):
        self.device = None
        self.samples = []
        self.error = None
        self.stop = threading.Event()
        self.thread = None
        self.interval = CFG["limits"]["sample_interval_s"]
        try:
            self.device = Package()
            self.device.sample()
        except (OSError, ValueError) as exc:
            self.device = None
            self.error = str(exc)
            if required:
                raise

    def record(self):
        try:
            self.samples.append(self.device.sample())
        except (OSError, ValueError) as exc:
            self.error = str(exc)

    def collect(self):
        while not self.stop.wait(self.interval):
            self.record()
            if self.error:
                return

    def start(self):
        if self.device:
            self.record()
            self.thread = threading.Thread(target=self.collect, daemon=True)
            self.thread.start()
        return time.monotonic_ns()

    def finish(self):
        end = time.monotonic_ns()
        result = dict(energy_j=None, sample_interval_s=self.interval)
        if self.device:
            self.stop.set()
            self.thread.join()
            self.record()
            result.update(self.device.info())
            result["samples"] = [asdict(s) for s in self.samples]
            if not self.error:
                try:
                    joules, wraps = delta_joules(self.samples, self.device.limit, CFG["limits"]["gap_s"],
                                                CFG["limits"]["max_package_w"])
                    result.update(energy_j=joules, wraps=wraps)
                except ValueError as exc:
                    self.error = str(exc)
        result["error"] = self.error
        return end, result
