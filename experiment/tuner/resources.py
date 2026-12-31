"""The same bounded allocation and tariff are used across all methods."""
import itertools
import math
import os
import shutil
from typing import NamedTuple
from .common import CFG, CLUSTER as C, ROOT


class Config(NamedTuple):
    n: int
    c: int
    m: int
    p: int
    a: bool

    @property
    def cores(self):
        return self.n * self.c

    @property
    def heap(self):
        return self.n * self.m

    def settings(self):
        return {"spark.cores.max": str(self.cores), "spark.executor.cores": str(self.c),
                "spark.executor.memory": f"{self.m}g", "spark.sql.shuffle.partitions": str(self.p),
                "spark.sql.adaptive.enabled": str(self.a).lower()}

    def required_gib(self):
        return self.heap + C["native_gib_per_executor"] * self.n + C["driver_gib"] + C["reserve_gib"]

    def rejection(self, available=math.inf):
        if any(type(v) is not type(CFG["knobs"][k][0]) or v not in CFG["knobs"][k]
               for k, v in zip(self._fields, self)):
            return "outside knob grid"
        if self.cores > C["cores"]:
            return "core ceiling"
        if self.heap > C["heap_gib"]:
            return "heap ceiling"
        if not available >= self.required_gib():
            return "insufficient memory headroom"
        return None


def raw():
    return [Config(*v) for v in itertools.product(*(CFG["knobs"][k] for k in Config._fields))]


def feasible(available=math.inf):
    return [c for c in raw() if c.rejection(available) is None]


def available_gib():
    with open("/proc/meminfo") as mem:
        return next(int(line.split()[1]) / 1048576 for line in mem if line.startswith("MemAvailable:"))


def host_state():
    return dict(available_gib=available_gib(), load_average=os.getloadavg(),
                disk_free_gib=shutil.disk_usage(ROOT).free / 2**30)


def rate(c):
    t = CFG["tariff"]
    cores = c.cores + (C["driver_cores"] if t["driver"] else 0)
    memory = c.heap + (C["driver_gib"] if t["driver"] else 0)
    return cores * t["cpu_hour"] + memory * t["gib_hour"]


def cost(c, seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid duration")
    return rate(c) * seconds / 3600


def bounded_seconds(c, remaining_usd, remaining_seconds, limits):
    return max(0.0, min(remaining_usd / rate(c) * 3600, remaining_seconds, limits["timeout_s"]))


def spark_args(c, default=False):
    from .common import MASTER
    if c.rejection():
        raise ValueError(c.rejection())
    opts = ["--master", MASTER, "--deploy-mode", "client", "--driver-memory", f"{C['driver_gib']}g",
            "--conf", "spark.dynamicAllocation.enabled=false", "--conf", "spark.sql.session.timeZone=UTC",
            "--conf", "spark.driver.maxResultSize=384m", "--conf", "spark.ui.showConsoleProgress=false"]
    if not default:
        for name, value in c.settings().items():
            opts.extend(["--conf", f"{name}={value}"])
    return opts
