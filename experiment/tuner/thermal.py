"""Keep serial development runs spaced on a shared laptop, without changing system settings."""
from pathlib import Path
import time
from .ledger import Halt
from .resources import available_gib


def package_c():
    readings = []
    for name in Path("/sys/class/thermal").glob("thermal_zone*/type"):
        if name.read_text().strip()=="x86_pkg_temp":
            readings.append(float((name.parent/"temp").read_text()) / 1000)
    for label in Path("/sys/class/hwmon").glob("hwmon*/temp*_label"):
        if label.read_text().strip()=="Package id 0":
            readings.append(float(label.with_name(label.name.replace("_label","_input")).read_text())/1000)
    return max(readings,default=None)


def package_throttle_ms():
    """Read one package counter, never sum duplicate per-logical-CPU reports."""
    p = Path("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_total_time_ms")
    try:
        return int(p.read_text().strip())
    except (OSError, ValueError):
        return None


def throttle_delta_ms(before, after):
    start = before.get("package_throttle_ms")
    end = after.get("package_throttle_ms")
    return None if start is None or end is None or start > end else end - start


def ac_connected():
    values = [(p.parent / "online").read_text().strip() for p in Path("/sys/class/power_supply").glob("*/type")
              if p.read_text().strip()=="Mains" and (p.parent/"online").exists()]
    return not values or "1" in values


def require_mains():
    if not ac_connected():
        raise Halt("AC disconnected. Connect the charger and resume the existing study.")


def wait_for_headroom(need, limit_s=180, cooldown=0):
    start = time.monotonic()
    while True:
        temp = package_c()
        mem = available_gib()
        require_mains()
        if (temp is None or temp <= 74) and mem >= need and time.monotonic() - start >= cooldown:
            return {"cooldown_s": time.monotonic()-start, "package_c":temp, "available_gib":mem}
        if time.monotonic() - start >= limit_s:
            raise Halt(f"Awaiting headroom: {temp} C, {mem:.2f} GiB available, {need:.2f} GiB required")
        time.sleep(2)
