#!/usr/bin/env bash
export LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1
check() {
  printf '\n$'
  printf ' %q' "$@"
  printf '\n'
  "$@" 2>&1
  printf '[exit %d]\n' "$?"
}
check date -u -Ins
check pwd
check ls -la
check id
check cat /etc/os-release
check uname -srmo
check systemd-detect-virt
check cat /sys/class/dmi/id/sys_vendor /sys/class/dmi/id/product_name
check lscpu
check free -h
check df -h .
check df -h /tmp
check cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max
check java -version
check javac -version
check python3 --version
check python3 -m venv --help
check python3 -m ensurepip --version
check python3 -m pip --version
check git --version
for name in java javac scala python3 python3.11 python3.12 uv pip3 spark-submit spark-shell pyspark powerstat mvn sbt hadoop git make gcc cmake docker perf; do
  check command -v "$name"
done
for name in scala python3.11 uv spark-submit spark-shell pyspark powerstat mvn hadoop make gcc cmake docker perf; do
  if command -v "$name" >/dev/null; then check timeout 18 "$name" --version; fi
done
check python3 -c 'from importlib.metadata import version,PackageNotFoundError
for pkg in "pyspark py4j torch torch-geometric gpytorch botorch optuna pandas numpy pyarrow duckdb scikit-learn networkx plotly streamlit pytest scipy pyyaml".split():
 try: print(pkg,version(pkg))
 except PackageNotFoundError: print(pkg,"NOT INSTALLED in this interpreter")'
printf '\nJAVA_HOME=%s\nSPARK_HOME=%s\n' "$JAVA_HOME" "$SPARK_HOME"
check ls -ld /usr/lib/jvm/* /usr/local/spark* /opt/spark* "$HOME"/spark*
check find -L /sys/class/powercap -maxdepth 4 \( -name name -o -name energy_uj -o -name max_energy_range_uj \) -print
for d in /sys/class/powercap/*:*; do
  check cat "$d/name" "$d/max_energy_range_uj"
  check stat -Lc '%A %a owner=%U group=%G %n' "$d/energy_uj"
  check cat "$d/energy_uj"
done
check cat /proc/sys/kernel/perf_event_paranoid
check ls -l /sys/bus/event_source/devices/power/events
check python3 -c 'import time, pathlib, datetime
domains=[p for p in pathlib.Path("/sys/class/powercap").glob("intel-rapl:[0-9]*") if p.name.count(":")==1 and (p/"name").read_text().strip().startswith("package-")]
if not domains: raise SystemExit("No package counter")
for p in domains:
 readings=[]
 for i in range(2):
  if i: time.sleep(2)
  print(datetime.datetime.now(datetime.timezone.utc).isoformat(),p/"energy_uj")
  try:
   readings.append(int((p/"energy_uj").read_text()))
   print(readings[-1],"microjoules")
  except OSError as exc: print(exc)
 if len(readings)==2:
  limit=int((p/"max_energy_range_uj").read_text())
  delta=(readings[1]-readings[0])%limit
  print("range",limit,"microjoules, delta",delta,"microjoules =",delta/1e6,"J")
  if delta<=0: raise SystemExit("counter failed to advance")
 else: raise SystemExit("No complete pair of readings")'
