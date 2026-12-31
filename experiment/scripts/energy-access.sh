#!/usr/bin/env bash
# Run as your account, from a terminal. sudo is used ONLY to open one fixed read-only file.
set -eu
cd "$(dirname "$0")/.."
if [[ "$(id -u)" == 0 ]]; then echo "Run this script as your normal user." >&2; exit 1; fi
if [[ -r /sys/class/powercap/intel-rapl:0/energy_uj ]]; then
  echo "Direct package access is already available."
  exit 0
fi
exec sudo -- /usr/bin/python3 -I -S -c '
import os
uid, gid = int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"])
if uid <= 0 or gid <= 0: raise SystemExit("Expected a non-root account")
fd = os.open("/sys/class/powercap/intel-rapl:0/energy_uj", os.O_RDONLY | os.O_NOFOLLOW)
os.setgroups([])
os.setresgid(gid,gid,gid)
os.setresuid(uid,uid,uid)
if os.getresuid() != (uid,uid,uid): raise SystemExit("Cannot drop privileges")
os.set_inheritable(fd,True)
os.execve("/usr/bin/python3",["python3","-I","-S","scripts/reader.py",str(fd)],{"PATH":"/usr/bin:/bin"})
'
