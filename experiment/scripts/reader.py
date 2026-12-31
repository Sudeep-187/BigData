"""Single-user RAPL reader. The calling wrapper has already dropped all privileges."""
import os
import socket
import struct
import sys
import time
from pathlib import Path

if 0 in os.getresuid() or 0 in os.getresgid():
    raise SystemExit("This reader must run without privileges.")
fd = int(sys.argv[1])
expected = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
if not os.path.samestat(os.fstat(fd), expected.stat()):
    raise SystemExit("Unexpected source file")
os.umask(0o077)
folder = Path("work/energy")
folder.mkdir(parents=True, exist_ok=True, mode=0o700)
if folder.is_symlink() or folder.stat().st_uid != os.getuid():
    raise SystemExit("Expected a private directory owned by this account.")
folder.chmod(0o700)
path = str(folder / "package.sock")
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
    try:
        probe.connect(path)
    except FileNotFoundError:
        pass
    except ConnectionRefusedError:
        os.unlink(path)
    else:
        raise SystemExit("A package reader is already running.")
server.bind(path)
server.listen(4)
server.settimeout(1)
stop = time.monotonic() + 12 * 3600
try:
    print("Reading CPU package 0 as UID", os.getuid(), "for up to 12 hours. Keep this terminal open. Ctrl+C stops the reader.", flush=True)
    while time.monotonic() < stop:
        try:
            conn, _ = server.accept()
        except TimeoutError:
            continue
        with conn:
            _, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if uid != os.getuid():
                continue
            raw = os.pread(fd, 64, 0).strip()
            if not raw.isdigit():
                raise OSError("Invalid package counter")
            try:
                conn.sendall(raw + b"\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
except KeyboardInterrupt:
    print("Reader stopped.")
finally:
    server.close()
    os.close(fd)
    os.unlink(path)
