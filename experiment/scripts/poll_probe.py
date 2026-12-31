"""Isolated diagnostic of PySpark's accumulator server. No study settings are changed."""
import csv
import inspect
import secrets
import sys
import threading
import time

from pyspark.accumulators import AccumulatorServer, _UpdateRequestHandler


def probe(interval, delay):
    server = AccumulatorServer(("127.0.0.1", 0), _UpdateRequestHandler, secrets.token_hex(24))
    started = threading.Event()

    def serve():
        started.set()
        if interval is None:
            server.serve_forever()
        else:
            server.serve_forever(poll_interval=interval)

    worker = threading.Thread(target=serve, daemon=True)
    start = time.monotonic()
    worker.start()
    started.wait()
    time.sleep(delay)
    before = time.monotonic()
    server.shutdown()
    worker.join()
    after = time.monotonic()
    return round(before - start, 6), round(after - before, 6), round(after - start, 6)


if __name__ == "__main__":
    default = inspect.signature(AccumulatorServer.serve_forever).parameters["poll_interval"].default
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["poll_s", "requested_s", "before_shutdown_s", "shutdown_s", "elapsed_s"])
    for seconds in (.08, .18, .28, .38, .48, .58, .68):
        for interval in (None, .05):
            writer.writerow([interval or default, seconds, *probe(interval, seconds)])
