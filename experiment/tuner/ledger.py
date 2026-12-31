"""Append-only attempt ledger. Reserve before launch and never refund a failed slot."""
import contextlib
import fcntl
import sqlite3
import math
import json
import time
import uuid
from .common import ROOT, RESULTS, CFG, key, utc, dump
from .resources import cost, Config, bounded_seconds


class Halt(RuntimeError):
    """No safe next trial. There was no new submission."""


@contextlib.contextmanager
def serial_lock():
    # The main study and the auxiliary capacity pilot share a single worker.
    lock_dir = ROOT / "results"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Halt("A BD-08 runner is already active") from exc
        yield


class Ledger:
    def __init__(self, path=None):
        path = path or RESULTS / "runs.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=10, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS sessions (
          id TEXT PRIMARY KEY, spec TEXT NOT NULL, started REAL NOT NULL, cap INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS attempts (
          run_id TEXT PRIMARY KEY, session TEXT REFERENCES sessions(id), number INTEGER NOT NULL,
          decision TEXT NOT NULL, outcome TEXT, charged REAL NOT NULL,
          UNIQUE(session,number)
        );
        CREATE TABLE IF NOT EXISTS rejections (
          id INTEGER PRIMARY KEY, session TEXT NOT NULL, time TEXT NOT NULL,
          candidate TEXT NOT NULL, reason TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS stops (
          id INTEGER PRIMARY KEY, session TEXT UNIQUE, time TEXT NOT NULL, reason TEXT NOT NULL
        );
        """)

    @contextlib.contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.rollback()
            raise
        else:
            self.db.commit()

    def session(self, phase, template, method, seed, spec, cap=10):
        if phase not in ("pilot", "training", "validation", "test", "development", "runtime-training", "runtime-validation"):
            raise ValueError("Unknown experiment phase")
        if phase in {"test", "development", "pilot"}:
            if cap > min(10, CFG["limits"]["attempts"]) or (method == "default" and cap != 1):
                raise ValueError("Attempt budget exceeds protocol")
        if cap < 1:
            raise ValueError("Invalid cap")
        if phase == "test" and (seed not in CFG["seeds"] or method not in CFG["evaluation"]["methods"]):
            raise ValueError("Unregistered comparison or seed")
        session_id = "/".join(map(str, [phase, template, method, seed]))
        spec = dict(**spec, phase=phase, template=template, method=method, seed=seed)
        with self.transaction():
            self.db.execute("INSERT OR IGNORE INTO sessions VALUES (?,?,?,?)", (session_id, dump(spec), time.time(), cap))
            old = self.db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if old["spec"] != dump(spec) or cap != old["cap"]:
                raise Halt("Cannot change a frozen session or start a new budget on resume")
        return session_id

    def stop(self, sid, reason):
        self.db.execute("INSERT OR IGNORE INTO stops(session,time,reason) VALUES (?,?,?)", (sid, utc(), reason))

    def reject(self, sid, c, reason):
        self.db.execute("INSERT INTO rejections(session,time,candidate,reason) VALUES (?,?,?,?)",
                        (sid, utc(), dump(c), reason))

    def remaining(self, sid):
        session = self.db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        if session is None:
            raise KeyError(sid)
        spec = json.loads(session["spec"])
        budget = spec["limits"]
        used, paid, pending = self.db.execute(
            "SELECT COUNT(*),COALESCE(SUM(charged),0),SUM(outcome IS NULL) FROM attempts WHERE session=?",
            (sid,)).fetchone()
        remaining_s = budget["session_s"] - max(time.time() - session["started"], 0)
        left = budget["session_usd"] - paid
        if pending:
            raise Halt("Unfinished submission. Recover it before proceeding.")
        stop = self.db.execute("SELECT reason FROM stops WHERE session=?", (sid,)).fetchone()
        if stop or used >= session["cap"] or left <= 0 or remaining_s <= 0:
            raise Halt(stop[0] if stop else "Attempt, spend or time budget exhausted")
        return spec, used, left, remaining_s

    def reserve(self, sid, c, metadata):
        with self.transaction():
            spec, used, left, remaining_s = self.remaining(sid)
            if c.rejection():
                raise Halt(c.rejection())
            timeout = bounded_seconds(c, left, remaining_s, spec["limits"]) - 2
            if timeout < spec["limits"]["deadline_s"]:
                raise Halt("A full deadline plus shutdown allowance will not fit")
            number = used + 1
            row = {**metadata, **spec, "session": sid, "config": list(c), "run_id": uuid.uuid4().hex,
                   "attempt": number, "decision_utc": utc(), "timeout_s": timeout,
                   "reserved_usd": cost(c, timeout + 2), "remaining_before_usd": left}
            self.db.execute("INSERT INTO attempts VALUES (?,?,?,?,NULL,?)",
                            (row["run_id"], sid, number, dump(row), row["reserved_usd"]))
        return row

    def finish(self, run_id, outcome):
        if not math.isfinite(outcome["cost_usd"]) or outcome["cost_usd"] < 0:
            raise ValueError("A charge must be finite and nonnegative")
        if outcome.get("status") not in {"ok","unsafe","aborted","timeout","failed","incorrect","missing_energy"}:
            raise Halt("Expected a terminal outcome")
        if set(outcome) & {"run_id","session","attempt","config","method","decision","phase","template","seed","version"}:
            raise Halt("Outcomes cannot change a reserved decision")
        with self.transaction():
            cur = self.db.execute("UPDATE attempts SET outcome=?,charged=? WHERE run_id=? AND outcome IS NULL",
                                  (dump(outcome), outcome["cost_usd"], run_id))
            if cur.rowcount != 1:
                raise Halt("Unknown or already closed attempt")

    def rows(self, session=None):
        query = "SELECT decision,outcome,charged FROM attempts"
        args = ()
        if session is not None:
            query += " WHERE session=?"
            args = (session,)
        rows = self.db.execute(query + " ORDER BY rowid", args).fetchall()
        return [{**json.loads(d), **(json.loads(o) if o else {"status":"pending","cost_usd":charge})}
                for d, o, charge in rows]

    def recover(self):
        """Call only under the serial lock. Preserve spend conservatively if a driver was interrupted."""
        from .common import read, save
        for row in self.rows():
            if row["status"] != "pending":
                continue
            path = RESULTS / "raw" / row["run_id"] / "outcome.json"
            decision_path = path.with_name("decision.json")
            # A crash can occur just after COMMIT and before the filesystem mirror.
            frozen = json.loads(self.db.execute(
                "SELECT decision FROM attempts WHERE run_id=?", (row["run_id"],)).fetchone()[0])
            if not decision_path.exists():
                save(decision_path, frozen, exclusive=True)
            elif read(decision_path) != frozen:
                raise Halt("Stored decision differs from the immutable reservation")
            if path.is_file():
                item = read(path)
            else:
                item = dict(status="aborted", reason="Interrupted after reservation, no complete outcome",
                            cost_usd=row["reserved_usd"], runtime_s=None, energy_j=None, estimated_charge=True,
                            end_utc=utc(), violations=[], output_ok=False)
                save(path, item, exclusive=True)
            self.finish(row["run_id"], item)
