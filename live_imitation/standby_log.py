"""Telemetry for every tick outside an episode, saved as it happens.

Episodes save their own arrays when they end. Everything else (manual moves, syncing,
holding a pose, gliding Home) used to leave no trace, so a fault there could not be
looked at afterwards. This writes one CSV row per tick to <session>/standby_telemetry.csv
and pushes it to disk every second, so the file is whole up to the last second even if
the arm is unplugged or the program dies.

Columns: t_s is the session clock, the same one the terminal's [ 12.3s] stamps use.
`cmd_*` is the goal the follower's servos hold on that tick: the command just sent, or
the last one sent when nothing is sent (holding a pose).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

JOINTS = ("pan", "lift", "elbow", "wflex", "wroll", "grip")
FILE_NAME = "standby_telemetry.csv"
GROUPS = (("follower", "deg"), ("cmd", "deg"), ("leader", "deg"), ("load", "pct"), ("current", "ma"),
          ("temp", "c"), ("fault", "bits"))      # temp: read once a second; fault: the servo's fault byte, 0 = none
HEADER = ["t_s", "mode"] + [f"{group}_{joint}_{unit}" for group, unit in GROUPS for joint in JOINTS]


class StandbyLog:
    def __init__(self, session_dir: Path, hz: float = 20.0):
        self.path = Path(session_dir) / FILE_NAME
        self._file = self.path.open("w", newline="")
        self._out = csv.writer(self._file)
        self._out.writerow(HEADER)
        self._file.flush()
        self._flush_every = max(1, int(round(hz)))
        self._rows = 0

    def write(self, t_s: float, mode: str, follower_q, cmd_q, leader_q, loads_pct, currents_ma,
              temps_c=None, faults=None) -> None:
        row = [f"{t_s:.3f}", mode]
        for values, digits in ((follower_q, 2), (cmd_q, 2), (leader_q, 2), (loads_pct, 1), (currents_ma, 0),
                               (temps_c, 0), (faults, 0)):
            values = np.full(len(JOINTS), np.nan) if values is None else np.asarray(values, dtype=float)
            row += [f"{v:.{digits}f}" for v in values]
        self._out.writerow(row)
        self._rows += 1
        if self._rows % self._flush_every == 0:
            self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


def read(path: Path) -> dict[str, np.ndarray]:
    """The log as arrays: t_s (N,), mode (N,) and one (N, 6) array per group the file has.

    The groups are taken from the file's own header, so a log from before temperature and faults were added
    (32 columns) still reads.
    """
    with Path(path).open() as f:
        header, *rows = list(csv.reader(f))
    rows = [r for r in rows if len(r) == len(header)]      # a last line cut short by a crash is dropped
    groups = [name.split("_")[0] for name in header[2::len(JOINTS)]]
    numbers = np.array([[float(v) for v in r[2:]] for r in rows], dtype=float).reshape(len(rows), len(groups), len(JOINTS))
    out: dict[str, np.ndarray] = {"t_s": np.array([float(r[0]) for r in rows]), "mode": np.array([r[1] for r in rows])}
    for i, group in enumerate(groups):
        out[group] = numbers[:, i]
    return out
