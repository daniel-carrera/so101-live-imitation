"""A stand-in for the internet, for rehearsals: a local relay that can add delay, limit speed and cut connections.

    Mac-side client --> 127.0.0.1:listen_port --[delay, speed limit, cuts]--> 127.0.0.1:target_port (the learner)

The client and the learner run unchanged; only the port the client is pointed at differs.
"""
from __future__ import annotations

import socket
import threading
import time


class NetSim:
    def __init__(self, listen_port: int, target_port: int, delay_ms: float = 0.0, up_mbit: float = 0.0, down_mbit: float = 0.0):
        self.target_port = target_port
        self.delay_s = delay_ms / 1000.0       # added once per message, each way
        self.up_mbit, self.down_mbit = up_mbit, down_mbit   # 0 = unlimited
        self.down = False                      # True: refuse new connections (the instance is unreachable)
        self.bytes_up = self.bytes_down = 0
        self._conns: list[socket.socket] = []
        self._lock = threading.Lock()
        self._srv = socket.socket()
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", listen_port))
        self._srv.listen(8)
        self._stop = False
        threading.Thread(target=self._accept, daemon=True).start()

    def cut(self) -> None:
        """Drop every open connection now, mid-message if one is in flight."""
        with self._lock:
            conns, self._conns = self._conns, []
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            c.close()

    def close(self) -> None:
        self._stop = True
        self._srv.close()
        self.cut()

    def _accept(self) -> None:
        while not self._stop:
            try:
                a, _ = self._srv.accept()
            except OSError:
                return
            if self.down:
                a.close()
                continue
            try:
                b = socket.create_connection(("127.0.0.1", self.target_port), timeout=5.0)
            except OSError:
                a.close()
                continue
            b.settimeout(None)      # the 5 s above is for connecting only: a quiet connection must stay open
            with self._lock:
                self._conns += [a, b]
            turn = {"up": None}      # which way data last flowed on this connection
            threading.Thread(target=self._pump, args=(a, b, True, turn), daemon=True).start()
            threading.Thread(target=self._pump, args=(b, a, False, turn), daemon=True).start()

    def _pump(self, src: socket.socket, dst: socket.socket, up: bool, turn: dict) -> None:
        try:
            while True:
                data = src.recv(65536)
                if not data:
                    break
                if self.delay_s and turn["up"] != up:       # the direction turned (request -> reply): one trip's delay
                    time.sleep(self.delay_s)
                turn["up"] = up
                mbit = self.up_mbit if up else self.down_mbit
                if mbit:
                    time.sleep(len(data) * 8 / (mbit * 1e6))
                dst.sendall(data)
                if up:
                    self.bytes_up += len(data)
                else:
                    self.bytes_down += len(data)
        except OSError:
            pass
        finally:
            for s in (src, dst):
                try:
                    s.close()
                except OSError:
                    pass
