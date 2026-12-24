"""Request a checkpoint at the next complete PPO update, outside signal handlers."""

import signal
import threading


class StopRequest:
    def __init__(self, enabled):
        self.enabled = enabled
        self.requested = False
        self.previous = {}

    def _request(self, signum, frame):
        self.requested = True

    def __enter__(self):
        if self.enabled and threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGTERM", "SIGHUP"):
                if hasattr(signal, name):
                    sig = getattr(signal, name)
                    self.previous[sig] = signal.signal(sig, self._request)
        return self

    def __exit__(self, *exc):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)
