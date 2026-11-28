import json
from pathlib import Path
import queue
import subprocess
import threading


class GlobalSpace:
    def __init__(self, backend="auto"):
        self.events = queue.Queue(maxsize=32)
        self.process = subprocess.Popen(["/usr/bin/python3", str(Path(__file__).with_name("hotkey_helper.py")), backend],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=True)
        self.thread = threading.Thread(target=self._read, name="global-space", daemon=True)
        self.thread.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    event = {"event": "error", "message": line.strip()[:300]}
                self.events.put(event)
        finally:
            self.process.stdout.close()

    def drain(self):
        result = []
        while True:
            try:
                result.append(self.events.get_nowait())
            except queue.Empty:
                return result

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        self.thread.join(timeout=1)
