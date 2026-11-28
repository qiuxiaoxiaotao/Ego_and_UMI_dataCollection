"""Approximate clock mapping. One common host origin; no per-device time zero."""
from collections import OrderedDict


TIMELINE = "session_time"


class ClockMapper:
    """Anchor a device clock to its first received image, then preserve intervals.

    The fixed offset includes image transport/encoding latency. This is deliberately
    not described as hardware synchronization or automatic drift compensation.
    Exact image times are cached for delayed poses (publisher rounds to 6 decimals).
    """
    def __init__(self):
        self.offset = None
        self.first_device = None
        self.last_device = None
        self.last_session = None
        self.image_times = OrderedDict()
        self.epoch = 0

    def image(self, device_time, receive_time):
        reset = self.last_device is not None and device_time < self.last_device - 0.5
        if self.offset is not None and device_time + self.offset > receive_time + 0.5:
            reset = True
        if reset:
            self.offset = None
            self.image_times.clear()
            self.epoch += 1
        if self.offset is None:
            self.offset = receive_time - device_time
            self.first_device = device_time
        elif device_time <= self.last_device:
            return None, False  # duplicates and small out-of-order arrivals
        stamp = device_time + self.offset
        self.last_device, self.last_session = device_time, stamp
        self.image_times[round(device_time, 6)] = stamp
        while len(self.image_times) > 512:
            self.image_times.popitem(last=False)
        return stamp, reset

    def pose(self, device_time, receive_time):
        if self.offset is None or device_time < self.first_device - 2e-6:
            return None
        for delta in (0.0, -1e-6, 1e-6):
            stamp = self.image_times.get(round(device_time + delta, 6))
            if stamp is not None:
                return stamp
        stamp = device_time + self.offset
        # Reject packets from an old clock epoch or impossible future samples.
        return stamp if stamp <= receive_time + 0.1 else None
