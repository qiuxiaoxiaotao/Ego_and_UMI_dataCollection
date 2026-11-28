"""Read Linux USB/sysfs identities without opening a camera or starting capture."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Camera:
    serial: str
    usb_path: Path
    video_nodes: tuple[str, ...]


def discover_cameras(usb_root=Path("/sys/bus/usb/devices"), video_root=Path("/sys/class/video4linux")):
    cameras = []
    for entry in sorted(Path(usb_root).iterdir()):
        try:
            if ((entry / "idVendor").read_text().strip().lower(),
                (entry / "idProduct").read_text().strip().lower()) != ("04b4", "00f9"):
                continue
            serial = (entry / "serial").read_text().strip()
            if not serial:
                continue
            physical = entry.resolve()
            nodes = []
            for video in Path(video_root).glob("video*"):
                if physical in (video / "device").resolve().parents:
                    nodes.append("/dev/" + video.name)
            cameras.append(Camera(serial, physical, tuple(sorted(nodes))))
        except (OSError, ValueError):
            continue  # interfaces without identity files, or hot-unplug during scan
    serials = [c.serial for c in cameras]
    if len(serials) != len(set(serials)):
        raise ValueError("Duplicate camera serial numbers found. Check USB devices before assigning roles.")
    return cameras
