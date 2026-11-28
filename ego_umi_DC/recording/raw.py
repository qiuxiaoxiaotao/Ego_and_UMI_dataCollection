"""Versioned raw RGB chunks plus append-only indices; never the preview JPEGs."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def write_json(path, data):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class RawWriter:
    def __init__(self, root, chunk_frames=64):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.chunk_frames = chunk_frames
        self.index = (self.root / "images.jsonl").open("x", encoding="utf-8")
        self.poses = (self.root / "poses.jsonl").open("x", encoding="utf-8")
        self.events = (self.root / "events.jsonl").open("x", encoding="utf-8")
        self.chunk = None
        self.count = 0
        self.last_seq = None
        self.shape = None

    def image(self, header, parts):
        h, w = header["height"], header["width"]
        shape = (h, w, 3)
        size = h*w*3
        if header.get("color") != "BGR8" or len(parts) != 2 or any(len(x) != size for x in parts):
            raise ValueError("采集图像不是完整的原始 BGR8 双目帧")
        if self.shape is not None and self.shape != shape:
            raise ValueError("采集过程中图像尺寸发生变化")
        if self.last_seq is not None and header["seq"] != self.last_seq + 1:
            raise ValueError("原始采集通道发生丢帧或乱序")
        self.shape, self.last_seq = shape, header["seq"]
        if self.count % self.chunk_frames == 0:
            self._close_chunk()
            self.chunk_name = f"rgb-{self.count // self.chunk_frames:06d}.bin"
            self.chunk = (self.root / self.chunk_name).open("xb")
        offset = self.chunk.tell()
        digest = hashlib.sha256()
        for data in parts:
            rgb = np.frombuffer(data, np.uint8).reshape(shape)[:, :, ::-1].copy()
            view = memoryview(rgb).cast("B")
            digest.update(view)
            self.chunk.write(view)
        row = {**header, "color": "RGB8", "file": self.chunk_name, "offset": offset,
               "eye_bytes": size, "sha256": digest.hexdigest()}
        self.index.write(json.dumps(row, allow_nan=False) + "\n")
        self.index.flush()
        self.count += 1

    def pose(self, header):
        self.poses.write(json.dumps(header, allow_nan=False) + "\n")
        self.poses.flush()

    def event(self, header):
        self.events.write(json.dumps(header, allow_nan=False) + "\n")
        self.events.flush()

    def _close_chunk(self):
        if self.chunk is not None:
            self.chunk.flush()
            os.fsync(self.chunk.fileno())
            self.chunk.close()
            self.chunk = None

    def close(self):
        self._close_chunk()
        for f in (self.index, self.poses, self.events):
            if not f.closed:
                f.flush()
                os.fsync(f.fileno())
                f.close()


def read_pair(root, row, verify=True):
    root = Path(root).resolve()
    path = (root / row["file"]).resolve()
    if path.parent != root or row["offset"] < 0:
        raise ValueError("无效 RGB 分块路径或偏移")
    size = row["eye_bytes"]
    shape = (row["height"], row["width"], 3)
    if size != int(np.prod(shape)) or row["color"] != "RGB8":
        raise ValueError("无效 RGB 索引")
    with path.open("rb") as f:
        f.seek(row["offset"])
        data = f.read(2*size)
    if len(data) != 2*size or (verify and hashlib.sha256(data).hexdigest() != row["sha256"]):
        raise ValueError(f"RGB 文件不完整或校验失败: {path}")
    return tuple(np.frombuffer(data[i*size:(i+1)*size], np.uint8).reshape(shape) for i in range(2))
