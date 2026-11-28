from dataclasses import dataclass
from pathlib import Path
import re

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "replay.yaml"


@dataclass(frozen=True)
class ReplayConfig:
    source: str = "lerobot"
    cache_dir: Path = Path("~/.cache/Ego_and_UMI_dataCollection/replay")
    viewer_memory: str = "4GiB"

    @property
    def memory_bytes(self):
        number, unit = re.fullmatch(r"([1-9]\d*)(MiB|GiB|MB|GB)", self.viewer_memory).groups()
        return int(number) * {"MiB": 2**20, "GiB": 2**30, "MB": 10**6, "GB": 10**9}[unit]


def load_replay_config(path=DEFAULT_CONFIG):
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"回放配置 YAML 格式错误: {exc}") from exc
    if not isinstance(data, dict) or set(data) - {"source", "cache_dir", "viewer_memory"}:
        raise ValueError("回放配置只能包含 source、cache_dir、viewer_memory")
    cfg = ReplayConfig(**data)
    if cfg.source not in {"lerobot", "raw"}:
        raise ValueError("replay.source 必须是 lerobot 或 raw")
    if not isinstance(cfg.viewer_memory, str) or not re.fullmatch(r"[1-9]\d*(MiB|GiB|MB|GB)", cfg.viewer_memory):
        raise ValueError("replay.viewer_memory 应类似 4GiB")
    if not isinstance(cfg.cache_dir, (str, Path)) or not str(cfg.cache_dir).strip():
        raise ValueError("replay.cache_dir 不能为空")
    cache = Path(cfg.cache_dir).expanduser()
    if not cache.is_absolute():
        cache = path.resolve().parent / cache
    return ReplayConfig(cfg.source, cache.resolve(), cfg.viewer_memory)
