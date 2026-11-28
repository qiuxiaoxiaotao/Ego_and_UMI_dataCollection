"""Startup panel + owned VIO lifecycle, or explicit subscription-only operation."""
import argparse
import json
import math
import os
from pathlib import Path
import select
import sys
import time
from dataclasses import replace

from .config import DEFAULT_CONFIG, load_config


def parser():
    p = argparse.ArgumentParser(description="1～3 台设备 VIO / RGB 采集与原生 Rerun 离线回放")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="设备和布局配置 YAML")
    p.add_argument("--startup-config", type=Path, default=Path(__file__).with_name("startup.yaml"), help="VIO 程序、词袋及初始化设置")
    p.add_argument("--recording-config", type=Path, default=Path(__file__).with_name("recording.yaml"), help="采集目录、帧率、任务描述及转换环境")
    p.add_argument("--replay", type=Path, metavar="DIRECTORY", help="直接回放采集目录，跳过启动面板")
    p.add_argument("--replay-config", type=Path, default=Path(__file__).with_name("replay.yaml"), help="回放数据来源、缓存目录及内存配置")
    p.add_argument("--no-recording", action="store_true", help="仅可视化，不注册全局空格，不接收或保存原始采集数据")
    p.add_argument("--attach", action="store_true", help="跳过启动面板，仅订阅已运行的 VIO（旧行为）")
    p.add_argument("--demo", action="store_true", help="使用模拟图像与轨迹，不连接设备")
    p.add_argument("--duration", type=float, help="指定运行秒数；省略则运行至 Ctrl+C 或终端 q")
    p.add_argument("--headless", action="store_true", help="无窗口自检；与 --replay 同用时只检查数据并生成回放缓存")
    p.add_argument("--connect", metavar="URL", help="连接已运行的 Rerun Viewer，例如 rerun+http://127.0.0.1:9876/proxy")
    return p


def check_runtime(args):
    import rerun as rr
    if rr.__version__ != "0.34.1":
        raise RuntimeError(f"本程序已验证 rerun-sdk 0.34.1，当前为 {rr.__version__}；请使用 requirements.txt 中的版本")
    if not args.headless and not args.connect and sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("未检测到桌面显示服务。请在桌面终端运行；仅订阅现有数据可用 --attach --headless")
    rr.set_strict_mode(True)


def _check_vio_exits(processes, view, now, reported):
    """Keep the Viewer and other VIOs alive after one publisher exits."""
    for serial, process in processes.items():
        if serial in reported:
            continue
        code = process.poll()
        if code is not None:
            view.stop_device(now, serial)
            reported.add(serial)
            print(f"VIO {serial} 已退出（{code}），保留最后模型和轨迹，名称置灰。\n{process.tail()}",
                  file=sys.stderr, flush=True)


def run(args, config, session=None):
    import rerun as rr
    check_runtime(args)
    from .blueprint import build_blueprint
    from .demo import DemoSource
    from .transport import PacketBuffer, ZmqSource
    from .visualizer import Visualizer
    # Keep automatic recording metadata out of the Streams entity tree.
    stream = rr.RecordingStream("ego_umi_DC_visualizer", send_properties=False)
    memory = None
    source = None
    view = None
    recorder = None
    start = time.monotonic()
    buffer = session.buffer if session else PacketBuffer(config.devices, config.settings.queue_capacity)
    receive_offset = 0.0
    try:
        blueprint = build_blueprint(config)
        if session is not None:
            session.start_viewer()
            start = time.monotonic()
            receive_offset = start - session.start_time
            buffer.discard()  # initialization motion does not enter the displayed trajectory
            rr.connect_grpc(f"rerun+http://127.0.0.1:{config.settings.viewer_port}/proxy", recording=stream)
        elif args.headless:
            memory = stream.memory_recording()
        elif args.connect:
            rr.connect_grpc(args.connect, recording=stream)
        else:
            rr.spawn(port=config.settings.viewer_port, memory_limit=config.settings.viewer_memory,
                     server_memory_limit=config.settings.server_memory, hide_welcome_screen=True,
                     detach_process=True, recording=stream)
        stream.send_blueprint(blueprint, make_active=True, make_default=True)
        if config.preset.enabled:
            from .preset_visualizer import PresetVisualizer
            view = PresetVisualizer(config, stream)
        elif config.aprilgrid.enabled and config.aprilgrid.mode == "environment_board":
            from .board_visualizer import BoardVisualizer
            view = BoardVisualizer(config, stream)
        else:
            view = Visualizer(config, stream)
        if session is not None:
            source = session.source
        else:
            source = (DemoSource if args.demo else ZmqSource)(config, buffer, start)
            source.start()
        if not (args.demo or args.headless or getattr(args, "no_recording", False)):
            from .recording.config import load_recording_config, DEFAULT_CONFIG as RECORDING_CONFIG
            from .recording.controller import RecordingController
            recording_cfg = load_recording_config(getattr(args, "recording_config", RECORDING_CONFIG))
            if recording_cfg.enabled:
                recorder = RecordingController(config, recording_cfg, view, start)
        print("模式：模拟数据" if args.demo else "模式：订阅本机 VIO", flush=True)
        for device in config.devices:
            print(f"  {device.name} {device.serial}: {device.pose_endpoint} / {device.image_endpoint}; {device.pose_convention}")
        print("时间轴暂停不会停止输入。全局空格控制原始采集。" if recorder else "仅可视化，未启用采集。")
        print("预设模式：短暂失跟可继续；地图重建后永久冻结，重新启动才能恢复；q 或 Ctrl+C 退出。" if config.preset.enabled else
              "终端命令：r 重置全部展示起点；r SN 重置单设备；q 退出；Ctrl+C 退出。", flush=True)
        duration = args.duration if args.duration is not None else (3.0 if args.headless else None)
        last_drain = 0.0
        last_error_check = 0.0
        previous_errors = {}
        exited_vios = set()
        while True:
            now = time.monotonic() - start
            if duration is not None and now >= duration:
                break
            if session is not None:
                if session.viewer.poll() is not None:
                    break
            if source.failure is not None:
                raise RuntimeError(f"输入线程失败: {source.failure}")
            packets = []
            for packet in buffer.drain():
                if session is not None:
                    if packet.receive_time < receive_offset:
                        continue
                    packet = replace(packet, receive_time=packet.receive_time - receive_offset)
                packets.append(packet)
            if config.preset.enabled:
                view.process_batch(packets)
            else:
                for packet in packets:
                    view.process(packet)
            # Anchor visibility starts after processing this batch, not at the
            # earlier loop timestamp (a large batch can contain newer samples).
            now = time.monotonic() - start
            if session is not None:
                _check_vio_exits(session.processes, view, now, exited_vios)
            view.tick(now)
            if recorder is not None:
                recorder.tick()
            if now - last_error_check >= config.settings.status_period:
                _, errors = buffer.snapshot()
                for serial, message in errors.items():
                    if previous_errors.get(serial) != message:
                        print(f"[{serial}] 输入错误: {message}", file=sys.stderr, flush=True)
                previous_errors = errors
                last_error_check = now
            if memory is not None and now - last_drain >= 0.5:
                stream.flush(timeout_sec=2)
                memory.drain_as_bytes()  # bounded self-check sink; never saved
                last_drain = now
            if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                command = sys.stdin.readline().strip().split()
                if command == ["q"]:
                    break
                if command and command[0] == "r" and len(command) <= 2:
                    if config.preset.enabled:
                        view.reset_origins(now)
                        continue
                    try:
                        if recorder is not None and recorder.state == "RECORDING":
                            recorder.stop("manual_origin_reset")
                        view.reset_origins(now, command[1] if len(command) == 2 else None)
                        print("所选设备等待重新对齐固定环境标定板。" if getattr(view,"board_mode",False) else
                              "头部重新设置展示起点；手部等待新的 AprilGrid 检测。" if config.aprilgrid.enabled
                              else "展示起点将在下一有效位姿重新设置；统一时间轴继续。", flush=True)
                    except ValueError as exc:
                        print(exc, file=sys.stderr)
            time.sleep(0.005)
    except KeyboardInterrupt:
        print("\n停止本次 VIO 和查看器。" if session else "\n停止接收。原生查看器保持打开，可查看仍在内存中的历史。", flush=True)
    finally:
        if recorder is not None:
            recorder.close()
        if source is not None:
            source.close()
        if view is not None:
            view.finish(time.monotonic() - start)
            view.close()
        stream.flush(timeout_sec=2)
        if memory is not None:
            memory.drain_as_bytes()
        stream.disconnect()
    summary = {
        "mode": "demo" if args.demo else "zmq",
        "recordings_saved": recorder.completed if recorder else [],
        "displayed": dict(view.metrics),
        "received": {f"{sn}/{kind}": count for (sn, kind), count in buffer.snapshot()[0].items()},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.headless and args.connect:
        p.error("--headless 与 --connect 不能同时使用")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        p.error("--duration 必须为有限正数")
    if args.replay and (args.attach or args.demo or args.connect or args.duration is not None):
        p.error("--replay 不能与 --attach、--demo、--connect 或 --duration 同用")
    try:
        config = load_config(args.config)
        check_runtime(args)
        if args.replay:
            from .replay.config import load_replay_config
            from .replay.player import prepare_replay, open_replay
            from .startup_config import load_startup
            prepared = prepare_replay(args.replay, load_replay_config(args.replay_config),
                                      load_startup(args.startup_config).rerun_binary, viewer_config=config)
            if args.headless:
                print(json.dumps(prepared.summary, ensure_ascii=False, indent=2))
                return 0
            return open_replay(prepared)
        if not (args.attach or args.headless or args.connect or args.demo):
            from .startup_config import load_startup
            from .startup_panel import configure_and_initialize
            from .replay.config import load_replay_config
            from .replay.player import PreparedReplay, open_replay
            session = configure_and_initialize(config, load_startup(args.startup_config),
                                               load_replay_config(args.replay_config))
            if session is None:
                return 0
            if isinstance(session, PreparedReplay):
                return open_replay(session)
            try:
                return run(args, session.config, session)
            finally:
                session.close()
        return run(args, config)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"启动/运行失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
