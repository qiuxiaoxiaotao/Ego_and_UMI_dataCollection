---
title: 头部与双手 UMI 数据采集及 LeRobot v3 实现规范
spec_version: 2.0.0
dataset_format: LeRobot v3.0
lerobot_version: 0.6.1
---

# 头部与双手 UMI 数据采集及 LeRobot v3 实现规范

本文件是 ego_umi_DC 当前采集实现的规范。原单夹爪版本保存在同目录的
`UMI_LeRobot_v3_规范_修改前备份.md`，不再作为本项目的当前验收依据。
格式版本 v3.0 与 Python 包版本 0.6.1 是两回事。

## 1. 范围与交互

- 一台电脑上的 1～3 台双目鱼眼相机，按启动面板绑定 head、left_hand、right_hand，不硬编码 SN。
- 每台采集位置、四元数和左右目原始分辨率彩色图像。当前设备每目 1280×1024，VIO 目标 15 fps。
- RGB 指 ISP 从 Bayer 转换得到的彩色像素，不是 Bayer 传感器原码；不缩放、不去畸变、不拼接、不叠加特征点。
- 在原生 Rerun 开启后，全局 Space 第一次开始，第二次停止并转换。无需点击终端。
- 长按不重复触发，400 ms 内的重复起止请求忽略。转换期间不能开始下一次。
- 结束采集不结束 VIO。退出程序时自动结束当前采集，等待在途位姿和转换。
- 开始前检查设备流、VIO、角色定位、标定文件、转换环境、写盘速度和剩余空间。
- 默认 preset_initial_world 模式：全部所选设备取得有效 VIO 后按预设起点建立固定变换，不要求识别标定板；记录各自 coordinate_mode。可选 environment_board 模式才要求所选设备识别同一固定大板。
- Rerun 仍负责 3D、图像和时间轴。采集用桌面通知反馈，没有新增常驻外层面板。

X11 使用被动按键抓取并消费 Space，避免同时触发 Rerun 播放。支持 CapsLock/NumLock。
Wayland 使用 org.freedesktop.portal.GlobalShortcuts，可能需要桌面首次授权；如不支持单独 Space 或绑定失败，明确报错，不回退为仅终端监听、不伪装已就绪。
`--no-recording` 不注册全局 Space。`--headless`、`--demo` 不启用记录器。

## 2. 不采集的内容

当前无实际夹爪开合传感器输入，不生成 gripper_width，不将 URDF 固定展示开度写成测量值。
当前不采集深度、原始 IMU、触觉、机械臂关节或真实控制指令。
离线测试的固定小图像仅用于校验协议与格式，不构成相机数据，也不会显示为实时演示。

## 3. 位姿、参考点和坐标系

约定 T_A_B 将 B 中的坐标变换到 A。位置单位 m，姿态使用 Hamilton 四元数 xyzw，归一化并保持相邻帧符号连续。
位姿格式为 T_cw；转换端先求逆得到 T_wc。旧版直接使用 TrackStereo 返回值；
当前预设起点模式及环境大板模式 `stable_vio_world_v1` 使用发布端补偿后的稳定 VIO 坐标，原始采集通道与 Rerun 接收相同位姿。
这份位姿仍来自 VIO，而不是由展示端反推；`raw` 表示采集通道原始数据，不表示未补偿的 SLAM 内部地图坐标。

- head：VIO 的左相机参考点。
- left_hand / right_hand：用户指定的两个镜头连线中心 P。采用当前所选标定的左相机到双目中点偏移，保持与模型轨迹一致。
- P 不是夹指 TCP。CAD 展示装配关系也不是实测安装外参。

Rerun 中的红色上肢骨架仅供显示：颈、肩、肘为估计点，不写入 `observation.state` 或 `action`。
显示配置中的 `skeleton` 参数保存在采集配置快照内；5 秒轨迹保留时间只裁减画面，不裁减采集数据。

每次开始采集时保存固定对齐变换。当前默认 `coordinate_mode=preset_initial_world`，
使用首次显示时的最新有效 VIO 参考点位姿计算 `T_world_vio = T_preset @ inverse(T_vio_reference_initial)`。
预设 head `[0,0,0]`、left_hand `[-0.25,0.30,-0.331]`、right_hand `[0.25,0.30,-0.331]`（m），
三相机同向 +Y 俯视 20°，光学相机到展示世界四元数 xyzw `[-0.8191520442889918,0,0,0.5735764363510462]`。
这是假定初始摆位，不是实测设备间外参；之后的移动和转动完全来自 VIO，不持续修正到预设位置。
元信息保存 `preset_initialization`、各角色 `initial_pose`、`map_rebuild=freeze_until_restart`
以及 `temporary_tracking_loss=hold_color_and_resume`。
短暂失跟仅保持最后姿态与原颜色，恢复同一地图后继续；只有地图重建/替换才永久冻结并变灰。
采集仍要求有效位姿：失跟时进行中的 episode 自动结束，冻结或无效位姿不能当训练样本；
暂时失跟恢复后可开始新的 episode，永久冻结设备需重新启动。
保留的环境大板模式为 `environment_board_world`，通过相机自身图像的 AprilGrid 和同帧 VIO 确定板坐标，
再旋转到共同 Z 向上的展示世界，原点为板中心。
对每个有效原始样本应用相同变换，不从 Rerun 最后位置、轨迹折线或冻结模型反推数据。

有头部时，以第一个同步有效时刻的头部位姿建立固定 episode 坐标 E：

```text
T_E_device(t) = inverse(T_world_head(t0)) @ T_world_device(t)
```

三台设备共享这一个变换。头部第一帧为单位位姿，双手保留相对于头部的位置。
预设模式或环境大板模式没有头部时，以角色顺序中首个设备的第一帧建立同一个 episode 坐标，所有设备共享，
保持对应的 coordinate_mode。只有旧的未建立共同空间关系的数据使用 independent_role_origins。
不同 coordinate_mode 不应不加区分地混成训练数据。

大板固定在环境中，无须夹爪码板安装外参；估计精度仍取决于内参、实物尺寸、角点质量及时间配对，
不会持续用板修正 VIO 漂移。元信息保存大板布局、尺寸、源文件哈希、T_world_board、各设备 T_world_vio、
定位质量、epoch_semantics=vio_map_lifetime 及 vio_output_frame=stable_vio_world_v1。
发布端在同一帧地图锁内，以固定关键帧和累计尺度进行坐标补偿。正常尺度/重力校正及回环不会改变 epoch，
不会要求重新看板；非刚性地图优化仍可能修正后续位姿。只有地图重建、切换或固定参考无法恢复时改变 epoch。
单纯丢跟踪不改变；录制中发生无效位姿仍自动停止。旧数据的 epoch_semantics=vio_world_reference 保持原含义，
回放时使用各次采集保存的位姿及变换，不追溯修改旧数据。

## 4. 原始采集通道

在 cyperstereo_online 的 ISP 输出后、预览缩小/JPEG 编码前分流。
不重复打开相机，不订阅 Rerun 的低清 JPEG 作为原始数据，不经过允许丢旧帧的预览缓冲。

- C++ Bridge 只负责有界队列与专用 ZMQ PAIR 通道；每个 socket 由自己的工作线程管理。
- Python 每台设备一个独立接收/写盘线程，主线程处理全局按键及采集状态机。
- 空闲时发送图像元信息和位姿；收到 START 后才复制和发送全分辨率像素。
- 每帧携带 seq、设备时间戳 device_time、源进程获取图像时的 CLOCK_MONOTONIC host_ns。
- 位姿携带同一图像 seq/时间、T_cw、valid 和 epoch；位姿计算延迟不改变采样时刻。
- 无效位姿也传递状态，禁止用上一帧有效位置顶替。
- 原始数据队列溢出、消息不完整、帧号缺口或结束计数不一致必须报错，不能静默丢帧。
- STOP 后最多等待 drain_seconds 接收在途位姿，并核对发布帧数与接收帧数。

TCP 通道端口为该角色 pose_endpoint 端口 +2，默认 5557 / 5567 / 5577，只绑定本机。
IPC 位姿入口对应追加 `.capture` 的采集入口。环境变量 VIO_RECORD_ENDPOINT 启用发布端。
旧外部 VIO 不支持该协议时只能预览，不能冒充原始采集就绪。

## 5. 原始文件格式 umi_rgb_v1

每次采集的根目录包含 recording.json、raw/ 和转换后的 lerobot/。

```text
raw/
  calibration/
    head.yaml
    left_hand.yaml
    right_hand.yaml
    target.yaml
  head/
    images.jsonl
    poses.jsonl
    events.jsonl
    rgb-000000.bin
    rgb-000001.bin
  left_hand/...
  right_hand/...
```

每个 rgb 分块默认最多 64 对图像。像素按左 RGB 后右 RGB 连续存储，uint8、HWC、无行填充。
每条 images.jsonl 保存消息元信息及 file、offset、eye_bytes、height、width、color=RGB8、整对像素 SHA256。
该格式无损保留完整像素，分块避免逐帧产生大量小文件；不是 JPEG，也不是假称无损的 MP4。
poses.jsonl 保存高精度原始浮点设备时间、整数 host_ns/seq/epoch、valid、convention=T_cw、7 维 pose。
events.jsonl 保存起止确认、通道事件及末尾收发计数。

recording.json 保存原始格式版本、采集 ID、起止 monotonic/unix 纳秒、结束原因、角色/SN、配置快照、标定 SHA256、参考点、对齐变换、跟踪 epoch 和完成状态。
设备原始时间是 double 秒；换算为整数纳秒用于计算不表示硬件具备纳秒精度。

## 6. 时间同步与连续性

1. 每设备用 `min(host_ns - round(device_time*1e9))` 建立固定偏移，记录到诊断报告。它只能减少变化的接收延迟，不能校准未知固定延迟；这不是硬件曝光同步。
2. 在采集起止区间和所有流共同有效区间内建立 target_fps 的等间隔网格。
3. 每台相机取最近且未被使用的真实双目帧，左右目始终成对。默认单设备匹配容差 40 ms，多设备间最大图像时间差 50 ms。
4. 位姿位置线性插值、四元数 SLERP；两个边界必须来自同一有效 epoch，默认最大间隔 100 ms。
5. 浮点秒转换造成的 ≤1 μs 误差视为同一时刻；不外推实际缺失的边界位姿。
6. 不重复旧图片凑 FPS，不跨定位丢失/重置插值，不把不连续片段压缩成连续时间。
7. 裁掉不完整开头。从首次有效网格开始，遇到第一个不可接受缺口即结束该连续片段；其余原始数据保留，报告裁剪区间与原因。
8. VIO 失效、设备退出、坐标重置、图像中断或磁盘不足会自动结束采集。有完整连续片段才导出；不满足最小帧数则保留 raw 并报告转换失败。
9. 传输完整性错误默认不自动导出，需查看日志后手动重试或重新采集。

原文 30 fps / 40 ms 位姿插值间隔不适用于当前目标 15 fps：正常间隔已约 66.7 ms。
默认导出 fps=15；修改输出 FPS 不会自动修改 Camera.fps。开始前检查实际输入帧率，低于目标 90% 时拒绝开始。

## 7. LeRobot features

使用官方 API 声明扁平字段，禁止手写内部元信息。
角色顺序固定 head、left_hand、right_hand，未选角色省略；角色与 SN 绑定写入元信息。

| 字段 | 三设备配置的形状/类型 | 含义 |
|---|---|---|
| observation.state | float32[21] | 按角色顺序，每角色 xyz + xyzw |
| observation.images.head_left | video[H,W,3] | 头部左 RGB |
| observation.images.head_right | video[H,W,3] | 头部右 RGB |
| observation.images.left_hand_left | video[H,W,3] | 左手左 RGB |
| observation.images.left_hand_right | video[H,W,3] | 左手右 RGB |
| observation.images.right_hand_left | video[H,W,3] | 右手左 RGB |
| observation.images.right_hand_right | video[H,W,3] | 右手右 RGB |
| action | 可选 float32[12] | 左右手各 6 维相邻帧相对运动 |

K 个角色的 state 维度为 7K；H 个手部角色的 action 维度为 6H。只有头部时不生成 action。
`derive_actions=false` 时不生成 action。缺失设备或夹爪开度不填零占位。
不同角色组合/坐标约定的 schema 不能未经适配直接混用。
写入 RGB 为 uint8 HWC；LeRobot 常规读取返回归一化 float32 CHW，勿混淆输入输出布局。
state、action 的 names 逐维声明 role.x / role.qx / role.dx 等。

## 8. 动作定义

对每个手部角色，以当前参考点坐标系定义下一帧相对变换：

```text
Delta = inverse(T_E_hand(t)) @ T_E_hand(t+1)
action_hand = [Delta.translation_xyz, Log(Delta.rotation)_xyz]
```

单位为 m 和 rad；旋转部分是旋转向量，不是欧拉角。头部不生成控制动作。
这是从演示轨迹派生的动作标签，不是采集到的机器人控制命令，也没有实际开合目标。
N 个同步时刻生成 N-1 个带动作样本，最后一帧只在 raw 中保留，禁止补零伪造终端 action。
关闭动作生成时导出全部 N 帧。
异常位移/旋转阈值只用于报错与结束有效片段，不能把真实轨迹静默裁剪到阈值内。

## 9. LeRobot v3 物理布局

```text
<保存根目录>/<结束时间>/
  recording.json
  raw/...
  conversion.log
  conversion_report.json
  lerobot/                       # LeRobotDataset 的 root
    data/chunk-000/file-000.parquet
    videos/observation.images.<role>_<eye>/chunk-000/file-000.mp4
    meta/info.json
    meta/stats.json
    meta/tasks.parquet
    meta/episodes/chunk-000/file-000.parquet
    meta/umi/
      recording_config.json
      device_bindings.json
      coordinate_transforms.json
      calibration/...
      episode_diagnostics.parquet
      conversion_report.json
```

每次采集生成一个独立数据集，正常包含一个连续 episode。LeRobot v3 本身使用分片存储，不能把文件名当作 episode 边界；内部布局由锁定版本 SDK 管理。
MP4 采用 H.264、yuv420p、默认 CRF18（有损），无损原像素始终在 raw 中保留。
原生显示中 swap_eyes 的选择体现在导出视频命名中；raw 保持发布顺序，标定与映射均保存。

## 10. 路径、状态与恢复

配置文件为 recording.yaml。output_root 默认 `~`，展开为当前用户主目录。
相对路径按配置文件所在目录解析，不按启动终端的 cwd 解析。
开始时建立 `.umi-capture-<UUID>` 临时目录；停止时按 Asia/Shanghai 时间命名：
`YYYY-MM-DD_HH-MM-SS-mmm`。结束时间在按键停止/自动停止时确定，不使用转换完成时间。
名称冲突追加序号，绝不覆盖已有采集。

记录器状态：IDLE → RECORDING → STOPPING → CONVERTING → IDLE。
保存状态另写 recording.json：recording / draining / converting / complete / raw_saved_export_failed。
转换先写 `.lerobot-<UUID>`，官方重新加载与校验通过后再原子重命名为 lerobot。
中断/失败不删除 raw；失败的转换临时目录保留用于排查。没有 complete 的数据不得宣称已验证成功。

## 11. 环境与代码入口

- 当前查看器继续使用现有 Python 和 rerun-sdk==0.34.1。
- 转换使用独立 Python >=3.12、lerobot==0.6.1、PyAV H.264 编码器；依赖见 requirements-lerobot.txt。
- converter_python=auto 优先项目根目录 `.venv-lerobot/bin/python`，再兼容应用包内环境，其次 `~/miniconda3/envs/py312/bin/python`，最后当前解释器；不自动安装/改动环境。
- 启动时实际导入 SDK、验证版本与编码器，失败会明确提示。

```bash
python3 /home/taoqiu/Ego_and_UMI_dataCollection/run_viewer.py

# 仅预览，恢复正常 Space 行为
python3 /home/taoqiu/Ego_and_UMI_dataCollection/run_viewer.py --no-recording

# 离线转换及校验：替换为实际采集目录
/home/taoqiu/miniconda3/envs/py312/bin/python /home/taoqiu/Ego_and_UMI_dataCollection/run_converter.py check
/home/taoqiu/miniconda3/envs/py312/bin/python /home/taoqiu/Ego_and_UMI_dataCollection/run_converter.py convert /path/to/session
/home/taoqiu/miniconda3/envs/py312/bin/python /home/taoqiu/Ego_and_UMI_dataCollection/run_converter.py validate /path/to/session/lerobot
```

使用官方 `LeRobotDataset.create → add_frame → save_episode → finalize`。finally 必须调用 finalize。
默认本地保存，不调用 push_to_hub。

## 12. 验收与真实验证边界

- 无损 RGB 的左右目、颜色、尺寸、分块偏移及 SHA256 往返正确。
- C++/Python 实际 IPC 协议通过两轮起止测试，收发帧数一致，无需相机或窗口。
- 原始设备时间、主机时间、帧号严格递增，位姿有限且四元数有效。
- 原点、T_cw 求逆、中点偏移、共同坐标、SLERP、四元数连续性、相对动作积分一致。
- 定位 epoch 改变、缺帧、长插值间隔不能跨越，错误保留原始数据。
- 真实调用官方 SDK 写入六个视频；全部视频解码帧数与 Parquet 行数一致。
- 重新加载首/中/末样本，校验 state/action/video 的 shape、有限值和 stats。
- 只选头部及关闭 action 的数据集也可以加载；已有输出目录不能覆盖。
- 原有可视化、模型、AprilGrid、初始化功能的回归测试通过。
- 三台真实设备的持续带宽、实际时间偏差与桌面全局 Space 仍须在本机桌面、连接相机后验收；离线测试不等于硬件验收。

六路 1280×1024 RGB @15fps 未压缩约 354 MB/s（21.2 GB/min）。开始前进行带 fsync 的短写盘预检，采集期间监测剩余空间；短预检不替代长时间硬件带宽测试。

## 参考资料

- [LeRobot v3 格式](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- [LeRobot 官方 API](https://huggingface.co/docs/lerobot/main/api/datasets)
- [LeRobot 0.6.1 源码与依赖](https://github.com/huggingface/lerobot/tree/v0.6.1)
- [XDG Global Shortcuts](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.GlobalShortcuts.html)
