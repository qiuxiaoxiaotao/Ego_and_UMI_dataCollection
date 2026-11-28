---
title: "UMI 数据集格式与代码实现规范（LeRobot v3）"
aliases:
  - "UMI LeRobot Dataset Specification"
tags:
  - UMI
  - LeRobot
  - VIO
  - RGB
  - imitation-learning
status: implementation-ready
version: "1.1.0"
updated: 2026-08-16
---

# UMI 数据集格式与代码实现规范（LeRobot v3）

## 摘要

本文档定义一个面向机器人模仿学习研究的 UMI 数据集格式。数据集参考 LeRobotDataset v3 的组织方式，以 episode 为基本单元，只包含三类核心数据：

1. 经 VIO 算法估计并转换到 UMI TCP 坐标系的六自由度位姿；
2. 夹爪开合物理行程；
3. UMI 腕部 RGB 相机画面。

为了能直接用于 LeRobot、Diffusion Policy 等模仿学习代码，数据集将同步后的 UMI 位姿与夹爪行程写入 `observation.state`，将相邻时刻的相对末端运动与下一时刻夹爪目标写入 `action`，将 RGB 图像写入 `observation.images.rgb`。

本文档同时规定原始输入、时间同步、坐标系变换、动作生成、LeRobot v3 输出、校验规则、代码模块和验收标准，可直接交给 AI 继续完成 Python 代码。

---

## 1. 研究范围

### 1.1 必须实现的内容

| 模态 | 数据来源 | 最终用途 |
|---|---|---|
| VIO 位姿 | RGB/IMU 经既有 VIO 算法输出的位姿结果 | 构造 `observation.state` 和相对 `action` |
| 夹爪开合行程 | 电机磁编码器及夹爪标定关系 | 构造当前夹爪状态和下一帧夹爪目标 |
| RGB 图像 | UMI 腕部 RGB 相机 | 作为视觉观测输入 |

### 1.2 明确不包含的内容

本版本不实现以下模块：

- 触觉、红外、外部相机和原始 IMU 数据（深度自 v1.1.0 起为可选特征，见第 16 节）；
- 纯视觉、纯 IMU 或多种 VIO solver 的并行格式；
- DAQScore、马氏距离、高/中/低质量评级等轨迹评分；
- 客户、产品、交付、报价、授权、ROI、运营或其他商业字段；
- 云端发布、数据售卖、用户权限和业务管理功能；
- 机器人本体关节角、力矩和电流等与本数据采集目标无关的字段。

如后续研究需要增加新模态，应通过新的数据集版本扩展，不应改变本版本已有字段的含义和维度。

> **深度扩展（v1.1.0）**：深度数据已按此原则通过新版本扩展支持（可选，默认不启用），格式见第 16 节《深度数据（LeRobot v3，v1.1.0）》。

---

## 2. 设计基线

### 2.1 LeRobot 版本

目标格式为 **LeRobotDataset v3.0**。实现时建议固定经过测试的 LeRobot 版本，例如：

```text
lerobot>=0.6.1,<0.7
```

正式提交代码时还应把实际测试版本和 Git commit 写入 `requirements.txt` 或锁文件。不要手工拼装 LeRobot 内部生成的 episode 偏移、视频索引和统计文件，应通过 `LeRobotDataset.create()`、`add_frame()`、`save_episode()` 和 `finalize()` 生成。

LeRobot v3 的主要组织原则是：

- 低维逐帧数据写入 Parquet；
- RGB 图像编码为 MP4；
- 多个 episode 可以共享同一个 Parquet/MP4 shard；
- episode 边界由 `meta/episodes/` 中的元数据恢复，而不是由“一条 episode 一个文件”的文件名恢复。

### 2.2 基本数据单位

一次完整的人类示教定义为一个 episode：

\[
\mathcal{E}_i=\{s_t, I_t, a_t\}_{t=0}^{N_i-2}
\]

其中：

- \(s_t\) 为同步后的 UMI 位姿和夹爪状态；
- \(I_t\) 为当前 RGB 图像；
- \(a_t\) 为从 \(t\) 到 \(t+1\) 的相对末端动作及下一时刻夹爪目标；
- 原始同步序列若有 \(N_i\) 帧，最终写入 \(N_i-1\) 个训练样本，因为最后一帧没有下一时刻动作标签。

### 2.3 最终训练接口

每个 LeRobot 样本只暴露三个核心训练特征：

```text
observation.state       float32[8]
observation.images.rgb  video[H, W, 3]
action                  float32[7]
```

LeRobot 自动管理下列索引字段，不在业务代码中手工赋值：

```text
timestamp
frame_index
episode_index
index
task_index
```

---

## 3. 坐标系与单位

### 3.1 变换记号

统一使用 \(T^A_B\) 表示“把坐标系 \(B\) 中的点变换到坐标系 \(A\)”的齐次变换：

\[
T^A_B=
\begin{bmatrix}
R^A_B & p^A_B\\
0 & 1
\end{bmatrix}\in SE(3)
\]

定义以下坐标系：

| 符号 | 含义 |
|---|---|
| \(W\) | VIO 输出的世界坐标系 |
| \(C\) | VIO 相机坐标系 |
| \(TCP\) | UMI 夹爪工具中心点坐标系 |
| \(E\) | 当前 episode 的相对起始坐标系 |

### 3.2 VIO 位姿到 TCP 位姿

假设 VIO 输出相机位姿 \(T^W_C(t)\)，标定文件提供固定外参 \(T^C_{TCP}\)，则：

\[
T^W_{TCP}(t)=T^W_C(t)T^C_{TCP}
\]

为了消除每个 episode 的 VIO 世界原点差异，将第一帧作为 episode 原点：

\[
T^E_{TCP}(t)=\left(T^W_{TCP}(0)\right)^{-1}T^W_{TCP}(t)
\]

最终写入数据集的是 \(T^E_{TCP}(t)\)，而不是未经处理的 \(T^W_C(t)\)。因此每个 episode 的第一帧理论上满足：

\[
p_0=[0,0,0]^T,\qquad q_0=[0,0,0,1]
\]

### 3.3 数值约定

| 项目 | 约定 |
|---|---|
| 位置 | m |
| 夹爪开合宽度 | m |
| 时间 | s；原始时间戳为整数 ns |
| 旋转动作 | 旋转向量，rad |
| 四元数顺序 | `[qx, qy, qz, qw]` |
| 四元数代数 | Hamilton convention |
| 坐标系 | 右手系 |
| 图像通道顺序 | RGB |
| 图像内存布局 | `uint8[H, W, 3]` |

四元数写入前必须归一化。为消除 \(q\) 与 \(-q\) 的符号二义性，若相邻四元数满足：

\[
q_t^Tq_{t-1}<0
\]

则令 \(q_t\leftarrow-q_t\)。

---

## 4. 原始采集输入格式

以下目录是转换程序的输入暂存格式，不是最终 LeRobot 数据集目录：

```text
umi_raw/
  dataset.json
  calibration/
    camera_intrinsics.json
    camera_to_tcp.json
    gripper_calibration.json
  episodes/
    episode_000000/
      episode.json
      rgb.mp4
      rgb_timestamps.csv
      vio_pose.csv
      gripper.csv
    episode_000001/
      ...
```

### 4.1 `dataset.json`

```json
{
  "dataset_name": "umi_vio_rgb",
  "raw_format_version": "1.0.0",
  "target_fps": 30,
  "image_height": 480,
  "image_width": 640,
  "vio_pose_frame": "camera",
  "timestamp_unit": "ns"
}
```

### 4.2 `episode.json`

```json
{
  "episode_id": 0,
  "task": "pick up the object and place it in the target area",
  "source": "umi_handheld_demonstration",
  "start_timestamp_ns": 1786710000000000000,
  "end_timestamp_ns": 1786710012000000000
}
```

`task` 是研究任务的自然语言描述，也是调用 `LeRobotDataset.add_frame()` 时必须提供的 `task` 值。同一个 episode 内所有帧使用相同的 task。

### 4.3 `rgb_timestamps.csv`

```csv
frame_index,timestamp_ns
0,1786710000000000000
1,1786710000033333333
2,1786710000066666667
```

约束：

- `frame_index` 从 0 连续递增；
- 行数必须与 `rgb.mp4` 解码帧数一致；
- `timestamp_ns` 必须严格单调递增；
- RGB 是最终同步时间轴的主时钟。

### 4.4 `vio_pose.csv`

```csv
timestamp_ns,px_m,py_m,pz_m,qx,qy,qz,qw,tracking_status
1786710000005000000,0.102,0.031,0.445,0.001,0.002,0.003,0.999993,OK
1786710000038000000,0.104,0.031,0.446,0.002,0.003,0.004,0.999983,OK
```

约束：

- 位姿必须表示 `dataset.json` 中声明的坐标系，默认是 \(T^W_C\)；
- `tracking_status` 的允许值为 `OK`、`RELOCALIZED`、`LOST`、`INVALID`；
- 只有能由有效 VIO 样本插值得到的 RGB 帧才能进入最终数据集；
- `LOST` 和 `INVALID` 样本不能参与插值。

### 4.5 `gripper.csv`

推荐直接保存物理宽度，同时保留编码器值用于追溯：

```csv
timestamp_ns,encoder_count,width_m
1786710000002000000,1024,0.0342
1786710000035000000,1031,0.0348
```

若采集系统只提供 `encoder_count`，转换程序必须根据 `gripper_calibration.json` 计算 `width_m`，不得直接把编码器计数写入 `observation.state`。

### 4.6 标定文件

`camera_to_tcp.json`：

```json
{
  "transform": "T_camera_tcp",
  "translation_m": [0.0, 0.0, 0.085],
  "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
  "calibration_id": "cam_tcp_20260814"
}
```

`gripper_calibration.json`：

```json
{
  "calibration_id": "gripper_20260814",
  "encoder_min": 120,
  "encoder_max": 3920,
  "width_min_m": 0.0,
  "width_max_m": 0.085,
  "mapping": "linear"
}
```

线性映射为：

\[
w=w_{min}+\frac{c-c_{min}}{c_{max}-c_{min}}(w_{max}-w_{min})
\]

其中 \(c\) 为编码器计数。超出标定区间时默认判为异常，不允许静默外推；是否裁剪必须由显式配置控制。

---

## 5. 时间同步方案

### 5.1 统一时间轴

RGB 帧时间戳 \(t_k^{rgb}\) 作为主时间轴。对每个 RGB 帧：

1. 在有效 VIO 样本中寻找包围 \(t_k^{rgb}\) 的前后两个时间戳；
2. 位置使用线性插值，姿态使用 SLERP；
3. 夹爪宽度使用线性插值；
4. 任一数据流无法在容差内完成插值时，丢弃该 RGB 帧；
5. 只把完成三路同步的帧编码到最终视频。

### 5.2 插值

位置和夹爪宽度的插值系数为：

\[
\alpha=\frac{t-t_0}{t_1-t_0}
\]

\[
p(t)=(1-\alpha)p_0+\alpha p_1
\]

\[
w(t)=(1-\alpha)w_0+\alpha w_1
\]

旋转使用：

\[
q(t)=\operatorname{SLERP}(q_0,q_1,\alpha)
\]

禁止直接对四元数四个分量做普通线性插值后不归一化。

### 5.3 默认同步阈值

```yaml
target_fps: 30
max_vio_bracket_gap_ms: 40
max_gripper_bracket_gap_ms: 40
min_episode_frames_after_sync: 16
```

这些值必须写入配置文件并可由命令行覆盖。同步程序同时输出每个 episode 的以下统计量：

```text
raw_rgb_frames
synced_frames
dropped_rgb_frames
drop_ratio
max_vio_bracket_gap_ms
max_gripper_bracket_gap_ms
```

若 `drop_ratio > 0.10`，默认拒绝整个 episode；可通过配置调整，但不能只打印警告后继续写入。

### 5.4 LeRobot 时间戳

LeRobot 的逐帧 `timestamp` 由 `frame_index / fps` 表示均匀训练时间轴。传感器的原始纳秒时间戳用于同步和审计，不直接替换 LeRobot 内部时间戳。每个 episode 的起止原始时间和同步统计写入 `meta/umi/episode_diagnostics.parquet`。

---

## 6. 状态与动作表示

### 6.1 `observation.state`

状态向量定义为：

\[
s_t=
[
x_t,y_t,z_t,
q_{x,t},q_{y,t},q_{z,t},q_{w,t},
w_t
]^T\in\mathbb{R}^8
\]

字段顺序不可变：

| 索引 | 名称 | 单位 | 含义 |
|---:|---|---|---|
| 0 | `tcp_x_m` | m | episode 坐标系下 TCP x |
| 1 | `tcp_y_m` | m | episode 坐标系下 TCP y |
| 2 | `tcp_z_m` | m | episode 坐标系下 TCP z |
| 3 | `tcp_qx` | 1 | TCP 四元数 x |
| 4 | `tcp_qy` | 1 | TCP 四元数 y |
| 5 | `tcp_qz` | 1 | TCP 四元数 z |
| 6 | `tcp_qw` | 1 | TCP 四元数 w |
| 7 | `gripper_width_m` | m | 两指之间的物理开合宽度 |

### 6.2 `action`

从相邻位姿计算相对变换：

\[
\Delta T_t=left(T^E_{TCP}(t)\right)^{-1}T^E_{TCP}(t+1)
\]

设 \(\Delta p_t\) 为 \(\Delta T_t\) 的平移部分，\(\Delta r_t=\operatorname{Log}(\Delta R_t)\) 为旋转向量，则：

\[
a_t=
[
\Delta x_t,\Delta y_t,\Delta z_t,
\Delta r_{x,t},\Delta r_{y,t},\Delta r_{z,t},
w_{t+1}
]^T\in\mathbb{R}^7
\]

字段顺序不可变：

| 索引 | 名称 | 单位 | 含义 |
|---:|---|---|---|
| 0 | `delta_x_m` | m | 当前 TCP 坐标系下相对位移 x |
| 1 | `delta_y_m` | m | 当前 TCP 坐标系下相对位移 y |
| 2 | `delta_z_m` | m | 当前 TCP 坐标系下相对位移 z |
| 3 | `delta_rx_rad` | rad | 相对旋转向量 x |
| 4 | `delta_ry_rad` | rad | 相对旋转向量 y |
| 5 | `delta_rz_rad` | rad | 相对旋转向量 z |
| 6 | `target_gripper_width_m` | m | 下一时刻夹爪目标宽度 |

该 `action` 是离线从 UMI 示教轨迹派生出的学习标签，不是采集时发送给机器人的控制指令。部署时必须由执行器适配层把 6 维相对 TCP 动作和夹爪目标宽度转换为具体机器人控制命令。

部署侧还必须复用同一状态定义：在每次 rollout 开始时记录机器人初始 TCP 位姿，并把机器人当前 TCP 位姿转换为相对该初始位姿的 `observation.state`。不得在训练时使用 episode 相对位姿、部署时却输入机器人基座坐标系下的绝对位姿。

### 6.3 最后一帧处理

禁止给最后一帧填充全零动作或复制上一帧动作。对同步后长度为 \(N\) 的 episode：

- 用第 0 到第 \(N-2\) 帧作为观测；
- 用第 1 到第 \(N-1\) 帧构造动作目标；
- 最终 Parquet 行数和最终 RGB 视频帧数均为 \(N-1\)。

---

## 7. LeRobot v3 输出目录

```text
umi_lerobot_dataset/
  meta/
    info.json
    stats.json
    tasks.parquet
    episodes/
      chunk-000/
        file-000.parquet
    umi/
      dataset_config.json
      camera_intrinsics.json
      camera_to_tcp.json
      gripper_calibration.json
      episode_diagnostics.parquet
      conversion_report.json
  data/
    chunk-000/
      file-000.parquet
  videos/
    observation.images.rgb/
      chunk-000/
        file-000.mp4
  README.md
```

说明：

- `meta/info.json`、`meta/stats.json`、`meta/tasks.parquet`、`meta/episodes/`、`data/` 和 `videos/` 由 LeRobot API 生成；
- `meta/umi/` 是本项目的研究复现附加信息，不参与模型训练；
- 不得采用旧版的 `episode_000000.parquet` 和 `episode_000000.mp4` 一 episode 一文件结构；
- 不得在 Parquet 中手工保存 MP4 路径，LeRobot 根据 `info.json` 和 episode 元数据定位视频。

---

## 8. LeRobot feature schema

创建数据集时使用以下 schema。`H`、`W` 由配置给出，并要求整个数据集保持一致。

```python
STATE_NAMES = [
    "tcp_x_m",
    "tcp_y_m",
    "tcp_z_m",
    "tcp_qx",
    "tcp_qy",
    "tcp_qz",
    "tcp_qw",
    "gripper_width_m",
]

ACTION_NAMES = [
    "delta_x_m",
    "delta_y_m",
    "delta_z_m",
    "delta_rx_rad",
    "delta_ry_rad",
    "delta_rz_rad",
    "target_gripper_width_m",
]

features = {
    "observation.state": {
        "dtype": "float32",
        "shape": (8,),
        "names": STATE_NAMES,
    },
    "action": {
        "dtype": "float32",
        "shape": (7,),
        "names": ACTION_NAMES,
    },
    "observation.images.rgb": {
        "dtype": "video",
        "shape": (H, W, 3),
        "names": ["height", "width", "channel"],
    },
}
```

`info.json` 的路径模板应由当前 LeRobot 版本生成，预期形式为：

```json
{
  "codebase_version": "v3.0",
  "robot_type": "umi_handheld",
  "fps": 30,
  "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
  "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
}
```

不要用这段 JSON 覆盖 LeRobot 生成的完整 `info.json`；它只用于说明关键约定。

---

## 9. 转换流程

### 9.1 总体流程

```mermaid
flowchart TD
    A["读取原始 episode"] --> B["校验时间戳与标定"]
    B --> C["以 RGB 时间轴同步 VIO 和夹爪"]
    C --> D["Camera 位姿转换为 TCP 位姿"]
    D --> E["相对第一帧重定位"]
    E --> F["生成 state 和 action"]
    F --> G["写入 LeRobot episode"]
    G --> H["finalize 与全量校验"]
```

### 9.2 伪代码

```python
from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset.create(
    repo_id=repo_id,
    root=output_root,
    fps=config.target_fps,
    robot_type="umi_handheld",
    features=features,
    use_videos=True,
)

for episode_path in sorted_episode_paths:
    raw = load_raw_episode(episode_path)
    validate_raw_episode(raw, calibration, config)

    synced = synchronize_to_rgb(raw, config)
    tcp_poses = camera_pose_to_tcp(synced.vio_poses, calibration.T_camera_tcp)
    episode_poses = rebase_to_first_pose(tcp_poses)

    states = build_states(episode_poses, synced.gripper_width_m)
    actions = build_relative_actions(episode_poses, synced.gripper_width_m)

    # 先完成整个 episode 的校验，再调用 add_frame，避免写入半个 episode。
    validate_processed_episode(states, actions, synced.rgb_frames[:-1], config)

    for k in range(len(actions)):
        dataset.add_frame(
            {
                "observation.state": states[k].astype("float32"),
                "action": actions[k].astype("float32"),
                "observation.images.rgb": synced.rgb_frames[k],
                "task": raw.task,
            }
        )

    dataset.save_episode()
    append_episode_diagnostics(...)

dataset.finalize()
validate_lerobot_dataset(output_root)
```

必须使用 `try/finally` 保证已创建的数据集最终调用 `finalize()`。如果在写入一个 episode 之前发现异常，应直接跳过或终止；不要依赖清空已写视频缓存来修复失败 episode。

---

## 10. 配置文件

建议使用 YAML：

```yaml
format_version: "1.0.0"
repo_id: "local/umi_vio_rgb"
robot_type: "umi_handheld"
target_fps: 30

image:
  width: 640
  height: 480
  input_color: "BGR"
  output_color: "RGB"

sync:
  max_vio_bracket_gap_ms: 40
  max_gripper_bracket_gap_ms: 40
  max_drop_ratio: 0.10
  min_episode_frames_after_sync: 16

pose:
  source_frame: "camera"
  output_frame: "episode_tcp"
  quaternion_order: "xyzw"
  rebase_to_first_frame: true

gripper:
  output_unit: "m"
  allow_clipping: false

validation:
  quaternion_norm_tolerance: 0.001
  max_translation_step_m: 0.15
  max_rotation_step_rad: 0.785398
  strict: true
```

`max_translation_step_m` 和 `max_rotation_step_rad` 是异常检测阈值，不是对轨迹进行裁剪的阈值。超过阈值时应报告 episode、frame 和实际数值。

---

## 11. 代码工程结构

```text
umi_lerobot_converter/
  pyproject.toml
  README.md
  configs/
    default.yaml
  src/umi_lerobot/
    __init__.py
    config.py
    raw_schema.py
    calibration.py
    synchronization.py
    pose.py
    action.py
    converter.py
    diagnostics.py
    validation.py
    cli.py
  tests/
    test_synchronization.py
    test_pose_transform.py
    test_quaternion_continuity.py
    test_action_generation.py
    test_gripper_calibration.py
    test_end_to_end_tiny_dataset.py
```

### 11.1 核心函数签名

```python
def interpolate_vio_pose(
    query_t_ns: int,
    vio_t_ns: np.ndarray,
    positions_m: np.ndarray,
    quaternions_xyzw: np.ndarray,
    max_bracket_gap_ns: int,
) -> tuple[np.ndarray, np.ndarray]: ...

def interpolate_gripper_width(
    query_t_ns: int,
    gripper_t_ns: np.ndarray,
    widths_m: np.ndarray,
    max_bracket_gap_ns: int,
) -> float: ...

def camera_pose_to_tcp(
    T_world_camera: np.ndarray,
    T_camera_tcp: np.ndarray,
) -> np.ndarray: ...

def rebase_to_first_pose(T_world_tcp: np.ndarray) -> np.ndarray: ...

def build_state(
    T_episode_tcp: np.ndarray,
    gripper_width_m: float,
) -> np.ndarray: ...

def build_action(
    T_episode_tcp_t: np.ndarray,
    T_episode_tcp_next: np.ndarray,
    gripper_width_next_m: float,
) -> np.ndarray: ...

def convert_dataset(
    input_root: Path,
    output_root: Path,
    config: ConverterConfig,
) -> ConversionReport: ...
```

### 11.2 命令行接口

```bash
umi-lerobot convert \
  --input /path/to/umi_raw \
  --output /path/to/umi_lerobot_dataset \
  --config configs/default.yaml \
  --repo-id local/umi_vio_rgb

umi-lerobot validate \
  --dataset /path/to/umi_lerobot_dataset \
  --strict
```

默认禁止覆盖已存在的输出目录。只有显式传入 `--overwrite` 时才允许重新生成，而且实现应先写入临时目录，校验成功后再原子替换目标目录。

---

## 12. 校验规则

### 12.1 原始数据校验

- 三路时间戳均严格单调递增；
- RGB 时间戳数量等于视频解码帧数；
- VIO 数值均为有限数；
- 有效 VIO 四元数范数满足 \(|\|q\|-1|\le10^{-3}\)；
- `camera_to_tcp.json` 可转换为合法 \(SE(3)\) 矩阵；
- 夹爪宽度位于标定物理范围内；
- episode task 非空；
- 同步后帧数不少于配置阈值。

### 12.2 处理后数据校验

- `state.shape == (N-1, 8)`；
- `action.shape == (N-1, 7)`；
- `rgb_frame_count == N-1`；
- 全部数组为有限值；
- 所有 state 四元数已归一化并保持符号连续；
- 第一帧 TCP 位姿接近单位变换；
- 相对动作重新积分后应与下一帧位姿一致；
- 夹爪当前宽度和目标宽度均在标定范围内；
- RGB 为 `np.uint8`、`HWC`、三通道 RGB，且分辨率固定。

### 12.3 LeRobot 输出校验

转换完成后必须：

1. 使用 `LeRobotDataset(repo_id=..., root=...)` 重新加载本地数据集；
2. 随机读取至少首、中、末三个样本；
3. 校验三个核心 key 存在且 shape 正确；
4. 校验每个 episode 的 Parquet 行数与对应视频帧数一致；
5. 校验 `meta/info.json` 中总帧数、episode 数和 task 数与实际一致；
6. 校验 `meta/stats.json` 已生成且数值有限；
7. 生成机器可读的 `meta/umi/conversion_report.json`，列出成功、跳过和失败的 episode。

---

## 13. 单元测试要求

至少实现以下测试：

| 测试 | 必须验证的内容 |
|---|---|
| VIO 插值 | 位置线性插值、姿态 SLERP、阈值拒绝 |
| 四元数连续性 | 输入 `q,-q,q` 后输出符号连续 |
| 外参变换 | `T_world_camera @ T_camera_tcp` 结果正确 |
| episode 重定位 | 第一帧为单位变换，其余相对位姿正确 |
| 动作生成 | `inv(T_t) @ T_{t+1}` 的平移和旋转向量正确 |
| 夹爪标定 | 编码器最小/最大/中点映射正确 |
| 异常输入 | 非单调时间、NaN、无效四元数会报错 |
| 端到端 | 生成至少 2 个 episode 的微型 LeRobot v3 数据集并能重新加载 |

端到端测试必须真实调用 `save_episode()` 和 `finalize()`，不能只 mock LeRobot API。

---

## 14. 代码验收标准

满足以下全部条件才视为实现完成：

- 能从本文第 4 章的原始目录生成本文第 7 章的 LeRobot v3 目录；
- 输出只包含 VIO/TCP 位姿、夹爪宽度和单路 RGB 对应的训练特征；
- `observation.state` 严格为 8 维，`action` 严格为 7 维；
- 坐标系、单位、四元数顺序和动作方向与本文一致；
- 最后一帧不会被填充伪造动作；
- 不会把无效 VIO 帧或超出同步阈值的帧写入数据集；
- 每个 episode 在写入前已完成全量校验；
- 转换结束一定调用 `finalize()`；
- 输出能被当前固定版本的 `LeRobotDataset` 重新加载；
- 单元测试全部通过，并输出转换诊断报告；
- README 中给出安装、转换、校验和最小加载示例；
- 代码中没有触觉、红外、商业字段或 DAQScore 等超出本版本范围的占位实现（深度自 v1.1.0 起为受支持特征，见第 16 节）。

---

## 15. 可直接发给 AI 的代码任务

```text
请严格按照《UMI 数据集格式与代码实现规范（LeRobot v3）》实现一个 Python 3.11 项目。

目标：把 UMI 原始 episode 转换成可由 LeRobotDataset v3 直接加载的数据集。核心数据只有：
1. VIO 相机位姿，经固定外参转换为 TCP 位姿并相对 episode 第一帧重定位；
2. 夹爪物理开合宽度，单位 m；
3. 单路腕部 RGB 图像。

必须实现：
- CSV/JSON/MP4 原始数据读取；
- 以 RGB 时间戳为主时钟的 VIO SLERP/位置线性插值与夹爪线性插值；
- Camera 到 TCP 的外参变换；
- observation.state[8] 和相对 action[7] 的生成；
- LeRobotDataset.create/add_frame/save_episode/finalize 写入；
- meta/umi/ 下的标定、配置与 episode 诊断文件；
- convert 和 validate 两个 CLI；
- 全部校验、异常报告和单元测试；
- 一个能生成微型假数据并完成端到端转换的示例。

约束：
- 使用配置文件，不要硬编码相机分辨率、FPS、标定值或同步阈值；
- 不要手工生成 LeRobot 的 info/stats/tasks/episodes 内部元数据；
- 不要给最后一帧伪造 action；
- 不要静默裁剪、外推或跳过错误；所有跳过都要写入 meta/umi/conversion_report.json；
- 默认不能覆盖已有输出目录；
- 不实现触觉、深度、红外、原始 IMU、DAQScore 或任何商业模块；
- 所有 ndarray 的 dtype、shape、单位和四元数顺序必须与规范一致；
- 先给出项目文件树和实现计划，再逐文件编写完整代码，最后运行测试并修复到全部通过。
```

---

## 16. 深度数据（LeRobot v3 扩展，v1.1.0）

本节是 v1.0.0 的扩展：v1.0.0 明确不包含深度（§1.2），v1.1.0 起可选支持一路与 RGB 对齐的深度图。**新增 `observation.images.depth` 特征，不改变 v1.0.0 已有字段（`observation.state`、`action`、`observation.images.rgb`）的任何含义与维度。**

### 16.1 特征声明（schema）

深度与 RGB 一样是 `observation.images` 下的一个**扁平点号键**（不是嵌套字典）：

```python
features = {
    # ... 原有 observation.state / action / observation.images.rgb ...
    "observation.images.depth": {
        "dtype": "float32",
        "shape": (H, W, 1),
        "names": ["height", "width", "channel"],
    },
}
```

并在该特征的 `info` / video info 里标记 `is_depth_map: true`，LeRobot 据此走深度专用编码与读取路径：

```json
{ "is_depth_map": true }
```

### 16.2 物理存储与编码

LeRobot v3 的深度**默认以视频存储**（与 RGB 同用 `use_videos=True`），但使用深度专用编码器 `DepthEncoderConfig`：

| 项 | RGB | 深度 |
|---|---|---|
| 编码器 | `RGBEncoderConfig`（通常 libx264 / libx264rgb） | `DepthEncoderConfig` |
| 视频编码 | H.264 / AV1 等 | HEVC Main 12（`vcodec="hevc"`） |
| 像素格式 | yuv / rgb | 12-bit 灰度 `gray12le` |
| 有无损 | 有损 | 无损（`x265-params lossless=1`） |
| 量化 | — | 浮点米 → 12-bit（0..4095）log/线性量化 |
| 通道数 | 3 | 1 |

默认量化参数（可在 video info 覆盖）：

```text
depth_min=0.01 m
depth_max=10.0 m
shift=3.5 m
use_log=true          # true=log 量化；false=线性
DEPTH_QUANT_BITS=12   # 对应 0..4095
```

> **与 LeRobot v2.x 的区别**：v2.x 深度是「16-bit PNG / TIFF 逐帧字节串塞进 Parquet」；v3.0 改用 12-bit 无损视频。本项目目标为 v3.0，**不采用** v2 的 PNG-in-Parquet 方案。

### 16.3 单位

- 源端（DROID / D405）深度为 **米（float32）**。
- LeRobot 读回默认单位是 **毫米（mm）**（`DEFAULT_DEPTH_UNIT="mm"`）；可用 `depth_output_unit="m"` 改为米。
- 建议：采集与转换全程用米，写入时由 LeRobot 量化，读回时按需选择 `m` 或 `mm`。

### 16.4 目录位置

```text
videos/observation.images.depth/
  chunk-000/
    file-000.mp4
```

（若改用逐帧 TIFF 模式则位于 `images/observation.images.depth/episode-{episode_index:06d}/frame-{frame_index:06d}.tiff`；本项目默认视频模式。）

### 16.5 相机内参

深度与 RGB 来自同一相机、逐像素对齐（`rs.align(color)` 后同尺寸 resize），**复用 RGB 内参，无需单独深度内参**。内参按本项目约定记录在 `meta/umi/camera_intrinsics.json`（第 7 节），不写在 `dataset_info.json`（那是 LeRobot v2.x 的约定）。

### 16.6 时间同步

深度帧与 RGB 帧必须**帧同步**，并以 RGB 时间轴为主时钟（第 5 节）。深度为稠密流（约 30fps），按最近 RGB 帧对齐（或与 VIO 位姿同法做线性插值）。

### 16.7 无效值处理

- 源端无效深度（RealSense 无数据）为 0；转换时须把 `depth<=0` 掩码为无效（NaN 或配置的哨兵），并在校验中报告无效像素比例。
- 超出量化范围（`<depth_min` 或 `>depth_max`）的值须裁剪或显式标记，禁止静默外推。

### 16.8 采集与转换链路（摘要）

1. 发布端逐帧发布 `/vio/depth`（32FC1，单位米）。
2. 采集端订阅并落盘原始深度（与 RGB 同帧率、同时间戳）。
3. 转换端按 RGB 主时钟对齐，写入 `observation.images.depth`（`add_frame`），由 LeRobot 完成深度视频编码。
4. 校验端检查深度 shape / 有限性 / 范围 / 无效掩码。

### 16.9 与 RGB 数据对比

| 对比项 | RGB | 深度 |
|---|---|---|
| 通道 | 3（R,G,B） | 1 |
| 存储 | 视频（有损） | 视频（HEVC Main12，12-bit 无损） |
| 单位 | 亮度 0–255 | 物理距离（源米，读回默认 mm） |
| 读回形状 | (H,W,3) uint8 | (H,W,1) float32 |
| 内参 | camera_intrinsics.json | 同 RGB（对齐复用） |

---

## 参考资料

1. Hugging Face, [LeRobotDataset v3.0 官方格式说明](https://huggingface.co/docs/lerobot/lerobot-dataset-v3).
2. Hugging Face, [LeRobot Datasets API](https://huggingface.co/docs/lerobot/main/api/datasets).
3. Hugging Face, [LeRobot 官方代码仓库](https://github.com/huggingface/lerobot).
