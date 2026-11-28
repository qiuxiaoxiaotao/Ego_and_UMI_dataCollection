# Ego and UMI Data Collection

头部 + 左右手双目鱼眼相机的 VIO、Rerun 显示、全局空格采集及 LeRobot v3 回放。
这是独立复制的项目：应用、相机参数、模型、词袋及改造版 ORB_SLAM3 均在本目录内。
原项目没有改动。Python/系统依赖沿用本机环境，不复制 Conda 环境。

## 启动

```bash
python3 /home/taoqiu/Ego_and_UMI_dataCollection/run_viewer.py
```
```bash
python3 /home/taoqiu/Ego_and_UMI_dataCollection/run_viewer.py --replay /path/to/capture
python3 /home/taoqiu/Ego_and_UMI_dataCollection/run_viewer.py --no-recording
python3 /home/taoqiu/Ego_and_UMI_dataCollection/scripts/check_environment.py
```

## 使用规则

1.从任意工作目录运行这个绝对路径都可以，原来的包内入口也保留。
2.面板选择采集或回放模式，采集支持任选 1～3 台相机，将 SN 与角色绑定，然后点击continue进入初始化，如果要重新选择相机点击左下角第二个按钮，如果要刷新可用相机点击左下角第一个按钮。
3.初始化预览为每台一行，左侧特征点、右侧地图，初始化设备时候与标定板保持适当距离，使大部分标定板处于鱼眼相机畸变较小的视野部分，所有已选设备初始化成功才进入 Rerun。
4.实时显示中按全局空格开始/结束一段采集，不需要先点击终端。转换完成后可再次采集。
5.回放模式不打开相机、不启动 VIO、不注册采集快捷键。
6.注意：两个项目可以分别启动使用；请勿同时将同一相机绑定在同一个角色；结束采集不会结束 VIO；退出程序会清理本程序启动的 VIO。录制文件仍默认保存在用户主目录。

## 目录

- `run_viewer.py`：采集/回放统一入口。
- `run_converter.py`：离线转换器入口，使用独立 LeRobot Python 环境。
- `ego_umi_DC/`：Python 应用、四份运行配置、原生通信桥、URDF 模型、测试；保留包名以兼容现有导入。
- `camera_parameters/`：专门存放相机标定参数，当前包含 s200032 / s200085 / s200086。
- `ORB_SLAM3-Cyperstereo/`：改造版 VIO 和相机驱动源码、词袋及本机可执行程序；未带 ROS 示例和历史数据。
- `scripts/`：本机环境检查和原生程序重新构建。
- `docs/`：数据格式、迁移说明、验证记录和历史参考文档。

## 配置

| 文件 | 内容 |
| --- | --- |
| `ego_umi_DC/config.yaml` | 设备默认配置、预设起点、模型显示、上肢红线、最近 5 秒轨迹 |
| `ego_umi_DC/startup.yaml` | 本项目 VIO、词袋、`camera_parameters` 目录、初始化就绪条件 |
| `ego_umi_DC/recording.yaml` | 保存位置、15 fps、转换环境、同步与完整性阈值 |
| `ego_umi_DC/replay.yaml` | LeRobot/raw 回放来源、内存及本项目独立缓存目录 |

相对路径以配置文件所在目录解析；不要按终端工作目录理解。
当前预设起点为头部 `[0,0,0]`、左手 `[-0.25,0.30,-0.331]`、右手 `[0.25,0.30,-0.331]` 米。
所有相机朝前俯视 20°，后续运动来自各自 VIO。AprilGrid 定位代码保留但默认关闭。
短暂失跟保持最后姿态和颜色，同地图恢复继续；地图重建/替换后冻结并变灰，重新启动才能恢复。
夹爪轨迹参考点为双目镜头连线中心；红色上肢是估计示意，不是采集到的人体关节数据。
只显示最近 5 秒轨迹，不裁减采集数据。进行中的采集遇到无效位姿会停止，不能跨失跟伪造连续数据。

## 相机参数

将新的 ORB_SLAM3 格式参数放到 `camera_parameters/cyperstereo_sn_<SN>.yaml`，选择相应 SN 时自动关联。
也可以在面板手动选参数文件。本程序不在启动时自动转换任意 Kalibr YAML。
搬迁时原样保留三个已使用参数文件，未更改内外参、左右眼关系或帧率。
YAML 中 `Camera.width/height` 保留原有历史值；当前设备驱动按硬件 profile 输出每目 1280×1024，VIO 目标 15 fps。
不要仅因为这两个字段仍为 752×480 就修改内参；标定调整应另行核对实物和原始标定。

## 数据与环境

每次采集以结束时间单独建文件夹，包含无压缩 RGB/位姿 `raw/`、采集元信息及转换后的 `lerobot/`。
LeRobot 包版本为 0.6.1，数据格式为 v3.0。导出 MP4 有损，未压缩像素保留在 raw 中。
三设备 state 为 21 维、视频 6 路；可选手部 action 为 12 维相邻帧运动，不包含真实夹爪开度或控制命令。
详见 `docs/UMI_LeRobot_v3_数据格式与代码实现规范.md`。

当前电脑可沿用已安装环境。新机器需分别准备：

- Python 查看器依赖：`requirements.txt`，包含 `rerun-sdk==0.34.1`、NumPy、OpenCV、ZeroMQ、PyYAML、PyArrow；另需 Tkinter。
- 独立 Python >=3.12 转换环境：`requirements-lerobot.txt`，包含 `lerobot==0.6.1` 和 PyAV H.264 编码依赖。
- Rerun Viewer 0.34.1、FFmpeg >=5.1；Linux X11/XWayland、OpenGL/Pangolin 支持初始化预览。
- 全局空格：X11 使用 libX11；Wayland 需要支持 GlobalShortcuts 的桌面门户及系统 Python dbus/gi。

转换环境 `auto` 优先查项目根目录 `.venv-lerobot/bin/python`，然后兼容包内环境、本机 `~/miniconda3/envs/py312/bin/python`，最后当前 Python。
如使用其他环境，在 `recording.yaml` 设置 `converter_python`。不自动安装或修改现有 Python 环境。

## 重新构建 VIO

本副本附带本机重新编译的程序和本地 DBoW2/g2o 库。运行时通过 `$ORIGIN` 查找同项目的库，无须原项目目录。
换电脑、CPU 或系统库版本后应重新编译。依赖包括 CMake、C++14、OpenCV 开发库、Eigen、Pangolin/OpenGL/X11、ZeroMQ、Boost serialization 和 OpenSSL。

```bash
bash /home/taoqiu/Ego_and_UMI_dataCollection/scripts/build_native.sh
```

默认并行 4 任务，可用 `BUILD_JOBS=2` 降低构建内存占用。
不要复制旧目录的 CMakeCache.txt；构建脚本从本项目源码配置生成。
保留原生源码及第三方自带许可证，见 `ORB_SLAM3-Cyperstereo/LICENSE` 和各依赖目录。

## 验证

```bash
cd /home/taoqiu/Ego_and_UMI_dataCollection
python3 scripts/run_tests.py
```

默认测试不打开相机。`EGO_TEST_X11=1` 可启用需要桌面/OpenGL 的原生窗口嵌入测试。
本次实际验证范围见 `docs/VALIDATION.md`；环境检查不能替代真实运动下的三相机 VIO 初始化。
