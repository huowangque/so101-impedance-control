# SO-101 五轴关节阻抗控制与柔顺回位

[English](README.en.md) · [控制原理](docs/control.md) · [真机操作](docs/hardware.md) · [实测数据](runs/README.md)

手推 SO-101 的前臂，夹爪会随手移动。松手后，机械臂自动回到抬升时记录的平衡点。**run37** 在肩轴向前推开的中段逐渐增加回拉力度，保留了轻推起步和自动回正的手感。试推不限时，可连续重复。

**[下载 run37 真机试推视频](media/so101-run37-4k-mosaic.mp4)** · 4K 竖屏 MP4 · 22.75 秒 · 66.6 MB · 背景已打码，保留原声

![SO-101 在 MuJoCo 中从低位到弯臂位的过程，箭头标明前臂测点](docs/pose.png)

## 一次完整的真机试验

在同一台空载机械臂上，试推持续 **125.12 秒**。14 个偏移峰值后，夹爪都回到距平衡点 5 mm 以内，并保持至少 0.2 秒。下图仅展示手推阶段。

![上图为夹爪到平衡点的三维距离，下图为前臂标记点的前移量](runs/upright_current/run37/gripper_returns.png)

| 观测量 | run37 实测记录 |
|---|---:|
| 夹爪最大三维偏移 | 207.44 mm |
| 前臂标记点最大三维偏移 | 93.61 mm |
| 从峰值回到 10 mm 内的中位时间 | 0.922 s |
| 从峰值回到 5 mm 内的中位时间 | 1.156 s |
| 最后 0.2 秒的夹爪平均距离 | 0.61 mm |

夹爪位置由五轴编码器和 MuJoCo 运动学估算。没有独立测量手推力、离手时刻或夹爪绝对坐标。表中的时间从偏移峰值起算，末段距离只反映这次试验的相对回正表现。[逐次数据](runs/upright_current/run37/gripper_returns.json) · [参数](runs/upright_current/run37/selected.json) · [电流记录](runs/upright_current/run37/current_check.json)

## 快速复现

以下命令适用于 Linux 和 Python 3.11。只做回放和测试时无需机械臂、摄像头或串口权限。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./run_whole_arm.sh verify
./run_whole_arm.sh test -q
```

`verify` 先核对文件和参数，再用记录的反馈重新计算 **32,280 帧** 五轴控制指令，包括 31,280 帧手推。测试使用 Linux 伪终端模拟舵机总线。命令不带参数时默认执行 `verify`。

| 可选命令 | 输出 |
|---|---|
| `./run_whole_arm.sh simulate` | MuJoCo 空载及 ±1 N 前臂推力对照，写入 `artifacts/simulation.json` |
| `./run_whole_arm.sh preview` | 用随附的低位记录渲染姿态图，写入 `artifacts/pose.png` |
| `python tools/review_gripper_push.py runs/upright_current/run37` | 在 `artifacts/` 重新生成回正曲线和逐峰统计 |

## 真机入口

先阅读 [设备与标定说明](docs/hardware.md)。随附的零位、方向、摩擦和电流标定来自一台具体设备。真机模式需要显式指定串口，通过低位和路线检查后，由现场操作者点击 **START** 才会使能。第六轴夹爪电机保持释放。

## 代码导航

| 路径 | 作用 |
|---|---|
| [station_run37.py](controller/station_run37.py) | 入口、记录回放、离线模拟与现场启动 |
| [forearm_law.py](controller/forearm_law.py) | 五轴弹簧阻尼、摩擦补偿、前推过渡与末段修正 |
| [upright_control.py](controller/upright_control.py) | 250 Hz 控制循环参数、电流 PI 和 PWM 生成 |
| [upright_station.py](controller/upright_station.py) | 总线反馈、状态切换、现场窗口和记录 |
| [runs](runs/README.md) | 复现所需的样例标定、基准与实测记录 |
| [model](model/README.md) | MuJoCo 模型、网格、来源和许可 |
| [tests](tests/test_run37.py) | 虚拟串口和控制器回归测试 |

## 许可证

项目原创代码、文档和复现实验数据采用 [Apache License 2.0](LICENSE)。[SO-101 模型](model/) 保留上游许可和署名。4K 真机演示视频仅供观看，未纳入上述开源许可。详见[第三方来源与许可范围](THIRD_PARTY.md)。
