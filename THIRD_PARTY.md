# 第三方来源与许可范围

## 项目代码、文档和试验数据

本项目的原创代码、文档和用于复现结果的实验数据采用 [Apache License 2.0](LICENSE)。这包括控制器、启动脚本、分析工具、测试，以及 `runs/` 中的标定、试验记录和统计结果。

## 机械臂模型

[model/](model) 包含 TheRobotStudio [SO-ARM100 项目的 SO-101 仿真模型](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101) 在本实验工程中使用的 MJCF 场景与网格。随附的 [Apache License 2.0](model/LICENSE)、[引用信息](model/CITATION.cff) 和 [上游说明](model/UPSTREAM.md) 保留在模型目录中。上游说明还列出了 CAD 转换工具和电机参数参考来源。

## 软件及接口

Python 依赖和实验版本列于 [requirements.txt](requirements.txt)。仓库不包含这些库的安装包。底层实现参考了 [飞特 STS 寄存器表](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/) 和 [LeRobot SOFollower 接口](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/robots/so_follower/so_follower.py)。run37 主入口使用 rustypot。历史代码中的可选 LeRobot 接口独立于主入口。

## 演示视频

[4K 真机演示视频](media/so101-run37-4k-mosaic.mp4)（含音轨）仅供观看，不在项目的 Apache License 2.0 授权范围内。
