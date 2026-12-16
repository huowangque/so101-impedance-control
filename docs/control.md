# run37 的控制过程

[返回项目首页](../README.md) · [实测参数](../runs/upright_current/run37/selected.json)

## 从起升到回正

| 阶段 | 设备动作 | 代码 |
|---|---|---|
| 低位检查 | 读取六轴状态，检查姿态稳定性、模型行程与自碰撞 | [station_run37.py](../controller/station_run37.py)、[upright_route.py](../controller/upright_route.py) |
| 起升 | 前五轴以位置模式由低位缓慢抬至弯臂位 | [fixed_point.py](../controller/fixed_point.py) |
| 接管 | 从实测角记录平衡点。先验证一次无接触电流控制与切回，再进行第二次接管和静稳检查 | [upright_station.py](../controller/upright_station.py) |
| PUSH | 以 250 Hz 读取五轴状态，计算每轴驱动。推开和回正使用同一组参考角与夹爪目标 | [forearm_law.py](../controller/forearm_law.py) |
| 退出 | END 后按实测角接回位置模式。操作者确认 LOWER 和 RELEASE | [upright_station.py](../controller/upright_station.py) |

## 每一拍的计算

1. [反馈解码](../controller/current_feedback.py) 区分电流原始值、负载方向和模型关节正方向。该台设备的闭环估计按同包驱动方向给电流幅值定向，换向时重新建立有效采样窗口。
2. [重力与运动学](../controller/gravity.py) 在当前关节角计算静态重力矩和固定爪参考点 `gripperframe` 的坐标。控制器保存初始参考角与初始夹爪坐标，推开后不会重置目标。
3. [外环](../controller/forearm_law.py) 根据各关节的位置偏差和速度计算非线性弹簧与阻尼。Run34 区分向外和回程，Run36 在距离缩小后用夹爪偏差辅助末段回正，Run37 调整肩轴前推时的软硬过渡。受推期间允许夹爪偏移。控制器根据运动反馈判断回程，没有额外的松手按钮。
4. [内环](../controller/upright_control.py) 把三个俯仰轴的重力、弹性和补偿需求换算为电流目标。底座与腕旋转按辨识得到的摩擦电流尺度换算，缺少独立的绝对力矩标定。电流 PI 配合前馈，经总线发送 PWM 指令。

## 前推过渡的变化

run37 只在肩轴向前偏转且仍在向外运动时改变回拉增量。普通前推时，中段的斜率近似恒定，两端平滑过渡。快速推出时按本次向外速度峰值衔接原曲线，反向时清除这个速度记录。回正过程继续使用 run36 的计算方式。

实测控制周期的中位数为 4.00 ms，99 分位为 4.07 ms，最大值为 6.25 ms，统计范围是第二次接管。控制周期与机械响应时间是两个不同的量。

## 如何读图

夹爪三维距离取当前坐标减去固定目标后的欧氏范数。前臂标记点在肘至腕连线的 63% 处，曲线下半部分显示该点的水平前移量。两个测点的位移不同，前臂的水平前移量也不同于它的三维距离。图中回正统计只使用 PUSH 阶段，排除了收臂过程。详细判据见[数据说明](../runs/README.md)。
