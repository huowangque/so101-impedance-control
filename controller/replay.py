"""用于单轴离线辨识的虚拟时钟和位置观测。"""

import arm


class Clock:
    """模拟主机的单调时钟。sleep 直接推进纳秒计数，所以回放无需等候真实时间。"""

    def __init__(self, epoch_ns):
        self.now = epoch_ns

    def monotonic_ns(self):
        return self.now

    def monotonic(self):
        return self.now / 1e9

    def sleep(self, seconds):
        self.now += round(seconds * 1e9)


class ReplayArm:
    """供 arm.stream 使用的机械臂替身。每发送一条轨迹指令，就切换到对应的仿真读数。"""
    def __init__(self, clock, observations):
        self.clock = clock
        self.observations = observations
        self.bus = self  # 采集程序通过 robot.bus 读取关节寄存器。
        self.enabled = False
        self.sample = -1  # 使能前的保持指令不占用轨迹采样点。

    def sync_read(self, register, joints, **kwargs):
        if list(joints) != list(arm.JOINTS):
            raise ValueError("回放仅支持五个轨迹关节")
        self.clock.sleep(0.0002)
        if register == "Operating_Mode":
            return dict.fromkeys(joints, 0)
        if register == "Present_Position":
            return self.observations[max(0, self.sample)]
        raise ValueError(f"未知寄存器 {register}")

    def enable_torque(self, joints):
        self.enabled = True

    def disable_torque(self, joints, **kwargs):
        self.enabled = False

    def send_action(self, action):
        if set(action) != {j + ".pos" for j in arm.JOINTS}:
            raise ValueError("指令的关节集合与计划不符")
        self.clock.sleep(0.0001)
        if self.enabled:
            self.sample += 1
        return dict(action)
