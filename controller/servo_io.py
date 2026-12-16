"""SO-101 底层接口。CLI 读取状态，位置和 PWM 写入由上层程序显式调用。"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from current_feedback import (
    CURRENT_REVERSE_BIT, CURRENT_MA_PER_COUNT, PWM_REVERSE_BIT, decode_current_ma,
)

from arm import (
    JOINTS,
    action,
    check_delta,
    finite,
    load_mapping,
    make_robot,
    positive,
    read_position,
    servo_angle_limit_deg,
    to_model,
    to_servo,
)


POSITION_MODE = 0
PWM_MODE = 2
PWM_COUNTS_PER_DUTY = 1000
PHASE_WITHOUT_CURRENT = 1 << 5


@dataclass(frozen=True)
class JointState:
    """原生寄存器快照。load 仅在与电流同包读取时提供。时间为单调时钟 ns。"""

    servo_deg: dict[str, float]
    model_deg: dict[str, float] | None
    current_raw: dict[str, int]
    current_ma: dict[str, float]
    position_read_ns: tuple[int, int]
    current_read_ns: tuple[int, int]
    load: dict[str, int] | None = None


class SO101IO:
    """使用调用方已连接、已标定的 SO101Follower，也可注入模拟总线。"""

    def __init__(self, robot, mapping=None, *, clock_ns=time.monotonic_ns):
        self.robot = robot
        self.bus = robot.bus
        self.mapping = mapping
        self._clock_ns = clock_ns

    def read_state(self) -> JointState:
        """支持连续寄存器的串口后端一次读完，其他后端分别记录两次请求的时间。"""
        position_start = self._clock_ns()
        load = None
        if hasattr(self.bus, "read_sts_feedback"):
            frames = self.bus.read_sts_feedback()
            position_end = current_end = self._clock_ns()
            current_start = position_start
            servo_deg = self.bus.feedback_angles(frames)
            raw = {j: f.current_raw for j, f in frames.items()}
            load = {j: f.load for j, f in frames.items()}
        else:
            servo_deg = read_position(self.bus)
            position_end = self._clock_ns()
            current_start = self._clock_ns()
            raw = self.bus.sync_read("Present_Current", list(JOINTS), normalize=False, num_retry=2)
            current_end = self._clock_ns()

        current_raw = {joint: raw[joint] for joint in JOINTS}
        current_ma = {joint: decode_current_ma(value) for joint, value in current_raw.items()}
        model_deg = to_model(servo_deg, self.mapping) if self.mapping is not None else None
        return JointState(servo_deg, model_deg, current_raw, current_ma,
                          (position_start, position_end), (current_start, current_end), load)

    def read_diagnostics(self) -> dict:
        """读取各轴工作模式、扭矩开关、电压、温度与状态字。用于低频诊断。"""
        registers = {
            "operating_mode": "Operating_Mode",
            "torque_enable": "Torque_Enable",
            "voltage_decivolt": "Present_Voltage",
            "temperature_c": "Present_Temperature",
            "status_raw": "Status",
            "phase_raw": "Phase",
        }
        start_ns = self._clock_ns()
        readings = {}
        for field, register in registers.items():
            readings[field] = self.bus.sync_read(register, list(JOINTS), normalize=False, num_retry=2)
        end_ns = self._clock_ns()
        return {
            "read_ns": (start_ns, end_ns),
            "joints": {
                joint: {
                    **{field: values[joint] for field, values in readings.items()},
                    "current_feedback_configured": not bool(readings["phase_raw"][joint] & PHASE_WITHOUT_CURRENT),
                }
                for joint in JOINTS
            },
        }

    def write_position(self, model_deg: dict[str, float], *, max_delta_deg: float) -> dict[str, float]:
        """在位置模式下发送五轴模型角，返回 LeRobot 接受的目标角（度）。

        max_delta_deg 限制目标与本次实测角的最大差。周期调度和速度限制由调用方负责。
        """
        if self.mapping is None or set(model_deg) != set(JOINTS):
            raise ValueError("需要标定映射和五个关节的模型目标角")
        max_delta_deg = positive(max_delta_deg)
        target_deg = to_servo({joint: finite(model_deg[joint]) for joint in JOINTS}, self.mapping)
        for joint in JOINTS:
            limit_deg = servo_angle_limit_deg(self.robot, joint)
            if abs(target_deg[joint]) > limit_deg:
                raise ValueError(f"{joint} 目标超过标定行程 ±{limit_deg:.2f}°")

        modes = self.bus.sync_read("Operating_Mode", list(JOINTS), normalize=False, num_retry=2)
        for joint in JOINTS:
            if modes[joint] != POSITION_MODE:
                raise ValueError(f"{joint} 当前不是位置模式")
        measured_deg = read_position(self.bus)
        check_delta(target_deg, measured_deg, max_delta_deg, "目标与当前角度偏差")
        return to_model(action(self.robot, target_deg), self.mapping)

    def write_pwm(self, joint: str, duty: float, *, max_abs_duty: float) -> float:
        """向已处于 PWM 模式的单轴发送舵机坐标下的占空比，返回实际量化值。

        duty 为比例，例如 0.05 表示 5%。调用方负责使能、限时和停机。
        """
        if joint not in JOINTS:
            raise ValueError(f"未知的 SO-101 关节 {joint!r}")
        duty = finite(duty)
        max_abs_duty = positive(max_abs_duty)
        if max_abs_duty > 1 or abs(duty) > max_abs_duty:
            raise ValueError("PWM 占空比超出本次试验上限")

        # 向零取整，避免量化后的输出超过调用方设定的上限。
        counts = int(duty * PWM_COUNTS_PER_DUTY)
        mode = self.bus.read("Operating_Mode", joint, normalize=False, num_retry=2)
        if mode != PWM_MODE:
            raise ValueError(f"{joint} 当前不是 PWM 模式（2）")
        if counts and self.bus.read("Torque_Enable", joint, normalize=False, num_retry=2) != 1:
            raise ValueError(f"{joint} 尚未使能驱动，拒绝写入非零 PWM")

        raw = abs(counts)
        if counts < 0:
            raw |= PWM_REVERSE_BIT
        # STS3215 在模式 2 使用地址 44/45。LeRobot 将该原始寄存器命名为 Goal_Time。
        self.bus.write("Goal_Time", joint, raw, normalize=False)
        return counts / PWM_COUNTS_PER_DUTY


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    read = commands.add_parser("read", help="读取反馈及舵机状态")
    read.add_argument("--port", required=True, help="从臂串口")
    read.add_argument("--id", required=True, help="已有标定对应的 follower ID")
    read.add_argument("--calibration-dir", type=Path, help="已有 LeRobot 标定目录")
    read.add_argument("--mapping", type=Path, help="舵机角与模型角的映射 JSON")
    args = parser.parse_args()

    try:
        mapping = load_mapping(args.mapping) if args.mapping else None
        robot = make_robot(args)
        # 直接连接总线。SO101Follower.connect() 还会配置模式和控制参数。
        robot.bus.connect()
        try:
            if not robot.bus.is_calibrated:
                raise ValueError("舵机与所选 ID 的标定文件不一致")
            io = SO101IO(robot, mapping)
            result = {"state": asdict(io.read_state()), "diagnostics": io.read_diagnostics()}
            print(json.dumps(result, ensure_ascii=False, indent=2))
        finally:
            robot.bus.disconnect(disable_torque=False)
    except (ValueError, KeyError, RuntimeError, OSError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
