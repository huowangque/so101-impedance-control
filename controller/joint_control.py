"""SO-101 的单关节电流内环和可选的关节阻抗外环。每个受控关节维护一份状态。"""

from __future__ import annotations

import math
from dataclasses import dataclass

from arm import JOINTS, finite
from current_feedback import CurrentFeedback
from servo_io import JointState


@dataclass(frozen=True)
class MotorConfig:
    """电流与 PWM 的方向都以模型关节正向为准，单独标定，和编码器方向分开。"""

    nm_per_a: float
    current_zero_ma: float
    current_sign: int
    pwm_sign: int
    kp_duty_per_a: float
    ki_duty_per_as: float
    max_current_a: float
    trip_current_a: float
    max_duty: float
    current_source: str = "register"
    current_window: int = 1
    current_max_gap_ms: float = 20.

    def __post_init__(self):
        if any(isinstance(v, bool) or not math.isfinite(v)
               for k, v in vars(self).items() if k != "current_source"):
            raise ValueError("电机参数必须是有限数值")
        if self.current_sign not in (-1, 1) or self.pwm_sign not in (-1, 1):
            raise ValueError("电流和 PWM 方向必须为 +1 或 -1")
        if self.nm_per_a <= 0 or self.kp_duty_per_a <= 0 or self.ki_duty_per_as < 0:
            raise ValueError("力矩系数和比例增益须为正，积分增益须非负")
        if not 0 < self.max_current_a < self.trip_current_a or not 0 < self.max_duty <= 1:
            raise ValueError("需要 0 < 目标电流上限 < 停机电流，且占空比上限在 (0, 1] 内")


@dataclass(frozen=True)
class Impedance:
    """围绕固定的平衡角，附加虚拟弹簧与阻尼力矩。"""

    reference_deg: float
    stiffness_nm_per_rad: float
    damping_nms_per_rad: float

    def __post_init__(self):
        finite(self.reference_deg)
        if finite(self.stiffness_nm_per_rad) < 0 or finite(self.damping_nms_per_rad) < 0:
            raise ValueError("刚度和阻尼须非负")

    def correction_nm(self, angle_deg: float, speed_rad_s: float) -> float:
        error_rad = math.radians(self.reference_deg - angle_deg)
        return self.stiffness_nm_per_rad * error_rad - self.damping_nms_per_rad * speed_rad_s


@dataclass(frozen=True)
class ControlSample:
    """本拍测量对应上一个控制区间。duty 是下一条待量化的舵机指令。"""

    angle_deg: float
    speed_rad_s: float
    feedforward_nm: float
    requested_nm: float
    target_a: float
    current_a: float
    estimated_nm: float
    duty: float
    current_limited: bool
    pwm_limited: bool
    instant_current_a: float
    current_samples: int
    current_age_ms: float


def midpoint_ns(interval: tuple[int, int]) -> int:
    return (interval[0] + interval[1]) // 2


def clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


class CurrentPI:
    """误差以 A、周期以 s、PWM 以占空比表示。支持前馈和每拍的输出边界。"""

    def __init__(self, kp, ki):
        self.kp, self.ki = kp, ki
        self.integral = 0.

    def step(self, error_a, dt_s, lower, upper, *, bias=0.):
        candidate = self.integral + self.ki * error_a * dt_s
        raw = bias + self.kp * error_a + candidate
        duty = max(lower, min(upper, raw))
        if (raw - duty) * error_a <= 0:
            self.integral = candidate
        return duty, duty != raw


class JointController:
    """一次 step 使用同一份编码器、电流快照，计算该关节的 PWM 占空比。"""

    def __init__(self, joint: str, motor: MotorConfig, impedance: Impedance | None = None):
        if joint not in JOINTS:
            raise ValueError(f"未知的臂关节 {joint!r}")
        self.joint = joint
        self.motor = motor
        self.impedance = impedance
        self._sense = CurrentFeedback(motor.current_source, motor.current_window, motor.current_max_gap_ms)
        self._previous_state = None
        self._speed_rad_s = 0.0
        self._pi = CurrentPI(motor.kp_duty_per_a, motor.ki_duty_per_as)

    def step(self, state: JointState, feedforward_nm: float) -> ControlSample:
        """直接给总力矩，或在阻抗模式下给当前位置的重力补偿力矩。"""
        if state.model_deg is None:
            raise ValueError("控制需要五轴编码器到模型角的映射")
        angle_deg = finite(state.model_deg[self.joint])
        motor = self.motor
        raw_ma = finite(state.current_ma[self.joint])
        if abs(raw_ma) >= 1000 * motor.trip_current_a:
            raise RuntimeError(f"{self.joint} 实测电流 {raw_ma/1000:.3f} A 达到停机阈值")

        # 按各寄存器的实际读取中点计时。首拍没有差分或积分。
        current_dt_s = 0.0
        previous = self._previous_state
        if previous is not None:
            position_dt_s = (
                midpoint_ns(state.position_read_ns) - midpoint_ns(previous.position_read_ns)
            ) * 1e-9
            current_dt_s = (
                midpoint_ns(state.current_read_ns) - midpoint_ns(previous.current_read_ns)
            ) * 1e-9
            if position_dt_s <= 0 or current_dt_s <= 0:
                raise ValueError("编码器和电流时间戳必须分别递增")

        # load 源先恢复驱动方向，再减去该坐标下标定的零偏。模型方向只乘一次。
        load = None if state.load is None else state.load[self.joint]
        reading = self._sense.update(midpoint_ns(state.current_read_ns), raw_ma, load)
        if reading.instant_ma is None:
            raise RuntimeError(f"{self.joint} 电流非零但驱动方向未知")
        instant_a = motor.current_sign * (reading.instant_ma - motor.current_zero_ma) / 1000.
        if abs(instant_a) >= motor.trip_current_a:
            raise RuntimeError(f"{self.joint} 校正电流 {instant_a:.3f} A 达到停机阈值")
        current_a = motor.current_sign * (reading.mean_ma - motor.current_zero_ma) / 1000.
        if previous is not None:
            difference_rad = math.radians(angle_deg - previous.model_deg[self.joint])
            # 30 ms 一阶低通，减轻编码器量化对阻尼项的影响。
            alpha = position_dt_s / (0.030 + position_dt_s)
            self._speed_rad_s += alpha * (difference_rad / position_dt_s - self._speed_rad_s)

        requested_nm = finite(feedforward_nm)
        if self.impedance is not None:
            requested_nm += self.impedance.correction_nm(angle_deg, self._speed_rad_s)

        # 将近似输出力矩换为电流目标，PI 直接闭合在校正后的电流上。
        requested_a = requested_nm / motor.nm_per_a
        target_a = clamp(requested_a, motor.max_current_a)
        error_a = target_a - current_a
        duty, limited = self._pi.step(error_a, current_dt_s, -motor.max_duty, motor.max_duty)
        self._previous_state = state
        return ControlSample(
            angle_deg=angle_deg, speed_rad_s=self._speed_rad_s, feedforward_nm=feedforward_nm,
            requested_nm=requested_nm, target_a=target_a, current_a=current_a,
            estimated_nm=motor.nm_per_a * current_a, duty=motor.pwm_sign * duty,
            current_limited=target_a != requested_a, pwm_limited=limited,
            instant_current_a=instant_a, current_samples=reading.samples, current_age_ms=reading.age_ms,
        )
