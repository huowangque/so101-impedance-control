"""五轴定点控制。只计算电流和总线 PWM，不读写串口，不改变锁定的平衡点。"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arm import JOINTS
from current_feedback import CurrentFeedback
from current_tracking import fit
from first_connect import DEG_PER_COUNT
from gravity import GravityModel
from joint_control import CurrentPI, clamp
from simulate_control import MODEL

ROOT = Path(__file__).resolve().parents[1] / "runs"
BASE = ROOT / "upright_current"
DEG = DEG_PER_COUNT
TARGET = (-29.0, -43.0, -9.0)
HZ = 250
DT = 1 / HZ
ARM_AXES = (1, 2, 3)
# 俯仰轴单位为 N m/rad 和 N m s/rad。偏航及腕转以各自实测摩擦电流为尺度。
LIMITS = (40, 52, 48, 40, 40)
STS_PWM_FULL_SCALE = 1000
# 五轴定点电流环共用实测电流绝对值阈值，含接管、平衡、手推和切回。
FEEDBACK_TRIP_MA = 200.0
SPEED_GUARD_DPS = 26.0
CURRENT = (3.25, 10.0, 6.0, 3.25, 3.25)
NAMES = (
    "angle_deg",
    "reference_deg",
    "velocity",
    "gravity",
    "elastic",
    "return_assist",
    "request",
    "target_ma",
    "mean_ma",
    "command",
    "clipped",
)


@dataclass(frozen=True)
class Gains:
    stiffness: tuple = (12.0, 1.3, 2.0, 1.6, 12.0)
    damping: tuple = (0.80, 0.45, 0.27, 0.17, 0.80)
    assist: tuple = (0.90, 1.55, 0.80, 0.80, 0.85)
    delay: float = 0.23
    rise: float = 0.14
    soft_deg: float = 0.80
    wall: tuple = (20.0, 20.0, 9.0, 6.0, 20.0)
    pwm: tuple = LIMITS
    ma: tuple = CURRENT
    travel_deg: tuple | None = None  # 兼容历史记录，真机手推不按相对偏角停发。


@dataclass(frozen=True)
class ForearmGains:
    """水平推前臂。肩、肘分配同一任务力，另以肘角限制折叠自由度。"""

    stiffness_n_m: float = 52.0
    damping_ns_m: float = 10.0
    # 肩的刚度和阻尼完全由任务给出。偏航、腕转只用各自的摩擦电流尺度。
    stiffness: tuple = (12.0, 0.0, 4.0, 1.6, 12.0)
    damping: tuple = (0.80, 0.0, 0.27, 0.17, 0.80)
    friction_fraction: float = 0.65
    friction_scale_rad_s: float = 0.022
    return_fraction: float = 1.0
    pwm: tuple = LIMITS
    ma: tuple = CURRENT
    travel_deg: tuple | None = None


@dataclass(frozen=True)
class DitherGains(ForearmGains):
    """仅在定点附近叠加肩轴交替项。振幅指模型力矩请求，仍由电流环限幅。"""

    alternating_nm: float = 0.13
    half_steps: int = 12
    initial_sign: float = 1.0
    fade_deg: float = 1.6
    balance: float = 1.0


@dataclass(frozen=True)
class ReliefGains(DitherGains):
    """OutwardRelief 的已验证配置。PWM、电流和运动停止线沿用 run05。"""

    alternating_nm: float = 0.15
    half_steps: int = 14
    balance: float = 1.35
    fade_deg: float = 3.7
    return_nm: float = 0.145
    return_window_s: float = 1.65


JOINT_GAINS = Gains()


@dataclass(frozen=True)
class YieldGains(ReliefGains):
    """定点不动，前臂沿示意方向推出时减小水平刚度与阻尼。"""

    target_deg: tuple = (-30.75, -43.0, -9.0)
    moving_k: float = 12.0
    moving_b: float = 9.0
    full_restore_deg: float = 4.45
    recoil_ticks: int = 7


@dataclass(frozen=True)
class ContinuousGains(ReliefGains):
    """按实际运动方向连续改变水平弹簧阻尼，固定平衡点。"""

    target_deg: tuple = (-30.75, -43.0, -9.0)
    moving_k: float = 10.0
    moving_b: float = 7.5
    # run05/06 在峰值后均反向至少 12 格。只用于确认回弹，不用于停机。
    recoil_ticks: int = 12
    excursion_scale_deg: float = 6.5
    return_damping: float = 4.0


@dataclass(frozen=True)
class SofterGains(ContinuousGains):
    """仅缓和前臂已推出后继续向前时的弹簧项。"""

    soften_start_m: float = 0.010
    soften_width_m: float = 0.012
    soften_fraction: float = 0.30
    soften_speed_m_s: float = 0.012
    fast_push_m_s: float = 0.019


@dataclass(frozen=True)
class LowerDampingGains(SofterGains):
    """只在前臂已经向前让开且仍在继续移动时降低水平阻尼。"""

    target_deg: tuple = (-31.5, -43.0, -9.0)
    damping_reduction: float = 0.4
    damping_ramp_m: float = 0.004
    damping_scale_m: float = 0.021
    damping_speed_m_s: float = 0.070


@dataclass(frozen=True)
class WholeArmGains(ForearmGains):
    """各轴独立的弹簧阻尼。前臂点只测量，不做水平单方向控制。"""

    target_deg: tuple = (-46.0, -40.0, 40.0)
    stiffness: tuple = (19.0, 2.35, 3.15, 1.55, 19.0)
    damping: tuple = (3.6, 1.04, 0.63, 0.30, 3.6)
    spring_scale: tuple = (1.75, 0.285, 0.245, 0.12, 1.75)
    ma: tuple = (None,) * 5
    pwm: tuple = (None,) * 5
    stiffness_n_m: float = 0.0
    damping_ns_m: float = 0.0
    friction_fraction: float = 0.0
    return_fraction: float = 0.0
    idle_ticks: int = 1
    bidirectional: bool = True
    soft_elbow: bool = True
    refine_return: bool = True
    quick_return: bool = True


@dataclass(frozen=True)
class Run34Gains(WholeArmGains):
    """在 run33 实测版本上区分推开和回程，不缩放重力与电流反馈。"""

    outward_ratio: float = 0.50
    fast_motion_rad_s: tuple = (0.52, 0.90)
    return_ratio: tuple = (2.9, 3.20, 1.82, 2.35, 2.55)
    center_width_deg: tuple = (1.35, 2.8, 2.4, 2.0, 1.4)
    rolloff_rad_s: tuple = (0.36, 0.385, 0.405, 0.402, 0.39)
    yaw_roll_trim: float = 0.58
    elbow_coupled: float = 0.80
    reverse_damping_scale: float = 0.47
    reverse_ratio: float = 3.65


@dataclass(frozen=True)
class Run36Gains(Run34Gains):
    """沿用 run34 弯臂姿态，向外更轻，回程才对夹爪落点作精调。"""

    outward_ratio: float = 0.26
    return_ratio: tuple = (3.8, 4.7, 2.65, 3.2, 3.25)
    center_width_deg: tuple = (1.2, 2.6, 2.0, 1.7, 1.25)
    rolloff_rad_s: tuple = (0.42, 0.49, 0.48, 0.47, 0.43)
    reverse_ratio: float = 4.8
    reverse_damping_scale: float = 0.54
    elbow_coupled: float = 1.1
    trim_n: float = 0.15
    elbow_breakaway_nm: tuple = (0.240, 0.288)
    elbow_settle_nm: float = 0.38
    outbound_damping_nm: float = 0.15
    progressive_nm: tuple = (0.37, 0.26)
    bend_rad: tuple = (0.51, 0.35)
    onset_rad: tuple = (0.25, 0.12)


@dataclass(frozen=True)
class Run37Gains(Run36Gains):
    """只在向前推肩时拉长从轻到重的过渡，回程完全沿用 run36。"""

    forward_span_rad: tuple = (0.310, 0.625)
    blend_end_fraction: float = 0.20
    light_nm: float = 0.053


PROFILES = {
    "whole_arm_37": Run37Gains,
    "whole_arm_36": Run36Gains,
    "whole_arm_34": Run34Gains,
    "whole_arm": WholeArmGains,
    "joint": Gains,
    "forearm": ForearmGains,
    "balanced": DitherGains,
    "relief": ReliefGains,
    "yield": YieldGains,
    "continuous": ContinuousGains,
    "softer": SofterGains,
    "lower_damping": LowerDampingGains,
}


def target_angles(tuning):
    return getattr(tuning, "target_deg", TARGET)


def parameters():
    fits = json.loads((ROOT / "current_arm/bent.json").read_text())["fit"]
    source = json.loads((ROOT / "five_axes.json").read_text())
    gain = np.zeros(5)
    loss = np.zeros(5)
    for i, j in enumerate(JOINTS):
        if i in ARM_AXES:
            gain[i] = fits[j]["gain"]
            loss[i] = source[j]["fitted_friction_nm"]
        else:
            gain[i] = source[j]["friction_current_ma"]
            loss[i] = 1.0
    return gain, loss, fit()


class Inner:
    """同包驱动定向的电流 PI。换向等待驱动清零，误差只取已返回的同向样本。"""

    def __init__(self, i, factors, maximum):
        self.j = JOINTS[i]
        self.factors = factors
        self.maximum = STS_PWM_FULL_SCALE if maximum is None else maximum
        self.zero = 3
        self.prev = 0
        self.n = 0
        self.pi = CurrentPI(2.0, 100.0)
        self.filter = CurrentFeedback("load", 5, 8.0)

    def step(self, ref, t_ns, dt, load, ma):
        sign = (1 if ref > 0 else -1) if abs(ref) >= 0.015 else 0
        if not sign or self.prev * sign < 0 or (self.prev == 0 and (self.zero < 3 or load)):
            if self.prev:
                self.n = 0
                self.pi.integral = 0.0
                self.filter = CurrentFeedback("load", 5, 8.0)
            self.prev = 0
            self.zero += 1
            return 0, None
        self.zero = 0
        feed = min(self.maximum, 30.0 * math.sqrt(abs(ref) / self.factors[self.j, sign > 0]))
        measured = None
        error = 0.0
        if self.n >= 2:
            if sign * load <= 0:
                raise RuntimeError(f"{self.j} 反馈方向与驱动不符")
            measured = self.filter.update(t_ns, ma, load).mean_ma
            if self.n >= 3:
                error = (abs(ref) - abs(measured)) * 0.001
        # 五轴同时发出，最多每拍改变 0.5 个百分点，方向切换可立即归零。
        lo = max(1, abs(self.prev) - 5)
        hi = min(self.maximum, abs(self.prev) + 5)
        value, _ = self.pi.step(error, dt, lo * 0.001, hi * 0.001, bias=0.001 * feed)
        self.pi.integral = clamp(self.pi.integral, 0.007)
        self.prev = sign * round(value * 1000)
        self.n += 1
        return self.prev, measured


class JointSpeed:
    """用九帧实测时间戳拟合角速度，避免一拍增量从一格变两格放大噪声。"""

    def __init__(self):
        self.samples = deque(maxlen=9)

    def update(self, q_deg, stamp_ns):
        self.samples.append((stamp_ns, q_deg.copy()))
        if len(self.samples) < self.samples.maxlen:
            return None
        stamps, angles = zip(*self.samples)
        t = (np.asarray(stamps, dtype=np.int64) - stamp_ns) * 1e-9
        t -= t.mean()
        return (t @ (np.asarray(angles) - q_deg)) / (t @ t)

    @staticmethod
    def guard(fast, fit, loads):
        # 当前校准中，正驱动对应负关节力矩。没有反向驱动证据时也保留原判据。
        if fit is None:
            return fast
        braking = (np.asarray(loads) * fast > 0.0) & (fit * fast > 0.0)
        return np.where(braking | (abs(fit) > abs(fast)), fit, fast)


class Upright:
    """输入角度按模型正向；输出目标电流和 PWM 按驱动正向。三轴重力系数均为 1。"""

    def __init__(self, reference, *, tuning=JOINT_GAINS, calibration=None, gravity=None):
        self.gain, self.loss, factors = parameters() if calibration is None else calibration
        self.reference = np.array(reference, dtype=float, copy=True)
        self.reference.setflags(write=False)
        self.cfg = tuning
        self.gravity = gravity or GravityModel(MODEL)
        self.inner = [Inner(i, factors, tuning.pwm[i]) for i in range(5)]
        self.old = self.reference.copy()
        self.velocity = np.zeros(5)
        self.prev_t = None
        self.peak = np.zeros(5)
        self.timer = np.zeros(5)
        self.extra = np.zeros(5)
        self.g(self.reference)
        self.point = isinstance(tuning, ForearmGains)
        if self.point:
            self.x0 = self.gravity.forearm_coordinate()[0]
        self.task = {}
        self.tick = 0

    def g(self, q):
        return self.gravity.holding_torque_nm(dict(zip(JOINTS, q, strict=True)), gripper_deg=22.3)

    def outer(self, angles, t_ns):
        """外环只接收角度和时间戳。回放其他控制律时不把旧电流当成新指令的反馈。"""
        dt = DT if self.prev_t is None else (t_ns - self.prev_t) * 1e-9
        if not 0 < dt <= 0.008:
            raise RuntimeError(f"定点反馈间隔 {dt * 1000:.3f} ms")
        self.prev_t = t_ns
        q = np.asarray(angles, dtype=float)
        self.velocity += dt / (0.030 + dt) * (np.deg2rad(q - self.old) / dt - self.velocity)
        self.old = q.copy()
        gravity = self.g(q)
        c = self.cfg
        if self.point:
            x, js, je = self.gravity.forearm_coordinate()
            speed = js * self.velocity[1] + je * self.velocity[2]
            f = c.stiffness_n_m * (self.x0 - x) - c.damping_ns_m * speed
            self.task = {
                "x_m": x,
                "x0_m": self.x0,
                "vx_m_s": speed,
                "force_n": f,
                "js_m": js,
                "je_m": je,
            }
            feedback = np.deg2rad(self.reference - q) * c.stiffness - self.velocity * c.damping
            feedback[1] += js * f
            feedback[2] += je * f
            v = self.velocity[1]
            delta = q[1] - self.reference[1]
            # 仅在有实际反向运动时跟随摩擦方向。静止时间不参与补偿。
            inward = delta * v < 0
            fraction = c.return_fraction if inward else c.friction_fraction
            torque = fraction * self.loss[1] * math.tanh(v / c.friction_scale_rad_s)
            if inward:
                # 中心附近逐步撤掉摩擦补偿，避免单格抖动引发来回驱动。
                torque *= min(1.0, abs(delta) / 0.50)
            else:
                # 向外只能抵消部分阻力，不能主动带着手往外走。大偏移处退出补偿。
                weight = min(1.0, max(0.0, (4.0 - abs(delta)) / 1.5))
                torque = math.copysign(
                    min(abs(torque) * weight, max(0.0, -math.copysign(1.0, v) * feedback[1])), v
                )
            self.extra[1] = torque
            if isinstance(c, DitherGains) and c.alternating_nm:
                weight = min(1.0, max(0.0, (c.fade_deg - abs(delta)) / 0.6))
                sign = c.initial_sign * (1 - 2 * ((self.tick // c.half_steps) % 2))
                # 换向清零和斜率限制会削弱慢变项，只补重力及水平弹簧的慢变偏置。
                base = gravity["shoulder_lift"] + js * c.stiffness_n_m * (self.x0 - x)
                bias = clamp(c.balance * base, 0.045)
                self.extra[1] += weight * (sign * c.alternating_nm + bias)
                self.task.update(
                    dither_nm=weight * sign * c.alternating_nm, slow_correction_nm=weight * bias
                )
            self.tick += 1
            return dt, q, gravity, feedback

        # run02 的关节外环只用于原有方案及其逐帧复算。
        feedback = np.zeros(5)
        for i, j in enumerate(JOINTS):
            e = float(self.reference[i] - q[i])
            v = float(self.velocity[i])
            # 只沿平衡点方向补静摩擦。向外位移继续增大时撤掉补偿，越过中心不带旧状态。
            if abs(e) < 0.13 or e * self.peak[i] < 0:
                self.timer[i] = self.peak[i] = self.extra[i] = 0.0
            if abs(e) > abs(self.peak[i]) + 0.07:
                self.peak[i], self.timer[i] = e, 0.0
            else:
                self.timer[i] += dt
            returning = abs(self.peak[i]) - abs(e) > 0.15 and e * v > 0.0
            assist = (self.timer[i] >= c.delay or returning) and abs(e) > 0.13
            amount = min(1.0, max(0.0, (abs(e) - 0.13) / 0.30)) if assist else 0.0
            help_torque = math.copysign(amount * c.assist[i] * self.loss[i], e)
            tc = c.rise if abs(help_torque) > abs(self.extra[i]) else 0.024
            self.extra[i] += dt / (dt + tc) * (help_torque - self.extra[i])
            feedback[i] = (
                c.stiffness[i] * math.radians(e)
                - c.damping[i] * v
                + math.copysign(c.wall[i] * math.radians(max(0.0, abs(e) - c.soft_deg)), e)
            )
        return dt, q, gravity, feedback

    def step(self, angles, load, ma, t_ns):
        dt, q, gravity, feedback = self.outer(angles, t_ns)
        cmds = []
        data = {}
        c = self.cfg
        for i, j in enumerate(JOINTS):
            elastic, v = feedback[i], self.velocity[i]
            # 偏航和滚转的 elastic、extra、request 是相对各自摩擦尺度的比例。
            if i in ARM_AXES:
                requested = gravity[j] + elastic + self.extra[i]
                raw = -math.copysign((requested / self.gain[i]) ** 2, requested)
            else:
                requested = elastic + self.extra[i]
                raw = -requested * self.gain[i]
            # 直接跟踪反算电流的轴不加固定的 mA 截断。PWM 和反馈故障判据独立执行。
            target = float(raw) if c.ma[i] is None else clamp(float(raw), c.ma[i])
            cmd, seen = self.inner[i].step(target, t_ns, dt, load[i], ma[i])
            cmds.append(cmd)
            data[j] = (
                q[i],
                self.reference[i],
                v,
                gravity[j],
                elastic,
                self.extra[i],
                requested,
                target,
                seen,
                cmd,
                int(c.ma[i] is not None and abs(raw) > c.ma[i]),
            )
        return cmds, data
