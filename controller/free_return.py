"""无人接触的五轴回位。位置模式制造初始偏移，回程全程用固定平衡点。"""

from dataclasses import dataclass, replace

import numpy as np

import fixed_point as fp
import upright_control as uc
from forearm_law import SofterReach
from identify_joint import move_angles

RUN17_BLEND = (0.013, 0.015)
# (完全回到近端弹簧的距离，过渡宽度)，米。仅缩短回程减力区。
BLEND = (0.003, 0.006)
TUNING = uc.LowerDampingGains(target_deg=(-43.0, -43.0, -9.0), alternating_nm=0.0, balance=0.0)
DURATION = 6
OFFSET_DEG = 18.0
OFFSET = round(OFFSET_DEG / uc.DEG)
# 按 run20 的同帧驱动与电流拟合估计，原始请求第 99 百分位对应 9.01%、5.37%。
RETURN_PWM = (40, 91, 60, 40, 40)
RETURN_TUNING = replace(
    TUNING,
    target_deg=(-45.5, -43.0, -9.0),
    pwm=RETURN_PWM,
    ma=(uc.CURRENT[0], None, None, *uc.CURRENT[3:]),
)


@dataclass(frozen=True)
class Trial:
    source: str
    tuning: uc.LowerDampingGains
    stroke_deg: float
    seconds: int
    nominal_mm: int
    torque_current: bool = False
    slow_friction: float = 0.0

    @property
    def anchor(self):
        return uc.BASE / self.source / "inspect_after.json"

    def outbound(self):
        ramp = [round(x / uc.DEG) for x in move_angles(0, self.stroke_deg, fp.HZ, 4.0)]
        return [np.array([0, n, 0, 0, 0]) for n in ramp + [ramp[-1]] * fp.HZ]


SHORT = Trial("run17", TUNING, OFFSET_DEG, DURATION, 65)
WIDE = Trial("run21", RETURN_TUNING, 23.6, 9, 83, True, 1.0)
TEN_CM = replace(WIDE, source="run22", stroke_deg=28.25, nominal_mm=100)
TRIALS = {str(p.nominal_mm): p for p in (SHORT, WIDE, TEN_CM)}


class FreeReturn(SofterReach):
    """无手推试验。保持原五轴电流环，回程大偏差区把肩轴回拉力矩和速度反馈分开。"""

    def __init__(
        self,
        ref,
        start,
        *,
        calibration=None,
        gravity=None,
        blend=BLEND,
        torque_current=False,
        slow_friction=0.0,
    ):
        super().__init__(
            ref,
            tuning=RETURN_TUNING if torque_current else TUNING,
            calibration=calibration,
            gravity=gravity,
        )
        # 切换前已停稳。用接管实测角初始化差分，不能把初始偏差当作一拍的速度。
        self.old = np.array(start, dtype=float, copy=True)
        self.return_blend_m = blend
        self.slow_friction = slow_friction

    def outer(self, angles, t_ns):
        dt, q, g, fb = super().outer(angles, t_ns)
        x = self.task["x_m"] - self.task["x0_m"]
        end, width = self.return_blend_m
        w = self.smooth((x - end) / width)
        for i, restoring in (
            (1, -0.285 - 1.25 * self.velocity[1]),
            (
                2,
                self.cfg.stiffness[2] * np.deg2rad(self.reference[2] - q[2])
                - self.cfg.damping[2] * self.velocity[2]
                - 0.018,
            ),
        ):
            fb[i] += w * (restoring - fb[i] - self.extra[i])
        # run21 在 12 mm 附近停滞。用辨识的肩轴摩擦矩补慢速段，靠近中心平滑退出。
        if self.slow_friction:
            region = self.smooth((x - 0.003) / 0.005) * self.smooth((0.030 - x) / 0.012)
            slow = 1.0 / (1.0 + (self.velocity[1] / 0.085) ** 2)
            self.extra[1] -= self.slow_friction * self.loss[1] * region * slow
        return dt, q, g, fb


def valid_commands(commands, *, torque_current=False):
    limits = RETURN_PWM if torque_current else uc.LIMITS
    return len(commands) == 5 and all(
        type(u) is int and abs(u) <= limit for u, limit in zip(commands, limits, strict=True)
    )


def corridor(q, ref, start):
    # 只校验无人接触的单程运动。若运动反向离开起始位置，不继续施加驱动。
    excess = np.maximum(q - np.maximum(ref, start), np.minimum(ref, start) - q)
    if max(excess) >= 2.0:
        raise RuntimeError("五轴偏离自动回位路线")


def metrics(angles, ref):
    from upright_report import RETURN_TOLERANCE_MM, position_track

    distance = np.linalg.norm(position_track(angles, ref, forearm=True), axis=1)
    end = float(np.mean(distance[-uc.HZ // 5 :]))
    return {
        "initial_mm": float(distance[0]),
        "final_mm": end,
        "within_10mm": end <= RETURN_TOLERANCE_MM,
        "current_frames": len(angles),
    }
