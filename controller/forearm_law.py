"""前臂阻抗的回位与向外减力控制律。真机、虚拟总线、模拟和回放共用。"""

import math
from dataclasses import replace

import numpy as np

import upright_control as uc


class ReturnStudy(uc.Upright):
    """按实际回弹格数识别返回。实测停滞时仍有两格往返，重推四格退出回位辅助。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.normal = self.cfg
        self.back = replace(self.cfg, fade_deg=2.55)
        self.farthest = 0.0
        self.closest = None
        self.previous = 0.0

    def outer(self, angles, t_ns):
        e = angles[1] - self.reference[1]
        a = abs(e)
        if e * self.previous < 0 or a <= 2.01 * uc.DEG:
            self.closest = None
            self.farthest = 0.0
        if self.closest is not None:
            self.closest = min(self.closest, a)
            if a - self.closest > 3.99 * uc.DEG:
                self.closest = None
                self.farthest = a
        self.farthest = max(a, self.farthest)
        if (
            self.farthest >= 1.6
            and self.farthest - a >= (getattr(self.cfg, "recoil_ticks", 5) - 0.01) * uc.DEG
            and self.closest is None
        ):
            self.closest = a
        self.previous = e
        self.cfg = self.back if self.closest is not None else self.normal
        return super().outer(angles, t_ns)


class SlipRecovery(ReturnStudy):
    """检测到回弹后短时补偿指向中心的摩擦。"""

    amplitude = 0.13
    window = 1.65

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.budget = 0.0
        self.back = replace(self.normal, alternating_nm=0.0)

    def outer(self, angles, t_ns):
        dt, q, g, feedback = super().outer(angles, t_ns)
        delta = q[1] - self.reference[1]
        self.return_active = False
        if self.closest is not None and self.budget < self.window:
            self.budget += dt
            a = abs(delta)
            fade = min(1.0, max(0.0, (a - 0.18) / 0.48), max(0.0, (2.65 - a) / 0.45))
            if fade > 0:
                value = max(abs(self.extra[1]), self.amplitude * fade)
                self.return_active = value > abs(self.extra[1])
                self.extra[1] = -math.copysign(value, delta)
        return dt, q, g, feedback


class ShapedRecovery(SlipRecovery):
    """把起动微动和离开中心后的幅值分开，以免换向死区抵消回复力。"""

    amplitude = 0.145
    ease_outward = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.center = self.normal

    def outer(self, angles, t_ns):
        departure = abs(angles[1] - self.reference[1])
        w = min(1.0, max(0.0, (departure - 0.60) / 0.95))
        slow_bias = 0.5
        if self.ease_outward and (angles[1] - self.reference[1]) * self.velocity[1] > 0.0:
            # 只卸掉换向修正中的一部分。用前一拍的滤波速度，未调用接触力或撤力时刻。
            slow_bias -= 0.45 * min(1.0, abs(self.velocity[1]) / 0.055)
        self.normal = replace(
            self.center,
            alternating_nm=(1 - w) * self.center.alternating_nm + w * 0.09,
            balance=(1 - w) * self.center.balance + w * slow_bias,
            fade_deg=3.7,
        )
        return super().outer(angles, t_ns)


class OutwardRelief(ShapedRecovery):
    ease_outward = True

    def __init__(self, reference, *, tuning=None, **kwargs):
        if tuning is None:
            tuning = uc.ReliefGains()
        super().__init__(reference, tuning=tuning, **kwargs)
        if isinstance(tuning, uc.ReliefGains):
            self.amplitude = tuning.return_nm
            self.window = tuning.return_window_s

    def outer(self, angles, t_ns):
        feedback = super().outer(angles, t_ns)
        # 回位阶段停用交替项，将零值与日志中的缺测区分开。
        self.task.setdefault("dither_nm", 0.0)
        self.task.setdefault("slow_correction_nm", 0.0)
        self.task.update(
            recoil_detected=int(self.closest is not None),
            return_active=int(self.return_active),
            return_elapsed_s=self.budget,
        )
        return feedback


class ReserveReturn(OutwardRelief):
    """保留 run06 的识别和时限。微动退出后用剩余力矩补偿，不再要求先回到 2.65°。"""

    reserve_limit_nm = 0.224  # 按现用拟合约 7.8 mA，低于肩轴的 10 mA 目标上限

    def outer(self, angles, t_ns):
        result = super().outer(angles, t_ns)
        _, q, g, feedback = result
        delta = q[1] - self.reference[1]
        a = abs(delta)
        # 沿用原有回弹计时，不延长窗口。额外补偿只填补原请求到上限之间的空缺。
        if self.closest is not None and self.budget <= self.window and 0.18 < a < 6.0:
            sign = math.copysign(1.0, delta)
            base = g["shoulder_lift"] + feedback[1]
            room = max(0.0, self.reserve_limit_nm + sign * base)
            fade = min(1.0, (a - 0.18) / 0.48, (6.0 - a) / 1.0)
            request = min(room, self.amplitude * fade)
            if request > 0 and request > -sign * self.extra[1]:
                self.extra[1] = -sign * request
                self.return_active = True
                self.task["return_active"] = 1
        return result


class ForwardYield(ReserveReturn):
    """复算 run07 的向前减力逻辑。"""

    def blend(self, a, nominal):
        w = 0.0
        if self.closest is None and 0.18 < a < nominal.full_restore_deg:
            distance = min(1.0, (a - 0.18) / 0.50, (nominal.full_restore_deg - a) / 1.25)
            motion = min(1.0, max(0.0, (self.velocity[1] - 0.006) / 0.030))
            w = distance * motion
        return w

    def outer(self, angles, t_ns):
        nominal = self.center
        w = self.blend(angles[1] - self.reference[1], nominal)
        self.center = replace(
            nominal,
            stiffness_n_m=nominal.stiffness_n_m + w * (nominal.moving_k - nominal.stiffness_n_m),
            damping_ns_m=nominal.damping_ns_m + w * (nominal.moving_b - nominal.damping_ns_m),
        )
        result = super().outer(angles, t_ns)
        self.center = nominal
        self.task.update(
            yield_fraction=w, effective_k=self.cfg.stiffness_n_m, effective_b=self.cfg.damping_ns_m
        )
        return result


class ContinuousYield(ForwardYield):
    """向外运动时软化，向内时恢复阻尼。不把偏角用于截断让位。"""

    def blend(self, a, nominal):
        if self.closest is not None or a <= 0 or self.velocity[1] <= 0:
            return 0.0
        # 一格抖动不会触发。速度接近零时平滑回到原有弹簧。
        speed = abs(self.velocity[1])
        motion = min(1.0, max(0.0, (speed - 0.006) / 0.030))
        ramp = min(1.0, max(0.0, (abs(a) - 0.18) / 0.50))
        # 快速推出时逐渐恢复阻尼，连续穿过原来退出微动和减力的角度。
        return (
            ramp
            * motion
            / ((1.0 + (speed / 0.40) ** 4) * (1.0 + (a / nominal.excursion_scale_deg) ** 4))
        )

    def outer(self, angles, t_ns):
        result = super().outer(angles, t_ns)
        v = self.velocity[1]
        if (angles[1] - self.reference[1]) * v < 0:
            # 回弹加快时平滑减掉助力，避免低摩擦场景中弹回过快。
            w = 1.0 / (1.0 + (abs(v) / 0.25) ** 4)
            self.extra[1] = (
                w * self.extra[1] - (1 - w) * self.center.return_damping * self.task["js_m"] ** 2 * v
            )
        return result


class SofterReach(ContinuousYield):
    """只有沿正方向继续推出才减小弹簧力。原阻尼、微动和回弹补偿保持不变。"""

    @staticmethod
    def smooth(value):
        x = min(1.0, max(0.0, value))
        return x * x * (3.0 - 2.0 * x)

    def outer(self, angles, t_ns):
        dt, q, g, tau = super().outer(angles, t_ns)
        c = self.center
        p = self.task
        x = p["x_m"] - p["x0_m"]
        w = 0.0
        if self.closest is None and x > c.soften_start_m and p["vx_m_s"] > 0:
            w = (
                c.soften_fraction
                * self.smooth((x - c.soften_start_m) / c.soften_width_m)
                * self.smooth(p["vx_m_s"] / c.soften_speed_m_s)
                / (1.0 + (p["vx_m_s"] / c.fast_push_m_s) ** 4)
            )
        # 把减少的弹簧项按原雅可比同时分配到肩和肘，不改内环、重力项和参考角。
        reduction = w * p["effective_k"] * x
        p["effective_k"] *= 1.0 - w
        if isinstance(c, uc.LowerDampingGains):
            v = p["vx_m_s"]
            trim = 0.0
            if self.closest is None and x > c.soften_start_m and v > 0.015:
                # 仅减小沿推向的阻尼。速度很高时连续回到原阻尼，不产生负阻尼。
                trim = (
                    c.damping_reduction
                    * self.smooth((x - c.soften_start_m) / c.damping_ramp_m)
                    * self.smooth((v - 0.015) / 0.015)
                    / (1.0 + (x / c.damping_scale_m) ** 8)
                    / (1.0 + (v / c.damping_speed_m_s) ** 6)
                )
            reduction += trim * p["effective_b"] * v
            p["effective_b"] *= 1.0 - trim
            p["damping_reduction"] = trim
        p["force_n"] += reduction
        p["soften_fraction"] = w
        tau[1] += p["js_m"] * reduction
        tau[2] += p["je_m"] * reduction
        return dt, q, g, tau


class WholeArm(uc.Upright):
    """五轴固定平衡点。俯仰三轴用模型力矩，底座和腕转按各自辨识的摩擦电流换算。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.turning = np.zeros(5)
        self.closest_deg = np.zeros(5)

    @staticmethod
    def damping_velocity(speed):
        # 非线性粘性阻尼。制动力矩随速度单调增加，快速过中心时减小增量。
        # 不改测速、位置反馈或手推状态。
        return speed / (1.0 + (speed / 0.305) ** 6) ** (1.0 / 6.0)

    def refine(self, err, fb, v):
        """逐轴跟踪该次偏转峰值。用实际回程激活近中心补偿，重新推开即撤销。"""
        for i in range(5):
            deviation = math.degrees(err[i])
            a = abs(deviation)
            # 不因单格编码器抖动丢掉回程状态。
            if (
                self.turning[i] * deviation <= 0
                or a > abs(self.turning[i])
                or a > self.closest_deg[i] + 4 * uc.DEG
            ):
                self.turning[i] = deviation
                self.closest_deg[i] = a
            self.closest_deg[i] = min(a, self.closest_deg[i])
            returning = SofterReach.smooth((abs(self.turning[i]) - a - uc.DEG) / (3 * uc.DEG))
            s = math.copysign(1.0, err[i])
            along = s * v[i]
            away = max(0.0, -along)
            fast = self.cfg.quick_return
            if fast and along > 0.0 and i == 1:
                # 低摩擦下回程加快，连续撤去加速项并增加阻尼，避免穿过平衡点。
                brake = SofterReach.smooth((along - 0.22) / 0.16)
                fb[i] -= brake * 0.32 * self.damping_velocity(v[i])
            # 保持推开方向的力小。速度回零时由弹簧自身恢复，不使用计时器。
            if i == 2:
                release = away**2 / (away**2 + 0.015**2)
                fb[i] = 0.207 * math.tanh(3.15 * err[i] / 0.207) * (1.0 - 0.91 * release) - (
                    (
                        0.63 * (1.0 - 0.94 * release)
                        if along < 0
                        else 0.63 - 0.30 / (1.0 + (along / 0.18) ** 4)
                    )
                    * v[i]
                )
            if i in (0, 3, 4):
                # 腕部屈伸在重力抵消回复作用的一侧需要更多准静态补偿。
                gain = (0.118 if s > 0 else 0.076) if i == 3 else 1.08
                slow = 1.0 / (1.0 + (v[i] / (0.135 if i == 3 else 0.11)) ** 2)
                low = math.tanh(err[i] / (0.009 if i == 3 else 0.008))
                if fast:
                    # 底座和腕部只在向外时卸力。回程中段减阻尼，到中心前恢复。
                    unload = away**2 / (away**2 + 0.028**2)
                    fb[i] *= 1.0 - 0.65 * unload
                    middle = SofterReach.smooth((a - 0.6) / 2.5)
                    if along > 0:
                        fb[i] += (
                            0.44 * self.cfg.damping[i] * v[i] * middle / (1.0 + (along / 0.26) ** 4)
                        )
                    if i == 3:
                        gain = 0.144 if s > 0 else 0.079
                        low = math.tanh(err[i] / 0.006)
                        slow = 1.0 / (1.0 + (v[i] / 0.177) ** 2)
                    else:
                        slow = 1.0 / (1.0 + (v[i] / 0.148) ** 2)
                extent = 1.0 if i == 3 else 1.0 / (1.0 + (err[i] / 0.084) ** 2)
                w = (
                    max(returning, SofterReach.smooth((a - 1.3) / 2.0))
                    * extent
                    / (1.0 + (away / 0.037) ** 2)
                )
                self.extra[i] += w * (gain * low * slow - self.extra[i])
            else:
                region = 1.0 / (1.0 + (a / (3.0 if i == 1 else 4.0)) ** 4)
                gain = (0.152 if s < 0 else 0.122) if i == 1 else 0.178
                if fast:
                    gain = (0.228 if s < 0 else 0.183) if i == 1 else 0.203
                wanted = (
                    gain
                    * math.tanh(err[i] / (0.0058 if fast else 0.009))
                    / (1.0 + (v[i] / 0.093) ** 2)
                )
                w = returning * region / (1.0 + (away / 0.038) ** 2)
                self.extra[i] += w * (wanted - self.extra[i])
            if fast and i == 1:
                # 反推时同时降低阻力；原先仅在回到原位附近才改变指令。
                if s > 0 and away > 0:
                    fb[i] *= 1.0 - 0.60 * away**2 / (away**2 + 0.030**2)
                if along > 0:
                    middle = SofterReach.smooth((a - 0.5) / 2.2)
                    boost = (
                        (0.055 if s > 0 else 0.104)
                        * math.tanh(along / 0.076)
                        / (1.0 + (along / 0.28) ** 6)
                    )
                    fb[i] += returning * middle * s * boost
            if i == 1 and along > 0.0:
                # 只在回程中段减阻尼，靠近中心或速度上升时恢复制动。
                w = returning * SofterReach.smooth((a - 1.5) / 3.0) / (1.0 + (along / 0.205) ** 4)
                fb[i] += w * (0.36 * v[i] + s * 0.041 * math.tanh(along / 0.05))

    def soften_elbow_and_center(self, err, fb, x, v):
        """按关节运动方向卸力。回程中段减阻尼，实际回程才在中心附近补摩擦。"""
        # 肘轴向外时，减少弹簧和阻尼。大角度不再叠加静摩擦矩。
        out = max(-np.sign(err[2]) * v[2], 0.0)
        moving = out**2 / (out**2 + 0.024**2)
        inward = max(np.sign(err[2]) * v[2], 0.0)
        damp = 0.63 - 0.17 / (1.0 + (inward / 0.16) ** 4) if inward else 0.63
        fb[2] = 0.207 * math.tanh(3.15 * err[2] / 0.207) * (1.0 - 0.84 * moving) - damp * v[2] * (
            1.0 - 0.88 * moving
        )
        self.extra[2] = 0.0
        # 只减小朝向平衡点的中段阻尼，低速启动和快到中心时保留制动。
        if err[1] * v[1] > 0 and err[1] * x < 0:
            middle = SofterReach.smooth((abs(x) - 0.008) / 0.012)
            fb[1] += 0.56 * middle * v[1] / (1.0 + (v[1] / 0.22) ** 4)
        for i, scale, spread in ((1, 0.95, 0.055), (2, 0.88, 0.085)):
            # peak 带符号。缩短至少三格判为回程，过中心或被再次推离时撤去。
            e = err[i]
            if e * self.peak[i] <= 0 or abs(e) > abs(self.peak[i]):
                self.peak[i] = e
            shrinking = abs(self.peak[i]) - abs(e)
            if e * v[i] < 0 and abs(v[i]) > 0.04:
                self.peak[i] = e
                shrinking = 0.0
            returning = SofterReach.smooth(
                (shrinking - np.deg2rad(2 * uc.DEG)) / np.deg2rad(2 * uc.DEG)
            )
            region = 1.0 / (1.0 + (e / spread) ** 4)
            bonus = scale * self.loss[i] * math.tanh(e / 0.015) / (1.0 + (v[i] / 0.068) ** 2)
            self.extra[i] += returning * region * (bonus - self.extra[i])

    def outer(self, angles, t_ns):
        dt, q, g, _ = super().outer(angles, t_ns)
        err = np.deg2rad(self.reference - q)
        return self.response(dt, q, g, err, self.velocity)

    def response(self, dt, q, g, err, v):
        c = self.cfg
        scale = np.asarray(c.spring_scale)
        spring = scale * np.tanh(c.stiffness * err / scale)
        if c.pwm[0] is None:
            # 同一个关节弹簧始终指向原平衡点。阻尼只取决于当前运动状态。
            away = np.maximum(-np.sign(err) * v, 0.0)
            relief = away**2 / (away**2 + 0.060**2)
            damping = c.damping * v * (1.0 - 0.82 * relief)
            shoulder_v = self.damping_velocity(v[1]) if c.quick_return else v[1]
            damping[1] = c.damping[1] * shoulder_v * (1.0 - 0.82 * relief[1])
            fb = spring * (1.0 - 0.55 * relief) - damping
            # 只有肩轴偏差与前臂偏移在同一方向时才混合。前、后两侧都指向原平衡点。
            x = self.task["x_m"] - self.task["x0_m"]
            direction = 1.0 if c.bidirectional and x < 0 else -1.0
            distance = -direction * x
            near = SofterReach.smooth((distance - 0.003) / 0.005) * SofterReach.smooth(
                (0.030 - distance) / 0.012
            )
            w = SofterReach.smooth((distance - 0.003) / 0.006) * SofterReach.smooth(
                direction * err[1] / 0.04
            )
            recovery = direction * 0.285 * (1.0 - 0.55 * relief[1]) - 1.25 * shoulder_v * (
                1.0 - 0.82 * relief[1]
            )
            fb[1] += w * (recovery - fb[1])
            self.extra[:] = (
                self.loss * np.tanh(err / 0.036) * 0.40 * (1.0 - relief) / (1.0 + (v / 0.085) ** 2)
            )
            slow = direction * self.loss[1] * near * (1.0 - relief[1]) / (1.0 + (v[1] / 0.085) ** 2)
            self.extra[1] += w * (slow - self.extra[1])
            if c.soft_elbow:
                self.soften_elbow_and_center(err, fb, x, v)
            if c.refine_return:
                self.refine(err, fb, v)
            # 这两轴没有重力项。原位附近的 1 格跳动无需正反向交替驱动。
            for i in (0, 4):
                if c.idle_ticks and abs(self.reference[i] - q[i]) <= c.idle_ticks * uc.DEG + 1e-9:
                    fb[i] = self.extra[i] = 0.0
            return dt, q, g, fb
        # run24 的原始控制律只供逐拍复算。
        # 向外移动时减少弹簧和阻尼，松开后靠连续状态反馈恢复。没有定时加力。
        outward = np.maximum(-np.sign(err) * v, 0.0)
        relief = (outward**2 / (outward**2 + 0.045**2)) / (1.0 + (outward / 0.30) ** 4)
        fb = spring * (1.0 - 0.58 * relief) - c.damping * v * (1.0 - 0.72 * relief)
        # 减小低速回程的静差。只朝平衡点，静止零位不施加额外驱动。
        weight = np.clip((abs(err) - np.deg2rad(0.4)) / np.deg2rad(2.0), 0.0, 1.0)
        self.extra[:] = (
            np.sign(err) * self.loss * 0.55 * weight * (1.0 - relief) / (1.0 + (v / 0.09) ** 2)
        )
        return dt, q, g, fb


class Run34(WholeArm):
    """推开时减弱非重力反馈，回程中段重标定阻尼，近中心恢复原制动。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ratio = np.asarray(self.cfg.return_ratio, dtype=float)
        self.width = np.deg2rad(self.cfg.center_width_deg)
        self.rolloff = np.asarray(self.cfg.rolloff_rad_s, dtype=float)

    def response(self, dt, q, g, err, v):
        along = np.sign(err) * v
        distance = np.abs(err)
        # 速度的正方向指向平衡点。只改变阻抗计算中的速度尺度，保留真实速度和时间戳。
        active = np.clip((distance - np.deg2rad(0.20)) / self.width, 0.0, 1.0)
        active = active**2 * (3 - 2 * active)
        inward = np.clip(along / 0.05, 0.0, 1.0)
        motion = active * inward**2 * (3 - 2 * inward)
        gain = (self.ratio - 1.0) * motion / (1.0 + (v / self.rolloff) ** 6)
        if err[1] > 0:
            gain[1] = (
                (self.cfg.reverse_ratio - 1.0)
                * motion[1]
                / (1.0 + (v[1] / self.cfg.reverse_damping_scale) ** 6)
            )
        # 肩、肘都在回程且肩仍有偏差时，补偿肘轴因两段臂联动而变慢的部分。
        gain[2] += (
            self.cfg.elbow_coupled * motion[1] * motion[2] / (1.0 + (v[2] / self.rolloff[2]) ** 6)
        )
        shaped = v / (1.0 + gain)
        dt, q, g, fb = super().response(dt, q, g, err, shaped)
        # 用每根关节的实际运动方向判断，重力补偿仍按实测姿态求解。
        away = np.clip(-along / 0.04, 0.0, 1.0)
        away *= np.clip((distance - np.deg2rad(0.1)) / np.deg2rad(0.35), 0.0, 1.0)
        # 超过 run33 的推开速度时平滑回到基准阻抗，避免轻载下突然加速。
        low, high = self.cfg.fast_motion_rad_s
        away *= np.clip((high + along) / (high - low), 0.0, 1.0)
        scale = 1.0 - (1.0 - self.cfg.outward_ratio) * away**2 * (3.0 - 2.0 * away)
        fb *= scale
        self.extra *= scale
        # 已经回程的两个旋转轴在小偏差处补偿静摩擦。推开、反向或接近零位即退掉。
        for i in (0, 4):
            if along[i] >= 0.0 and active[i] > 0:
                reduction = abs(self.turning[i]) - math.degrees(distance[i])
                returning = SofterReach.smooth((reduction - uc.DEG) / (4 * uc.DEG))
                weight = (
                    active[i]
                    * returning
                    / (1.0 + (v[i] / 0.15) ** 2)
                    / (1.0 + (distance[i] / 0.105) ** 4)
                )
                self.extra[i] += math.copysign(self.cfg.yaw_roll_trim * weight, err[i])
        return dt, q, g, fb


class Run36(Run34):
    """手推时保持柔顺。空间目标从接管角锁定，缩回时用真实夹爪偏差补足末段。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target, _ = self.gravity.gripper_kinematics()
        self.target.setflags(write=False)
        self.farthest_m = 0.0

    def shoulder_ramp(self, angle, side, outward_speed):
        start = self.cfg.onset_rad[side]
        return SofterReach.smooth((angle - start) / (self.cfg.bend_rad[side] - start))

    def response(self, dt, q, g, err, v):
        dt, q, g, fb = super().response(dt, q, g, err, v)
        c = self.cfg
        pos, jac = self.gravity.gripper_kinematics()
        delta = self.target - pos
        distance = float(np.linalg.norm(delta))
        toward = np.sign(err) * v
        # 只有向外速度很快时才渐进增加阻尼，不用偏角、距离或试推计时来停发。
        fast = SofterReach.smooth((-toward[1] - 0.48) / 0.26)
        # 向外的小偏差仍用低刚度。长推时，逐渐恢复承重所需的弹簧，速度降到零不突加。
        side = int(err[1] > 0)
        progress = self.shoulder_ramp(abs(err[1]), side, -toward[1])
        fade = 1.0 - SofterReach.smooth(toward[1] / 0.09)
        amount = c.progressive_nm[side] * progress
        amount += c.outbound_damping_nm * fast * (1.0 - progress)
        fb[1] += math.copysign(fade * max(0.0, amount - abs(fb[1])), err[1])

        # 肘端缓慢停滞时补静摩擦。向外一动就退出，避免在继续推时顶手。
        direction = 1 if err[2] > 0 else -1
        slow = 1.0 / (1.0 + (v[2] / 0.13) ** 2)
        away = 1.0 / (1.0 + (min(0.0, toward[2]) / 0.016) ** 2)
        active = SofterReach.smooth((abs(err[2]) - 0.006) / 0.038)
        wanted = c.elbow_breakaway_nm[int(direction > 0)]
        # 肩已回程且肘的重力负担下降时，才加足克服肘静摩擦所需的余量。
        if direction < 0 and self.farthest_m > distance:
            back = SofterReach.smooth((self.farthest_m - distance) / 0.025)
            light = SofterReach.smooth((0.235 - abs(g["elbow_flex"])) / 0.070)
            wanted += (c.elbow_settle_nm - wanted) * back * light
        missing = max(0.0, wanted - direction * (fb[2] + self.extra[2]))
        self.extra[2] += direction * slow * away * active * missing

        # 只在确有回程、距离较小、速度变慢且各轴未重新向外时，微调 XYZ。
        closing = float(delta @ (jac @ v)) / max(distance, 0.0001)
        if distance < 0.001 or closing < -0.006:
            self.farthest_m = distance
        self.farthest_m = max(self.farthest_m, distance)
        returning = SofterReach.smooth((self.farthest_m - distance - 0.0007) / 0.0025)
        window = returning * SofterReach.smooth((0.034 - distance) / 0.020)
        window *= SofterReach.smooth((distance - 0.00075) / 0.002)
        window /= 1.0 + (closing / 0.038) ** 2
        correction = (jac.T @ delta) * (c.trim_n * window / max(0.002, distance))
        # 俯仰轴用 N·m。无绝对力矩标定的底座和腕旋转沿用各自的摩擦电流控制。
        for i in uc.ARM_AXES:
            if err[i] * correction[i] > 0.0 and toward[i] >= -0.008:
                self.extra[i] += correction[i] * SofterReach.smooth((abs(err[i]) - 0.0015) / 0.008)
        for i, name in enumerate("xyz"):
            self.task["tip_" + name + "_m"] = pos[i]
            self.task["target_" + name + "_m"] = self.target[i]
        self.task["tip_error_mm"] = 1000.0 * distance
        self.task["tip_trim"] = window
        return dt, q, g, fb


class Run37(Run36):
    """向前推开的力矩按位移渐增，过渡两端斜率为零，中央斜率恒定。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stroke_speed = 0.0

    def shoulder_ramp(self, angle, side, outward_speed):
        original = super().shoulder_ramp(angle, side, outward_speed)
        c = self.cfg
        a, b = c.forward_span_rad
        if side or outward_speed <= 0.0:
            self.stroke_speed = 0.0
            return original
        self.stroke_speed = max(self.stroke_speed, outward_speed)
        if angle <= a or angle >= b:
            return original
        x = (angle - a) / (b - a)
        r = c.blend_end_fraction
        if x < r:
            u = x * x / (2 * r * (1 - r))
        elif x > 1 - r:
            u = 1 - (1 - x) ** 2 / (2 * r * (1 - r))
        else:
            u = (x - 0.5 * r) / (1 - r)
        floor = c.light_nm / c.progressive_nm[0]
        desired = floor + (1.0 - floor) * u
        # 快推时保留原来的阻尼与承重余量，减速时不突然撤掉。反向即复位。
        fast = SofterReach.smooth((self.stroke_speed - 0.56) / 0.16)
        weight = SofterReach.smooth(outward_speed / 0.045) * (1.0 - fast)
        return original - weight * max(0.0, original - desired)


def make_law(reference, *, tuning, calibration=None):
    if isinstance(tuning, uc.Run37Gains):
        return Run37(reference, tuning=tuning, calibration=calibration)
    if isinstance(tuning, uc.Run36Gains):
        return Run36(reference, tuning=tuning, calibration=calibration)
    if isinstance(tuning, uc.Run34Gains):
        return Run34(reference, tuning=tuning, calibration=calibration)
    if isinstance(tuning, uc.WholeArmGains):
        return WholeArm(reference, tuning=tuning, calibration=calibration)
    if isinstance(tuning, uc.SofterGains):
        return SofterReach(reference, tuning=tuning, calibration=calibration)
    if isinstance(tuning, uc.ContinuousGains):
        return ContinuousYield(reference, tuning=tuning, calibration=calibration)
    if isinstance(tuning, uc.YieldGains):
        return ForwardYield(reference, tuning=tuning, calibration=calibration)
    controller = OutwardRelief if isinstance(tuning, uc.ReliefGains) else uc.Upright
    return controller(reference, tuning=tuning, calibration=calibration)
