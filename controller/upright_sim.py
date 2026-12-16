"""用真机控制代码仿真无支撑定点及水平推力。只访问本地日志和 MuJoCo。"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

import upright_control as uc
from gravity import GravityModel, forearm_point
from simulate_control import MODEL, SimBus


@dataclass(frozen=True)
class Case:
    name: str = "nominal"
    friction: float = 1.0
    motor: float = 1.0
    roll_yaw: float = 1.0
    amps: float = 1.0
    payload_g: float = 0.0
    err_deg: tuple = (0.0, 0.0, 0.0)
    damping: float = 0.10
    armature: float = 1.0
    jitter: bool = False
    seed: int = 101


CASES = [
    Case(),
    Case("light", 0.82, 1.12, 1.0, 1.1, 0.0, (-0.3, 0.9, -0.3), 0.06, 0.75, True, 102),
    Case("heavy", 1.18, 0.88, 1.0, 0.9, 35.0, (-0.3, 1.7, -0.7), 0.12, 1.3, True, 103),
    Case("offset", 1.0, 1.0, 1.0, 1.0, 25.0, (0.3, 2.0, 0.5), 0.1, 1.0, True, 104),
]


class Model:
    def __init__(self):
        self.bus = SimBus(uc.JOINTS)
        self.m = self.bus.model
        self.d = self.bus.data
        self.data = uc.parameters()
        self.g = GravityModel(MODEL)
        self.xml_loss = self.m.dof_frictionloss[:5].copy()
        self.armature = self.m.dof_armature[:5].copy()
        self.sensor = self.m.site("gripperframe").id
        self.tool = self.m.site_bodyid[self.sensor]
        self.limits = self.m.jnt_range[:5].copy()

    def run(
        self,
        case=CASES[0],
        force=0.0,
        *,
        point="wrist",
        gains=None,
        ref=None,
        hold_s=1.0,
        duration=4.0,
        initial_gap=0.024,
        trace=False,
        push_at=1.0,
        cap=None,
        feedback_ticks=2,
        radial=False,
        ramp_s=0.0,
        controller=uc.Upright,
        observed_prefix=None,
    ):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        rng = np.random.default_rng(case.seed)
        q = np.array([-1.45, *uc.TARGET, 0.37] if ref is None else ref, float)
        q[1:4] += case.err_deg
        d.qpos[:] = np.deg2rad([*q, 22.3])
        d.ctrl[5] = d.qpos[5]
        gain, loss, factors = self.data
        nominal = loss.copy()
        nominal[[0, 4]] = self.xml_loss[[0, 4]] * case.roll_yaw
        m.dof_frictionloss[:5] = nominal * case.friction
        m.dof_damping[:5] = case.damping
        m.dof_armature[:5] = case.armature * self.armature
        mj.mj_forward(m, d)
        start_tip = d.site_xpos[self.sensor].copy()
        start_pad = forearm_point(d.xanchor)
        z = np.zeros(3)
        weight = np.array([0.0, 0.0, -case.payload_g * 0.00981])
        forward = np.array([np.cos(d.qpos[0]), np.sin(d.qpos[0]), 0.0])
        if radial:
            forward = np.cross(d.xaxis[1], [0.0, 0.0, 1.0])
        if point == "side":
            forward = np.cross([0.0, 0.0, 1.0], forward)

        def motion(applied):
            d.qfrc_applied.fill(0.0)
            if case.payload_g:
                mj.mj_applyFT(m, d, weight, z, d.site_xpos[self.sensor], self.tool, d.qfrc_applied)
            if applied:
                p = d.xanchor[3] if point != "tool" else d.site_xpos[self.sensor]
                body = m.jnt_bodyid[3] if point != "tool" else self.tool
                if point in ("forearm", "side"):
                    p = forearm_point(d.xanchor)
                    body = m.jnt_bodyid[2]
                mj.mj_applyFT(m, d, forward * applied, z, p, body, d.qfrc_applied)
            mj.mj_step(m, d)

        for _ in range(round(initial_gap / m.opt.timestep)):
            motion(0.0)
        gap = np.rad2deg(d.qpos[:5]) - q
        law = controller(q, tuning=gains or uc.Gains(), calibration=self.data, gravity=self.g)
        # cap 仅用于重放历史试验，当前控制不设相对偏移停机条件。
        threshold = law.cfg.travel_deg if cap is None else cap
        if feedback_ticks not in (1, 2):
            raise ValueError("模拟一拍或两拍回读")
        ts = 0.0
        old = [0] * 5
        measured = [0.0] * 5
        load = old.copy()
        peak = np.zeros(5)
        history = []
        torque = np.zeros(5)
        peak_speed = 0.0
        contacts = 0
        start = None
        force_peak = 0.0
        pad_peak = pad_idle = pad_last = 0.0
        pad_before = np.zeros(3)
        filtered_speed = 0.0
        idle_deg = 0.0
        phase_limits = np.zeros(5, int)
        pushed = 0
        max_disp = 0.0
        initial = 0.0
        end_dist = 0.0
        tail = []
        limit = np.zeros(5, int)
        count = 0
        target_sq = np.zeros(5)
        error = None
        while ts < duration - 1e-9:
            # 条件回放只固定此前观测到的角度。松开虚拟夹具后完全由动力学演化。
            forced = observed_prefix is not None and count < len(observed_prefix)
            if forced:
                d.qpos[:5] = np.deg2rad(q + observed_prefix[count])
                d.qvel.fill(0.0)
                d.qacc_warmstart.fill(0.0)
                mj.mj_forward(m, d)
            angles = np.rad2deg(d.qpos[:5])
            encoder = q + np.rint((angles - q) / uc.DEG) * uc.DEG
            f = force if push_at <= ts < push_at + hold_s else 0.0
            if f and ramp_s:
                f *= min(1.0, (ts - push_at) / ramp_s, (push_at + hold_s - ts) / ramp_s)
            if np.any(np.deg2rad(encoder) < self.limits[:, 0]) or np.any(
                np.deg2rad(encoder) > self.limits[:, 1]
            ):
                error = "model_range"
                break
            cmd, row = law.step(encoder, load, measured, round(ts * 1e9))
            filtered_speed = max(filtered_speed, float(np.rad2deg(abs(law.velocity)).max()))
            count += 1
            limit += np.array([x[-1] for x in row.values()])
            target_sq += np.square([x[7] for x in row.values()])
            if f:
                phase_limits += np.array([x[-1] for x in row.values()])
                pushed += 1
            if threshold is not None and np.any(np.maximum(abs(encoder - q), peak) >= threshold):
                error = "displacement"
                break
            if isinstance(law.cfg, uc.WholeArmGains):
                if max(map(abs, measured)) >= uc.FEEDBACK_TRIP_MA:
                    error = "current"
                    break
            elif threshold is None and filtered_speed > uc.SPEED_GUARD_DPS:
                error = "speed"
                break
            dt = uc.DT
            if not forced and case.jitter and rng.random() < 0.05:
                dt += (-1 if rng.random() < 0.5 else 1) * m.opt.timestep
            # 生成下一拍读取的数据。run02 多数回读对应刚发出的 cmd，少数对应再前一拍。
            load = cmd.copy() if feedback_ticks == 1 else old.copy()
            for i, j in enumerate(uc.JOINTS):
                u = load[i]
                mag = case.amps * factors[j, u > 0] * (u / 30) ** 2
                measured[i] = 6.5 * int(mag / 6.5 + rng.random())
            for n in range(round(dt / m.opt.timestep)):
                if forced:
                    continue
                # 输出滞后 2 ms。偏航和滚转只用 XML 摩擦与实测摩擦电流建立相对尺度。
                uvec = old if n == 0 else cmd
                for i, j in enumerate(uc.JOINTS):
                    u = uvec[i]
                    mag = case.amps * factors[j, u > 0] * (u / 30) ** 2
                    scale = (
                        gain[i] * np.sqrt(mag)
                        if i in uc.ARM_AXES
                        else nominal[i] * np.sqrt(mag / gain[i])
                    )
                    torque[i] = -np.sign(u) * scale * case.motor
                d.ctrl[:5] = torque
                motion(f)
                contacts += int(d.ncon > 0)
                if d.warning.number.any() or not np.isfinite(d.qpos).all():
                    raise RuntimeError("动力学积分异常")
                peak = np.maximum(peak, np.abs(np.rad2deg(d.qpos[:5]) - q))
                peak_speed = max(peak_speed, float(np.rad2deg(abs(d.qvel[:5])).max()))
            old = cmd
            mj.mj_fwdPosition(m, d)
            tip = (d.site_xpos[self.sensor] - start_tip) * 1000
            pad = (forearm_point(d.xanchor) - start_pad) * 1000
            end_dist = float(np.linalg.norm(tip))
            max_disp = max(max_disp, end_dist)
            if ts < push_at:
                initial = max(initial, end_dist)
                start = tip.copy()
                pad_before = pad.copy()
                pad_idle = max(pad_idle, float(np.linalg.norm(pad)))
                idle_deg = max(idle_deg, float(max(peak)))
            elif f:
                force_peak = max(force_peak, float(np.sign(f) * (tip - start) @ forward))
                pad_peak = max(pad_peak, float(np.sign(f) * (pad - pad_before) @ forward))
            pad_last = float(np.linalg.norm(pad - pad_before))
            if ts > duration - 0.25:
                tail.append(tip.copy())
            if trace:
                history.append(
                    [
                        ts,
                        f,
                        *tip,
                        *np.rad2deg(d.qpos[:5] - np.deg2rad(q)),
                        *cmd,
                        *measured,
                        *pad,
                        law.task.get("force_n", 0.0),
                        row["shoulder_lift"][7],
                        getattr(law, "return_active", False),
                    ]
                )
            ts += dt
        return {
            "case": case.name,
            "point": point,
            "force_n": force,
            "gap_deg": gap.tolist(),
            "initial_mm": initial,
            "peak_mm": max_disp,
            "along_mm": force_peak,
            "pad_mm": pad_peak,
            "pad_idle_mm": pad_idle,
            "idle_deg": idle_deg,
            "pad_residual_mm": pad_last if not error else None,
            "filtered_dps": filtered_speed,
            "push_clipped_fraction": (phase_limits / max(pushed, 1)).tolist(),
            "time_s": ts,
            "residual_mm": end_dist if not error else None,
            "peak_deg": peak.tolist(),
            "peak_speed_dps": peak_speed,
            "clipped_fraction": (limit / count).tolist(),
            "rms_target_ma": np.sqrt(target_sq / count).tolist(),
            "contacts": contacts,
            "trip": error,
            "tail_mm": float(np.max(np.ptp(tail, axis=0))) if len(tail) > 2 else None,
        }, np.array(history)


def show(x):
    print(
        x["case"],
        x["point"],
        x["force_n"],
        "max",
        np.round(x["peak_deg"], 2),
        "speed",
        round(x["peak_speed_dps"], 2),
        "init",
        round(x["initial_mm"], 1),
        "excursion",
        round(x["along_mm"], 1),
        "tail",
        round(x["residual_mm"], 2) if x["residual_mm"] is not None else x["trip"],
        "sat",
        np.round(x["clipped_fraction"], 2),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    model = Model()
    tests = []
    for case in CASES:
        for force in [0.0, 0.5, -0.5, 1.0, -1.0]:
            result, _ = model.run(case, force)
            tests.append(result)
            show(result)
    if args.out:
        args.out.write_text(
            json.dumps(
                {"cases": [asdict(c) for c in CASES], "tests": tests}, indent=2, allow_nan=False
            )
            + "\n"
        )
