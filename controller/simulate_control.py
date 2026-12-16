"""离线运行 SO-101 双向力矩阶跃、五轴关节阻抗受扰与回位实验。"""

import argparse
import csv
import json
import math
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from arm import JOINTS
from gravity import GravityModel
from joint_control import Impedance, JointController, MotorConfig
from servo_io import (
    CURRENT_MA_PER_COUNT,
    CURRENT_REVERSE_BIT,
    PWM_COUNTS_PER_DUTY,
    PWM_MODE,
    PWM_REVERSE_BIT,
    SO101IO,
)


MODEL = Path(__file__).resolve().parents[1] / "model" / "scene.xml"
START_DEG = dict(zip(JOINTS, (0.0, -30.0, 20.0, 15.0, 0.0)))
BASE = "shoulder_pan"
SHOULDER = "shoulder_lift"
PERIOD_S = 0.010
LOAD_NM = 0.30
STIFFNESS = {"soft": 2.0, "stiff": 6.0}
DAMPING = 0.35

# 仅供仿真。故意让控制器标定和被控电机的系数有偏差，分别观察估算值和实际施加值。
SIM_MOTOR = MotorConfig(
    nm_per_a=0.90, current_zero_ma=0.0, current_sign=1, pwm_sign=1,
    kp_duty_per_a=0.12, ki_duty_per_as=14.0,
    max_current_a=1.2, trip_current_a=1.6, max_duty=0.5,
)
PLANT_NM_PER_A = 0.86


class SimBus:
    """模拟舵机寄存器，控制器只通过 SO101IO 读取量化反馈和发送 PWM。"""

    def __init__(self, joints):
        self.model = model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = data = mujoco.MjData(model)
        for name, angle in START_DEG.items():
            data.joint(name).qpos[0] = math.radians(angle)
            data.actuator(name).ctrl[0] = math.radians(angle)

        self.joints = tuple(joints)
        self.actuators = [model.actuator(name).id for name in self.joints]
        self.dofs = [model.joint(name).dofadr[0] for name in self.joints]
        # 仅在内存里把受控轴的位置伺服换成单位增益力矩执行器，保留 XML 力矩限制。
        model.actuator_gainprm[self.actuators, 0] = 1.0
        model.actuator_biasprm[self.actuators, :] = 0.0
        model.actuator_ctrlrange[self.actuators] = model.actuator_forcerange[self.actuators]
        data.ctrl[self.actuators] = 0.0
        mujoco.mj_forward(model, data)

        self.current_a = np.zeros(len(joints))
        self.duty = dict.fromkeys(joints, 0.0)
        self.applied_duty = np.zeros(len(joints))
        self.steps_per_sample = round(PERIOD_S / model.opt.timestep)
        if not math.isclose(self.steps_per_sample * model.opt.timestep, PERIOD_S):
            raise ValueError("控制周期需为物理步长的整数倍")

    def time_ns(self):
        return round(self.data.time * 1e9)

    def sync_read(self, name, joints, *, normalize=True, num_retry=0):
        if name == "Present_Position":
            step_deg = 360.0 / 4095
            return {
                j: round(math.degrees(self.data.joint(j).qpos[0]) / step_deg) * step_deg
                for j in joints
            }
        if name != "Present_Current" or normalize:
            raise ValueError(name)
        raw = dict.fromkeys(joints, 0)
        for joint, amps in zip(self.joints, self.current_a):
            counts = round(1000.0 * float(amps) / CURRENT_MA_PER_COUNT)
            raw[joint] = abs(counts) | (CURRENT_REVERSE_BIT if counts < 0 else 0)
        return raw

    def read(self, name, joint, *, normalize, num_retry):
        return {"Operating_Mode": PWM_MODE, "Torque_Enable": 1}[name]

    def write(self, name, joint, value, *, normalize):
        if name != "Goal_Time" or normalize:
            raise ValueError(name)
        magnitude = (value & (PWM_REVERSE_BIT - 1)) / PWM_COUNTS_PER_DUTY
        self.duty[joint] = -magnitude if value & PWM_REVERSE_BIT else magnitude

    def advance(self, external_nm):
        """新指令延迟一个物理步生效。按一阶电流模型积分，再把力矩送进机械模型。"""
        alpha = 1.0 - math.exp(-self.model.opt.timestep / 0.012)
        self.data.joint(SHOULDER).qfrc_applied[0] = external_nm
        next_duty = np.array([self.duty[j] for j in self.joints])
        for _ in range(self.steps_per_sample):
            speed_rad_s = self.data.qvel[self.dofs]
            equilibrium_a = 3.0 * self.applied_duty - 0.15 * speed_rad_s
            self.current_a += alpha * (equilibrium_a - self.current_a)
            self.data.ctrl[self.actuators] = PLANT_NM_PER_A * self.current_a
            mujoco.mj_step(self.model, self.data)
            self.applied_duty = next_duty


def simulate(stiffness=None):
    """直接力矩模式在底座做正反阶跃。阻抗模式只改变肩俯仰轴的刚度。"""
    if stiffness is None:
        controllers = {BASE: JointController(BASE, SIM_MOTOR)}
    else:
        gravity = GravityModel(MODEL)
        controllers = {}
        for joint in JOINTS:
            stiffness_j = stiffness if joint == SHOULDER else 6.0
            spring = Impedance(START_DEG[joint], stiffness_j, damping_nms_per_rad=DAMPING)
            controllers[joint] = JointController(joint, SIM_MOTOR, spring)

    bus = SimBus(controllers)
    mapping = dict.fromkeys(JOINTS, (1, 0.0))
    io = SO101IO(SimpleNamespace(bus=bus), mapping, clock_ns=bus.time_ns)
    rows = []
    for index in range(round(6.0 / PERIOD_S)):
        t_s = index * PERIOD_S
        state = io.read_state()
        external_nm = 0.0
        if stiffness is None:
            target_nm = 0.0
            if 1.0 <= t_s < 3.0:
                target_nm = 0.24
            elif 3.0 <= t_s < 5.0:
                target_nm = -0.24
            feedforward = {BASE: target_nm}
        else:
            feedforward = gravity.holding_torque_nm(state.model_deg)
            if 1.0 <= t_s < 3.0:
                external_nm = LOAD_NM

        for joint, controller in controllers.items():
            sample = controller.step(state, feedforward[joint])
            sent = io.write_pwm(joint, sample.duty, max_abs_duty=controller.motor.max_duty)
            # 此刻的力矩来自上一段积分，不能用本拍下发的 PWM 反推。
            motor_nm = float(bus.data.joint(joint).qfrc_actuator[0])
            rows.append(dict(t_s=t_s, joint=joint, **asdict(sample), sent_duty=sent,
                             motor_nm=motor_nm, external_nm=external_nm if joint == SHOULDER else 0.0))
        bus.advance(external_nm)
    return rows


def summarize(runs):
    """在阶跃结束前 0.2 s 取平均，加载偏转相对于加载前，回位误差相对于平衡角。"""
    summary = dict(simulation=True, period_s=PERIOD_S, external_nm=LOAD_NM,
                   model_nm_per_a=SIM_MOTOR.nm_per_a, plant_nm_per_a=PLANT_NM_PER_A,
                   damping_nms_per_rad=DAMPING)
    for label, end_s in (("positive", 3.0), ("negative", 5.0)):
        tail = [row for row in runs["torque"] if end_s - 0.2 <= row["t_s"] < end_s]
        summary[label] = {
            field: float(np.mean([row[field] for row in tail]))
            for field in ("requested_nm", "target_a", "current_a", "estimated_nm", "motor_nm")
        }
    for label, stiffness in STIFFNESS.items():
        shoulder = [row for row in runs[label] if row["joint"] == SHOULDER]
        before, loaded, released = [
            float(np.mean([row["angle_deg"] for row in shoulder if end_s - 0.2 <= row["t_s"] < end_s]))
            for end_s in (1.0, 3.0, 6.0)
        ]
        summary[label] = dict(stiffness_nm_per_rad=stiffness, deflection_deg=loaded - before,
                              final_error_deg=released - START_DEG[SHOULDER])
    return summary


def plot_response(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    chinese = "Noto Sans CJK JP" in font_manager.fontManager.get_font_names()
    if chinese:
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
    blue, orange, ink = "#12678c", "#c85421", "#223441"
    fig, (torque, shoulder) = plt.subplots(2, 1, figsize=(9, 6.1), sharex=True, layout="constrained")
    fig.suptitle("SO-101 关节控制  ·  MuJoCo 仿真" if chinese else "SO-101 joint control in MuJoCo",
                 fontsize=17, color=ink, weight="bold")
    times = [row["t_s"] for row in runs["torque"]]
    torque.set_title("底座正反向力矩阶跃" if chinese else "Base torque steps", loc="left")
    for field, title, color, style in (
        ("requested_nm", "目标" if chinese else "Target", ink, "--"),
        ("estimated_nm", "电流估算" if chinese else "Current estimate", orange, ":"),
        ("motor_nm", "电机施加" if chinese else "Motor output", blue, "-"),
    ):
        torque.plot(times, [row[field] for row in runs["torque"]], color=color, ls=style,
                    label=title, lw=1.8)
    torque.set(ylabel="力矩 (N·m)" if chinese else "Torque (N·m)", ylim=(-0.31, 0.36))
    shoulder.set_title("肩俯仰轴受扰与回位" if chinese else "Shoulder disturbance response", loc="left")
    shoulder.axvspan(1, 3, color=blue, alpha=0.08)
    shoulder.text(2, 8.65, f"+{LOAD_NM:.2f} N·m", color=ink, ha="center")
    for (label, stiffness), color in zip(STIFFNESS.items(), (blue, orange)):
        offsets = [row["angle_deg"] - START_DEG[SHOULDER] for row in runs[label] if row["joint"] == SHOULDER]
        shoulder.plot(times, offsets, color=color, label=f"K = {stiffness:g} N·m/rad", lw=2)
    shoulder.set(xlabel="时间 (s)" if chinese else "Time (s)", xlim=(0, 6), ylim=(-0.45, 9.8),
                 ylabel="相对平衡角 (°)" if chinese else "Angle from reference (°)")
    for axis in (torque, shoulder):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", color="#dce5ea", lw=0.7)
        axis.set_axisbelow(True)
        axis.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=3, borderaxespad=0)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="新建的仿真输出目录")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    runs = {"torque": simulate()}
    for label, stiffness in STIFFNESS.items():
        runs[label] = simulate(stiffness)
    for label, rows in runs.items():
        with (args.out / f"{label}.csv").open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    result = json.dumps(summarize(runs), indent=2, allow_nan=False)
    (args.out / "metrics.json").write_text(result + "\n", encoding="utf-8")
    plot_response(runs, args.out / "response.png")
    print(result)


if __name__ == "__main__":
    main()
