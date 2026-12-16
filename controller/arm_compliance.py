"""SO-101 五轴位置内环的相对刚度外环。check 只用文件与 MuJoCo，collect 等本机 START。"""

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

import arm
import elbow_session as es
import shoulder_session as sh
from arm import JOINTS
from first_connect import DEG_PER_COUNT as DEG
from identify_joint import MODEL

DT = 0.020
PRE, RISE, PLATEAU, REST, END = 60, 50, 45, 65, 40
BLOCK = 2 * RISE + PLATEAU + REST
ORDER = (("firm", 1), ("soft", 1), ("soft", -1), ("firm", -1))
LENGTH = PRE + len(ORDER) * BLOCK + END
DIRECTION = np.array([1.0, 1.0, -1.0, 1.0, -1.0])
GAIN = {"firm": 1.0, "soft": 0.48}
AMPLITUDE = 13  # 编码器格，叠加于相对位置环输出
DAMP = 0.035  # 秒
TAU = 0.090
MAX_TARGET = 30  # 手动摆放并确认的低位 ±2.64°
MAX_SHIFT = 3.0
TRACKING = 3.0
BASE = sh.ROOT / "runs/arm_compliance"
REFERENCE = sh.PROFILE / "reference.json"
MAPPING = sh.PROFILE / "mapping.json"
GRIPPER = 22.3
# 第一轮两向起动前的目标差中点和半宽，单位均为编码器格。
BIAS = np.array([-1.0, -1.0, -16.0, -3.0, 0.0])
BREAKAWAY = np.array([6.0, 5.0, 15.0, 7.0, 5.0])
NEGATIVE_LIMIT = np.array([30, 30, 48, 30, 30])


@dataclass(frozen=True)
class Stage:
    block: int
    mode: str
    sign: int
    section: str
    u: float


def stage(i, crossover=False):
    if i < PRE or i >= LENGTH - END:
        return Stage(-1, "hold", 0, "start" if i < PRE else "finish", 0.0)
    block, j = divmod(i - PRE, BLOCK)
    mode, sign = ORDER[block]
    if crossover:
        mode = "soft" if mode == "firm" else "firm"
    if j < RISE:
        phase, r = "rise", (j + 1) / RISE
    elif j < RISE + PLATEAU:
        phase, r = "plateau", 1.0
    elif j < 2 * RISE + PLATEAU:
        phase, r = "fall", (2 * RISE + PLATEAU - 1 - j) / RISE
    else:
        phase, r = "return", 0.0
    return Stage(block, mode, sign, phase, sign * AMPLITUDE * (1 - math.cos(math.pi * r)) / 2)


class Feedback:
    """q 与命令均为相对原位的模型方向计数。伺服器自身位置误差给出回复作用。"""

    def __init__(self, compensated=False, crossover=False):
        self.compensated = compensated
        self.crossover = crossover
        self.prev = None
        self.basis = []
        self.eq = np.zeros(5)
        self.v = np.zeros(5)
        self.last = np.zeros(5, dtype=int)

    def step(self, i, q, dt):
        s = stage(i, self.crossover)
        if self.prev is not None:
            self.v += (1.0 - math.exp(-dt / TAU)) * ((q - self.prev) / dt - self.v)
        self.prev = q.copy()
        latch = PRE - 25 if self.compensated else PRE
        if latch - 20 <= i < latch:
            self.basis.append(q.copy())
        if i == latch:
            self.eq = np.median(self.basis, axis=0)
        # e_target - e_actual = -k * (q-q_eq) - b * v + u。
        # 原位持位的静差保留在目标与实测之差中。前后原位阶段不加激励。
        x = np.zeros(5)
        if self.compensated and i >= latch:
            # 有界、连续的非线性弹簧项。方向来自当前弹簧误差，不依赖运动计划的方向。
            gain = 0.60 if s.mode == "soft" else 1.0
            s = Stage(s.block, s.mode, s.sign, s.section, 10 * s.u / AMPLITUDE)
            spring = s.u * DIRECTION - gain * (q - self.eq)
            drive = BIAS + spring + BREAKAWAY * np.tanh(spring / 4.0) - DAMP * self.v
            x = q + np.clip(drive, -32, 32)
        elif s.mode != "hold":
            x = (1 - GAIN[s.mode]) * (q - self.eq) - DAMP * self.v + s.u * DIRECTION
        low = -NEGATIVE_LIMIT if self.compensated else -MAX_TARGET
        desired = np.clip(np.rint(x), low, MAX_TARGET).astype(int)
        self.last += np.clip(desired - self.last, -1, 1)
        return s, self.last.copy()


def check_report(report, *, elbow_min=75, shoulder_min=-94.):
    servo = dict(zip(JOINTS, sh.encoder_pose(report, sh.read_json(REFERENCE)), strict=True))
    if report["issues"] or any(
        m["torque_enable"] or m["operating_mode"] for m in report["motors"].values()
    ):
        raise ValueError("必须从位置模式、全部断使能且无报警的姿态开始")
    mapping = arm.load_mapping(MAPPING)
    q = np.array(list(arm.to_model(servo, mapping).values()))
    if not (shoulder_min <= q[1] <= -79 and elbow_min <= q[2] <= 90):
        raise ValueError("本轮只测可自行停稳的折叠低位")
    return servo, q, np.array([mapping[j][0] for j in JOINTS], dtype=int)


def geometry(report, q0, compensated=False):
    m = mujoco.MjModel.from_xml_path(str(MODEL))
    d = mujoco.MjData(m)
    for i in range(1, 6):
        r = report["motors"][str(i)]
        if (
            min(
                r["present_position"] - r["min_position_limit"],
                r["max_position_limit"] - r["present_position"],
            )
            * DEG
            < MAX_SHIFT
        ):
            raise ValueError(f"ID {i} 距舵机限位不足")

    def set_pose(q):
        d.qpos[:] = np.deg2rad(np.r_[q, GRIPPER])
        if np.any(d.qpos < m.jnt_range[:, 0]) or np.any(d.qpos > m.jnt_range[:, 1]):
            raise ValueError(f"超出模型行程 {q}")
        mujoco.mj_forward(m, d)
        if d.ncon:
            raise ValueError(f"姿态在模型中发生接触 {q}")
        return d.site("gripperframe").xpos.copy()

    tip = set_pose(q0)
    ranges = [(-MAX_SHIFT, 0.0, MAX_SHIFT)] * 5
    if compensated:
        ranges[2] = (-NEGATIVE_LIMIT[2] * DEG, -MAX_SHIFT, 0.0, MAX_SHIFT)
    corners = [set_pose(q0 + v) for v in product(*ranges)]
    return {
        "grid": len(corners),
        "max_tip_mm": float(np.linalg.norm(corners - tip, axis=1).max() * 1000),
    }


def simulate(q0, compensated=False, crossover=False):
    """在项目 XML 位置执行器和 2 ms 物理步上运行同一反馈，包括编码器量化。"""
    m = mujoco.MjModel.from_xml_path(str(MODEL))
    d = mujoco.MjData(m)
    steps = round(DT / m.opt.timestep)
    d.qpos[:] = np.deg2rad(np.r_[q0, GRIPPER])
    d.ctrl[:] = d.qpos
    mujoco.mj_forward(m, d)
    tip = d.site("gripperframe").xpos.copy()
    policy = Feedback(compensated, crossover)
    motion = []
    for i in range(LENGTH):
        q = np.rint((np.rad2deg(d.qpos[:5]) - q0) / DEG)
        _s, target = policy.step(i, q, DT)
        if max(abs(q - target)) * DEG > TRACKING:
            raise ValueError("仿真跟踪差越限")
        d.ctrl[:5] = np.deg2rad(q0 + target * DEG)
        for _ in range(steps):
            mujoco.mj_step(m, d)
            delta = np.rad2deg(d.qpos[:5]) - q0
            if d.ncon or not np.isfinite(delta).all() or max(abs(delta)) > MAX_SHIFT:
                raise ValueError(f"仿真接触或位移越限 {i} {delta}")
            motion.append((max(abs(delta)), 1000 * np.linalg.norm(d.site("gripperframe").xpos - tip)))
    peaks = np.max(motion, axis=0)
    return {
        "peak_deg": float(peaks[0]),
        "tip_mm": float(peaks[1]),
        "period_ms": DT * 1e3,
        "duration_s": LENGTH * DT,
    }


def check(report, compensated=False, crossover=False):
    _, q0, _ = check_report(report)
    return {
        "start_deg": q0.tolist(),
        "compensated": compensated,
        "crossover": crossover,
        "geometry": geometry(report, q0, compensated),
        "simulation": simulate(q0, compensated, crossover),
    }


AXIS_FIELDS = (
    "position",
    "current_raw",
    "load",
    "temp",
    "voltage",
    "angle_deg",
    "eq",
    "speed",
    "target",
)
COLUMNS = (
    "i",
    "t",
    "block",
    "mode",
    "sign",
    "section",
    "u",
    "current_start_ns",
    "current_end_ns",
    "write_ns",
    "written_ns",
    "current_raw",
    "current_ma",
    "status",
    "peak_ma",
    "min_voltage_v",
    "max_temp_c",
    "load_raw",
    "load_word",
    "elbow_ma",
    "elbow_load_raw",
    *(j + "_temp_c" for j in JOINTS),
    *(j + "_" + field for j in JOINTS for field in AXIS_FIELDS),
    "error",
)


def ordered(values):
    return np.array([values[j] for j in JOINTS], dtype=int)


def record(robot, report, op, log, compensated=False, crossover=False):
    servo, q0, directions = check_report(report)
    status = SimpleNamespace(servo=servo)
    writer = csv.DictWriter(log, fieldnames=COLUMNS)
    writer.writeheader()
    sh.check_start(robot, status)
    op.poll()
    policy = Feedback(compensated, crossover)
    primed = False
    reason = "完成"
    try:
        sh.prime(robot, status)
        primed = True
        initial = ordered(sh.raw(robot, "goal_position"))
        expect = ordered(
            {j: report["motors"][str(i)]["present_position"] for i, j in enumerate(JOINTS, 1)}
        )
        if max(abs(initial - expect)) > 2:
            raise ValueError("持位前起点已变化")
        mapping = arm.load_mapping(MAPPING)
        start_angles = arm.to_model(
            {
                j: sh.relative_deg(v, robot.calibration[j].range_min, robot.calibration[j].range_max)
                for j, v in zip(JOINTS, initial, strict=True)
            },
            mapping,
        )
        q0 = np.array([start_angles[j] for j in JOINTS])
        start = time.monotonic_ns()
        previous = None
        for i in range(LENGTH):
            row = {"i": i, "t": i * DT}
            try:
                arm.wait_for_sample(start, i * DT, DT, 8)
                op.poll()
                frames = sh.read_feedback(robot, row)
                now = (row["current_start_ns"] + row["current_end_ns"]) // 2
                dt = DT if previous is None else (now - previous) * 1e-9
                previous = now
                if not 0.010 <= dt <= 0.030:
                    raise RuntimeError(f"采样间隔异常 {1000 * dt:.2f} ms")
                if i % 10 == 0 and any(v != 1 for v in sh.raw(robot, "torque_enable").values()):
                    raise RuntimeError("五轴使能状态异常")
                q = (ordered({j: f.position for j, f in frames.items()}) - initial) * directions
                prior_error = max(abs(policy.last - q)) * DEG
                s, cmd = policy.step(i, q, dt)
                row.update(vars(s))
                for k, j in enumerate(JOINTS):
                    f = frames[j]
                    values = (
                        f.position,
                        f.current_raw,
                        f.load_word,
                        f.temperature_c,
                        f.voltage_v,
                        q0[k] + q[k] * DEG,
                        policy.eq[k],
                        policy.v[k],
                        cmd[k],
                    )
                    row.update(
                        {j + "_" + field: v for field, v in zip(AXIS_FIELDS, values, strict=True)}
                    )
                if (
                    max(abs(q)) * DEG >= MAX_SHIFT
                    or max(prior_error, max(abs(cmd - q)) * DEG) >= TRACKING
                ):
                    raise RuntimeError(
                        f"位移或目标偏差达限，偏移 {q.tolist()} 格，目标 {cmd.tolist()} 格"
                    )
                if time.monotonic_ns() - row["current_start_ns"] > 10_000_000:
                    raise RuntimeError("本帧反馈超时")
                op.poll()
                goal = (initial + cmd * directions).tolist()
                for j, value in zip(JOINTS, goal, strict=True):
                    c = robot.calibration[j]
                    if not c.range_min <= value <= c.range_max:
                        raise RuntimeError(f"{j} 目标超出实机行程")
                row["write_ns"] = time.monotonic_ns()
                robot.link.sync_write_register([1, 2, 3, 4, 5], "goal_position", goal, retries=0)
                row["written_ns"] = time.monotonic_ns()
                if i % 5 == 0:
                    op.progress(row)
            except BaseException as exc:
                row["error"] = str(exc)
                raise
            finally:
                writer.writerow(row)
        if not compensated and policy.last.any():
            raise RuntimeError("结束目标未回到原位")
    except BaseException as exc:
        reason = f"停止下发 · {exc}"
        raise
    finally:
        try:
            if primed:
                log.flush()
                print(reason, flush=True)
                op.wait_for_support(reason)
        finally:
            robot.disable_torque(JOINTS, num_retry=3)
        print("前五轴已释放", flush=True)


class ArmPanel(sh.Panel):
    def progress(self, row):
        elapsed = row["t"]
        self.bar["value"] = elapsed
        self.title.config(text="SO-101   |   Five-axis compliance")
        self.info.config(
            text=f"{elapsed:.1f} / {self.duration:.1f} s    {row['mode'].upper()}    {row['section']}\n"
            "Hands off until stopped. Support the forearm before RELEASE."
        )


def collect(path, out, compensated=False, crossover=False):
    old = sh.read_json(path)
    old_servo, _, _ = check_report(old)
    out.mkdir(parents=True, exist_ok=False)
    partial = out / "samples.csv.partial"
    panel = ArmPanel(LENGTH * DT)
    panel.root.title("SO-101  /  Five-axis compliance")
    message = "No commands sent."
    try:
        panel.begin(
            False,
            title="Five-axis compliance",
            stop_text="STOP AND HOLD",
            description="IDs 1-5, 18.8 s, travel limit 3 deg. Support before RELEASE.",
        )
        before = sh.snapshot(sh.PORT, out / "before.json")
        servo, _, _ = check_report(before)
        arm.check_delta(old_servo, servo, 0.25, "与复核起点不符")
        if (
            abs(old["motors"]["6"]["present_position"] - before["motors"]["6"]["present_position"])
            > 10
        ):
            raise ValueError("夹爪开度已变化")
        plan = check(before, compensated, crossover)
        (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")

        def work(op):
            nonlocal message
            robot = sh.PositionFollower(
                SimpleNamespace(port=sh.PORT, serial_profile=REFERENCE, max_tracking_deg=TRACKING)
            )
            robot.connect(timeout_s=0.008)
            try:
                with partial.open("x", newline="") as log:
                    message = "If release is uncertain, cut servo power."
                    record(robot, before, op, log, compensated, crossover)
            finally:
                robot.disconnect()
                final = sh.snapshot(sh.PORT, out / "after.json")
                # 松开后的角度变化单独分析，不用起步的静止判据覆盖使能回读。
                if any(m["operating_mode"] for m in final["motors"].values()):
                    raise RuntimeError("释放后模式异常")
                message = "All six axes off. Position mode confirmed."
                print(message, flush=True)

        es.supervised(panel, work)
        partial.rename(out / "samples.csv")
    except BaseException as exc:
        print(str(exc), flush=True)
        panel.finish(message + "\nSession interrupted.")
        raise
    panel.finish(message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "collect"))
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compensated", action="store_true", help="使用低位双向起动的静差补偿")
    parser.add_argument("--crossover", action="store_true", help="保持扰动序列，互换软硬档顺序")
    args = parser.parse_args()
    print(check(sh.read_json(args.pose), args.compensated, args.crossover), flush=True)
    if args.mode == "collect":
        if args.out is None:
            parser.error("采集需要全新目录")
        collect(args.pose, args.out, args.compensated, args.crossover)
