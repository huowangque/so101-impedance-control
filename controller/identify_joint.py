"""在位置模式下采集自重标定和摩擦辨识数据。demo 使用模拟总线，collect 连接从臂。"""

import argparse
import math
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

import arm
from arm import JOINTS, Sample, to_servo
from fit_joint import GRAVITY_AXES, MODEL, analyze
from servo_io import CURRENT_MA_PER_COUNT, CURRENT_REVERSE_BIT, SO101IO, decode_current_ma


# 每次只改变一轴，其余轴保持对应的模型角。夹爪保持原开度。
START_DEG = {
    "shoulder_pan": (0, -40, -30, 15, 0),
    "shoulder_lift": (0, -40, -30, 15, 0),
    "elbow_flex": (0, -60, -20, 0, 0),
    "wrist_flex": (0, -60, -30, 0, 0),
    "wrist_roll": (0, -40, -30, 15, 0),
}
FIELDS = (
    "source", "joint", "gripper_deg", "t0_ns", "t_s", "phase", "direction", "speed_deg_s", "split",
    *arm.IO_TIMESTAMPS, "current_start_ns", "current_end_ns", "current_raw", "current_ma",
    *arm.joint_log_columns, "error",
)


def move_angles(start, end, hz, speed=8):
    """梯形速度曲线，两端各用约 0.5 s 加减速。返回起点之后的各拍角度。"""
    distance = abs(end - start)
    if not distance:
        return
    direction = 1 if end > start else -1
    ramp = round(0.5 * hz)
    steps = math.ceil(distance * hz / speed) + ramp
    step_deg = distance / (steps - ramp)
    for i in range(1, steps + 1):
        if i < ramp:
            travel = step_deg * i**2 / (2 * ramp)
        elif i > steps - ramp:
            travel = distance - step_deg * (steps - i)**2 / (2 * ramp)
        else:
            travel = step_deg * (i - 0.5 * ramp)
        yield start + direction * travel


def make_plan(args, mapping, *, start_pose=None, offsets=(-40, -30, -20, 0, 20, 30, 40),
              turnaround=45, sweeps_only=False, speeds=(2, 4, 6, 8)):
    """先从正反方向依次进入各静态点，再按四档速度双向穿过同一角度区间。"""
    joint, hz = args.joint, args.hz
    pose = dict(zip(JOINTS, START_DEG[joint])) if start_pose is None else start_pose.copy()
    center = pose[joint]
    samples = []

    def append(angle, phase="move", direction=0, speed=0, split=""):
        model = {**pose, joint: angle}
        meta = dict(source=args.command, joint=joint, gripper_deg=args.gripper_deg,
                    t_s=len(samples) / hz, phase=phase, direction=direction,
                    speed_deg_s=speed, split=split)
        samples.append(Sample(meta, model, to_servo(model, mapping)))

    def move(end, speed=8, sweep=False):
        start = samples[-1].model[joint]
        direction = 1 if end > start else -1
        for angle in move_angles(start, end, hz, speed):
            if sweep and abs(angle - center) <= 13:
                append(angle, "sweep", direction, speed, "check" if speed == 6 else "fit")
            else:
                append(angle)

    append(center)
    if joint in GRAVITY_AXES and not sweeps_only:
        for direction in (1, -1):
            move(center - direction * turnaround)
            for offset in offsets[::direction]:
                angle = center + offset
                move(angle)
                for _ in range(hz):
                    append(angle, "settle")
                for _ in range(hz):
                    append(angle, "hold", direction, split="check" if abs(offset) == offsets[-2] else "fit")

    move(center - 18)
    for speed in speeds:
        move(center + 18, speed, sweep=True)
        move(center - 18, speed, sweep=True)
    move(center)
    append(center, "done")
    return samples


def check_path(samples, gripper_deg):
    """用当前 XML 检查指令的关节行程和接触。相同姿态只算一次。"""
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    names = (*JOINTS, "gripper")
    qpos = [model.joint(name).qposadr[0] for name in names]
    limits = np.array([model.joint(name).range for name in names])
    poses = {tuple(sample.model[j] for j in JOINTS) for sample in samples}
    for pose in poses:
        angles = np.deg2rad((*pose, gripper_deg))
        if np.any(angles < limits[:, 0]) or np.any(angles > limits[:, 1]):
            raise ValueError(f"辨识姿态超出模型行程 {pose}")
        data.qpos[qpos] = angles
        mujoco.mj_forward(model, data)
        if data.ncon:
            raise ValueError(f"辨识姿态在模型中发生接触 {pose}")


def record(robot, samples, mapping, args, log, *, clock_ns=time.monotonic_ns):
    """沿用 arm.stream 的位置指令、起点、跟踪检查及停机逻辑，在编码器读完后读电流。"""
    def record_current(row):
        joint = row.get("current_joint", args.joint)
        row["current_start_ns"] = clock_ns()
        try:
            raw = robot.bus.read("Present_Current", joint, normalize=False, num_retry=2)
        finally:
            row["current_end_ns"] = clock_ns()
        row["current_raw"] = raw
        row["current_ma"] = decode_current_ma(raw)

    limits = SimpleNamespace(start_tol_deg=1.0, max_step_deg=1.0, max_speed_deg_s=12.0,
                             max_tracking_deg=args.max_tracking_deg, max_late_ms=10.0)
    extra = tuple(key for key in samples[0].meta if key not in FIELDS)
    arm.stream(robot, samples, mapping, limits, log, fieldnames=FIELDS + extra, record_extra=record_current)


def collect(samples, mapping, args, log):
    if getattr(args, "serial_profile", None):
        from serial_position import PositionFollower
        robot = PositionFollower(args)
    else:
        robot = arm.make_robot(args)
    robot.bus.connect()
    try:
        if not robot.bus.is_calibrated:
            raise ValueError("舵机与所选 ID 的标定文件不一致")
        arm.check_servo_ranges(robot, samples)
        diagnostics = SO101IO(robot, mapping).read_diagnostics()["joints"]
        for joint in {s.meta.get("current_joint", args.joint) for s in samples}:
            if not diagnostics[joint]["current_feedback_configured"]:
                raise ValueError(f"{joint} 的相位设置不支持电流反馈")
        if any(info["status_raw"] for info in diagnostics.values()):
            raise ValueError("存在舵机报警，请用 servo_io.py read 查看状态")
        record(robot, samples, mapping, args, log)
    finally:
        robot.bus.disconnect(disable_torque=False)


def demo(samples, mapping, args, log, *, model=None, signed_gains=None):
    """构造带跟踪滞后、方向摩擦、量化和电流噪声的观测，用已知参数核对辨识结果。"""
    from unittest.mock import patch
    from replay import Clock, ReplayArm

    if model is None:
        model = mujoco.MjModel.from_xml_path(str(MODEL))
    if signed_gains is None:
        signed_gains = {args.joint: -0.86}
    data = mujoco.MjData(model)
    data.joint("gripper").qpos[0] = math.radians(args.gripper_deg)
    dofs = {joint: model.joint(joint).dofadr[0] for joint in signed_gains}
    rng = np.random.default_rng(101)
    pose = samples[0].model.copy()
    alpha = 1 - math.exp(-1 / (0.04 * args.hz))
    encoder_step = 360 / 4095
    positions, currents = [], []
    for sample in samples:
        measured_joint = sample.meta.get("current_joint", args.joint)
        speed = math.radians((sample.model[measured_joint] - pose[measured_joint]) * alpha * args.hz)
        for joint in JOINTS:
            pose[joint] += (sample.model[joint] - pose[joint]) * alpha
            data.joint(joint).qpos[0] = math.radians(pose[joint])
        mujoco.mj_forward(model, data)
        gravity_nm = data.qfrc_bias[dofs[measured_joint]]
        friction_nm = 0.052 * np.sign(speed) + 0.60 * speed
        if sample.meta["phase"] == "hold":
            friction_nm = 0.018 * sample.meta["direction"]
        current_ma = 13.0 + 1000 * (gravity_nm + friction_nm) / signed_gains[measured_joint] + rng.normal(0, 3.0)
        counts = round(float(current_ma) / CURRENT_MA_PER_COUNT)
        currents.append(abs(counts) | (CURRENT_REVERSE_BIT if counts < 0 else 0))
        servo = to_servo(pose, mapping)
        positions.append({j: round(value / encoder_step) * encoder_step for j, value in servo.items()})

    class CurrentReplay(ReplayArm):
        def read(self, register, joint, *, normalize, num_retry):
            expected = samples[self.sample].meta.get("current_joint", args.joint)
            if register != "Present_Current" or joint != expected or normalize:
                raise ValueError("模拟总线只接受选定关节的原始电流读取")
            self.clock.sleep(0.0002)
            return currents[self.sample]

    clock = Clock(1_000_000_000_000)
    robot = CurrentReplay(clock, positions)
    with patch.object(arm, "time", clock):
        record(robot, samples, mapping, args, log, clock_ns=clock.monotonic_ns)


def capture_options(parser, joints, default_joint):
    commands = parser.add_subparsers(dest="command", required=True)
    simulated = commands.add_parser("demo", help="用模拟总线检查采集和拟合")
    hardware = commands.add_parser("collect", help="用从臂位置模式执行扫角并采集")
    for command in (simulated, hardware):
        command.add_argument("--out", type=Path, required=True, help="新建实验目录")
        command.add_argument("--joint", choices=joints, default=default_joint, required=default_joint is None)
        command.add_argument("--gripper-deg", type=arm.finite, default=0.0, help="固定的夹爪模型角")
        command.add_argument("--hz", type=int, choices=(20, 25, 50, 100), default=50)
        command.set_defaults(max_tracking_deg=3.0)
    hardware.add_argument("--port", required=True)
    backend = hardware.add_mutually_exclusive_group(required=True)
    backend.add_argument("--id", help="LeRobot 的 follower ID")
    backend.add_argument("--serial-profile", type=Path, help="robot 环境，使用已核对的 first_connect.py 实机报告")
    hardware.add_argument("--calibration-dir", type=Path)
    hardware.add_argument("--mapping", type=Path, required=True)
    return commands, simulated, hardware


def capture(args, plan, simulate):
    """记录整次实验，成功结束后才把临时文件改名。"""
    if args.command == "demo":
        mapping = {joint: ((-1)**i, 2.0 * i) for i, joint in enumerate(JOINTS)}
    else:
        mapping = arm.load_mapping(args.mapping)
    samples = plan(args, mapping)
    check_path(samples, args.gripper_deg)
    start = tuple(samples[0].model[j] for j in JOINTS)
    print(f"{args.joint} 起止姿态 {start}°，时长 {samples[-1].meta['t_s']:.2f} s")
    args.out.mkdir(parents=True, exist_ok=False)
    partial = args.out / "samples.csv.partial"
    with partial.open("x", encoding="utf-8", newline="") as log:
        if args.command == "demo":
            simulate(samples, mapping, args, log)
        else:
            collect(samples, mapping, args, log)
    path = args.out / "samples.csv"
    partial.rename(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    capture_options(parser, JOINTS, "shoulder_lift")
    args = parser.parse_args()
    try:
        path = capture(args, make_plan, demo)
        analyze(path, args.out / "results.json")
    except KeyboardInterrupt:
        parser.exit(130, "辨识已中断。\n")
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
