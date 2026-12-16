"""在 SO-101 上读取姿态，或执行规划好的轨迹并记录反馈。

运行流程可以从 main、run、stream 三个函数读起。run 管理文件和串口，stream
执行控制循环。关节角以度表示，笔尖参考位置以米表示。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

# 五个臂关节按从底座到腕部的顺序排列。第六个舵机控制夹爪，本实验只驱动前五轴。
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
REF_FIELDS = ("t_s", "phase", "x_ref_m", "y_ref_m", "z_ref_m")
JOINT_FIELDS = tuple(f"{joint}_deg" for joint in JOINTS)

# ref_deg 是规划角，sent_deg 是经过驱动限幅的指令角，meas_deg 是编码器实测角。
# 这三项均已换算到模型坐标。其余两项保留舵机坐标下的指令和读数。
ANGLE_COLUMNS = ("ref_deg", "sent_deg", "meas_deg", "servo_sent_deg", "servo_meas_deg")
IO_TIMESTAMPS = ("write_start_ns", "write_end_ns", "read_start_ns", "read_end_ns")
joint_log_columns = [f"{joint}_{column}" for joint in JOINTS for column in ANGLE_COLUMNS]
LOG_FIELDS = ("t0_ns", *REF_FIELDS, *IO_TIMESTAMPS, *joint_log_columns, "error")


def finite(value):
    """将 CSV、命令行参数和驱动读数转换为有限的浮点数。"""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"数值必须有限，收到 {value!r}")
    return number


def positive(value):
    """解析严格大于零的参数，例如允许的最大关节速度。"""
    number = finite(value)
    if number <= 0:
        raise ValueError("参数必须大于零")
    return number


def load_mapping(path):
    """读取五个关节的实测 (方向 sign, 模型零位对应的舵机角 zero_deg)。"""
    with path.open(encoding="utf-8") as source:
        data = json.load(source)
    if set(data) != set(JOINTS):
        raise ValueError(f"映射需要五个关节：{', '.join(JOINTS)}")

    mapping = {}
    for joint, calibration in data.items():
        sign = calibration["sign"]
        if isinstance(sign, bool) or sign not in (-1, 1):
            raise ValueError(f"{joint}.sign 应为 1 或 -1")
        mapping[joint] = (sign, finite(calibration["zero_deg"]))
    return mapping


def to_servo(model, mapping):
    """将按关节名索引的五个模型角换成舵机角。

    例如某轴的 sign=-1、zero_deg=12°，其模型角从 0° 增至 5° 时，舵机角从 12° 降至 7°。
    """
    servo = {}
    for joint in JOINTS:
        sign, zero_deg = mapping[joint]
        servo[joint] = zero_deg + sign * model[joint]
    return servo


def to_model(servo, mapping):
    """将舵机角反算为模型角，供驱动返回值、编码器实测值和参考角相互比较。"""
    model = {}
    for joint in JOINTS:
        sign, zero_deg = mapping[joint]
        model[joint] = sign * (servo[joint] - zero_deg)
    return model


def check_delta(first, second, limit, context):
    """逐轴比较同一坐标下两组角度，limit 是统一的度数或各关节的度数表。"""
    for joint in JOINTS:
        difference = abs(first[joint] - second[joint])
        threshold = limit[joint] if isinstance(limit, dict) else limit
        if difference > threshold + 1e-8:
            raise ValueError(f"{context}，{joint} 差值 {difference:.3f}° 超过 {threshold:.3f}°")


@dataclass
class Sample:
    """轨迹的一行。meta 保存相对时间、运动阶段和笔尖参考位置。

    model 和 servo 各有五个关节，分别存放同一目标姿态在模型和舵机坐标中的角度。
    """

    meta: dict
    model: dict
    servo: dict


def load_plan(path, mapping, step, speed):
    """读整条轨迹，检查规划单步位移（度）和速度（度/秒），提前发现不能执行的目标。"""
    samples = []
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = set(REF_FIELDS + JOINT_FIELDS)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"轨迹缺列：{', '.join(sorted(missing))}")

        for line, row in enumerate(reader, 2):  # CSV 第一行是表头。
            meta = {"t_s": finite(row["t_s"]), "phase": row["phase"]}
            for field in ("x_ref_m", "y_ref_m", "z_ref_m"):
                meta[field] = finite(row[field])
            model = {joint: finite(row[f"{joint}_deg"]) for joint in JOINTS}
            if samples:
                previous = samples[-1]
                interval_s = meta["t_s"] - previous.meta["t_s"]
                if interval_s <= 0:
                    raise ValueError(f"轨迹第 {line} 行时间未严格递增")
                allowed_step_deg = min(step, speed * interval_s)
                check_delta(model, previous.model, allowed_step_deg, f"轨迹第 {line} 行步幅或速度超限")
            elif meta["t_s"] != 0:
                raise ValueError("轨迹必须从 t_s=0 开始")
            samples.append(Sample(meta, model, to_servo(model, mapping)))

    if len(samples) < 2:
        raise ValueError("轨迹至少需要两个采样点")
    return samples


def make_robot(args):
    """加载这台机械臂原有的 LeRobot 标定文件，串口在 run 中打开。"""
    if version("lerobot") != "0.7.0":
        raise RuntimeError("该适配器对应 lerobot[feetech]==0.7.0（Python >=3.12）")
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    config = SO101FollowerConfig(
        port=args.port,
        id=args.id,
        calibration_dir=args.calibration_dir,
        use_degrees=True,
        cameras={},
        max_relative_target=getattr(args, "max_tracking_deg", None),
    )
    robot = SO101Follower(config)
    if not robot.calibration:
        raise ValueError(f"找不到现有标定文件 {robot.calibration_fpath}")
    return robot


def read_position(bus):
    """一次同步读取五轴编码器，返回舵机坐标下的关节角（度）。"""
    result = bus.sync_read("Present_Position", list(JOINTS), num_retry=2)
    return {joint: finite(result[joint]) for joint in JOINTS}


def servo_angle_limit_deg(robot, joint):
    """返回 LeRobot 舵机坐标下的标定半行程（度）。"""
    calibration = robot.calibration[joint]
    motor = robot.bus.motors[joint]
    resolution = robot.bus.resolution(motor.model)
    if not (0 <= calibration.range_min < calibration.range_max < resolution):
        raise ValueError(f"{joint} 舵机标定行程无效")
    # LeRobot 以标定行程中点为 0°，因此角度边界是标定总行程的一半。
    span_ticks = calibration.range_max - calibration.range_min
    return span_ticks * 180.0 / (resolution - 1)


def check_servo_ranges(robot, samples):
    """逐关节检查映射后的整条轨迹是否都在该舵机的标定行程内。"""
    for joint in JOINTS:
        half_range_deg = servo_angle_limit_deg(robot, joint)
        if any(abs(sample.servo[joint]) > half_range_deg for sample in samples):
            raise ValueError(f"{joint} 映射后的目标超过标定行程 ±{half_range_deg:.2f}°")


def action(robot, target):
    """发送五个舵机角，返回驱动限幅后的目标。实测关节角由 read_position 单独获取。"""
    command = {f"{joint}.pos": target[joint] for joint in JOINTS}
    sent = robot.send_action(command)
    return {joint: finite(sent[f"{joint}.pos"]) for joint in JOINTS}


def add_values(record, suffix, values):
    """把一组五轴角度写入本周期日志，例如 shoulder_pan_meas_deg。"""
    for joint in JOINTS:
        record[f"{joint}_{suffix}"] = values[joint]


def wait_for_sample(origin_ns, time_s, period_s, max_late_ms):
    """等待轨迹中指定的下发时刻。迟到超过设定上限或半个周期就终止，以免连续补发。"""
    deadline_ns = origin_ns + round(time_s * 1e9)
    remaining_s = (deadline_ns - time.monotonic_ns()) / 1e9
    if remaining_s > 0:
        time.sleep(remaining_s)
    now_ns = time.monotonic_ns()
    late_ns = now_ns - deadline_ns
    late_limit_ns = min(max_late_ms * 1e6, period_s * 0.5e9)
    if late_ns > late_limit_ns:
        raise RuntimeError(f"控制周期迟到 {late_ns / 1e6:.2f} ms")
    return now_ns


def send_and_measure(robot, target, mapping, row):
    """先写指令再读编码器，分别记录两次调用的主机起止时刻，以纳秒计。"""
    row["write_start_ns"] = time.monotonic_ns()
    try:
        sent = action(robot, target)
    finally:
        row["write_end_ns"] = time.monotonic_ns()
    add_values(row, "servo_sent_deg", sent)
    add_values(row, "sent_deg", to_model(sent, mapping))

    row["read_start_ns"] = time.monotonic_ns()
    try:
        measured = read_position(robot.bus)
    finally:
        row["read_end_ns"] = time.monotonic_ns()
    add_values(row, "servo_meas_deg", measured)
    add_values(row, "meas_deg", to_model(measured, mapping))
    return sent, measured


def stream(robot, samples, mapping, args, file, *, fieldnames=LOG_FIELDS, record_extra=None):
    """执行整条轨迹，每个采样点写一行，并在运动结束或中断时释放五个臂关节的扭矩。"""
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    file.flush()

    # 先检查工作模式和起点。操作者事先将臂摆到规划的起点。
    modes = robot.bus.sync_read("Operating_Mode", list(JOINTS), normalize=False)
    if any(mode != 0 for mode in modes.values()):
        raise ValueError("五个 STS3215 关节都必须处于位置模式")
    start_deg = read_position(robot.bus)
    start_limit_deg = min(args.start_tol_deg, args.max_step_deg)
    check_delta(start_deg, samples[0].servo, start_limit_deg, "当前姿态与轨迹起点不符")

    try:
        # 使能前先写当前位置，防止舵机突然追赶先前保存的目标角。
        hold_deg = action(robot, start_deg)
        check_delta(hold_deg, start_deg, 1e-7, "初始保持指令被限幅")
        robot.bus.enable_torque(list(JOINTS))
        measured_deg = read_position(robot.bus)
        check_delta(measured_deg, samples[0].servo, start_limit_deg, "使能后起点变化")

        # t_s 是从轨迹起点起算的秒数。(串口时间戳 - origin_ns) / 1e9 落在同一时间轴上。
        origin_ns = time.monotonic_ns()
        previous_write_ns = None
        previous_sent_deg = None
        for index, sample in enumerate(samples):
            row = {"t0_ns": origin_ns, **sample.meta}
            add_values(row, "ref_deg", sample.model)
            try:
                time_s = sample.meta["t_s"]
                if index == 0:
                    period_s = samples[1].meta["t_s"]  # 首点 t_s=0，以第一个区间计算容许延迟。
                else:
                    period_s = time_s - samples[index - 1].meta["t_s"]
                now_ns = wait_for_sample(origin_ns, time_s, period_s, args.max_late_ms)

                # 除规划速度外，这里按实际下发间隔检查一次，防止周期抖动产生过大的指令速度。
                check_delta(sample.servo, measured_deg, args.max_tracking_deg, "写入前目标与测量偏差")
                if previous_write_ns is not None:
                    interval_s = (now_ns - previous_write_ns) / 1e9
                    allowed_step_deg = args.max_speed_deg_s * interval_s
                    check_delta(sample.servo, previous_sent_deg, allowed_step_deg,
                                "相邻实际写入时刻对应的指令速度超限")

                sent_deg, measured_deg = send_and_measure(robot, sample.servo, mapping, row)
                previous_write_ns = row["write_start_ns"]
                previous_sent_deg = sent_deg
                check_delta(sent_deg, sample.servo, 1e-7, "驱动对目标限幅")
                check_delta(measured_deg, sent_deg, args.max_tracking_deg, "实测跟踪偏差")
                if record_extra is not None:
                    record_extra(row)
            except BaseException as error:
                # 在读写中途收到串口错误或 Ctrl+C 时，本行仍记录已经取得的字段。
                row["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                writer.writerow(row)
                file.flush()
    finally:
        robot.bus.disable_torque(list(JOINTS), num_retry=5)


def run(args):
    """read 输出一次姿态。run 校验轨迹并采集，全程成功才写出最终文件名。"""
    mapping = load_mapping(args.mapping) if args.mapping else None
    if args.command == "run":
        samples = load_plan(args.plan, mapping, args.max_step_deg, args.max_speed_deg_s)
        partial_path = args.out.with_name(args.out.name + ".partial")
        if args.out.exists() or partial_path.exists():
            raise FileExistsError("采集文件已存在，请指定新的 --out")

    robot = make_robot(args)
    bus = robot.bus
    bus.connect()
    try:
        if not bus.is_calibrated:
            raise ValueError("舵机与所选 ID 的标定文件不一致，请核对 --id 和 --calibration-dir")
        if args.command == "read":
            read_start_ns = time.monotonic_ns()
            measured_deg = read_position(bus)
            read_end_ns = time.monotonic_ns()
            result = {"read_start_ns": read_start_ns, "read_end_ns": read_end_ns, "servo_deg": measured_deg}
            if mapping:
                result["model_deg"] = to_model(measured_deg, mapping)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return

        check_servo_ranges(robot, samples)
        # “x” 以独占方式创建文件。若中途异常，已写入的采样保存在 .partial 中。
        with partial_path.open("x", newline="", encoding="utf-8") as log:
            stream(robot, samples, mapping, args, log)
        # 完整采集有了最终文件名后再移除临时名。os.link 会拒绝覆盖同名实验。
        os.link(partial_path, args.out)
        partial_path.unlink()
        print(args.out)
    finally:
        # read 保持原扭矩状态，轨迹采集涉及的五个关节已经由 stream 处理。
        bus.disconnect(disable_torque=False)


def main():
    """解析 read 或 run 的串口、标定和轨迹参数。"""
    parser = argparse.ArgumentParser(description="SO-101 五轴实机基线采集（LeRobot 0.7.0）")
    commands = parser.add_subparsers(dest="command", required=True)
    read_help = "只读角度，保持原有扭矩状态"
    run_help = "执行轨迹并记录，结束或中断后释放五轴扭矩"
    read = commands.add_parser("read", help=read_help, description=read_help)
    execute = commands.add_parser("run", help=run_help, description=run_help)
    for command in (read, execute):
        command.add_argument("--port", required=True, help="follower 连接的串口")
        command.add_argument("--id", required=True, help="先前标定的 follower ID")
        command.add_argument("--calibration-dir", type=Path, help="包含 ID.json 的现有标定目录")
    read.add_argument("--mapping", type=Path, help="可选，提供后同时输出模型角")
    execute.add_argument("--mapping", type=Path, required=True, help="五关节实测 sign 与 zero_deg")
    execute.add_argument("--plan", type=Path, required=True, help="规划器生成的 plan.csv")
    execute.add_argument("--out", type=Path, required=True, help="新的编码器 CSV 文件路径")
    execute.add_argument("--start-tol-deg", type=positive, default=1.0, help="各关节的起点容许偏差（度）")
    execute.add_argument("--max-step-deg", type=positive, default=1.0, help="每个计划周期的关节最大步幅（度）")
    execute.add_argument("--max-speed-deg-s", type=positive, default=12.0, help="最大关节指令速度（度/秒）")
    execute.add_argument("--max-tracking-deg", type=positive, default=3.0, help="目标与实测的最大关节偏差（度）")
    execute.add_argument("--max-late-ms", type=positive, default=10.0, help="单次允许迟到的上限（毫秒）")
    args = parser.parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        parser.exit(130, "采集已中断，已写入的记录保存在 .partial 文件中。\n")
    except (ValueError, KeyError, RuntimeError, OSError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
