"""SO-101 五轴实机与 MuJoCo 的方向和零位标定。串口只用于读取。"""

import argparse
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import mujoco
import numpy as np
import rustypot

import arm
from arm import JOINTS
from first_connect import DEFINITION, MODEL_NUMBER, read_arm, relative_deg


MODEL = Path(__file__).resolve().parents[1] / "model" / "scene.xml"
STEPS = ("reference", *JOINTS, "check")
POSITIVE = (
    "从上方俯视，底座顺时针转",
    "大臂向夹爪伸出的方向前倾",
    "大臂不动，前臂向下转",
    "前臂不动，腕部向下转",
    "从夹爪尖端朝腕部看，夹爪顺时针转",
)
REGISTERS = ("model_number", "angular_resolution", "min_position_limit", "max_position_limit",
             "homing_offset", "phase")


def poses(model):
    """按模型轴心计算直角基准。大臂竖直、前臂和腕轴水平、夹爪铰轴水平。"""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    centers = np.array([data.joint(j).xanchor for j in JOINTS[1:]])
    links = np.diff(centers, axis=0)
    upper, lower, wrist = np.degrees(np.arctan2(links[:, 2], links[:, 0]))
    hinge = data.joint("gripper").xaxis
    roll = np.degrees(np.arctan2(-hinge[2], -hinge[1]))
    ref = np.array([0., upper - 90, lower - upper + 90, wrist - lower, roll])
    return {"reference": ref, "check": ref + [45, 45, -45, -45, 90]}


def set_pose(model, data, angles, *, display_only=False):
    """给模型直接赋关节位置，前向运动学不经过伺服器或物理积分。"""
    for name, value in zip(JOINTS, angles, strict=True):
        rad = np.radians(arm.finite(value))
        low, high = model.joint(name).range
        if not display_only and not low <= rad <= high:
            raise ValueError(f"{name} 的模型角 {value:.2f}° 超出 XML 行程")
        data.joint(name).qpos[0] = rad
    mujoco.mj_forward(model, data)
    site = data.site("gripperframe")
    return site.xpos.copy(), site.xmat.reshape(3, 3).copy()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data, mode="w"):
    with path.open(mode, encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def encoder_pose(report, reference=None):
    """取各轴 10 帧同步编码器的中位数，检查本次采样与基准采用同一编码器坐标。"""
    frames = report.get("arm_frames", [])
    if len(frames) < 10:
        raise ValueError("需要完整的五轴同步读取记录")
    if any(any(f["present_position"]["packet_status"]) for f in frames):
        raise ValueError("编码器应答状态异常")
    raw = np.array([f["present_position"]["raw"] for f in frames], dtype=float)
    angles = []
    for i, joint in enumerate(JOINTS):
        key = str(i + 1)
        m = report["motors"][key]
        if m.get("error") or m["expected_joint"] != joint or m["model_number"] != MODEL_NUMBER:
            raise ValueError(f"ID {key} 的型号或顺序与 {joint} 不符")
        if "servo_deg" not in m or m["status"] or m["packet_status"]:
            raise ValueError(f"{joint} 的角度配置或舵机状态异常")
        if reference:
            for name in REGISTERS:
                if m[name] != reference["motors"][key][name]:
                    raise ValueError(f"{joint} 的 {name} 已改变，不能混用两次采集")
        deg = relative_deg(raw[:, i], m["min_position_limit"], m["max_position_limit"])
        if np.ptp(deg) > 0.5:
            raise ValueError(f"{joint} 在采样期间变化 {np.ptp(deg):.2f}°，请保持静止后重采")
        angles.append(float(np.median(deg)))
    return np.array(angles)


def direction(step, delta):
    """正向单轴拨动只决定符号，不把拨动量当作已知模型角。"""
    i = JOINTS.index(step)
    moved = int(np.argmax(np.abs(delta)))
    if abs(delta[moved]) < 5:
        raise ValueError(f"{step} 变化不足 5°，请从拨动前的姿态单独正向拨动约 10–15°")
    if moved != i:
        raise ValueError(f"预期 {step} 对应 ID {i+1}，实际变化最大的是 ID {moved+1}，请核实轴序")
    if abs(delta[i]) >= 180:
        raise ValueError(f"{step} 读数可能跨过编码器回绕点，请复查原始计数及行程")
    # 单轴拨动不用于拟合零位。只需确认越过辨向阈值的是唯一且占主导的轴。
    other = np.max(np.abs(np.delete(delta, i)))
    if other >= 5 or 2 * other > abs(delta[i]):
        raise ValueError(f"其他关节最大变化 {other:.2f}°，请让目标轴单独达到 5° 且变化量至少为其他轴的两倍")
    return 1 if delta[i] > 0 else -1


def capture(args):
    run, step = args.run, args.step
    if (run / "mapping.json").exists() or (step == "reference" and (run / "reference.json").exists()):
        raise ValueError("该轮已有基准或已完成，请为新基准使用新目录")
    ref = None if step == "reference" else read_json(run / "reference.json")
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    known = poses(model).get(step)
    if args.angles_deg is not None:
        if step in JOINTS:
            raise ValueError("单轴辨向不需要指定模型角")
        known = np.array(args.angles_deg)
    if known is not None:
        set_pose(model, mujoco.MjData(model), known)
    before = None
    if getattr(args, "direction_base", None):
        if step not in JOINTS:
            raise ValueError("--direction-base 只用于单轴辨向")
        before = read_json(args.direction_base)
        encoder_pose(before, ref)
    if args.report:
        report = read_json(args.report)
    else:
        report = read_arm(args.port, args.baudrate, interval_s=0.05)
        report["motors"] = {str(k): v for k, v in report["motors"].items()}
    servo = encoder_pose(report, ref)
    if step in JOINTS:
        if before is not None:
            report["before_move"] = before
        delta = servo - encoder_pose(report.get("before_move", ref), ref)
        sign = direction(step, delta)
        print(f"{step} 方向 {sign:+d}，五轴变化 {delta.round(2)}°")
    else:
        report["known_model_deg"] = known.tolist()
        print(f"{step} 外部对齐的模型角 {known.round(3)}°")
    report["step"] = step
    report["median_servo_deg"] = dict(zip(JOINTS, servo))
    run.mkdir(parents=True, exist_ok=True)
    save_json(run / f"{step}.json", report)
    print(f"舵机角 {servo.round(3)}°，已保存到 {run / (step + '.json')}")


def estimate(run):
    """仅从 A 和逐轴拨动估计参数。给镜像预览使用，不生成控制用文件。"""
    ref = read_json(run / "reference.json")
    base = encoder_pose(ref)
    q0 = np.array(ref["known_model_deg"])
    params, changes = {}, {}
    for i, joint in enumerate(JOINTS):
        # 局部前后差只用于判定正负号。模型零位始终从 A 对齐姿态计算。
        record = read_json(run / f"{joint}.json")
        prior = record.get("before_move", ref)
        delta = encoder_pose(record, ref) - encoder_pose(prior, ref)
        sign = direction(joint, delta)
        changes[joint] = delta.tolist()
        params[joint] = dict(sign=sign, zero_deg=float(base[i] - sign * q0[i]))
    mapping = {j: (p["sign"], p["zero_deg"]) for j, p in params.items()}
    return mapping, params, changes


def preview_mapping(run, anchor=None):
    """可用额外姿态局部修正只读镜像。原来的 A 和验收计算不变。"""
    mapping, _, _ = estimate(run)
    if anchor is None:
        return mapping
    hint = read_json(anchor)
    report = read_json(anchor.parent / hint["report"])
    servo = encoder_pose(report, read_json(run / "reference.json"))
    for joint, angle in hint["estimated_model_deg"].items():
        sign, _ = mapping[joint]
        mapping[joint] = (sign, float(servo[JOINTS.index(joint)]) - sign * arm.finite(angle))
    return mapping


def solve(run, tolerance_deg):
    """用基准与正向拨动求映射。check 只用于检验，不能参与零偏拟合。"""
    if (run / "mapping.json").exists():
        raise ValueError("该轮已完成，已保留原映射和复核报告")
    ref = read_json(run / "reference.json")
    check = read_json(run / "check.json")
    q_check = np.array(check["known_model_deg"])
    if np.any(np.abs(q_check - ref["known_model_deg"]) <= tolerance_deg):
        raise ValueError("复核姿态每轴与基准的角差都应大于验收容差，才能验证方向")
    mapping, params, changes = estimate(run)
    observed = dict(zip(JOINTS, encoder_pose(check, ref)))
    mapped = arm.to_model(observed, mapping)
    error = np.array([mapped[j] for j in JOINTS]) - q_check
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    pos, rot = set_pose(model, data, q_check)
    result = dict(tolerance_deg=tolerance_deg, changes_deg=changes, parameters=params,
                  check_target_deg=dict(zip(JOINTS, q_check)), check_mapped_deg=mapped,
                  error_deg=dict(zip(JOINTS, error)), max_error_deg=float(np.max(np.abs(error))))
    try:
        measured_pos, measured_rot = set_pose(model, data, [mapped[j] for j in JOINTS])
    except ValueError as exc:
        result["range_error"] = str(exc)
    else:
        cosine = (np.trace(rot.T @ measured_rot) - 1) / 2
        result["model_fk_delta_mm"] = float(1000 * np.linalg.norm(measured_pos - pos))
        result["model_fk_delta_deg"] = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    result["passed"] = "range_error" not in result and result["max_error_deg"] <= tolerance_deg
    save_json(run / "validation.json", result)
    for j, p in params.items():
        print(f"{j:15} 方向 {p['sign']:+d}  零位 {p['zero_deg']:8.3f}°  复核误差 {result['error_deg'][j]:+7.3f}°")
    if not result["passed"]:
        raise ValueError(f"独立姿态复核未通过，详见 {run / 'validation.json'}")
    save_json(run / "mapping.json", params, mode="x")
    print(f"已生成 {run / 'mapping.json'}")
    return result


def follow_pose(bus, reference, mapping, model, data):
    """一帧镜像只发一次五轴位置读取，不向舵机回写仿真状态。"""
    readings = bus.sync_read_register_with_error([1, 2, 3, 4, 5], "present_position")
    servo = {}
    for i, (joint, (raw, status)) in enumerate(zip(JOINTS, readings, strict=True), 1):
        if status:
            raise RuntimeError(f"{joint} 编码器应答状态 {status:#04x}")
        motor = reference["motors"][str(i)]
        servo[joint] = relative_deg(raw, motor["min_position_limit"], motor["max_position_limit"])
    mapped = arm.to_model(servo, mapping)
    # 显示真实读数，不把超出模型行程的角度钳在限位上。复核仍使用严格行程。
    set_pose(model, data, [mapped[j] for j in JOINTS], display_only=True)
    return mapped


@contextmanager
def passive_window(model, data):
    """等 MuJoCo 的渲染线程释放窗口再退出，避免 GLFW 在销毁过程中被终止。"""
    import mujoco.viewer

    before = set(threading.enumerate())
    window = mujoco.viewer.launch_passive(model, data)
    started = set(threading.enumerate()) - before
    try:
        yield window
    finally:
        window.close()
        for thread in started:
            thread.join()


def mirror(args):
    if args.preview:
        mapping = preview_mapping(args.run, args.preview_anchor)
        print("只读预览，使用未通过独立复核的估计量，不写入 mapping.json。", flush=True)
    else:
        if args.preview_anchor:
            raise ValueError("--preview-anchor 只能配合 --preview 使用")
        mapping = arm.load_mapping(args.run / "mapping.json")
    reference = read_json(args.run / "reference.json")
    baud = reference["baudrate"]
    report = read_arm(args.port, baud)
    report["motors"] = {str(k): v for k, v in report["motors"].items()}
    encoder_pose(report, reference)
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    data.joint("gripper").qpos[0] = np.radians(args.gripper_deg)
    if args.side_view:
        model.vis.global_.orthographic = 1
        model.vis.global_.fovy = 0.48
    with rustypot.Bus(args.port, baud, 0.05, dict.fromkeys(range(1, 6), DEFINITION)) as bus:
        initial = follow_pose(bus, reference, mapping, model, data)
        with passive_window(model, data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = (0.14, 0, 0.19)
                viewer.cam.distance = 0.76
                viewer.cam.azimuth, viewer.cam.elevation = 75, -22
                if args.side_view:
                    # 按启动时的底座方向摆正相机，便于与实物侧照核对轴心高度。
                    viewer.cam.orthographic = 1
                    viewer.cam.azimuth = 90 - initial["shoulder_pan"]
                    viewer.cam.elevation = 0
                    viewer.cam.distance = 1
            while viewer.is_running():
                start = time.monotonic()
                with viewer.lock():
                    angles = follow_pose(bus, reference, mapping, model, data)
                title = "PREVIEW   /   unverified" if args.preview else "READ ONLY"
                if args.preview_anchor:
                    title = "PREVIEW   /   adjusted, unverified"
                lines = []
                for j in JOINTS:
                    low, high = np.degrees(model.joint(j).range)
                    flag = "" if low <= angles[j] <= high else "   outside XML"
                    lines.append(f"{j:16}  {angles[j]:+6.1f} deg{flag}")
                viewer.set_texts((None, None, "\n".join(["SO-101  " + title, *lines]), None))
                viewer.sync()
                time.sleep(max(0., 1 / 25 - (time.monotonic() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("guide", help="显示默认的两组姿态和逐轴正方向")
    sample = commands.add_parser("sample", help="手动摆好后只读采样，或导入一份接机报告")
    sample.add_argument("--step", required=True, choices=STEPS)
    source = sample.add_mutually_exclusive_group(required=True)
    source.add_argument("--port")
    source.add_argument("--report", type=Path, help="该姿态下 first_connect.py 的只读报告")
    sample.add_argument("--direction-base", type=Path, help="单轴正向拨动前的只读报告，默认使用 A")
    sample.add_argument("--baudrate", type=int, default=1_000_000)
    sample.add_argument("--angles-deg", type=arm.finite, nargs=5, help="基准或复核的实测模型角，按关节顺序")
    fit = commands.add_parser("fit", help="离线计算方向和零位，复核通过后生成 mapping.json")
    fit.add_argument("--tolerance-deg", type=arm.positive, default=1.0, help="单轴复核容差，默认 1°")
    view = commands.add_parser("mirror", help="通过只读串口实时将五个关节映射到 MuJoCo")
    view.add_argument("--port", required=True)
    view.add_argument("--preview", action="store_true", help="直接用 A 基准和五次辨向只读预览，不生成控制参数文件")
    view.add_argument("--preview-anchor", type=Path, help="仅预览可用，按额外姿态的估计角更新指定轴的零位")
    view.add_argument("--side-view", action="store_true", help="从启动时的正侧面平视，使用正交投影")
    view.add_argument("--gripper-deg", type=arm.finite, default=0., help="夹爪固定模型角")
    for command in (sample, fit, view):
        command.add_argument("--run", type=Path, required=True, help="本轮标定目录")
    args = parser.parse_args()
    try:
        if args.command == "guide":
            known = poses(mujoco.MjModel.from_xml_path(str(MODEL)))
            print("reference", known["reference"].round(4), "°")
            print("每次从基准开始，仅将下列一轴沿正向拨动约 10–15°。")
            for i, (j, explanation) in enumerate(zip(JOINTS, POSITIVE), 1):
                print(f"{i}  {j:15} {explanation}")
            print("check    ", known["check"].round(4), "°")
        elif args.command == "sample":
            capture(args)
        elif args.command == "fit":
            solve(args.run, args.tolerance_deg)
        else:
            mirror(args)
    except KeyboardInterrupt:
        parser.exit(130, "已停止读取。\n")
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
