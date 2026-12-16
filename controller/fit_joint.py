"""从位置模式采集日志拟合自重电流标定、库仑摩擦和黏性摩擦，可独立重算。"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from arm import JOINTS, finite
from gravity import GravityModel
from servo_io import CURRENT_MA_PER_COUNT, decode_current_ma


MODEL = Path(__file__).resolve().parents[1] / "model" / "scene.xml"
GRAVITY_AXES = ("shoulder_lift", "elbow_flex", "wrist_flex")


def read_log(path):
    """保留编码器与电流各自的读取时钟，将五轴实测角插值到电流采样时刻。"""
    with path.open(encoding="utf-8-sig", newline="") as log:
        rows = list(csv.DictReader(log))
    if not rows or rows[-1]["phase"] != "done" or any(row["error"] for row in rows):
        raise ValueError("需要完整结束且无采集错误的辨识日志")
    return decode_rows(rows)


def decode_rows(rows):
    """对经完整性检查的同一段记录做时钟对齐，每次采集各用自己的时钟。"""
    first = rows[0]
    for field in ("source", "joint", "gripper_deg", "t0_ns"):
        if any(row[field] != first[field] for row in rows):
            raise ValueError(f"同一次实验的 {field} 必须一致")

    origin = int(first["t0_ns"])

    def times(prefix):
        start = np.array([int(r[f"{prefix}_start_ns"]) - origin for r in rows])
        end = np.array([int(r[f"{prefix}_end_ns"]) - origin for r in rows])
        midpoint = (start + end) * 0.5e-9
        if np.any(end < start) or np.any(np.diff(midpoint) <= 0):
            raise ValueError(f"{prefix} 读取时间戳无效")
        return midpoint

    position_t = times("read")
    current_t = times("current")
    if np.any(current_t < position_t) or np.any(current_t[:-1] >= position_t[1:]):
        raise ValueError("电流与角度的读取顺序不一致")
    measured = np.array([[finite(row[f"{j}_meas_deg"]) for j in JOINTS] for row in rows])
    angles = np.column_stack([np.interp(current_t, position_t, q) for q in measured.T])
    currents = np.array([decode_current_ma(int(row["current_raw"])) for row in rows]) / 1000
    return rows, current_t, angles, currents


def paired_measurements(rows, times, angles, currents, *, tilt_deg=0.0, sweep_audit=None):
    """将同一静态目标或同一档速度的两次经过配对。过渡、停稳等待与换向段均不参与。"""
    joint = rows[0]["joint"]
    axis = JOINTS.index(joint)
    # 从实机停放位展开时，进入测量段的首点才是扫角中心。
    first_measurement = next(r for r in rows if r["phase"] != "approach")
    center = finite(first_measurement[f"{joint}_ref_deg"])
    gripper = finite(rows[0]["gripper_deg"])
    gravity = GravityModel(MODEL, tilt_deg=tilt_deg)
    groups = {}
    for i, row in enumerate(rows):
        phase = row["phase"]
        if phase == "hold":
            level = finite(row[f"{joint}_ref_deg"])
        elif phase == "sweep" and abs(angles[i, axis] - center) <= 10:
            level = finite(row["speed_deg_s"])
        else:
            continue
        key = (phase, level, row["split"])
        direction = int(row["direction"])
        groups.setdefault(key, {}).setdefault(direction, []).append(i)

    def summarize(indices, phase, direction):
        if len(indices) < 3:
            raise ValueError("稳定段采样点不足")
        pose = angles[indices]
        t = times[indices]
        q = pose[:, axis]
        speed = 0.0
        line_error = None
        if phase == "hold":
            if np.ptp(pose, axis=0).max() > 0.5:
                raise ValueError(f"在 {q.mean():.2f}° 附近持位时关节仍在移动")
        else:
            # 对整段实测角做直线拟合，避免逐拍差分放大编码器量化误差。
            slope, intercept = np.polyfit(t - t[0], q, 1)
            speed = math.radians(slope)
            if direction * speed <= 0 or np.ptp(q) < 18:
                raise ValueError("实测扫角未按指定方向覆盖公共角度区间")
            line_error = float(np.max(np.abs(q - (slope * (t - t[0]) + intercept))))
            if line_error > 0.5 and sweep_audit is None:
                raise ValueError("匀速段偏离直线超过 0.5°，请检查跟踪或采样")
        gravity_nm = [
            gravity.holding_torque_nm(dict(zip(JOINTS, a)), gripper_deg=gripper)[joint] for a in pose
        ]
        summary = dict(samples=len(indices), angle_deg=float(q.mean()), speed_rad_s=speed,
                       current_a=float(currents[indices].mean()), gravity_nm=float(np.mean(gravity_nm)))
        if line_error is not None and sweep_audit is not None:
            summary["max_line_error_deg"] = line_error
        return summary

    holds, sweeps = [], []
    for (phase, level, split), directions in sorted(groups.items()):
        if set(directions) != {-1, 1}:
            raise ValueError(f"{phase} {level} 缺少正反向配对数据")
        pair = dict(split=split, forward=summarize(directions[1], phase, 1),
                    reverse=summarize(directions[-1], phase, -1))
        if phase == "hold":
            holds.append(dict(target_deg=level, **pair))
        else:
            # 不放宽 0.5° 判据，任一方向超限时整档只进入诊断记录。
            if sweep_audit is not None:
                accepted = max(pair[d]["max_line_error_deg"] for d in ("forward", "reverse")) <= .5
                sweep_audit.append(dict(command_deg_s=level, accepted=accepted, **pair))
                if not accepted:
                    continue
            sweeps.append(dict(command_deg_s=level, **pair))
    return holds, sweeps


def fit_line(points, x_key, y_key):
    """每对观测等权。留出的独立姿态或速度只参与误差计算。"""
    x = np.array([p[x_key] for p in points])
    y = np.array([p[y_key] for p in points])
    train = np.array([p["split"] == "fit" for p in points], dtype=bool)
    check = np.array([p["split"] == "check" for p in points], dtype=bool)
    if train.sum() < 2 or not check.any() or not np.all(train | check):
        raise ValueError("需要至少两组拟合数据及一组留出数据")
    design = np.column_stack((x, np.ones_like(x)))
    coefficients, _, rank, _ = np.linalg.lstsq(design[train], y[train], rcond=None)
    if rank < 2:
        raise ValueError(f"{x_key} 缺少变化量，无法辨识斜率")
    residuals = y - design @ coefficients
    for point, residual in zip(points, residuals):
        point["residual"] = float(residual)
    rmse = {k: float(np.sqrt(np.mean(residuals[mask]**2))) for k, mask in (("fit", train), ("check", check))}
    return float(coefficients[0]), float(coefficients[1]), rmse


def fit_current(holds):
    """拟合 g = a I + b，I 为原始舵机方向的有符号电流 (A)。"""
    for pair in holds:
        forward, reverse = pair["forward"], pair["reverse"]
        pair["current_a"] = (forward["current_a"] + reverse["current_a"]) / 2
        pair["gravity_nm"] = (forward["gravity_nm"] + reverse["gravity_nm"]) / 2
        pair["approach_gap_ma"] = 1000 * (forward["current_a"] - reverse["current_a"])
    train = [p for p in holds if p["split"] == "fit"]
    if len(train) < 2 or np.ptp([p["current_a"] for p in train]) < CURRENT_MA_PER_COUNT / 1000:
        raise ValueError("持位电流变化不足一个寄存器计数，无法标定")
    slope, offset, rmse = fit_line(holds, "current_a", "gravity_nm")
    if abs(slope) < 1e-10:
        raise ValueError("没有可辨识的重力矩变化")
    return dict(nm_per_a=abs(slope), current_sign=1 if slope > 0 else -1,
                current_zero_ma=-1000 * offset / slope, intercept_nm=offset,
                rmse_nm=rmse, poses=holds)


def fit_friction(sweeps, calibration):
    """正反向取半差，分离随速度换向的摩擦。拟合速度单位为 rad/s。"""
    if not sweeps:
        raise ValueError("没有可用的匀速扫角数据")
    unit = "nm" if calibration else "a"
    for pair in sweeps:
        forward, reverse = pair["forward"], pair["reverse"]
        pair["speed_rad_s"] = (forward["speed_rad_s"] - reverse["speed_rad_s"]) / 2
        half_current = (forward["current_a"] - reverse["current_a"]) / 2
        if calibration:
            signed_gain = calibration["nm_per_a"] * calibration["current_sign"]
            half_gravity = (forward["gravity_nm"] - reverse["gravity_nm"]) / 2
            pair["friction_nm"] = signed_gain * half_current - half_gravity
        else:
            pair["friction_a"] = half_current
    train = [p for p in sweeps if p["split"] == "fit"]
    if len({p["command_deg_s"] for p in train}) < 2:
        raise ValueError("区分库仑与黏性摩擦至少需要两档不同的拟合速度")
    differences = [abs(p["forward"]["current_a"] - p["reverse"]["current_a"]) for p in train]
    if max(differences) < CURRENT_MA_PER_COUNT / 1000:
        raise ValueError("正反向电流差不足一个寄存器计数，无法辨识摩擦")
    viscous, coulomb, rmse = fit_line(sweeps, "speed_rad_s", f"friction_{unit}")
    return {
        "domain": "model_torque" if calibration else "signed_servo_current",
        f"coulomb_{unit}": coulomb, f"viscous_{unit}s_per_rad": viscous,
        f"rmse_{unit}": rmse, "speeds": sweeps,
    }


def analyze(path, destination):
    rows, times, angles, currents = read_log(path)
    joint = rows[0]["joint"]
    holds, sweeps = paired_measurements(rows, times, angles, currents)
    calibration = fit_current(holds) if joint in GRAVITY_AXES else None
    friction = fit_friction(sweeps, calibration)
    result = dict(source=rows[0]["source"], joint=joint, gripper_deg=finite(rows[0]["gripper_deg"]),
                  samples=len(rows),
                  mean_period_ms=1000 * float(np.mean(np.diff(times))),
                  calibration=calibration, friction=friction)
    data = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    with destination.open("x", encoding="utf-8") as file:
        file.write(data + "\n")
    print(f"{result['source']} · {joint} · {len(rows)} 个采样点")
    if calibration:
        print(f"电流标定 {calibration['nm_per_a']:.4f} N·m/A，符号 {calibration['current_sign']:+d}，"
              f"等效零偏 {calibration['current_zero_ma']:.2f} mA，"
              f"留出姿态 RMSE {calibration['rmse_nm']['check']:.4g} N·m")
        key, unit = "nm", "N·m"
    else:
        print("自重力矩变化不足，摩擦参数保留舵机电流方向。")
        key, unit = "a", "A"
    print(f"库仑项 {friction[f'coulomb_{key}']:.5f} {unit}，"
          f"黏性系数 {friction[f'viscous_{key}s_per_rad']:.5f} {unit}·s/rad，"
          f"留出速度 RMSE {friction[f'rmse_{key}']['check']:.4g} {unit}")
    print(destination)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="identify_joint.py 采集的 samples.csv")
    parser.add_argument("--out", type=Path, required=True, help="新的辨识结果 JSON 文件")
    args = parser.parse_args()
    try:
        analyze(args.samples, args.out)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")
