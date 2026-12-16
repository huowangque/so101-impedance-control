"""合并肩、肘、腕俯仰的双向持位与往返日志，保留各次采集的时钟和原始符号。"""

import argparse
import csv
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

import fit_joint as fit
from current_feedback import sign_by_load


def read_holds(path, *, joint="shoulder_lift", center=-60):
    """温度停机发生在扫角时。只取首段 sweep 之前已结束的持位，不改写中止标记。"""
    with path.open(encoding="utf-8-sig", newline="") as log:
        rows = list(csv.DictReader(log))
    cutoff = next((i for i, r in enumerate(rows) if r["phase"] in ("sweep", "return")), None)
    if not cutoff or rows[cutoff-1]["phase"] != "move" or any(r["error"] for r in rows[:cutoff]):
        raise ValueError("静态段未完整结束")
    spacing = 12 if joint == "wrist_flex" else 8
    expected = {(center+k*spacing, d, "check" if abs(k)==2 else "fit"): 25
                for k in range(-3,4) for d in (1, -1)}
    counts = Counter((float(r[joint+"_ref_deg"]), int(r["direction"]), r["split"])
                     for r in rows[:cutoff] if r["phase"] == "hold")
    if counts != expected:
        raise ValueError("需要七个目标各两个方向，每次完整记录 25 帧")
    return fit.decode_rows(rows[:cutoff])


def read_sweeps(path, *, joint="shoulder_lift"):
    """仅接收等待/过渡段隔开的完整正反扫角。最后一次中断所在档整档排除。"""
    with path.open(encoding="utf-8-sig", newline="") as log:
        rows = list(csv.DictReader(log))
    cutoff = 0
    pending = None
    for key, group in groupby(enumerate(rows), lambda x: x[1]["phase"]):
        part = list(group)
        if any(r["error"] for _, r in part):
            break
        if key != "sweep":
            continue
        last = part[-1][0]
        if last+1 == len(rows) or rows[last+1]["phase"] != "move" or rows[last+1]["error"]:
            break
        speed = int(part[0][1]["speed_deg_s"])
        direction = int(part[0][1]["direction"])
        start = float(part[0][1][joint+"_ref_deg"])
        end = float(part[-1][1][joint+"_ref_deg"])
        if (direction * (end - start) < 25 or any(
                int(r["direction"]) != direction or int(r["speed_deg_s"]) != speed
                or r["split"] != ("check" if speed == 6 else "fit") for _, r in part)):
            raise ValueError("扫角段不完整或分组不一致")
        if direction == 1 and pending is None:
            pending = speed
        elif direction == -1 and pending == speed:
            pending = None
            cutoff = last + 2
        else:
            raise ValueError("扫角方向次序异常")
    if not cutoff:
        raise ValueError("未找到完整的双向扫角")
    return fit.decode_rows(rows[:cutoff])


def load_signed(data, *, joint="shoulder_lift"):
    """使用原始逐帧电流做双向标定，保留驱动坐标，不在配对前平滑。"""
    rows, times, q, current = data
    if rows[0]["source"] != "collect" or rows[0]["joint"] != joint:
        raise ValueError(f"需要 {joint} 真机日志")
    load = np.array([int(r["load_raw"]) for r in rows])
    if np.any(current < 0) or not load.min() < 0 < load.max():
        raise ValueError("此处理只适用无符号电流和双向驱动输出")
    signed = np.array([sign_by_load(i, value) for i, value in zip(current, load)], dtype=float)
    keep = np.isfinite(signed)
    return ([r for r, ok in zip(rows, keep) if ok], times[keep], q[keep],
            signed[keep])


def calibrate(data, *, joint="shoulder_lift"):
    holds, _ = fit.paired_measurements(*load_signed(data, joint=joint))
    return fit.fit_current(holds)


def source_info(path, data):
    rows, times, _, current = data
    return dict(file=str(path), start_ns=int(rows[0]["t0_ns"]), prefix_rows=len(rows),
                mean_period_ms=float(np.mean(np.diff(times))*1000),
                ambiguous_current_in_prefix=sum(1 for r, i in zip(rows, current)
                                                if i and not int(r["load_raw"])))


def analyze(holds_path, sweep_paths, output, *, joint="shoulder_lift", center=-60, audit_speeds=False,
            folded_wrist=False):
    if folded_wrist and joint != "wrist_flex":
        raise ValueError("折叠补测只适用于腕俯仰")
    sweep_center = -21 if folded_wrist else center
    static = read_holds(holds_path, joint=joint, center=center)
    calibration = calibrate(static, joint=joint)
    gain = calibration["current_sign"] * calibration["nm_per_a"]
    # 同一个斜率在各自单向持位上的误差，量化双向均值对迟滞的掩盖。
    single = [s["gravity_nm"] - gain * s["current_a"] - calibration["intercept_nm"]
              for p in calibration["poses"] if p["split"] == "check"
              for s in (p["forward"], p["reverse"])]
    calibration["single_approach_check_rmse_nm"] = float(np.sqrt(np.mean(np.square(single))))
    calibration["signed_slope_nm_per_a"] = gain
    calibration["domain"] = "mean_of_opposite_approaches_in_position_mode"
    calibration["current_definition"] = "abs(Present_Current_A) * sign(rustypot_decoded_Present_Load)"
    gripper = float(static[0][0]["gripper_deg"])
    files = [source_info(holds_path, static)]
    sweeps = []
    independent = []
    audit = [] if audit_speeds else None
    for path in sweep_paths:
        data = read_sweeps(path, joint=joint)
        first = next(r for r in data[0] if r["phase"] != "approach")
        if float(first[joint+"_ref_deg"]) != sweep_center:
            raise ValueError("扫角中心与所选路线不一致")
        if float(data[0][0]["gripper_deg"]) != gripper:
            raise ValueError("持位与扫角的模型夹爪角不一致")
        extra, pairs = fit.paired_measurements(*load_signed(data, joint=joint), sweep_audit=audit)
        if folded_wrist:
            if (len(extra) != 1 or extra[0]["split"] != "check" or extra[0]["target_deg"] != sweep_center
                    or any(extra[0][d]["samples"] != 25 for d in ("forward","reverse"))
                    or data[0][0]["t0_ns"] == static[0][0]["t0_ns"]):
                raise ValueError("缺少独立的折叠双向持位记录")
            a, b = extra[0]["forward"], extra[0]["reverse"]
            mean_a = (a["current_a"]+b["current_a"])/2
            reference = (a["gravity_nm"]+b["gravity_nm"])/2
            prediction = gain*mean_a + calibration["intercept_nm"]
            independent.append(dict(**extra[0],current_a=mean_a,gravity_nm=reference,
                                    predicted_nm=prediction,residual_nm=reference-prediction))
        record = dict(source_info(path, data), speeds_deg_s=[p["command_deg_s"] for p in pairs])
        if audit_speeds:
            record["speeds_recorded_deg_s"] = sorted({int(r["speed_deg_s"]) for r in data[0] if r["phase"] == "sweep"})
        files.append(record)
        sweeps.extend(pairs)
    sweeps.sort(key=lambda p: p["command_deg_s"])
    recorded = audit if audit_speeds else sweeps
    if sorted(p["command_deg_s"] for p in recorded) != [2, 4, 6, 8]:
        raise ValueError("需要 2、4、6、8°/s 各一对完整记录")
    friction = fit.fit_friction(sweeps, calibration)
    # 斜率为负时，在 B >= 0 的约束下最小二乘解位于 B = 0。
    if friction["viscous_nms_per_rad"] < 0:
        fc = float(np.mean([p["friction_nm"] for p in sweeps if p["split"] == "fit"]))
        rmse = {split: float(np.sqrt(np.mean([(p["friction_nm"] - fc)**2
                                              for p in sweeps if p["split"] == split])))
                for split in ("fit", "check")}
        friction["nonnegative_fit"] = dict(coulomb_nm=fc, viscous_nms_per_rad=0., rmse_nm=rmse)
    def count_samples(pairs):
        return sum(p[d]["samples"] for p in pairs for d in ("forward", "reverse"))

    result = dict(source="collect", joint=joint, gripper_deg=gripper, inputs=files,
                  gravity_reference="model/scene.xml, no added camera or cables",
                  ready_for_current_loop=False, static_samples=count_samples(calibration["poses"]),
                  sweep_samples=count_samples(sweeps), calibration=calibration, friction=friction)
    if folded_wrist:
        result.update(folded_check=independent,sweep_center_deg=sweep_center)
    if audit_speeds:
        for pair in audit:
            a, b = pair["forward"], pair["reverse"]
            pair["diagnostic_friction_nm"] = (gain*(a["current_a"]-b["current_a"])-(a["gravity_nm"]-b["gravity_nm"]))/2
        result["sweep_audit"] = dict(limit_deg=.5, pairs=audit)
        result[joint.split("_")[0]+"_center_deg"] = center
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    print(f"双向持位 {gain:.3f} N·m/A，留出 RMSE {calibration['rmse_nm']['check']:.4f} N·m")
    print(f"摩擦拟合 {friction['coulomb_nm']:.4f} N·m，{friction['viscous_nms_per_rad']:+.4f} N·m·s/rad")
    print(f"结果仅供位置模式分析与模型对照，未写入控制器。{output}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=("shoulder","elbow","elbow-low","wrist","wrist-folded"),default="shoulder")
    parser.add_argument("--audit-speeds", action="store_true",
                        help="保留各档诊断，整对排除不满足 0.5° 匀速要求的速度。默认拒绝整次拟合")
    parser.add_argument("--holds", required=True, type=Path)
    parser.add_argument("--sweeps", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    joint, center = {"shoulder":("shoulder_lift",-60), "elbow":("elbow_flex",-53),
                     "elbow-low":("elbow_flex",57),"wrist":("wrist_flex",-43),
                     "wrist-folded":("wrist_flex",-43)}[args.route]
    analyze(args.holds, args.sweeps, args.out, joint=joint, center=center, audit_speeds=args.audit_speeds,
            folded_wrist=args.route=="wrist-folded")
