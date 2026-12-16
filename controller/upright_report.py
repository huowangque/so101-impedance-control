"""PWM 外环、电流回读、控制空窗和模型爪尖位移。只回放已保存的日志。"""

import argparse
import csv
import gzip
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

import upright_control as uc
from forearm_law import make_law
from free_return import BLEND, FreeReturn, valid_commands
from gravity import forearm_point
from pwm_arm import dump
from upright_station import LIMITS

# 操作者给出的最终允许偏差，针对前臂标记点，不改变运动保护阈值。
RETURN_TOLERANCE_MM = 10.0


def rows(file):
    """新会话为 CSV，仓库中两份逐拍归档为无损压缩的 CSV。"""
    if file.name == "current.csv" and file.with_suffix(".csv.gz").exists():
        source = gzip.open(file.with_suffix(".csv.gz"), "rt", encoding="utf-8", newline="")
    else:
        source = file.open(encoding="utf-8", newline="")
    with source as f:
        return list(csv.DictReader(f))


def steps(items):
    s = np.array([int(r["read_ns"]) for r in items])
    return np.diff(s) * 1e-6


def q_matrix(items, key):
    return np.array([[float(r[j + "_" + key]) for j in uc.JOINTS] for r in items])


def position_track(q, ref, *, forearm=False):
    m = mj.MjModel.from_xml_path(str(uc.MODEL))
    d = mj.MjData(m)
    point = m.site("gripperframe").id
    body = m.site_bodyid[point]
    points = []
    for angles in [ref, *q]:
        d.qpos[:] = np.radians([*angles, 22.3])
        mj.mj_kinematics(m, d)
        points.append(
            forearm_point(d.xanchor)
            if forearm
            else d.xpos[body] + d.xmat[body].reshape(3, 3) @ m.site_pos[point]
        )
    return 1000 * (np.array(points[1:]) - points[0])


def tip_track(q, ref):
    return position_track(q, ref)


# 仅供 run20 逐拍复算。
START_PWM = 60
START_MA = 13.0
START_SECONDS = 3.0
START_END_M = 0.065


class Run20Replay(FreeReturn):
    """只供复算 run20。后续实机入口不再给肩轴设置这个起步限幅。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_assist = True
        self.started_ns = None

    def outer(self, angles, t_ns):
        dt, q, g, fb = super().outer(angles, t_ns)
        x = self.task["x_m"] - self.task["x0_m"]
        if self.start_assist:
            # run19 同一姿态位置回中时，肩轴首次内移约为 +6% / 13 mA。
            # 只为向内的起步请求预留余量，时间或距离先到即退回 run18 上限。
            if self.started_ns is None:
                self.started_ns = t_ns
            elapsed = (t_ns - self.started_ns) * 1e-9
            if x <= START_END_M or elapsed >= START_SECONDS or self.tick > uc.HZ * START_SECONDS:
                self.start_assist = False
            inward = g["shoulder_lift"] + fb[1] + self.extra[1] < 0
            ratio = (
                min(
                    self.smooth((x - START_END_M) / 0.008),
                    self.smooth((START_SECONDS - elapsed) / 0.25),
                )
                if self.start_assist and inward
                else 0.0
            )
            ma = list(uc.CURRENT)
            ma[1] += ratio * (START_MA - ma[1])
            self.inner[1].maximum = round(uc.LIMITS[1] + ratio * (START_PWM - uc.LIMITS[1]))
            self.cfg = replace(self.cfg, ma=tuple(ma))
        return dt, q, g, fb


def replay(
    items,
    ref,
    tuning=uc.JOINT_GAINS,
    *,
    takeover=None,
    blend=None,
    start_assist=False,
    slow_friction=0.0,
):
    torque_current = tuple(tuning.ma[1:3]) == (None, None) and takeover is not None
    if takeover is not None:
        cls = Run20Replay if start_assist else FreeReturn
        law = cls(
            ref,
            takeover,
            blend=BLEND if blend is None else blend,
            torque_current=torque_current,
            slow_friction=slow_friction,
        )
    else:
        law = make_law(ref, tuning=tuning)
    for r in items:
        q = [float(r[j + "_angle_deg"]) for j in uc.JOINTS]
        u = [int(r[j + "_load"]) for j in uc.JOINTS]
        ma = [float(r[j + "_current_ma"]) for j in uc.JOINTS]
        stamp = (int(r["read_ns"]) + int(r["end_ns"])) // 2
        cmd, _stats = law.step(q, u, ma, stamp)
        if cmd != [int(r[j + "_command"]) for j in uc.JOINTS]:
            raise ValueError(f"无法复现第 {r['frame']} 拍")
        if any(abs(float(r[key]) - value) > 1e-9 for key, value in law.task.items()):
            raise ValueError(f"任务空间数据不符，第 {r['frame']} 拍")
        if start_assist:
            upper = START_PWM if law.start_assist else LIMITS[1]
            if not -LIMITS[1] <= cmd[1] <= upper or any(abs(cmd[i]) > LIMITS[i] for i in (0, 2, 3, 4)):
                raise ValueError("run20 PWM 超限")
        elif takeover is not None:
            if not valid_commands(cmd, torque_current=torque_current):
                raise ValueError("回位 PWM 超限")
        elif isinstance(tuning, uc.WholeArmGains) and tuning.pwm[0] is None:
            if any(abs(x) > uc.STS_PWM_FULL_SCALE for x in cmd):
                raise ValueError("超出 STS 编码范围")
        elif any(abs(x) > lim for x, lim in zip(cmd, LIMITS, strict=True)):
            raise ValueError("PWM 超限")
    return len(items)


def metrics(
    part,
    ref,
    tuning=uc.JOINT_GAINS,
    *,
    takeover=None,
    blend=None,
    start_assist=False,
    slow_friction=0.0,
):
    q = q_matrix(part, "angle_deg")
    dist = tip_track(q, ref)
    peak_norm = np.linalg.norm(dist, axis=1)
    angles = abs(q - ref)
    current = q_matrix(part, "current_ma")
    target = q_matrix(part, "target_ma")
    load = q_matrix(part, "load")
    command = q_matrix(part, "command")
    phases = np.array([r["phase"] for r in part])
    pad = position_track(q, ref, forearm=True)
    baseline = pad[phases == "balance"][-50:].mean(axis=0) if "balance" in phases else np.zeros(3)
    pad -= baseline
    res = {
        "replayed": replay(
            part,
            ref,
            tuning,
            takeover=takeover,
            blend=blend,
            start_assist=start_assist,
            slow_friction=slow_friction,
        ),
        "peak_ma": abs(current).max(axis=0).tolist(),
        "peak_pwm_pct": (0.1 * abs(command).max(axis=0)).tolist(),
        "max_read_ms": max(int(r["end_ns"]) - int(r["read_ns"]) for r in part) * 1e-6,
        "max_temp_c": max(int(r["max_temp_c"]) for r in part),
        "min_voltage": min(float(r["min_voltage_v"]) for r in part),
        "interval_ms": np.percentile(steps(part), [50, 99, 100]).tolist() if len(part) > 1 else [],
        "same_previous_command": (load[1:] == command[:-1]).sum(axis=0).tolist(),
        "unknown_sign": ((load == 0) & (current != 0)).sum(axis=0).tolist(),
        "phase_stats": {},
    }
    for phase in dict.fromkeys(phases):
        idx = np.flatnonzero(phases == phase)
        matching = idx[idx < len(phases) - 1]
        entry = {
            "n": len(idx),
            "max_tip_mm": float(peak_norm[idx].max()),
            "max_pad_mm": float(np.linalg.norm(pad[idx], axis=1).max()),
            "last_200ms_pad_mm": float(np.linalg.norm(np.mean(pad[idx[-50:]], axis=0))),
            "target_clipped_frames": q_matrix(part, "clipped")[idx].sum(axis=0).astype(int).tolist(),
            "last_200ms_tip_mm": float(np.linalg.norm(np.mean(dist[idx[-50:]], axis=0))),
            "last_200ms_tip_mean_norm_mm": float(peak_norm[idx[-50:]].mean()),
            "last_200ms_tip_max_mm": float(peak_norm[idx[-50:]].max()),
            "p95_tip_error_mm": float(np.percentile(peak_norm[idx], 95)),
            "max_per_joint_deg": angles[idx].max(axis=0).tolist(),
            "end_per_joint_deg": (np.mean(q[idx[-50:]], axis=0) - ref).tolist(),
            "span_tip_mm": np.ptp(dist[idx], axis=0).tolist(),
        }
        if len(matching):
            entry["mean_signed_current_ma"] = (
                (np.sign(load[matching + 1]) * current[matching + 1]).mean(axis=0).tolist()
            )
            entry["mean_target_ma"] = target[matching].mean(axis=0).tolist()
        res["phase_stats"][phase] = entry
    return res


def summarize(folder):
    audit = json.loads((folder / "audit.json").read_text())
    profile = audit.get("profile", "joint")
    auto = profile == "free_return"
    blend = None
    if auto:
        from free_return import RUN17_BLEND

        blend = audit.get("return_blend_m", RUN17_BLEND)
    kind = uc.LowerDampingGains if auto else uc.PROFILES[profile]
    gains = dict(audit.get("gains", {}))
    if kind is uc.WholeArmGains:
        gains.setdefault("idle_ticks", 0)
        gains.setdefault("bidirectional", False)
        gains.setdefault("soft_elbow", False)
        gains.setdefault("refine_return", False)
        gains.setdefault("quick_return", False)
    tuning = kind(**gains)
    after = json.loads((folder / "after.json").read_text())
    items = rows(folder / "current.csv")
    travel = rows(folder / "travel.csv")
    result = {
        "profile": profile,
        "finished": bool(audit.get("completed")),
        "error": audit.get("error"),
        "off": all(
            r["operating_mode"] == r["torque_enable"] == r["status"] == 0
            for r in after["motors"].values()
        ),
        "pwm_zero": not any(audit["after"]["goal_time"]),
        "locked": audit["after"]["lock"] == [1] * 5,
        "travel": dict(Counter(r["phase"] for r in travel)),
        "pose_deg": audit.get("reference_deg"),
        "travel_max_ma": max((float(r["peak_ma"]) for r in travel if r["peak_ma"]), default=None),
        "passes": [],
    }
    for event in audit.get("passes", []):
        subset = [r for r in items if r["pass_id"] == str(event["pass_id"]) and r["written_ns"]]
        takeover = audit.get("takeover_deg") if auto else None
        vals = (
            metrics(
                subset,
                np.array(audit["reference_deg"]),
                tuning,
                takeover=takeover,
                blend=blend,
                start_assist=bool(audit.get("shoulder_start")),
                slow_friction=audit.get("automatic_trial", {}).get("slow_friction", 0.0),
            )
            if subset
            else {}
        )
        if auto and subset and result["finished"]:
            from free_return import metrics as return_metrics

            result["return_only"] = return_metrics(
                q_matrix(subset, "angle_deg"), audit["reference_deg"]
            )
        for key, a, b in (
            ("start_ms", "disable_ns", "first_pwm_ns"),
            ("capture_ms", "leave_ns", "hold_ns"),
        ):
            if a in event and b in event:
                vals[key] = (event[b] - event[a]) * 1e-6
        result["passes"].append(vals)
    dump(folder / "metrics.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(summarize(parser.parse_args().folder), indent=2, ensure_ascii=False))
