"""从同一次连续手推里寻找与 run33 振幅和方向接近的前推，绝不混入 LOWER。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

import upright_control as uc
import upright_report as ur
from pwm_arm import dump


def measure(folder, *, save=True):
    audit = json.loads((folder / "audit.json").read_text())
    if not audit.get("completed") or audit.get("profile") not in ("whole_arm", "whole_arm_34"):
        raise ValueError("仅统计完整的整机手推试验")
    r = [x for x in ur.rows(folder / "current.csv") if x["phase"] == "push"]
    if not r or not all(x["written_ns"] for x in r):
        raise ValueError("试推阶段缺少指令或时间戳")
    ref = np.asarray(audit["reference_deg"])
    q = ur.q_matrix(r, "angle_deg")
    t = np.array([int(row["read_ns"]) for row in r])
    t = (t - t[0]) * 1e-9
    dd = np.linalg.norm(ur.position_track(q, ref, forearm=True), axis=1)
    x = np.array([float(row["x_m"]) - float(row["x0_m"]) for row in r]) * 1000
    benchmark = json.loads((uc.BASE / "run33" / "selected.json").read_text())
    baseline = benchmark["forearm_3d_peak_mm"]
    t0 = benchmark["to_10mm_s"]
    events = []
    # 同方向、幅度相差不超过 10%，且以肩轴运动为主。以向下穿过 1 cm 并保持 0.2 秒计。
    idx = find_peaks(dd, prominence=10.0, distance=uc.HZ // 2)[0]
    for i, p in enumerate(idx):
        # 平台峰或峰顶来回跳一个编码器格时，与 run33 同样取最高值首次出现的时刻。
        a = max(0, p - uc.HZ // 4)
        p = a + int(np.argmax(dd[a : p + 1]))
        end = idx[i + 1] if i + 1 < len(idx) else len(t)
        ok = np.flatnonzero(dd[p:end] <= ur.RETURN_TOLERANCE_MM) + p
        settled = None
        for j in ok:
            k = int(np.searchsorted(t, t[j] + 0.20))
            if k >= end:
                break
            if np.max(dd[j : k + 1]) <= ur.RETURN_TOLERANCE_MM:
                settled = float(t[j] - t[p])
                break
        event = {
            "peak_s": float(t[p]),
            "peak_mm": float(dd[p]),
            "forward_mm": float(x[p]),
            "return_s": settled,
            "matched": bool(
                abs(dd[p] - baseline) <= 0.10 * baseline
                and x[p] > 0.9 * dd[p]
                and abs(q[p, 2] - ref[2]) <= 3.0
            ),
        }
        if event["matched"] and settled:
            event["speed_change_pct"] = 100.0 * (
                (dd[p] - 10.0) / (baseline - 10.0) * t0 / settled - 1.0
            )
        events.append(event)
    pairs = [a for a in events if a["matched"]]
    matched = [a["speed_change_pct"] for a in pairs if a["return_s"]]
    out = {
        "profile": audit["profile"],
        "push_s": float(t[-1]),
        "baseline_mm": baseline,
        "target_at_baseline_s": t0 / 1.5,
        "matched": len(pairs),
        "returned": len(matched),
        "median_speed_change_pct": float(np.median(matched)) if matched else None,
        "residual_mm": float(np.mean(dd[t > t[-1] - 0.2])),
        "peak_abs_deg": np.max(abs(q - ref), axis=0).tolist(),
        "events": events,
    }
    if save:
        dump(folder / "manual_comparison.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    print(json.dumps(measure(ap.parse_args().folder, save=False), ensure_ascii=False, indent=2))
