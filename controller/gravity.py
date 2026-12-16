"""根据 SO-101 关节角计算静态持位所需的重力补偿力矩。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import mujoco
import numpy as np

from planner import JOINTS, SITE


class GravityModel:
    """使用独立的 MuJoCo 状态计算重力矩。一条控制循环使用一个实例。"""

    def __init__(self, model_path: Path | str, *, tilt_deg: float = 0.0):
        self._model = mujoco.MjModel.from_xml_path(str(Path(model_path).resolve()))
        if tilt_deg:
            # 底板绕模型 +Y 轴旋转，正角表示 +X 端向下。重力转回底板坐标。
            angle = np.deg2rad(tilt_deg)
            g = np.linalg.norm(self._model.opt.gravity)
            self._model.opt.gravity[:] = (g * np.sin(angle), 0, -g * np.cos(angle))
        self._data = mujoco.MjData(self._model)

        # 既要查询 qpos 的下标，也要查询广义力的下标。两者在 MuJoCo 中含义不同。
        joint_names = (*JOINTS, "gripper")
        joint_ids = np.array([self._model.joint(name).id for name in joint_names])
        if np.any(self._model.jnt_type[joint_ids] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("SO-101 的五个臂关节和夹爪都必须是转动关节")
        self._angle_indices = self._model.jnt_qposadr[joint_ids]
        self._arm_dof_indices = self._model.jnt_dofadr[joint_ids[:-1]]
        self._joint_limits_rad = self._model.jnt_range[joint_ids]
        self._joint_has_limit = self._model.jnt_limited[joint_ids].astype(bool)
        self._default_gripper_deg = float(np.rad2deg(self._model.qpos0[self._angle_indices[-1]]))

        self._site_id = self._model.site(SITE).id
        self._site_body_id = int(self._model.site_bodyid[self._site_id])
        self._bias_nm = np.empty(self._model.nv)
        self._point_jacobian = np.empty((3, self._model.nv))
        self._hinges = joint_ids[1:4]

    def gripper_kinematics(self):
        """使用最近一次重力计算的位姿。返回固定爪参考点的基座坐标和 3×5 雅可比，单位 m、m/rad。"""
        m, d, body = self._model, self._data, self._site_body_id
        p = d.xpos[body] + d.xmat[body].reshape(3, 3) @ m.site_pos[self._site_id]
        mujoco.mj_jac(m, d, self._point_jacobian, None, p, body)
        return p, self._point_jacobian[:, self._arm_dof_indices]

    def forearm_coordinate(self):
        """在刚计算重力的姿态，返回前臂标记点的水平坐标及其对肩、肘的导数。

        水平轴随底座转动，沿臂所在竖直平面。原点取肩心。
        标记点在肘腕连线 63% 处，肩、肘两轴平行，其余三轴对此坐标的导数为零。
        """
        d = self._data
        shoulder, elbow, wrist = self._hinges
        p = forearm_point(d.xanchor, elbow, wrist)
        r = p - d.xanchor[shoulder]
        ax = d.xaxis[shoulder]
        # SO-101 的俯仰轴水平，方向为 ax × world_z。
        x = ax[1] * r[0] - ax[0] * r[1]
        return x, r[2], p[2] - d.xanchor[elbow, 2]

    def holding_torque_nm(
        self,
        model_deg: Mapping[str, float],
        *,
        gripper_deg: float | None = None,
        payload_kg: float = 0.0,
        payload_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> dict[str, float]:
        """返回五轴在模型正向上的持位力矩，单位 N·m。

        model_deg 使用五个关节名和模型角度。gripper_deg 省略时沿用 XML
        的夹爪初始角。payload_kg 为附加负载质量，payload_offset_m 为
        负载质心在 gripperframe 下的坐标。输入姿态须在模型关节限位内。
        输出包含裸臂和附加负载的静态重力项。
        """
        if set(model_deg) != set(JOINTS):
            raise ValueError(f"关节角需要包含五个臂关节（{', '.join(JOINTS)}）")
        if gripper_deg is None:
            gripper_deg = self._default_gripper_deg
        angles_deg = [model_deg[joint] for joint in JOINTS] + [gripper_deg]
        angles_rad = np.deg2rad(np.asarray(angles_deg, dtype=float))
        if angles_rad.shape != (6,) or not np.isfinite(angles_rad).all():
            raise ValueError("五轴与夹爪角度须为有限数值")

        lower_rad, upper_rad = self._joint_limits_rad.T
        outside = (angles_rad < lower_rad - 1e-12) | (angles_rad > upper_rad + 1e-12)
        for joint, limited, violates_limit in zip((*JOINTS, "gripper"), self._joint_has_limit, outside):
            if limited and violates_limit:
                raise ValueError(f"{joint} 角度超出 MuJoCo 关节限位")

        payload_kg = float(payload_kg)
        offset_m = np.asarray(payload_offset_m, dtype=float)
        if not np.isfinite(payload_kg) or payload_kg < 0:
            raise ValueError("附加负载质量须为有限且非负的数值")
        if offset_m.shape != (3,) or not np.isfinite(offset_m).all():
            raise ValueError("负载质心须为夹爪坐标系中的三个有限坐标")

        self._data.qpos[self._angle_indices] = angles_rad
        self._data.qvel.fill(0.0)
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_comPos(self._model, self._data)
        mujoco.mj_comVel(self._model, self._data)
        # 逆动力学不计加速度项，且速度为零，所以此处只留下 g(q)。
        mujoco.mj_rne(self._model, self._data, 0, self._bias_nm)
        torque_nm = self._bias_nm[self._arm_dof_indices]

        gravity_disabled = self._model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)
        if payload_kg > 0 and not gravity_disabled:
            rotation_to_world = self._data.site_xmat[self._site_id].reshape(3, 3)
            point_world_m = self._data.site_xpos[self._site_id] + rotation_to_world @ offset_m
            mujoco.mj_jac(self._model, self._data, self._point_jacobian, None, point_world_m, self._site_body_id)

            # 负载的实际重力映射到关节为 Jᵀ m g。持位需要施加其反向力矩。
            payload_force_n = payload_kg * self._model.opt.gravity
            torque_nm -= self._point_jacobian[:, self._arm_dof_indices].T @ payload_force_n

        if not np.isfinite(torque_nm).all():
            raise ValueError("静态力矩计算超出浮点数范围，请检查模型和负载参数")
        return {joint: float(torque) for joint, torque in zip(JOINTS, torque_nm)}


def forearm_point(anchors, elbow=2, wrist=3):
    """示意图、受力模型、控制与离线复算共用的前臂标记点，单位 m。"""
    return 0.37 * anchors[elbow] + 0.63 * anchors[wrist]


def main() -> None:
    """离线输入一组模型姿态，以 JSON 输出五轴的静态持位力矩。"""
    parser = argparse.ArgumentParser(description=__doc__)
    default_model = Path(__file__).resolve().parents[1] / "model" / "scene.xml"
    parser.add_argument("--model", type=Path, default=default_model, help="MuJoCo 场景 XML")
    parser.add_argument("--angles-deg", nargs=5, type=float, required=True, metavar="DEG",
                        help=f"五个模型角度，依次为 {', '.join(JOINTS)}")
    parser.add_argument("--gripper-deg", type=float, help="夹爪模型角度，默认使用 XML 初始角")
    parser.add_argument("--payload-kg", type=float, default=0.0, help="额外负载质量（kg）")
    parser.add_argument("--payload-offset-m", nargs=3, type=float, default=(0.0, 0.0, 0.0),
                        help="负载质心在 gripperframe 下的 X Y Z 坐标（m）")
    args = parser.parse_args()
    try:
        gravity = GravityModel(args.model)
        torque_nm = gravity.holding_torque_nm(
            dict(zip(JOINTS, args.angles_deg)),
            gripper_deg=args.gripper_deg,
            payload_kg=args.payload_kg,
            payload_offset_m=tuple(args.payload_offset_m),
        )
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps({"holding_torque_nm": torque_nm}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
