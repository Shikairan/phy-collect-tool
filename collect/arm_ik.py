from __future__ import annotations

from pathlib import Path

import casadi
import mujoco
import numpy as np
import pinocchio as pin
from pinocchio import casadi as cpin


DEX1_BASE_OFFSET = np.array([0.0415, 0.0, 0.0], dtype=np.float64)
DEX1_GRASP_OFFSET = np.array([0.073, 0.0, 0.0], dtype=np.float64)
DEX1_EE_OFFSET = DEX1_BASE_OFFSET + DEX1_GRASP_OFFSET


class IkFailed(Exception):
    def __init__(self, pos_err: float, rot_err: float, arm: str) -> None:
        super().__init__(f"IK failed arm={arm} pos_err={pos_err} rot_err={rot_err}")
        self.pos_err = float(pos_err)
        self.rot_err = float(rot_err)
        self.arm = arm


def _arm_joint_names(joint_map, arm: str) -> list[str]:
    lo = 0 if arm == "left" else 7
    names: list[str] = []
    for i in range(lo, lo + 7):
        e = joint_map._entries[i]
        names.append(
            mujoco.mj_id2name(joint_map.model, mujoco.mjtObj.mjOBJ_JOINT, e.joint_id)
        )
    return names


def _all_lock_joint_names(full_model: pin.Model, active_names: set[str]) -> list[str]:
    locked: list[str] = []
    for jid in range(1, full_model.njoints):
        name = full_model.names[jid]
        j = full_model.joints[jid]
        if name in active_names:
            continue
        if j.nq == 0:
            continue
        if j.nq == 1:
            locked.append(name)
        elif name == "floating_base_joint":
            locked.append(name)
    return locked


class ArmIK:
    def __init__(
        self,
        urdf_path: Path,
        mesh_dir: Path,
        joint_map,
        arm: str,
        *,
        pos_fail: float,
        w_trans: float,
        w_rot: float,
        w_reg: float,
        w_smooth: float,
        ipopt_max_iter: int,
        ipopt_tol: float,
    ) -> None:
        if arm not in ("left", "right"):
            raise ValueError("arm must be 'left' or 'right'")
        self.arm = arm
        self.pos_fail = float(pos_fail)
        self.joint_map = joint_map
        self._pelvis_bid = mujoco.mj_name2id(
            joint_map.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
        )
        if self._pelvis_bid < 0:
            raise RuntimeError("pelvis body missing in MjModel")

        lo = 0 if arm == "left" else 7
        self._qpos_adr = np.array(
            [joint_map._entries[i].qpos_adr for i in range(lo, lo + 7)], dtype=int
        )
        expected_names = _arm_joint_names(joint_map, arm)

        self.robot = pin.RobotWrapper.BuildFromURDF(str(urdf_path), str(mesh_dir))
        active = set(expected_names)
        lock = _all_lock_joint_names(self.robot.model, active)
        ref = np.zeros(self.robot.model.nq)
        self.reduced = self.robot.buildReducedRobot(
            list_of_joints_to_lock=lock,
            reference_configuration=ref,
        )
        if self.reduced.model.nq != 7:
            raise RuntimeError(f"expected nq=7, got {self.reduced.model.nq}")

        pin_names = []
        for j in self.reduced.model.joints[1:]:
            if j.nq == 1:
                pin_names.append(self.reduced.model.names[j.id])
        if pin_names != expected_names:
            raise RuntimeError(
                f"Pinocchio joint order {pin_names} != joint_map {expected_names}"
            )

        wrist = f"{arm}_wrist_yaw_joint"
        ee_name = "L_ee" if arm == "left" else "R_ee"
        self.reduced.model.addFrame(
            pin.Frame(
                ee_name,
                self.reduced.model.getJointId(wrist),
                pin.SE3(np.eye(3), DEX1_EE_OFFSET.copy()),
                pin.FrameType.OP_FRAME,
            )
        )
        self._ee_id = self.reduced.model.getFrameId(ee_name)
        self.reduced_data = self.reduced.model.createData()

        cmodel = cpin.Model(self.reduced.model)
        cdata = cmodel.createData()
        cq = casadi.SX.sym("q", 7)
        cTf = casadi.SX.sym("tf", 4, 4)
        cpin.framesForwardKinematics(cmodel, cdata, cq)
        trans_err = cdata.oMf[self._ee_id].translation - cTf[:3, 3]
        rot_err = cpin.log3(cdata.oMf[self._ee_id].rotation @ cTf[:3, :3].T)
        self._trans_fn = casadi.Function(
            "trans_err", [cq, cTf], [trans_err]
        )
        self._rot_fn = casadi.Function("rot_err", [cq, cTf], [rot_err])

        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(7)
        self.var_q_last = self.opti.parameter(7)
        self.param_tf = self.opti.parameter(4, 4)
        trans_cost = casadi.sumsqr(self._trans_fn(self.var_q, self.param_tf))
        rot_cost = casadi.sumsqr(self._rot_fn(self.var_q, self.param_tf))
        reg_cost = casadi.sumsqr(self.var_q)
        smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)
        self.opti.subject_to(
            self.opti.bounded(
                self.reduced.model.lowerPositionLimit,
                self.var_q,
                self.reduced.model.upperPositionLimit,
            )
        )
        self.opti.minimize(
            w_trans * trans_cost
            + w_rot * rot_cost
            + w_reg * reg_cost
            + w_smooth * smooth_cost
        )
        opts = {
            "ipopt": {"print_level": 0, "max_iter": int(ipopt_max_iter), "tol": float(ipopt_tol)},
            "print_time": False,
            "calc_lam_p": False,
        }
        self.opti.solver("ipopt", opts)

    def _T_world_pelvis(self, data: mujoco.MjData) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = np.array(data.xpos[self._pelvis_bid], dtype=np.float64, copy=True)
        T[:3, :3] = np.array(data.xmat[self._pelvis_bid], dtype=np.float64, copy=True).reshape(3, 3)
        return T

    def _q7_from_data(self, data: mujoco.MjData) -> np.ndarray:
        return np.array(data.qpos[self._qpos_adr], dtype=np.float64, copy=True)

    def _fk_pelvis(self, q7: np.ndarray) -> np.ndarray:
        q7 = np.asarray(q7, dtype=np.float64).reshape(7)
        pin.forwardKinematics(self.reduced.model, self.reduced_data, q7)
        pin.updateFramePlacements(self.reduced.model, self.reduced_data)
        return self.reduced_data.oMf[self._ee_id].homogeneous.copy()

    def _errors_against(self, q7: np.ndarray, T_pelvis_tgt: np.ndarray) -> tuple[float, float]:
        T_ee = self._fk_pelvis(q7)
        pos_err = float(np.linalg.norm(T_ee[:3, 3] - T_pelvis_tgt[:3, 3]))
        R_err = T_ee[:3, :3] @ T_pelvis_tgt[:3, :3].T
        rot_err = float(np.linalg.norm(pin.log3(R_err)))
        return pos_err, rot_err

    def fk(self, data: mujoco.MjData) -> np.ndarray:
        q7 = self._q7_from_data(data)
        T_pelvis_ee = self._fk_pelvis(q7)
        return self._T_world_pelvis(data) @ T_pelvis_ee

    def solve(
        self, data: mujoco.MjData, target_T: np.ndarray, seed_q: np.ndarray
    ) -> np.ndarray:
        target_T = np.asarray(target_T, dtype=np.float64).reshape(4, 4)
        seed_q = np.asarray(seed_q, dtype=np.float64).reshape(7)
        T_w_p = self._T_world_pelvis(data)
        T_pelvis_tgt = np.linalg.inv(T_w_p) @ target_T

        seed_pos, seed_rot = self._errors_against(seed_q, T_pelvis_tgt)

        try:
            self.opti.set_initial(self.var_q, seed_q)
            self.opti.set_value(self.param_tf, T_pelvis_tgt)
            self.opti.set_value(self.var_q_last, seed_q)
            self.opti.solve()
            sol_q = np.array(self.opti.value(self.var_q), dtype=np.float64).reshape(7)
        except Exception:
            raise IkFailed(seed_pos, seed_rot, self.arm) from None

        pos_err, rot_err = self._errors_against(sol_q, T_pelvis_tgt)
        if pos_err > self.pos_fail:
            raise IkFailed(pos_err, rot_err, self.arm)
        return sol_q.copy()