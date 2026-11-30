#!/usr/bin/env python3
"""V4.3 Leading-Edge-Optimized (4-Spar + 75/50 µm Graded Mylar) Full-Mission 36-DOF Co-Design & On-Policy PPO RL.

Warm-starts from V4.2's `avian_v42_triangulated_ppo.pt` (8/10 Strict PASS) and runs:
  - Stage 0: 10-Scenario Zero-Shot Benchmark of V4.2 Policy on V4.3 4-Spar Wing (`M = 3.996 kg`, `I_xx = 0.12703 kg·m²`)
  - Stage A: 16-Core Parallel Prior Alignment CEM over ALL 10 Wind/Mass/Friction Scenarios (28 cands/gen)
  - Stage B: 14-Core Parallel On-Policy PyTorch PPO RL (40 iters, hard-scenario oversampling, KL early-stop & elite rollback)
  - Stage C: 10-Core Final Verified Audit WITH Full 500 Hz Online 18-Rib FEM & ASTM E1049 Rainflow Fatigue!
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "warp_vpm"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "codesign"))

import fluxvortex.kernel as fxk
import codesign_rl_platform_v3 as v3
import train_v4_cloudowl_policy as tv4
from v3_pointfoot_env import StepPerformance
from v4_cloudowl_env import KeySystemStatesV4, V4_PHASE_NAMES
from v42_triangulated_env import V42_OUT_DIR
from v43_le_opt_env import DesignParamsV43, V43_OUT_DIR, WholeAircraftSystemV43

V42_CKPT = V42_OUT_DIR / "avian_v42_triangulated_ppo.pt"
V43_CKPT_OUT = V43_OUT_DIR / "avian_v43_le_opt_ppo.pt"
V43_SUMMARY_OUT = V43_OUT_DIR / "v43_rl_mission_grandslam_summary.json"
V43_DASHBOARD_OUT = V43_OUT_DIR / "v43_rl_mission_grandslam_dashboard.png"


class CoDesignEnvV43:
    """Two-Subsystem Co-Design RL Environment wrapping `WholeAircraftSystemV43` (4-Spar + Graded Mylar LE-Opt)."""

    def __init__(
        self,
        theta: DesignParamsV43,
        prior_params: np.ndarray,
        *,
        wind_world: tuple[float, float, float] = (0.0, 0.0, 0.0),
        friction_scale: float = 1.0,
        mass_scale: float = 1.0,
        force_meshes: bool = False,
        enable_online_rib_fem: bool = True,
    ) -> None:
        self.whole_system = WholeAircraftSystemV43(
            theta,
            wind_world=wind_world,
            friction_scale=friction_scale,
            mass_scale=mass_scale,
            force_meshes=force_meshes,
            enable_online_rib_fem=enable_online_rib_fem,
        )
        self.ctrl_prior = tv4.InternalControlSystemV4(theta, prior_params, ppo_model=None, residual_scale=0.0)
        self.reset()

    def reset(self) -> np.ndarray:
        self.raw_st = self.whole_system.reset_standing()
        self.ctrl_prior.reset()
        self.prev_phase = 0
        self.phases_reached = {0}
        self.crashed = False
        self.crash_reason = ""
        self.wingtip_strikes = 0
        self.gimbal_strikes = 0
        self.min_wingtip_z_all = 9.9
        self.min_gimbal_z_all = 9.9
        self.min_rib_sf_all = 99.0
        self.max_rib_stress_all = 0.0
        self.crit_rib_idx_all = 0
        self.tailskid_touched = False
        self.tailskid_first_time: float | None = None
        self.belly_first_time: float | None = None
        self.cruise_steps = 0
        self.settle_safe_s = 0.0
        self.max_grf_land = 0.0
        self.max_fsi_bend_deg = 0.0
        self.max_fsi_tors_deg = 0.0
        self.max_fsi_billow_deg = 0.0
        self.hist_tau = {"lumos": [], "hip_p": [], "knee_p": [], "hip_r": []}
        self.hist_sat = {"lumos": [], "hip_p": [], "knee_p": [], "hip_r": []}
        self.hist_phase: list[int] = []
        return self.whole_system.build_obs(self.raw_st, 0, self.ctrl_prior.wing_phase, self.ctrl_prior.tuck_blend)

    def step(self, rl_action: np.ndarray | None = None) -> tuple[StepPerformance, KeySystemStatesV4, np.ndarray, bool]:
        dt_ctrl = 0.01
        cmd = self.ctrl_prior.compute_control(self.raw_st, rl_action=rl_action, dt_ctrl=dt_ctrl)
        ph = self.ctrl_prior.phase
        self.whole_system.reset_substep_rib_window()
        for _ in range(5):
            self.whole_system.step_substep_mit(
                cmd["q_des"], cmd["qd_des"], cmd["kp"], cmd["kd"], cmd["tau_ff"],
                cmd["delta_elev"], cmd["delta_rud"], cmd["flare_brake"],
            )
        st = self.whole_system.get_raw_state()
        self.raw_st = st
        self.phases_reached.add(ph)

        z, vx, vz = float(st["pos"][2]), float(st["vel"][0]), float(st["vel"][2])
        roll_d, pitch_d = math.degrees(st["roll"]), math.degrees(st["pitch_up"])
        wt_z = float(st["wingtip_z_min"])
        gimb_z = float(st["gimbal_z"])
        grf = float(st["grf_l"] + st["grf_r"])
        aero = st["aero"]
        mt, sf = st["motor_tau"], st["sat_flags"]

        t_lum = float(max(mt[0], mt[1])); s_lum = float(max(sf[0], sf[1]))
        t_hr = float(max(mt[2], mt[5]));  s_hr = float(max(sf[2], sf[5]))
        t_hp = float(max(mt[3], mt[6]));  s_hp = float(max(sf[3], sf[6]))
        t_kp = float(max(mt[4], mt[7]));  s_kp = float(max(sf[4], sf[7]))

        self.hist_tau["lumos"].append(t_lum); self.hist_sat["lumos"].append(s_lum)
        self.hist_tau["hip_p"].append(t_hp);  self.hist_sat["hip_p"].append(s_hp)
        self.hist_tau["knee_p"].append(t_kp); self.hist_sat["knee_p"].append(s_kp)
        self.hist_tau["hip_r"].append(t_hr);  self.hist_sat["hip_r"].append(s_hr)
        self.hist_phase.append(ph)

        self.min_wingtip_z_all = min(self.min_wingtip_z_all, wt_z)
        self.min_gimbal_z_all = min(self.min_gimbal_z_all, gimb_z)
        win_sf = float(st.get("win_min_rib_sf", 99.0))
        win_sig = float(st.get("win_max_rib_stress_mpa", 0.0))
        if win_sf < self.min_rib_sf_all:
            self.min_rib_sf_all = win_sf
            self.crit_rib_idx_all = int(st.get("win_crit_rib_idx", 0))
        if win_sig > self.max_rib_stress_all:
            self.max_rib_stress_all = win_sig

        if st["wingtip_contact"]:
            self.wingtip_strikes += 1
        if st["gimbal_contact"]:
            self.gimbal_strikes += 1
        if ph >= 6 and st["tailskid_contact"]:
            self.tailskid_touched = True
            if self.tailskid_first_time is None:
                self.tailskid_first_time = float(st["t"])
        if ph >= 6 and st["belly_contact"] and self.belly_first_time is None:
            self.belly_first_time = float(st["t"])

        bend_d = float(aero.get("fsi_bend_tip_deg", 0.0))
        tors_d = float(aero.get("fsi_tors_tip_deg", 0.0))
        bil_d = float(st["billow_deg"])
        if ph in (3, 4):
            self.max_fsi_bend_deg = max(self.max_fsi_bend_deg, abs(bend_d))
            self.max_fsi_tors_deg = max(self.max_fsi_tors_deg, abs(tors_d))
            self.max_fsi_billow_deg = max(self.max_fsi_billow_deg, abs(bil_d))

        r_prog = 25.0 if ph > self.prev_phase else 0.0
        self.prev_phase = ph
        r_track = 0.0
        if ph == 1:
            r_track = 0.08 * min(vx, 3.0)
        elif ph == 3:
            r_track = 0.12 * max(vz, 0.0) + 0.03 * min(z, 5.5)
        elif ph == 4:
            self.cruise_steps += 1
            r_track = 0.25 + 0.10 * aero.get("u_tuck", 0.0) - 0.05 * abs(z - self.ctrl_prior.pr[10]) - 0.12 * abs(st["roll"])
        elif ph == 7:
            self.max_grf_land = max(self.max_grf_land, grf)
            if (
                abs(st["roll"]) < 0.45
                and st["pitch_up"] > math.radians(2.0)
                and st["pitch_up"] < math.radians(38.0)
                and gimb_z >= 0.14
                and (not st["gimbal_contact"])
                and (not st["wingtip_contact"])
            ):
                self.settle_safe_s += dt_ctrl
                r_track = 0.35 + (0.12 if st["tailskid_contact"] else 0.0) - 0.12 * max(vx - 0.6, 0.0)

        p_sat = -0.18 * (s_hp + s_kp) - 0.25 * s_hr - 0.30 * s_lum
        p_therm = -0.02 * max(t_hp - 3.5, 0.0) - 0.02 * max(t_kp - 3.5, 0.0)
        p_clear = (
            (-0.80 * max(0.24 - wt_z, 0.0) if wt_z < 0.24 else 0.0)
            + (-1.5 * max(0.16 - gimb_z, 0.0) if gimb_z < 0.16 else 0.0)
            + (-1.2 * max(3.0 - win_sf, 0.0) if win_sf < 3.0 else 0.0)
        )
        rew = r_prog + r_track + p_sat + p_therm + p_clear

        belly_crash = bool(st["belly_contact"]) and (ph in (1, 2, 3, 4, 5) or (ph == 7 and vx > 2.8))
        low_z_crash = (z < 0.18) and (ph in (1, 2, 3, 4, 5))
        if st["dorsal_contact"] or st["gimbal_contact"] or st["wingtip_contact"] or belly_crash or low_z_crash or abs(st["roll"]) > 1.05 or abs(st["pitch_up"]) > 1.20:
            self.crashed = True
            self.crash_reason = (
                f"Crash @ t={st['t']:.2f}s ph={V4_PHASE_NAMES[ph]} "
                f"(z={z:.2f}, vx={vx:.1f}, wt={wt_z:.2f}, gimb={gimb_z:.2f}, r={roll_d:.0f}°, p={pitch_d:.0f}°)"
            )
            rew -= 65.0

        done = self.crashed or (st["t"] >= 22.0) or (ph == 7 and self.settle_safe_s >= 1.80 and abs(vx) < 0.65)
        if done and (not self.crashed) and (7 in self.phases_reached) and self.settle_safe_s >= 1.50 and abs(vx) < 0.70 and self.tailskid_touched:
            rew += 65.0

        perf = StepPerformance(
            reward=float(rew), r_phase_progress=float(r_prog), r_flight_tracking=float(r_track),
            p_actuator_sat=float(p_sat), p_thermal_rms=float(p_therm), p_wingtip_clear=float(p_clear),
            inst_elec_power_w=float(18.0 + 1.8 * t_lum * abs(float(st["qd_wing"][0]))),
        )
        kstate = KeySystemStatesV4(
            t=float(st["t"]), phase=ph, z_m=z, vx_m_s=vx, vz_m_s=vz, roll_deg=roll_d, pitch_deg=pitch_d,
            wingtip_z_m=wt_z, wingtip_contact=bool(st["wingtip_contact"]),
            gimbal_z_m=gimb_z, gimbal_contact=bool(st["gimbal_contact"]),
            tailskid_contact=bool(st["tailskid_contact"]), belly_contact=bool(st["belly_contact"]),
            grf_total_n=grf, u_tuck=float(aero.get("u_tuck", 0.0)),
            tau_lumos_nm=t_lum, tau_hip_pitch_nm=t_hp, tau_knee_pitch_nm=t_kp, tau_hip_roll_nm=t_hr,
            sat_lumos=s_lum, sat_hip_pitch=s_hp, sat_knee_pitch=s_kp, sat_hip_roll=s_hr,
            tau_knee_spring_nm=float(st["tau_knee_spring"]),
            delta_elev_deg=math.degrees(float(st["delta_elev"])),
            delta_rud_deg=math.degrees(float(st["delta_rud"])),
            fsi_bend_deg=bend_d, fsi_tors_deg=tors_d, fsi_billow_deg=bil_d,
            wing_lift_n=float(aero.get("total_lift_n", 0.0)), wing_thrust_n=float(aero.get("wing_thrust_n", 0.0)),
            min_rib_sf=win_sf, max_rib_stress_mpa=win_sig,
            critical_rib_idx=int(st.get("win_crit_rib_idx", 0)),
            max_rib_te_defl_mm=float(st.get("win_max_te_defl_mm", 0.0)),
        )
        obs_next = self.whole_system.build_obs(st, ph, self.ctrl_prior.wing_phase, self.ctrl_prior.tuck_blend)
        return perf, kstate, obs_next, done

    def episode_summary(self, total_reward: float) -> dict[str, Any]:
        ph = np.array(self.hist_phase, dtype=int)
        gnd = (ph <= 2) | (ph == 7)
        cr = ph == 4

        def _stats(key: str, mask: np.ndarray) -> dict[str, float]:
            a = np.asarray(self.hist_tau[key], dtype=np.float64)[mask]
            s = np.asarray(self.hist_sat[key], dtype=np.float64)[mask]
            if len(a) == 0:
                return {"peak_nm": 0.0, "rms_nm": 0.0, "sat_pct": 0.0}
            return {"peak_nm": round(float(np.max(a)), 2), "rms_nm": round(float(np.sqrt(np.mean(a**2))), 2), "sat_pct": round(float(np.mean(s) * 100.0), 1)}

        tail_before_belly = bool(
            self.tailskid_touched
            and (self.belly_first_time is None or (self.tailskid_first_time is not None and self.tailskid_first_time <= self.belly_first_time + 1e-6))
        )
        final_pitch_deg = round(math.degrees(float(self.raw_st["pitch_up"])), 1)
        success = (
            (not self.crashed)
            and (self.wingtip_strikes == 0)
            and (self.gimbal_strikes == 0)
            and (self.min_wingtip_z_all >= 0.20)
            and (self.min_gimbal_z_all >= 0.14)
            and (self.min_rib_sf_all >= 2.50)
            and self.tailskid_touched
            and tail_before_belly
            and (final_pitch_deg >= 4.0)
            and (7 in self.phases_reached)
            and (self.cruise_steps >= 350)
            and (self.settle_safe_s >= 1.50)
            and (abs(float(self.raw_st["vel"][0])) < 0.70)
        )
        return {
            "success": bool(success),
            "crashed": bool(self.crashed),
            "crash_reason": self.crash_reason,
            "reward": round(float(total_reward), 2),
            "max_phase": int(max(self.phases_reached)),
            "cruise_s": round(self.cruise_steps * 0.01, 2),
            "settle_safe_s": round(self.settle_safe_s, 2),
            "final_vx_mps": round(float(self.raw_st["vel"][0]), 3),
            "final_pitch_deg": final_pitch_deg,
            "tailskid_touched": bool(self.tailskid_touched),
            "tail_before_belly": tail_before_belly,
            "wingtip_strikes": int(self.wingtip_strikes),
            "gimbal_strikes": int(self.gimbal_strikes),
            "min_wingtip_z_all_m": round(self.min_wingtip_z_all, 3),
            "min_gimbal_z_all_m": round(self.min_gimbal_z_all, 3),
            "min_rib_sf_all": round(self.min_rib_sf_all, 2),
            "max_rib_stress_mpa": round(self.max_rib_stress_all, 2),
            "crit_rib_idx": int(self.crit_rib_idx_all),
            "max_grf_land_n": round(self.max_grf_land, 1),
            "max_fsi_bend_deg": round(self.max_fsi_bend_deg, 1),
            "max_fsi_tors_deg": round(self.max_fsi_tors_deg, 1),
            "max_fsi_billow_deg": round(self.max_fsi_billow_deg, 1),
            "actuators": {
                "lumos_all": _stats("lumos", np.ones_like(ph, dtype=bool)),
                "lumos_cruise": _stats("lumos", cr),
                "lm3806_hip_gnd": _stats("hip_p", gnd),
                "lm3806_knee_gnd": _stats("knee_p", gnd),
                "j288_roll_gnd": _stats("hip_r", gnd),
            },
        }


def run_v43_episode(
    theta: DesignParamsV43,
    prior_p: np.ndarray,
    ppo_model: v3.PPOActorCriticV3 | None = None,
    *,
    wind_world: tuple[float, float, float] = (0.0, 0.0, 0.0),
    friction_scale: float = 1.0,
    mass_scale: float = 1.0,
    deterministic: bool = True,
    record_qpos: bool = False,
    record_rib_fatigue: bool = False,
    enable_online_rib_fem: bool = True,
    res_scale: float = 0.24,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env = CoDesignEnvV43(
        theta, prior_p, wind_world=wind_world, friction_scale=friction_scale, mass_scale=mass_scale,
        enable_online_rib_fem=enable_online_rib_fem or record_rib_fatigue or record_qpos,
    )
    if ppo_model is not None:
        env.ctrl_prior.res_scale = res_scale
    obs = env.reset()
    n_ribs = env.whole_system.rib_fem.n_ribs
    rib_sf_min = np.full(n_ribs, 99.0)
    rib_sig_pk = np.zeros(n_ribs)
    signed_l: list[np.ndarray] = []
    signed_r: list[np.ndarray] = []
    if record_rib_fatigue:
        def _cb(_t: float, res: dict[str, Any]) -> None:
            np.minimum(rib_sf_min, np.minimum(res["rib_min_sf"][0], res["rib_min_sf"][1]), out=rib_sf_min)
            np.maximum(rib_sig_pk, np.maximum(res["rib_max_sigma_mpa"][0], res["rib_max_sigma_mpa"][1]), out=rib_sig_pk)
            signed_l.append(res["rib_signed_sigma_mpa"][0].copy())
            signed_r.append(res["rib_signed_sigma_mpa"][1].copy())
        env.whole_system.on_substep_rib_callback = _cb

    tot_r = 0.0
    traj: list[dict[str, Any]] = []
    step_i = 0
    while True:
        if ppo_model is not None:
            with torch.no_grad():
                act_t, logp_t, _, val_t = ppo_model.get_action_and_value(torch.from_numpy(obs.astype(np.float32)).unsqueeze(0), deterministic=deterministic)
                a_np = act_t.squeeze(0).numpy()
                lp, vl = float(logp_t.item()), float(val_t.item())
        else:
            a_np, lp, vl = None, 0.0, 0.0
        perf, ks, obs_next, done = env.step(a_np)
        tot_r += perf.reward
        if record_qpos and step_i % 2 == 0:
            rf = env.whole_system.last_rib_stress
            rib_sig_9 = np.maximum(rf["rib_max_sigma_mpa"][0], rf["rib_max_sigma_mpa"][1]).copy()
            traj.append({"ks": asdict(ks), "qpos": env.whole_system.data.qpos.copy(), "rib_sig_9": rib_sig_9})
        elif ppo_model is not None and not deterministic:
            traj.append({"obs": obs, "act": a_np, "logp": lp, "val": vl, "rew": perf.reward, "done": done})
        obs = obs_next
        step_i += 1
        if done:
            break
    summ = env.episode_summary(tot_r)
    if record_rib_fatigue and len(signed_l) > 2:
        dur_s = max(float(env.raw_st["t"]), 0.1)
        sl = np.asarray(signed_l, dtype=np.float64)
        sr = np.asarray(signed_r, dtype=np.float64)
        per_rib_fat = []
        min_life_h = 1e9
        for r_i in range(n_ribs):
            mat_rib = env.whole_system.v43.materials.get(env.whole_system.v43.ribs[r_i].material_name)
            fl = fxk.palmgren_miner_fatigue(sl[:, r_i], mat_rib, mission_s=dur_s)
            fr = fxk.palmgren_miner_fatigue(sr[:, r_i], mat_rib, mission_s=dur_s)
            fw = fl if fl["miner_damage_per_mission"] >= fr["miner_damage_per_mission"] else fr
            lh = float(fw["safe_flight_hours_to_D1"])
            min_life_h = min(min_life_h, lh)
            per_rib_fat.append({
                "rib_idx": r_i,
                "eta": round(float(env.whole_system.v43.ribs[r_i].eta), 2),
                "min_sf": round(float(rib_sf_min[r_i]), 2),
                "peak_sigma_mpa": round(float(rib_sig_pk[r_i]), 2),
                "fatigue_life_hours": round(lh, 1),
            })
        summ["rib_fatigue_audit"] = {
            "min_fatigue_life_hours": round(float(min_life_h), 1),
            "n_substeps_500hz": int(len(signed_l)),
            "per_rib": per_rib_fat,
        }
    return summ, traj


def _eval_v43_prior_worker(args: tuple[DesignParamsV43, np.ndarray]) -> tuple[float, int, int, float, float, float]:
    th, pr = args
    passes = zcr = 0
    min_tip = min_gimb = 9.9
    rew_sum = knee_sat_sum = 0.0
    for _nm, wv, fr, ms in v3.SCENARIOS_10:
        s, _ = run_v43_episode(th, pr, None, wind_world=wv, friction_scale=fr, mass_scale=ms, enable_online_rib_fem=False)
        passes += int(s["success"])
        zcr += int(not s["crashed"])
        min_tip = min(min_tip, s["min_wingtip_z_all_m"])
        min_gimb = min(min_gimb, s["min_gimbal_z_all_m"])
        rew_sum += s["reward"]
        knee_sat_sum += s["actuators"]["lm3806_knee_gnd"]["sat_pct"]
    score = passes * 220.0 + zcr * 90.0 + rew_sum / 10.0 + 180.0 * min(min_tip, 0.26) + 220.0 * min(min_gimb, 0.20) - 0.8 * (knee_sat_sum / 10.0)
    return float(score), int(passes), int(zcr), float(min_tip), float(min_gimb), float(knee_sat_sum / 10.0)


def _eval_v43_det10_worker(args: tuple[DesignParamsV43, np.ndarray, dict[str, Any] | None, tuple[str, tuple[float, float, float], float, float], bool, float]) -> dict[str, Any]:
    th, pr, sd, (nm, wv, fr, ms), rec_fat, res_scale = args
    torch.set_num_threads(1)
    mdl = None
    if sd is not None:
        mdl = v3.PPOActorCriticV3()
        mdl.load_state_dict(sd)
        mdl.eval()
    s, _ = run_v43_episode(th, pr, mdl, wind_world=wv, friction_scale=fr, mass_scale=ms, deterministic=True, record_rib_fatigue=rec_fat, enable_online_rib_fem=rec_fat, res_scale=res_scale)
    s["name"] = nm
    return s


def _collect_v43_ppo_worker(args: tuple[DesignParamsV43, np.ndarray, dict[str, Any], tuple[str, tuple[float, float, float], float, float], int, float, float]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    th, pr, sd, (nm, wv, fr, ms), seed, wjit, res_scale = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    wv_j = (float(wv[0] + rng.uniform(-wjit, wjit)), float(wv[1] + rng.uniform(-0.5 * wjit, 0.5 * wjit)), 0.0)
    fr_j = float(np.clip(fr + rng.uniform(-0.02, 0.02), 0.76, 1.05))
    mdl = v3.PPOActorCriticV3()
    mdl.load_state_dict(sd)
    mdl.eval()
    env = CoDesignEnvV43(th, pr, wind_world=wv_j, friction_scale=fr_j, mass_scale=ms, enable_online_rib_fem=False)
    env.ctrl_prior.res_scale = res_scale
    obs = env.reset()
    ol, al, lpl, vl, rl, dl = [], [], [], [], [], []
    tot_r = 0.0
    while True:
        with torch.no_grad():
            act_t, logp_t, _, val_t = mdl.get_action_and_value(torch.from_numpy(obs.astype(np.float32)).unsqueeze(0), deterministic=False)
            a_np = act_t.squeeze(0).numpy()
            lp, val = float(logp_t.item()), float(val_t.item())
        perf, ks, obs_n, done = env.step(a_np)
        rp = float(perf.reward) - 0.008 * float(np.sum(a_np * a_np))
        if ks.wingtip_z_m < 0.22:
            rp -= 2.0 * (0.22 - ks.wingtip_z_m)
        if ks.gimbal_z_m < 0.16:
            rp -= 3.0 * (0.16 - ks.gimbal_z_m)
        ol.append(obs); al.append(a_np); lpl.append(lp); vl.append(val); rl.append(rp); dl.append(float(done))
        tot_r += perf.reward
        obs = obs_n
        if done:
            break
    s = env.episode_summary(tot_r)
    s["name"] = nm
    return s, {"obs": np.asarray(ol, np.float32), "act": np.asarray(al, np.float32), "logp": np.asarray(lpl, np.float32), "val": np.asarray(vl, np.float32), "rew": np.asarray(rl, np.float32), "done": np.asarray(dl, np.float32)}


def _score_v43_10(ev10: list[dict[str, Any]]) -> tuple[int, int, int, int, float, float]:
    passes = sum(int(r["success"]) for r in ev10)
    zcr = sum(int(not r["crashed"]) for r in ev10)
    strikes = sum(int(r["wingtip_strikes"] + r["gimbal_strikes"]) for r in ev10)
    tail_ok = sum(int(r["tail_before_belly"]) for r in ev10)
    min_tip = min(r["min_wingtip_z_all_m"] for r in ev10)
    min_gimb = min(r["min_gimbal_z_all_m"] for r in ev10)
    min_sf = min(r["min_rib_sf_all"] for r in ev10)
    qual = float(np.mean([r["reward"] for r in ev10])) + 100.0 * min(min_tip, 0.25) + 120.0 * min(min_gimb, 0.20) + 12.0 * min(min_sf, 4.0)
    return (passes, zcr, tail_ok, -strikes, round(min(min_tip, 0.25), 3), round(qual, 2))


def plot_v43_rl_dashboard(summary: dict[str, Any]) -> Path:
    ev10 = summary["eval_10_scenarios"]
    h = summary["headline"]
    fig = plt.figure(figsize=(16.8, 9.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    pass_rows = [r for r in ev10 if r["success"]]
    min_gimb_pass = min((r["min_gimbal_z_all_m"] for r in pass_rows), default=h["min_gimbal_z_10_m"])
    min_tip_pass = min((r["min_wingtip_z_all_m"] for r in pass_rows), default=h["min_wingtip_z_10_m"])
    fig.suptitle(
        "FLUXVortex V4.3 Leading-Edge-Optimized Cloud-Owl (4-Spar Dual Ø3×2 + 75/50 µm Graded Mylar) — Full-Mission PPO RL Audit (10 Scenarios)\n"
        f"M = 3.996 kg (+41.3 g 2w) | SM = 25.4% | {h['strict_pass_10']}/10 Strict PASS | Tail-First = {h['tail_first_10']}/10 | "
        f"Passing Min Gimbal Z = +{min_gimb_pass:.3f} m | Passing Min Wingtip Z = +{min_tip_pass:.3f} m | "
        f"500 Hz 18-Rib W10 Min SF = {h['worst_of_10_rib_sf']:.2f}",
        fontsize=10.8, fontweight="bold", y=0.985,
    )
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.28, left=0.095, right=0.975, top=0.895, bottom=0.075)

    s_names = [
        r["name"].replace(" m/s", "").replace("10. Combined Gust+Wet+Heavy", "10. Combined")
        .replace("Strong Headwind", "Strong HW").replace("Light Battery", "Light Bat")
        .replace("Heavy Payload", "Heavy Pay").replace("Wet Tarmac", "Wet")
        .replace("Crosswind", "CW").replace("Headwind", "HW").replace("Tailwind", "TW")
        for r in ev10
    ]
    yi = np.arange(len(s_names))

    # (a) Nose Gimbal Protection & Tail-First Rest Pitch
    ax1 = fig.add_subplot(gs[0, 0])
    gimbs = [r["min_gimbal_z_all_m"] for r in ev10]
    pitches = [r["final_pitch_deg"] for r in ev10]
    b1_cols = ["#0284c7" if r["success"] else "#f59e0b" for r in ev10]
    b1 = ax1.barh(yi, [max(g, 0.0) for g in gimbs], color=b1_cols, edgecolor="#0f172a", height=0.64)
    ax1.axvline(0.14, color="#dc2626", ls="--", lw=1.8, label="Gimbal Safety Gate (+0.14 m)")
    for i, b in enumerate(b1):
        lbl = f"+{gimbs[i]:.3f}m | Rest p={pitches[i]:+.1f}° | RibSF={ev10[i]['min_rib_sf_all']:.2f}" if ev10[i]["tail_before_belly"] else f"{gimbs[i]:+.3f}m | Ph-{ev10[i]['max_phase']} FAIL"
        ax1.text(b.get_width() + 0.006, b.get_y() + b.get_height() / 2, lbl, va="center", fontsize=7.4, fontweight="bold", color="#0f172a")
    ax1.set_yticks(yi); ax1.set_yticklabels(s_names, fontsize=8.3); ax1.invert_yaxis()
    ax1.set_xlim(0.0, max(max(gimbs) + 0.26, 0.48))
    ax1.set_ylim(10.6, -0.7)
    ax1.set_xlabel("Minimum Full-Mission Nose 3-Axis Gimbal Clearance [m]", fontsize=9.2)
    ax1.grid(True, axis="x", alpha=0.28)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.94)
    ax1.set_title("(a) Nose Gimbal Clearance, Tail-First Pitch & Live 18-Rib SF", fontsize=10.0, fontweight="bold")

    # (b) Wingtip Clearance & Actuator Saturation across 10 Scenarios
    ax2 = fig.add_subplot(gs[0, 1])
    tips = [r["min_wingtip_z_all_m"] for r in ev10]
    b2 = ax2.barh(yi, tips, color=["#10b981" if r["success"] else "#f59e0b" for r in ev10], edgecolor="#0f172a", height=0.64)
    ax2.axvline(0.20, color="#dc2626", ls="--", lw=1.8, label="Wingtip Clearance Gate (+0.20 m)")
    for i, (b, r) in enumerate(zip(b2, ev10)):
        hs, ks = r["actuators"]["lm3806_hip_gnd"]["sat_pct"], r["actuators"]["lm3806_knee_gnd"]["sat_pct"]
        tag = "PASS" if r["success"] else "FAIL"
        ax2.text(max(b.get_width(), 0.0) + 0.006, b.get_y() + b.get_height() / 2, f"{tips[i]:+.3f}m | H/K {hs:.1f}%/{ks:.1f}% [{tag}]", va="center", fontsize=7.4, fontweight="bold", color="#0f172a")
    ax2.set_yticks(yi); ax2.set_yticklabels(s_names, fontsize=8.3); ax2.invert_yaxis()
    ax2.set_xlim(0.0, max(max(tips) + 0.28, 0.62))
    ax2.set_ylim(10.6, -0.7)
    ax2.set_xlabel("Worst-Case Full-Mission Wingtip Ground Clearance [m]", fontsize=9.2)
    ax2.grid(True, axis="x", alpha=0.28)
    ax2.legend(loc="lower right", fontsize=7.8, framealpha=0.94)
    ax2.set_title(f"(b) 10-Scenario Domain-Randomized Audit: {h['strict_pass_10']}/10 Strict PASS", fontsize=10.0, fontweight="bold")

    # (c) V4.2 vs. V4.3: Live FSI Flex, Nose Pillowing & 18-Rib SF
    ax3 = fig.add_subplot(gs[1, 0])
    nom = ev10[0]
    cats = ["Spar Bend\n[deg]", "Pronation Twist\n[deg]", "TE Billow\n[deg]", "Nose Pillow\n[mm×5]", "18-Rib W10\nMin SF (×5)"]
    v42_vals = [13.6, 12.7, 22.7, 2.84 * 5.0, 3.65 * 5.0]
    v43_vals = [nom["max_fsi_bend_deg"], nom["max_fsi_tors_deg"], nom["max_fsi_billow_deg"], 1.16 * 5.0, h["worst_of_10_rib_sf"] * 5.0]
    xf = np.arange(len(cats))
    ax3.bar(xf - 0.18, v42_vals, width=0.35, color="#94a3b8", edgecolor="#0f172a", label="V4.2 (2-Spar + Icarex LE)")
    ax3.bar(xf + 0.18, v43_vals, width=0.35, color="#0ea5e9", edgecolor="#0f172a", label="V4.3 (4-Spar Dual Ø3×2 + 75/50 µm Mylar)")
    for i in range(len(cats)):
        t1 = f"{v42_vals[i]/5:.2f}" if i >= 3 else f"{v42_vals[i]:.1f}°"
        t2 = f"{v43_vals[i]/5:.2f}" if i >= 3 else f"{v43_vals[i]:.1f}°"
        ax3.text(xf[i] - 0.18, v42_vals[i] + 0.45, t1, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#475569")
        ax3.text(xf[i] + 0.18, v43_vals[i] + 0.45, t2, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0369a1")
    ax3.set_xticks(xf); ax3.set_xticklabels(cats, fontsize=8.3)
    ax3.set_ylim(0, max(max(v42_vals + v43_vals) * 1.24, 30.0))
    ax3.set_ylabel("FSI Angle [deg] / Pillowing & SF (×5)", fontsize=9.2)
    ax3.grid(True, axis="y", alpha=0.28)
    ax3.legend(loc="upper left", fontsize=7.8, framealpha=0.94)
    ax3.set_title("(c) V4.2 vs. V4.3 Aeroelastic FSI, -59% LE Pillowing & 18-Rib Strength", fontsize=10.0, fontweight="bold")

    # (d) Actuator Torque Saturation & Cruise LUMOS Load: V4.2 vs. V4.3
    ax4 = fig.add_subplot(gs[1, 1])
    a_lbls = ["J288 Roll\nSat [%]", "LM-3806 Hip\nSat [%]", "LM-3806 Knee\nSat [%]", "LUMOS Cruise\nRMS [Nm]", "LUMOS Cruise\nPeak [Nm]"]
    v42_act = [2.4, 3.7, 8.5, 15.5, 31.4]
    v43_act = [
        nom["actuators"]["j288_roll_gnd"]["sat_pct"],
        nom["actuators"]["lm3806_hip_gnd"]["sat_pct"],
        nom["actuators"]["lm3806_knee_gnd"]["sat_pct"],
        nom["actuators"]["lumos_cruise"]["rms_nm"],
        nom["actuators"]["lumos_cruise"]["peak_nm"],
    ]
    xa = np.arange(len(a_lbls))
    ax4.bar(xa - 0.18, v42_act, width=0.35, color="#64748b", alpha=0.86, edgecolor="#0f172a", label="V4.2 (8/10 PASS, 3.954 kg)")
    ax4.bar(xa + 0.18, v43_act, width=0.35, color="#10b981", alpha=0.94, edgecolor="#0f172a", label=f"V4.3 ({h['strict_pass_10']}/10 PASS, 3.996 kg)")
    for i in range(len(xa)):
        suf = "%" if i < 3 else "Nm"
        ax4.text(xa[i] - 0.18, v42_act[i] + 0.6, f"{v42_act[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#475569")
        ax4.text(xa[i] + 0.18, v43_act[i] + 0.6, f"{v43_act[i]:.1f}{suf}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065f46")
    ax4.set_xticks(xa); ax4.set_xticklabels(a_lbls, fontsize=8.3)
    ax4.set_ylim(0, max(max(v42_act + v43_act) * 1.24, 38.0))
    ax4.set_ylabel("Saturation Duty [%] / Torque [N·m]", fontsize=9.2)
    ax4.grid(True, axis="y", alpha=0.28)
    ax4.legend(loc="upper left", fontsize=7.8, framealpha=0.94)
    ax4.set_title("(d) Nominal Actuator Load & Saturation: V4.2 vs. V4.3 LE-Opt Wing", fontsize=10.0, fontweight="bold")

    fig.savefig(V43_DASHBOARD_OUT, dpi=180)
    plt.close(fig)
    return V43_DASHBOARD_OUT


def main() -> None:
    t0 = time.perf_counter()
    res_scale_use = 0.24
    torch.set_num_threads(4)
    print("=" * 106)
    print("V4.3 LEADING-EDGE-OPTIMIZED CLOUD-OWL (4-SPAR DUAL Ø3×2 + 75/50 µm GRADED MYLAR) — FULL-MISSION PPO RL")
    print("=" * 106, flush=True)

    theta = DesignParamsV43()
    _ = WholeAircraftSystemV43(theta, force_meshes=False)

    seed_ckpt = torch.load(V42_CKPT, map_location="cpu", weights_only=False)
    pr_seed = np.asarray(seed_ckpt["prior_params"], dtype=np.float64)
    sd_seed = seed_ckpt["model_state_dict"]
    seed_rs = float(seed_ckpt.get("res_scale", 0.22))

    # Stage 0: Benchmark V4.2 Seed Checkpoint Zero-Shot on V4.3 Wing (10 Scenarios)!
    print(f"\n[Stage 0] Zero-Shot Benchmark ({V42_CKPT.name}) on V4.3 4-Spar LE-Opt Wing (10 Scenarios)...", flush=True)
    with mp.Pool(processes=10) as pool:
        ev0_pr = pool.map(_eval_v43_det10_worker, [(theta, pr_seed, None, sc, False, seed_rs) for sc in v3.SCENARIOS_10])
        ev0_ppo = pool.map(_eval_v43_det10_worker, [(theta, pr_seed, sd_seed, sc, False, seed_rs) for sc in v3.SCENARIOS_10])
    k0_pr, k0_ppo = _score_v43_10(ev0_pr), _score_v43_10(ev0_ppo)
    print(f"  [V4.2 Prior Zero-Shot] Pass={k0_pr[0]:2d}/10 | ZCr={k0_pr[1]:2d}/10 | Tail1st={k0_pr[2]:2d}/10", flush=True)
    print(f"  [V4.2 PPO   Zero-Shot] Pass={k0_ppo[0]:2d}/10 | ZCr={k0_ppo[1]:2d}/10 | Tail1st={k0_ppo[2]:2d}/10", flush=True)
    for r in ev0_ppo:
        st_tag = "PASS" if r["success"] else f"FAIL(ph={r['max_phase']},cr={r['cruise_s']:.1f}s,tip={r['min_wingtip_z_all_m']:+.2f},gimb={r['min_gimbal_z_all_m']:+.2f})"
        print(f"    {r['name']:<32}: {st_tag}", flush=True)

    # Stage A: 16-Core Parallel Prior Alignment CEM over ALL 10 Scenarios!
    cem_cache = V43_OUT_DIR / "v43_cem_prior.npy"
    best_pr = np.load(cem_cache) if cem_cache.exists() else pr_seed.copy()
    best_pr_score = _eval_v43_prior_worker((theta, best_pr))[0]
    cem_hist: list[dict[str, Any]] = []
    n_cem = 2 if cem_cache.exists() else (3 if k0_pr[0] == 10 else 8)
    n_cands = 24
    print(f"\n[Stage A] Aligning 20-D Gait/Flight Prior to V4.3 LE-Opt Wing ({n_cem} gens x {n_cands} cands on 16 cores)...", flush=True)
    rng = np.random.default_rng(2026113043)
    mu = best_pr.copy()
    sig = (0.045 if cem_cache.exists() else 0.095) * (v3.V3_PRIOR_HI - v3.V3_PRIOR_LO)
    with mp.Pool(processes=16) as pool:
        for gen in range(n_cem):
            cands = [mu.copy(), best_pr.copy()]
            while len(cands) < n_cands:
                cands.append(np.clip(mu + sig * rng.standard_normal(len(mu)), v3.V3_PRIOR_LO, v3.V3_PRIOR_HI))
            res = pool.map(_eval_v43_prior_worker, [(theta, c) for c in cands])
            order = np.argsort([-r[0] for r in res])
            top_i = int(order[0])
            if res[top_i][0] > best_pr_score:
                best_pr_score = res[top_i][0]
                best_pr = cands[top_i].copy()
                np.save(cem_cache, best_pr)
            elites = np.array([cands[int(i)] for i in order[:8]])
            mu = 0.60 * elites.mean(axis=0) + 0.40 * best_pr
            sig = np.maximum(0.60 * elites.std(axis=0) + 0.40 * sig * 0.86, 0.018 * (v3.V3_PRIOR_HI - v3.V3_PRIOR_LO))
            rb = res[top_i]
            cem_hist.append({"gen": gen + 1, "pass_10": int(rb[1]), "zcr_10": int(rb[2]), "min_tip_m": round(rb[3], 3), "min_gimbal_m": round(rb[4], 3)})
            print(f"  [V4.3 CEM Gen {gen+1:2d}/{n_cem}] Pass={rb[1]:2d}/10 | ZCr={rb[2]:2d}/10 | MinTip={rb[3]:+.3f}m | MinGimb={rb[4]:+.3f}m | KneeSat={rb[5]:.1f}%", flush=True)
            if rb[1] >= 9 and rb[3] >= 0.22 and rb[4] >= 0.14 and gen >= 2:
                print(f"  [V4.3 CEM] {rb[1]}/10 Strict PASS + high clearance reached -> advancing immediately to PPO!", flush=True)
                break
    np.save(cem_cache, best_pr)

    # Stage B: Focused On-Policy PyTorch PPO RL across ALL 10 Scenarios (oversampling hard cases!)
    res_scale_use = 0.22
    n_ppo = 36
    print(f"\n[Stage B] Running {n_ppo}-Iteration On-Policy PyTorch PPO RL on V4.3 LE-Opt Wing (res_scale={res_scale_use})...", flush=True)
    torch.manual_seed(2026113043)
    ppo = v3.PPOActorCriticV3(obs_dim=33, act_dim=10, hidden=96)
    ppo_ws = v3.PPOActorCriticV3(obs_dim=33, act_dim=10, hidden=96)
    ppo_ws.load_state_dict(sd_seed)
    with mp.Pool(processes=10) as pool:
        ev_fresh = pool.map(_eval_v43_det10_worker, [(theta, best_pr, copy.deepcopy(ppo.state_dict()), sc, False, res_scale_use) for sc in v3.SCENARIOS_10])
        ev_ws = pool.map(_eval_v43_det10_worker, [(theta, best_pr, copy.deepcopy(ppo_ws.state_dict()), sc, False, res_scale_use) for sc in v3.SCENARIOS_10])
    if _score_v43_10(ev0_ppo) > max(_score_v43_10(ev_ws), _score_v43_10(ev_fresh)):
        best_pr = pr_seed.copy()
        ppo.load_state_dict(sd_seed)
        best_eval10 = ev0_ppo
        res_scale_use = seed_rs
        print("  [PPO Init] Preserved V4.2 Prior + PPO elite (strictly superior on 10 scenarios)!", flush=True)
    elif _score_v43_10(ev_ws) > _score_v43_10(ev_fresh):
        ppo.load_state_dict(sd_seed)
        best_eval10 = ev_ws
        print("  [PPO Init] Warm-started from V4.2 PPO weights on V4.3 aligned prior!", flush=True)
    else:
        best_eval10 = ev_fresh
        print("  [PPO Init] Initialized clean residual head on V4.3 aligned prior!", flush=True)

    with torch.no_grad():
        ppo.log_std.fill_(-1.75)
    opt = torch.optim.Adam(ppo.parameters(), lr=2.0e-4, eps=1e-5)

    best_sd = copy.deepcopy(ppo.state_dict())
    best_key = _score_v43_10(best_eval10)
    torch.save({"model_state_dict": best_sd, "prior_params": best_pr, "design_params": asdict(theta), "res_scale": res_scale_use, "strict_pass_10": int(best_key[0])}, V43_CKPT_OUT)
    print(f"  [V4.3 PPO Iter  0/{n_ppo} DET] Pass={best_key[0]:2d}/10 | ZCr={best_key[1]:2d}/10 | Tail1st={best_key[2]:2d}/10 | MinTip={min(r['min_wingtip_z_all_m'] for r in best_eval10):+.3f}m | MinGimb={min(r['min_gimbal_z_all_m'] for r in best_eval10):+.3f}m", flush=True)
    for r in best_eval10:
        if not r["success"]:
            print(f"    [Remaining hard case] {r['name']:<30}: ph={r['max_phase']}, cr={r['cruise_s']:.1f}s, tip={r['min_wingtip_z_all_m']:+.3f}m, gimb={r['min_gimbal_z_all_m']:+.3f}m, endP={r['final_pitch_deg']:+.1f}°, vx={r['final_vx_mps']:.2f}", flush=True)

    ppo_hist = []
    tot_steps = 0
    hard_idxs = [i for i, r in enumerate(best_eval10) if not r["success"]][:4]
    batch_scenarios = list(v3.SCENARIOS_10) + [v3.SCENARIOS_10[i] for i in hard_idxs] * 2
    batch_scenarios = batch_scenarios[:14]
    with mp.Pool(processes=min(max(len(batch_scenarios), 10), 14)) as pool:
        for it in range(1, n_ppo + 1):
            sd_cpu = {k: v.detach().cpu() for k, v in ppo.state_dict().items()}
            roll = pool.map(_collect_v43_ppo_worker, [(theta, best_pr, sd_cpu, sc, 63000 + it * 43 + si, 0.04, res_scale_use) for si, sc in enumerate(batch_scenarios)])
            obs_l, act_l, lp_l, val_l, adv_l, ret_l = [], [], [], [], [], []
            st_rews, st_pass = [], 0
            for s_i, b_i in roll:
                st_rews.append(s_i["reward"]); st_pass += int(s_i["success"])
                adv, ret = tv4._compute_gae(b_i["rew"], b_i["val"], b_i["done"])
                obs_l.append(b_i["obs"]); act_l.append(b_i["act"]); lp_l.append(b_i["logp"]); val_l.append(b_i["val"]); adv_l.append(adv); ret_l.append(ret)
            b_obs = torch.from_numpy(np.concatenate(obs_l)); b_act = torch.from_numpy(np.concatenate(act_l))
            b_lp = torch.from_numpy(np.concatenate(lp_l)); b_val = torch.from_numpy(np.concatenate(val_l))
            b_adv = torch.from_numpy(np.concatenate(adv_l)); b_ret = torch.from_numpy(np.concatenate(ret_l))
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            nb = int(b_obs.shape[0]); tot_steps += nb
            ppo.train()
            last_kl = 0.0
            for _ in range(4):
                perm = torch.randperm(nb)
                kls = []
                for s0 in range(0, nb, 512):
                    idx = perm[s0 : s0 + 512]
                    _, nlp, ent, nv = ppo.get_action_and_value(b_obs[idx], action=b_act[idx])
                    lr = nlp - b_lp[idx]; rat = lr.exp()
                    with torch.no_grad():
                        kls.append(((rat - 1.0) - lr).mean().item())
                    pl = torch.max(-b_adv[idx] * rat, -b_adv[idx] * torch.clamp(rat, 0.85, 1.15)).mean()
                    vl = 0.5 * ((nv - b_ret[idx]) ** 2).mean()
                    loss = pl + 0.45 * vl - 0.002 * ent.mean()
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ppo.parameters(), 0.5); opt.step()
                last_kl = float(np.mean(kls))
                if last_kl > 0.020:
                    break
            with torch.no_grad():
                ppo.log_std.clamp_(-2.3, -1.25)
            det_rec = None
            if it % 3 == 0:
                sd_ev = {k: v.detach().cpu() for k, v in ppo.state_dict().items()}
                ev10 = pool.map(_eval_v43_det10_worker, [(theta, best_pr, sd_ev, sc, False, res_scale_use) for sc in v3.SCENARIOS_10])
                key = _score_v43_10(ev10)
                det_rec = {
                    "strict_pass": int(key[0]), "zero_crash": int(key[1]), "tail_first": int(key[2]),
                    "min_tip_m": round(min(r["min_wingtip_z_all_m"] for r in ev10), 3),
                    "min_gimbal_m": round(min(r["min_gimbal_z_all_m"] for r in ev10), 3),
                    "mean_rew": round(float(np.mean([r["reward"] for r in ev10])), 1),
                }
                tag = ""
                if key > best_key:
                    best_key, best_sd, best_eval10 = key, copy.deepcopy(sd_ev), ev10
                    torch.save({"model_state_dict": best_sd, "prior_params": best_pr, "design_params": asdict(theta), "res_scale": res_scale_use, "strict_pass_10": int(best_key[0])}, V43_CKPT_OUT)
                    hard_idxs = [i for i, r in enumerate(best_eval10) if not r["success"]][:4]
                    batch_scenarios = (list(v3.SCENARIOS_10) + [v3.SCENARIOS_10[i] for i in hard_idxs] * 2)[:14]
                    tag = " *NEW ELITE*"
                elif key[0] < best_key[0] - 1:
                    ppo.load_state_dict(best_sd)
                    with torch.no_grad():
                        ppo.log_std.fill_(-1.80)
                    tag = " [rollback]"
                print(
                    f"  [V4.3 PPO Iter {it:2d}/{n_ppo}] Stoch={np.mean(st_rews):5.1f} ({st_pass:2d}/{len(roll)}) | "
                    f"DET Pass={key[0]:2d}/10 ZCr={key[1]:2d}/10 Tail1st={key[2]:2d}/10 Tip={det_rec['min_tip_m']:+.3f}m "
                    f"Gimb={det_rec['min_gimbal_m']:+.3f}m | KL={last_kl:.4f}{tag}",
                    flush=True,
                )
            ppo_hist.append({"iter": it, "stoch_rew": round(float(np.mean(st_rews)), 1), "stoch_pass": int(st_pass), "det_eval": det_rec})

    # Stage C: Final Complete 10-Scenario Audit WITH Full 500 Hz 18-Rib Fatigue & Per-Rib SF Recording!
    print("\n[Stage C] Running Final Verified 10-Scenario Audit + 500 Hz 18-Rib Rainflow Fatigue...", flush=True)
    with mp.Pool(processes=10) as pool:
        final_eval10 = pool.map(_eval_v43_det10_worker, [(theta, best_pr, best_sd, sc, True, res_scale_use) for sc in v3.SCENARIOS_10])
    final_key = _score_v43_10(final_eval10)

    torch.save(
        {
            "model_state_dict": best_sd,
            "prior_params": best_pr,
            "design_params": asdict(theta),
            "res_scale": res_scale_use,
            "strict_pass_10": int(final_key[0]),
        },
        V43_CKPT_OUT,
    )

    worst_sf_10 = min(r["min_rib_sf_all"] for r in final_eval10)
    worst_fat_h = min(r.get("rib_fatigue_audit", {}).get("min_fatigue_life_hours", 1e9) for r in final_eval10)
    headline = {
        "strict_pass_10": int(final_key[0]),
        "zero_crash_10": int(final_key[1]),
        "tail_first_10": int(final_key[2]),
        "total_strikes_10": int(-final_key[3]),
        "min_wingtip_z_10_m": round(min(r["min_wingtip_z_all_m"] for r in final_eval10), 3),
        "min_gimbal_z_10_m": round(min(r["min_gimbal_z_all_m"] for r in final_eval10), 3),
        "worst_of_10_rib_sf": round(float(worst_sf_10), 2),
        "worst_of_10_fatigue_hours": round(float(worst_fat_h), 1),
        "total_ppo_steps": int(tot_steps),
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }
    summary = {
        "architecture": "V4.3 Cloud-Owl LE-Opt (4-Spar Dual Ø3×2 mm Tubes + 75/50 µm Graded Mylar)",
        "design_params": asdict(theta),
        "headline": headline,
        "cem_history": cem_hist,
        "ppo_history": ppo_hist,
        "eval_10_scenarios": final_eval10,
    }
    V43_SUMMARY_OUT.write_text(json.dumps(summary, indent=2))
    dash = plot_v43_rl_dashboard(summary)

    print("\n" + "=" * 106)
    print(f"V4.3 FULL-MISSION RL SUMMARY (wall={headline['wall_time_s']}s, PPO steps={tot_steps}):")
    print(f"  Strict PASS={headline['strict_pass_10']}/10 | Zero-Crash={headline['zero_crash_10']}/10 | Tail-First={headline['tail_first_10']}/10 | Strikes={headline['total_strikes_10']}")
    print(f"  Worst-of-10 18-Rib Min SF={headline['worst_of_10_rib_sf']:.2f} | Min Fatigue Life={headline['worst_of_10_fatigue_hours']:.1f} h")
    for r in final_eval10:
        a = r["actuators"]
        st = "PASS" if r["success"] else f"FAIL(ph={r['max_phase']})"
        print(
            f"  {r['name']:<30} | {st:<10} | tip={r['min_wingtip_z_all_m']:+.3f}m | gimb={r['min_gimbal_z_all_m']:+.3f}m | "
            f"endP={r['final_pitch_deg']:+5.1f}° | RibSF={r['min_rib_sf_all']:.2f} | H/K={a['lm3806_hip_gnd']['sat_pct']:4.1f}/{a['lm3806_knee_gnd']['sat_pct']:4.1f}% | "
            f"LUM_cr={a['lumos_cruise']['rms_nm']:4.1f}/{a['lumos_cruise']['peak_nm']:4.1f}Nm | FSI={r['max_fsi_bend_deg']:.1f}/{r['max_fsi_tors_deg']:.1f}/{r['max_fsi_billow_deg']:.1f}°"
        )
    print(f"Saved: {V43_CKPT_OUT}\n       {V43_SUMMARY_OUT}\n       {dash}", flush=True)


if __name__ == "__main__":
    main()
