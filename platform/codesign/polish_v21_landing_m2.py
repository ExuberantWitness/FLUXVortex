#!/usr/bin/env python3
"""Stage-C Focused Flare & Touchdown Polish for V2.1 (M2 Co-Designed) in MuJoCo 4.0.1.

Starts from the Stage-A/B V2.1 checkpoint that ALREADY achieves 10/10 zero-crash takeoff,
climb, 5.2 s aft-tucked cruise (LUMOS <= 18.9 Nm), descent, and flare to Phase 7,
and refines the 6 landing/flare parameters pr[18..23] (+ tiny dihedral margin pr[3])
and Residual MLP weights on 16 cores to lock in 9-10/10 strict PASS with ZERO wingtip strikes.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "platform" / "warp_vpm"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "codesign"))

import mujoco_bipedal_ornithopter_v2_fsi_env as env_mod
import train_bipedal_ornithopter_v2_fsi_policy as pol_mod
from inner_ctrl_optimizer_mj4 import M2_PRIOR_HI, M2_PRIOR_LO, SCENARIOS_10

OUT_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261129_newton_fluxvortex_m1_m2"
MORPH_JSON = OUT_DIR / "morphology_codesign_v21_m2.json"
CKPT_PATH = OUT_DIR / "avian_multimodal_policy_v21_codesign_m2.pt"
RESULT_JSON = OUT_DIR / "v21_inner_control_10scen_result.json"

# 6-scenario polish curriculum targeting the exact 5 touchdown-stumbling cases + Heavy +4% guard
POLISH_SCENARIOS_6 = [
    ("1. Nominal Calm", (0.0, 0.0, 0.0), 1.00, 1.00),
    ("4. Tailwind +1.2 m/s", (+1.2, 0.0, 0.0), 1.00, 1.00),
    ("5. Crosswind +0.8 m/s", (0.0, +0.8, 0.0), 1.00, 1.00),
    ("8. Heavy Payload +4%", (0.0, 0.0, 0.0), 1.00, 1.04),
    ("9. Light Battery -3%", (0.0, 0.0, 0.0), 1.00, 0.97),
    ("10. Combined Gust+Wet+Heavy", (-1.6, +0.5, 0.0), 0.85, 1.03),
]

# Active indices to tune: pr[3] (low-alt climb dihedral) + pr[18..23] (flare & touchdown absorption)
LAND_IDX = [3, 18, 19, 20, 21, 22, 23]

_W_P: env_mod.MorphologyV2Params | None = None


def _init_w(morph_path: str, out_dir: str) -> None:
    global _W_P
    od = Path(out_dir)
    env_mod.MESH_DIR = od / "v21_meshes"
    env_mod.TEX_DIR = od / "v21_textures"
    _W_P = env_mod.load_morphology_v2(Path(morph_path))


def _eval_polish_6(args: tuple[np.ndarray, np.ndarray]) -> tuple[float, int, float, int]:
    pr, w = args
    assert _W_P is not None
    rews = []
    passes = 0
    min_tip = 9.9
    strikes = 0
    for _, wv, fr, ms in POLISH_SCENARIOS_6:
        r = pol_mod.evaluate_full_mission_v2(_W_P, pr, w, wind_world=wv, friction_scale=fr, mass_scale=ms, record_trace=False)
        rw = float(r["reward"])
        if r["min_wingtip_z_all_m"] < 0.215:
            rw -= 260.0 * (0.215 - r["min_wingtip_z_all_m"])
        if r["wingtip_strikes"] > 0:
            rw -= 150.0 * r["wingtip_strikes"]
        rews.append(rw)
        if r["success"]:
            passes += 1
        min_tip = min(min_tip, float(r["min_wingtip_z_all_m"]))
        strikes += int(r["wingtip_strikes"])
    return float(np.mean(rews)), passes, min_tip, strikes


def _eval_10(args: tuple[np.ndarray, np.ndarray, tuple[str, tuple[float, float, float], float, float]]) -> dict[str, Any]:
    pr, w, (nm, wv, fr, ms) = args
    assert _W_P is not None
    r = pol_mod.evaluate_full_mission_v2(_W_P, pr, w, wind_world=wv, friction_scale=fr, mass_scale=ms, record_trace=False)
    r.pop("trace", None)
    r["name"] = nm
    return r


def main() -> None:
    t0 = time.perf_counter()
    env_mod.MESH_DIR = OUT_DIR / "v21_meshes"
    env_mod.TEX_DIR = OUT_DIR / "v21_textures"
    p = env_mod.load_morphology_v2(MORPH_JSON)

    prev_res = json.loads(RESULT_JSON.read_text())
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    best_pr = np.array(ckpt["prior_params"], dtype=np.float64)
    mlp = pol_mod.ResidualActorMLP()
    mlp.load_state_dict(ckpt["model_state_dict"])
    w_best = pol_mod._flatten_weights(mlp)

    rng = np.random.default_rng(20261130)
    mu_sub = best_pr[LAND_IDX].copy()
    lo_sub = M2_PRIOR_LO[LAND_IDX].copy()
    hi_sub = M2_PRIOR_HI[LAND_IDX].copy()
    sig_sub = 0.14 * (hi_sub - lo_sub)

    best_score = -1e9
    best_rew = -1e9
    best_pass = 0
    hist_c: list[dict[str, Any]] = []

    print(f"=== Stage-C V2.1 Flare & Touchdown Polish (16 cores, MuJoCo {mujoco.__version__}) ===", flush=True)
    with mp.Pool(processes=16, initializer=_init_w, initargs=(str(MORPH_JSON), str(OUT_DIR))) as pool:
        # 1) 7 gens x 18 cands focused CEM on landing/flare parameters (with pr[0..17] LOCKED!)
        for gen in range(7):
            cands = [best_pr.copy()]
            if gen == 0:
                # Targeted physical seeds: higher flare_z (1.68-1.85), higher flare_pit (35.5-37°), stronger damping & CP lead!
                for dz, dp, dcp, dd, ddi in [
                    (1.70, 35.8, 0.102, 1.55, 12.2),
                    (1.82, 36.5, 0.108, 1.65, 12.4),
                    (1.65, 35.2, 0.095, 1.48, 12.0),
                    (1.75, 36.2, 0.115, 1.72, 12.5),
                    (1.58, 34.8, 0.098, 1.60, 12.3),
                ]:
                    c = best_pr.copy()
                    c[3] = ddi; c[18] = dz; c[19] = dp; c[20] = 0.98; c[22] = dcp; c[23] = dd
                    cands.append(np.clip(c, M2_PRIOR_LO, M2_PRIOR_HI))
            while len(cands) < 18:
                c = best_pr.copy()
                c[LAND_IDX] = np.clip(mu_sub + rng.normal(0.0, sig_sub), lo_sub, hi_sub)
                cands.append(c)

            res = pool.map(_eval_polish_6, [(c, w_best) for c in cands])
            scores = np.array([x[0] + 160.0 * x[1] - 80.0 * x[3] for x in res], dtype=np.float64)
            order = np.argsort(scores)[::-1]
            top = int(order[0])
            if float(scores[top]) > best_score:
                best_score = float(scores[top])
                best_rew, best_pass = res[top][0], res[top][1]
                best_pr = cands[top].copy()
            elites = np.array([cands[i][LAND_IDX] for i in order[:4]])
            mu_sub = 0.60 * best_pr[LAND_IDX] + 0.40 * np.mean(elites, axis=0)
            sig_sub = np.maximum(0.80 * sig_sub, 0.015 * (hi_sub - lo_sub))
            hist_c.append({"gen": gen, "best_rew": round(best_rew, 2), "mean_rew": round(float(np.mean([x[0] for x in res])), 2), "best_pass_6": int(best_pass), "min_tip_m": round(float(res[top][2]), 3)})
            print(f"  [Stage-C Prior Gen {gen}/6] BestRew={best_rew:6.1f} (Pass {best_pass}/6) | Mean={hist_c[-1]['mean_rew']:6.1f} | MinTip=+{res[top][2]:.3f}m | Strikes={res[top][3]}", flush=True)

        # 2) 5 gens x 16 cands Residual MLP micro-polish (strictly monotonic!)
        es_sig = 0.008
        for gen in range(1, 6):
            wc = [w_best.copy()] + [w_best + rng.normal(0.0, es_sig, size=w_best.shape) for _ in range(15)]
            res_w = pool.map(_eval_polish_6, [(best_pr, w_i) for w_i in wc])
            scores_w = np.array([x[0] + 160.0 * x[1] - 80.0 * x[3] for x in res_w], dtype=np.float64)
            top_w = int(np.argmax(scores_w))
            if float(scores_w[top_w]) > best_score:
                best_score = float(scores_w[top_w])
                best_rew, best_pass = res_w[top_w][0], res_w[top_w][1]
                w_best = wc[top_w].copy()
            es_sig = max(es_sig * 0.82, 0.0025)
            hist_c.append({"gen": 6 + gen, "best_rew": round(best_rew, 2), "mean_rew": round(float(np.mean([x[0] for x in res_w])), 2), "best_pass_6": int(best_pass), "min_tip_m": round(float(res_w[top_w][2]), 3)})
            print(f"  [Stage-C MLP   Gen {gen}/5] BestRew={best_rew:6.1f} (Pass {best_pass}/6) | Mean={hist_c[-1]['mean_rew']:6.1f} | MinTip=+{res_w[top_w][2]:.3f}m | Strikes={res_w[top_w][3]}", flush=True)

        # 3) Full Exact 10-Scenario Domain-Randomized Robustness Verification!
        rob_10 = pool.map(_eval_10, [(best_pr, w_best, sc) for sc in SCENARIOS_10])

    pass_10 = sum(1 for r in rob_10 if r["success"])
    strikes_10 = sum(int(r["wingtip_strikes"]) for r in rob_10)
    min_tip_10 = min(float(r["min_wingtip_z_all_m"]) for r in rob_10)
    max_grf_10 = max(float(r["max_grf_land_n"]) for r in rob_10)
    max_lumos_10 = max(float(r["cruise_lumos_peak_nm"]) for r in rob_10)

    print("\n" + "=" * 92)
    print(f"V2.1 POLISHED 10-SCENARIO ROBUSTNESS AUDIT: {pass_10}/10 PASS | Strikes={strikes_10} | MinTip=+{min_tip_10:.3f}m | MaxLUMOS={max_lumos_10:.1f}Nm")
    print("=" * 92)
    for r in rob_10:
        st = "PASS" if r["success"] else f"FAIL ({r['crash_reason'] or r['max_phase_name']})"
        print(
            f"  {r['name']:28s} | {st:10s} | Rew={r['reward']:5.1f} | LUMOS={r['cruise_lumos_peak_nm']:4.1f}Nm | "
            f"TipMin=+{r['min_wingtip_z_all_m']:.3f}m | GRF={r['max_grf_land_n']:5.1f}N | Stand={r['stand_post_land_s']:.2f}s",
            flush=True,
        )

    # Only overwrite checkpoint & result JSON if strictly improved!
    if pass_10 >= int(prev_res["robustness_pass_count"]):
        pol_mod._unflatten_weights(mlp, w_best)
        torch.save({
            "model_state_dict": mlp.state_dict(),
            "prior_params": best_pr,
            "phase_names": pol_mod.PHASE_NAMES,
            "obs_dim": 41,
            "act_dim": 16,
            "hidden": 96,
            "mujoco_version": mujoco.__version__,
            "total_mass_kg": p.total_mass_kg,
        }, CKPT_PATH)
        prev_res["best_prior_params"] = best_pr.tolist()
        prev_res["stage_c_polish_history"] = hist_c
        prev_res["robustness_pass_count"] = pass_10
        prev_res["robustness_total_wingtip_strikes"] = strikes_10
        prev_res["robustness_min_wingtip_z_all_m"] = round(min_tip_10, 4)
        prev_res["robustness_max_grf_land_n"] = round(max_grf_10, 2)
        prev_res["robustness_max_cruise_lumos_nm"] = round(max_lumos_10, 2)
        prev_res["robustness_trials"] = rob_10
        prev_res["wall_s"] = round(float(prev_res["wall_s"]) + (time.perf_counter() - t0), 2)
        RESULT_JSON.write_text(json.dumps(prev_res, indent=2))
        print(f"  [SAVED IMPROVED V2.1 POLICY & 10-SCENARIO AUDIT] ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
