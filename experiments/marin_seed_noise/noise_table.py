import json
import math
from pathlib import Path

from scipy import stats

HERE = Path(__file__).resolve().parent


def chi2_sd_ci(sd, df, alpha=0.05):
    lo = sd * math.sqrt(df / stats.chi2.ppf(1.0 - alpha / 2.0, df))
    hi = sd * math.sqrt(df / stats.chi2.ppf(alpha / 2.0, df))
    return float(lo), float(hi)


def row(name, metric, seed_type, sd, df, effects=(0.002, 0.005, 0.010), bar=0.005):
    lo, hi = chi2_sd_ci(sd, df)
    diff_sd_1v1 = math.sqrt(2.0) * sd
    # One-sided chance win (delta <= -bar) and two-sided false-call (|delta| >= bar) under normal null
    p_win_1v1 = float(stats.norm.cdf(-bar / diff_sd_1v1))
    mde_1v1 = float(1.96 * diff_sd_1v1)
    # Seeds per arm for two-sided alpha=0.05, power=0.80: n = 2*(1.96+0.8416)^2 * sd^2 / delta^2
    z_sum = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    seeds_needed = {f"delta_{e}": int(math.ceil(2.0 * (z_sum ** 2) * (sd ** 2) / (e ** 2))) for e in effects}
    return {
        "source": name,
        "metric": metric,
        "seed_type": seed_type,
        "df": df,
        "seed_sd": sd,
        "sd_ci95": [lo, hi],
        "diff_sd_1v1": diff_sd_1v1,
        "mde_1v1_alpha05": mde_1v1,
        "chance_win_under_bar": p_win_1v1,
        "two_sided_false_call_under_bar": 2.0 * p_win_1v1,
        "bar": bar,
        "seeds_per_arm_power80": seeds_needed,
    }


def main():
    dw = json.loads((HERE / "results" / "delphi_wandb.json").read_text())
    sw = json.loads((HERE / "results" / "swarm_selection.json").read_text())

    p16_same = dw["paloma_subset_decomposition"]["primary_same_codebase_42_62746_raw"]["pooled_macro_16_sd"]
    p14_same = dw["paloma_subset_decomposition"]["primary_same_codebase_42_62746_raw"]["pooled_macro_14_sd"]
    p16_3e18 = dw["same_seed_control_drift"]["3e18"]["paloma_16"]["sd_with_rerun_seed0"]
    p16_9e18 = dw["same_seed_control_drift"]["9e18"]["paloma_16"]["sd_with_rerun_seed0"]
    p16_5e19 = dw["rungs"]["5e19"]["paloma_16"]["sd_3seed"]
    p16_6e20 = dw["rungs"]["6e20"]["paloma_16"]["sd_3seed"]
    p16_1e22 = dw["rungs"]["1e22"]["paloma_16"]["sd_3seed"]

    rows = [
        # Reconciled Belay d512 from bethehand (Oct 13, marin#9514, 305 near-frontier pairs: 2-seed paired delta SD = 0.0016 => single-run SD = 0.0016)
        row("Belay d512 (bethehand #9514, same-seed arms)", "Paloma-16 macro loss", "per-seed SD (shared seed shift cancels)", 0.00160, 234, bar=0.005),
        row("Belay d512 (bethehand #9514, same-seed arms)", "Paloma-14 (no ptb/wt103)", "per-seed SD (shared seed shift cancels)", 0.00130, 234, bar=0.005),
        # Delphi same-codebase 11-rung pooled (42 vs 62746, 11 df)
        row("Delphi 11-rung pooled (42 vs 62746)", "Paloma-16 macro loss", "trainer_seed (init+data)", p16_same, 11, bar=0.005),
        row("Delphi 11-rung pooled (42 vs 62746)", "Paloma-14 (no ptb/wt103)", "trainer_seed (init+data)", p14_same, 11, bar=0.005),
        # Delphi clean same-codebase 3-seed rungs
        row("Delphi 3e18 (clean 3-seed rerun)", "Paloma-16 macro loss", "trainer_seed (init+data)", p16_3e18, 2, bar=0.005),
        row("Delphi 9e18 (clean 3-seed rerun)", "Paloma-16 macro loss", "trainer_seed (init+data)", p16_9e18, 2, bar=0.005),
        row("Delphi 5e19 (clean 3-seed)", "Paloma-16 macro loss", "trainer_seed (init+data)", p16_5e19, 2, bar=0.005),
        row("Delphi 6e20 (clean 3-seed)", "Paloma-16 macro loss", "trainer_seed (init+data)", p16_6e20, 2, bar=0.005),
        row("Delphi 1e22 (clean 3-seed)", "Paloma-16 macro loss", "trainer_seed (init+data)", p16_1e22, 2, bar=0.005),
        # Marin swarms (10 repeats = 9 df each)
        row("Marin Llama 160M/1.2B", "OBE Easy BPB", "trainer_seed (init+data)", sw["noise"]["swarm_llama_160m_1p2b"]["bpb__obe_easy"]["repeat_sd"], 9, bar=0.002),
        row("Marin Llama 200M/6B", "OBE Easy BPB", "trainer_seed (init+data)", sw["noise"]["swarm_llama_200m_6b"]["bpb__obe_easy"]["repeat_sd"], 9, bar=0.002),
        row("Marin Qwen3 360M/1.6B", "OBE Easy BPB", "data_seed only (init fixed)", sw["noise"]["swarm_qwen3_360m_1p6b"]["bpb__obe_easy"]["repeat_sd"], 9, bar=0.002),
        row("Marin Llama 160M/1.2B", "Uncheatable BPB", "trainer_seed (init+data)", sw["noise"]["swarm_llama_160m_1p2b"]["bpb__uncheatable"]["repeat_sd"], 9, bar=0.002),
        row("Marin Llama 200M/6B", "Uncheatable BPB", "trainer_seed (init+data)", sw["noise"]["swarm_llama_200m_6b"]["bpb__uncheatable"]["repeat_sd"], 9, bar=0.002),
        row("Marin Qwen3 360M/1.6B", "Uncheatable BPB", "data_seed only (init fixed)", sw["noise"]["swarm_qwen3_360m_1p6b"]["bpb__uncheatable"]["repeat_sd"], 9, bar=0.002),
    ]

    # Ladder projection noise propagation for Belay: Delta_hero = -0.533 d512 - 0.115 d768 + 0.434 d1024 + 0.980 d1280
    # Under uniform per-rung SD sigma, Var(Delta_hero for 1v1) = 2 * (0.533^2 + 0.115^2 + 0.434^2 + 0.980^2) * sigma^2
    w_norm = math.sqrt(0.533 ** 2 + 0.115 ** 2 + 0.434 ** 2 + 0.980 ** 2)
    z80 = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    belay_proj = {
        "weights_l2_norm": w_norm,
        "at_sigma_0.0016_bethehand_d512": {
            "diff_sd_1v1_hero": math.sqrt(2.0) * w_norm * 0.0016,
            "crit95_alpha05": 1.96 * math.sqrt(2.0) * w_norm * 0.0016,
            "mde_power80_alpha05": z80 * math.sqrt(2.0) * w_norm * 0.0016,
        },
        "at_sigma_0.00213_delphi_same_code": {
            "diff_sd_1v1_hero": math.sqrt(2.0) * w_norm * p16_same,
            "crit95_alpha05": 1.96 * math.sqrt(2.0) * w_norm * p16_same,
            "mde_power80_alpha05": z80 * math.sqrt(2.0) * w_norm * p16_same,
        },
    }

    out = {"rows": rows, "belay_ladder_projection_noise": belay_proj}
    (HERE / "results" / "noise_table.json").write_text(json.dumps(out, indent=1))
    print(f"{'Source':36s} {'Metric':24s} {'SD':>7s} {'95% CI':>17s} {'P(win)':>7s} {'n(.002)':>7s} {'n(.005)':>7s} {'n(.010)':>7s}")
    for r in rows:
        lo, hi = r["sd_ci95"]
        sn = r["seeds_per_arm_power80"]
        print(f"{r['source']:36s} {r['metric']:24s} {r['seed_sd']:7.5f} [{lo:.5f},{hi:.5f}] {r['chance_win_under_bar']:7.3f} {sn['delta_0.002']:7d} {sn['delta_0.005']:7d} {sn['delta_0.01']:7d}")
    print("\nBelay ladder_projection 1v1 noise:", json.dumps(belay_proj, indent=2))


if __name__ == "__main__":
    main()
