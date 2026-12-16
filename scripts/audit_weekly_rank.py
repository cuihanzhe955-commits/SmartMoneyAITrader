"""只读独立审计脚本：校验 scripts.weekly_rank_development 的既有开发期产出。"""
from collections import Counter
from datetime import date
import json
import math
from statistics import mean
import sys

from scripts.research_weekly_spot import DAY, no_network
from scripts.verify_weekly_budget import verify_book
from scripts.weekly_blind_archive import json_bytes
from scripts.weekly_budget_book import near, paired
from scripts.weekly_rank_books import concentration, labels, portfolio, split_regimes
from scripts.weekly_rank_model import N, decision
from scripts.weekly_rank_panel import LOCK, ROOT, plan, read, sha

EXPECTED_HASHES = {
    "manifest.json": "561eabfe9e7f26ff970f86bdb0d3e2661d0a1506e13cbf614ef80f9b0944edfb",
    "models.json": "a222efddcc2b2623c763d003bed9d95685c5917fa0cef4d1348e19ab64cc6757",
    "results.json": "8085e221eea1486cc3dd2bc91cd9c7996fbe6484bd8013835b347dd023c6f6b8",
}
EXPECTED_GROUPS = 4
EXPECTED_WEEKS = 195
EXPECTED_YEARS = range(2023, 2027)
PRIMARY_LEDGER_ARMS = ("ai", "half", "raw", "shuffled")
PRIMARY_ARMS = ("ai", "half", "raw", "shuffled", "hold")
SUMMARY_METRICS = ("net", "gross", "fee", "slippage", "turnover", "deployed_days", "marked_days")
VARIANT_ARMS = tuple(f"{k}_{mode}" for mode in ("net", "daily", "lag") for k in ("ai", "half"))


def _require(condition, message):
    """条件不满足时立即显式抛出 ValueError。"""
    if not condition:
        raise ValueError(message)


def _close(actual, expected, label, *, abs_tol=1e-12, rel_tol=1e-12):
    """按给定浮点容差校验标量数值。"""
    if not math.isclose(actual, expected, abs_tol=abs_tol, rel_tol=rel_tol):
        raise ValueError(f"{label} mismatch: got {actual!r}, expected {expected!r}")


def _load_pinned_json(filename):
    """读取开发期产物并校验其固定的 SHA-256 摘要。"""
    path = ROOT / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing required development artifact: {path.as_posix()}")
    raw = path.read_bytes()
    actual_sha = sha(raw)
    expected_sha = EXPECTED_HASHES[filename]
    _require(
        actual_sha == expected_sha,
        f"Digest mismatch for {filename}: expected {expected_sha}, got {actual_sha}",
    )
    return json.loads(raw), raw


def _audit_models(models):
    """校验各年份模型结构、标签截断期（<= Jan1 - 9d）及权重维度。"""
    _require(isinstance(models, dict), "models.json must decode to an object")
    expected_keys = {str(y) for y in EXPECTED_YEARS}
    _require(set(models) == expected_keys, f"Unexpected model years: {sorted(models)}")

    for year_key, pair in models.items():
        year = int(year_key)
        embargo_limit = date(year, 1, 1) - 9 * DAY
        _require(set(pair) == {"ai", "shuffled"}, f"Unexpected arms for model {year_key}")
        for arm, expected_shuffle in (("ai", False), ("shuffled", True)):
            model = pair[arm]
            _require(model["year"] == year, f"Model {year_key}/{arm} year mismatch")
            _require(model["shuffle"] is expected_shuffle, f"Model {year_key}/{arm} shuffle flag mismatch")
            _require(
                isinstance(model["n_dates"], int) and model["n_dates"] >= 52,
                f"Model {year_key}/{arm} insufficient training dates",
            )
            _require(
                isinstance(model["n_rows"], int) and model["n_rows"] >= model["n_dates"] * 2,
                f"Model {year_key}/{arm} invalid row count",
            )
            last_label = date.fromisoformat(model["last_label"])
            _require(
                last_label <= embargo_limit,
                f"Model {year_key}/{arm} label {last_label} exceeds {embargo_limit}",
            )
            scale = model["scale"]
            beta = model["beta"]
            _require(
                len(scale) == N and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in scale),
                f"Model {year_key}/{arm} invalid scale vector",
            )
            _require(
                len(beta) == N
                and all(
                    len(row) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in row)
                    for row in beta
                ),
                f"Model {year_key}/{arm} invalid beta matrix",
            )


def _audit_groups_and_decisions(tape, spec, models, groups):
    """校验 4 组、195 周连续无断档，并基于已存权重重算每周决策与风控约束。"""
    _require(len(spec["groups"]) == EXPECTED_GROUPS, "Protocol groups count must be 4")
    _require(len(groups) == EXPECTED_GROUPS, f"Expected {EXPECTED_GROUPS} groups, got {len(groups)}")

    first_str, sched_weeks = spec["schedule"]
    _require(sched_weeks == EXPECTED_WEEKS, f"Protocol schedule weeks must be {EXPECTED_WEEKS}, got {sched_weeks}")
    start_date = date.fromisoformat(first_str)

    for g_idx, (group, expected_symbols) in enumerate(zip(groups, spec["groups"], strict=True)):
        _require(group["symbols"] == expected_symbols, f"Group {g_idx} symbols mismatch")
        _require(group["start"] == first_str, f"Group {g_idx} start mismatch")
        _require(group["n"] == EXPECTED_WEEKS, f"Group {g_idx} week count mismatch")
        weekly = group["weekly"]
        _require(len(weekly) == EXPECTED_WEEKS, f"Group {g_idx} weekly list length mismatch")

        sub_tape = {s: tape[s] for s in expected_symbols}
        symbol_set = set(expected_symbols)
        active_counts = Counter()

        for w_idx, week in enumerate(weekly):
            expected_d = start_date + w_idx * 7 * DAY
            expected_cutoff = expected_d - 2 * DAY
            _require(week["decision"] == str(expected_d), f"Group {g_idx} week {w_idx} decision gap/mismatch")
            _require(week["cutoff"] == str(expected_cutoff), f"Group {g_idx} week {w_idx} D-2 cutoff mismatch")
            _require(week["year"] == expected_d.year, f"Group {g_idx} week {w_idx} year mismatch")

            year_models = models[str(expected_d.year)]
            for arm in ("ai", "shuffled"):
                last_label = date.fromisoformat(year_models[arm]["last_label"])
                _require(
                    last_label <= expected_cutoff - 7 * DAY,
                    f"Group {g_idx} week {w_idx} embargo failed for {arm}",
                )

            recomputed = decision(sub_tape, expected_d, year_models)

            preds = week["predictions"]
            _require(set(preds) == {"ai", "shuffled"}, f"Group {g_idx} week {w_idx} prediction keys mismatch")
            for k in ("ai", "shuffled"):
                _require(
                    set(preds[k]) == set(recomputed["predictions"][k]),
                    f"Group {g_idx} week {w_idx} {k} active symbols mismatch",
                )
                for sym, stored_pair in preds[k].items():
                    _require(len(stored_pair) == 2, f"Group {g_idx} week {w_idx} {k}/{sym} prediction width != 2")
                    ref_pair = recomputed["predictions"][k][sym]
                    _close(stored_pair[0], ref_pair[0], f"g{g_idx}.w{w_idx}.{k}.{sym}[0]")
                    _close(stored_pair[1], ref_pair[1], f"g{g_idx}.w{w_idx}.{k}.{sym}[1]")

            active_syms = set(preds["ai"])
            _require(
                set(preds["shuffled"]) == active_syms,
                f"Group {g_idx} week {w_idx} shuffled active symbols differ from ai",
            )
            active_counts[len(active_syms)] += 1

            targets = week["targets"]
            shifts = week["shifts"]
            _require(set(targets) == {"half", "ai", "raw", "shuffled"}, f"Group {g_idx} week {w_idx} target keys mismatch")
            _require(set(shifts) == {"ai", "raw", "shuffled"}, f"Group {g_idx} week {w_idx} shift keys mismatch")

            expected_half = {s: 200.0 if s in active_syms else 0.0 for s in expected_symbols}
            _require(targets["half"] == expected_half, f"Group {g_idx} week {w_idx} half equal allocation mismatch")
            expected_budget = 200.0 * len(active_syms)

            for arm in ("ai", "raw", "shuffled"):
                arm_target = targets[arm]
                _require(set(arm_target) == symbol_set, f"Group {g_idx} week {w_idx} {arm} target symbols mismatch")
                _require(
                    arm_target == recomputed["targets"][arm],
                    f"Group {g_idx} week {w_idx} {arm} recomputed target mismatch",
                )
                _require(
                    all(arm_target[s] == 0.0 for s in symbol_set - active_syms),
                    f"Group {g_idx} week {w_idx} {arm} allocated inactive symbol",
                )
                near(sum(arm_target.values()), expected_budget)

                stored_shift = shifts[arm]
                ref_shift = recomputed["shifts"][arm]
                if stored_shift is None:
                    _require(ref_shift is None, f"Group {g_idx} week {w_idx} {arm} missing rotation")
                    _require(arm_target == expected_half, f"Group {g_idx} week {w_idx} {arm} non-half weight without shift")
                else:
                    _require(ref_shift is not None, f"Group {g_idx} week {w_idx} {arm} unexpected rotation")
                    add_s = stored_shift["add"]
                    red_s = stored_shift["reduce"]
                    _require(
                        add_s == ref_shift["add"] and red_s == ref_shift["reduce"],
                        f"Group {g_idx} week {w_idx} {arm} shift symbols mismatch",
                    )
                    _require(
                        add_s != red_s and add_s in active_syms and red_s in active_syms,
                        f"Group {g_idx} week {w_idx} {arm} invalid shift pair",
                    )
                    _require(
                        arm_target[add_s] == 300.0 and arm_target[red_s] == 100.0,
                        f"Group {g_idx} week {w_idx} {arm} rotation sizing mismatch",
                    )
                    _require(
                        all(arm_target[s] == 200.0 for s in active_syms - {add_s, red_s}),
                        f"Group {g_idx} week {w_idx} {arm} non-rotated active weight != 200",
                    )
                    _require(stored_shift["edge"] > 0.005, f"Group {g_idx} week {w_idx} {arm} edge <= 0.005")
                    if arm in ("ai", "shuffled"):
                        _require(
                            stored_shift["risk_delta"] <= 0.0,
                            f"Group {g_idx} week {w_idx} {arm} adverse cap violated",
                        )
                        _require(
                            stored_shift["new_var"] <= stored_shift["original_var"],
                            f"Group {g_idx} week {w_idx} {arm} variance cap violated",
                        )
                    for field in ("edge", "risk_delta", "original_var", "new_var"):
                        _close(
                            stored_shift[field],
                            ref_shift[field],
                            f"g{g_idx}.w{w_idx}.{arm}.{field}",
                        )

        expected_active = {str(k): v for k, v in active_counts.items()}
        _require(group["active"] == expected_active, f"Group {g_idx} active counter mismatch")


def _adapt_group_for_verify_book(group, arm):
    """将 raw/shuffled 目标权重映射为 ai 键，以适配 verify_book 的周度独立平仓校验。"""
    if arm in ("ai", "half"):
        return group
    return {
        **group,
        "weekly": [
            {**week, "targets": {**week["targets"], "ai": week["targets"][arm]}}
            for week in group["weekly"]
        ],
    }


def _compare_weeks_and_marks(actual, expected, label):
    """校验聚合组合的周度序列及关键标量统计。"""
    for metric in SUMMARY_METRICS + ("dd",):
        near(actual[metric], expected[metric])
    _require(actual["fills"] == expected["fills"], f"{label} fills mismatch")
    if "weeks" in actual and "weeks" in expected:
        _require(len(actual["weeks"]) == len(expected["weeks"]), f"{label} weeks length mismatch")
        for w_act, w_exp in zip(actual["weeks"], expected["weeks"], strict=True):
            _require(w_act["start"] == w_exp["start"], f"{label} week start mismatch")
            for k in ("net", "initial", "capital", "cost"):
                near(w_act[k], w_exp[k])


def _audit_cases_and_ledgers(tape, spec, groups, cases):
    """使用 verify_book 逐成本情景独立核对四组交易账本、总均值净收益与配对统计。"""
    costs = spec["costs"]
    _require(set(cases) == set(costs), f"Cost scenarios mismatch: {sorted(cases)}")
    report = {}

    for scenario, rates in costs.items():
        case = cases[scenario]
        books = case["books"]
        _require(len(books) == len(groups), f"{scenario}: books count != {len(groups)}")

        expected_invalid = [
            [idx, arm, book["reason"]]
            for idx, cohort in enumerate(books)
            for arm, book in cohort.items()
            if not book["valid"]
        ]
        _require(case["invalid"] == expected_invalid, f"{scenario}: invalid ledger list mismatch")

        verified_fills = 0
        for g_idx, (group, cohort) in enumerate(zip(groups, books, strict=True)):
            _require(set(PRIMARY_ARMS) <= set(cohort), f"{scenario} group {g_idx}: missing primary arms")
            sub_tape = {s: tape[s] for s in group["symbols"]}
            for arm in PRIMARY_LEDGER_ARMS:
                book = cohort[arm]
                if not book["valid"]:
                    continue
                alias = "ai" if arm in ("raw", "shuffled") else arm
                adapted_group = _adapt_group_for_verify_book(group, arm)
                fills = verify_book(sub_tape, adapted_group, alias, book, rates)
                _require(fills == book["fills"], f"{scenario} group {g_idx} {arm}: fills count mismatch")
                verified_fills += fills

        summary = case["summary"]
        _require(set(summary) == set(PRIMARY_ARMS), f"{scenario}: summary keys mismatch")
        mean_nets = {}
        for arm in PRIMARY_ARMS:
            arm_books = [cohort[arm] for cohort in books]
            all_valid = all(book["valid"] for book in arm_books)
            _require(summary[arm]["valid"] is all_valid, f"{scenario} {arm}: summary valid flag mismatch")
            if not all_valid:
                mean_nets[arm] = None
                continue

            mean_net = mean(book["net"] for book in arm_books)
            near(mean_net, summary[arm]["net"])
            mean_nets[arm] = mean_net

            recomputed_port = portfolio(arm_books)
            _compare_weeks_and_marks(summary[arm], recomputed_port, f"{scenario}.summary.{arm}")
            if arm in ("ai", "half"):
                _compare_weeks_and_marks(case["total"][arm], recomputed_port, f"{scenario}.total.{arm}")

        if summary["ai"]["valid"] and summary["half"]["valid"]:
            recomputed_pair = paired(case["total"]["ai"], case["total"]["half"])
            stored_pair = case["pair"]
            near(stored_pair["excess"], recomputed_pair["excess"])
            _require(
                stored_pair["positive"] == recomputed_pair["positive"]
                and stored_pair["negative"] == recomputed_pair["negative"],
                f"{scenario}: paired win/loss counts mismatch",
            )
            near(stored_pair["median"], recomputed_pair["median"])
            near(stored_pair["average"], recomputed_pair["average"])
            for a_val, b_val in zip(stored_pair["interval"], recomputed_pair["interval"], strict=True):
                near(a_val, b_val)
            for del_key in ("top_ai", "top_half", "top_excess"):
                s_del = stored_pair[del_key]
                r_del = recomputed_pair[del_key]
                _require(s_del["week"] == r_del["week"], f"{scenario} {del_key}: omitted week mismatch")
                near(s_del["excess"], r_del["excess"])
                for sub_arm in ("ai", "half"):
                    near(s_del[sub_arm]["net"], r_del[sub_arm]["net"])
                    near(s_del[sub_arm]["dd"], r_del[sub_arm]["dd"])

            by_group = case["by_group"]
            _require(len(by_group) == len(books), f"{scenario}: by_group length mismatch")
            for row, cohort in zip(by_group, books, strict=True):
                near(row["ai"], cohort["ai"]["net"])
                near(row["half"], cohort["half"]["net"])
                near(row["excess"], cohort["ai"]["net"] - cohort["half"]["net"])
        else:
            _require("pair" not in case and "by_group" not in case, f"{scenario}: unexpected pair/by_group")

        report[scenario] = {"verified_fills": verified_fills, "mean_net": mean_nets}

    return report


def _audit_metrics_contrib_regimes(tape, groups, res):
    """核对标签实现指标、单币集中度归因与 13 周区制划分。"""
    ref_metrics = labels(tape, groups)
    stored_metrics = res["metrics"]
    _require(stored_metrics["weeks"] == ref_metrics["weeks"], "metrics.weeks mismatch")
    _require(stored_metrics["comparable_dates"] == ref_metrics["comparable_dates"], "metrics.comparable_dates mismatch")
    _require(stored_metrics["contrasts"] == ref_metrics["contrasts"], "metrics.contrasts mismatch")

    _require(set(stored_metrics["mse"]) == set(ref_metrics["mse"]), "metrics.mse keys mismatch")
    for k, v in ref_metrics["mse"].items():
        near(stored_metrics["mse"][k], v)

    _require(len(stored_metrics["rotations"]) == len(ref_metrics["rotations"]), "metrics.rotations length mismatch")
    for s_rot, r_rot in zip(stored_metrics["rotations"], ref_metrics["rotations"], strict=True):
        for k in ("decision", "add", "reduce"):
            _require(s_rot[k] == r_rot[k], f"rotation {k} mismatch")
        for k in ("edge", "risk_delta", "original_var", "new_var", "realized", "dip"):
            near(s_rot[k], r_rot[k])

    stress = res["cases"]["stress"]
    if stress.get("pair"):
        ref_contrib = concentration(groups, stress)
        stored_contrib = res["contribution"]
        _require(stored_contrib is not None, "Missing stress contribution")
        _require(
            set(stored_contrib["without_coin"]) == set(ref_contrib["without_coin"]),
            "contribution.without_coin keys mismatch",
        )
        for k, v in ref_contrib["without_coin"].items():
            near(stored_contrib["without_coin"][k], v)
        _require(
            len(stored_contrib["weighted_changes"]) == len(ref_contrib["weighted_changes"]),
            "contribution.weighted_changes length mismatch",
        )
        for s_chg, r_chg in zip(stored_contrib["weighted_changes"], ref_contrib["weighted_changes"], strict=True):
            for k in ("decision", "add", "reduce"):
                _require(s_chg[k] == r_chg[k], f"weighted_changes {k} mismatch")
            for k in ("change", "base"):
                near(s_chg[k], r_chg[k])

        ref_regimes = split_regimes(tape, stress["total"])
        stored_regimes = res["regimes"]
        _require(len(stored_regimes) == len(ref_regimes), "regimes length mismatch")
        for s_reg, r_reg in zip(stored_regimes, ref_regimes, strict=True):
            _require(s_reg["start"] == r_reg["start"], "regime start mismatch")
            _require(s_reg["weeks"] == r_reg["weeks"], "regime weeks mismatch")
            _require(s_reg["regime"] == r_reg["regime"], "regime classification mismatch")
            for arm in ("ai", "half"):
                near(s_reg[arm]["net"], r_reg[arm]["net"])
                near(s_reg[arm]["dd"], r_reg[arm]["dd"])
    else:
        _require(res["contribution"] is None, "Unexpected contribution without stress pair")
        _require(res["regimes"] == [], "Unexpected regimes without stress pair")


def _compute_expected_gates(res):
    """独立重算全部开发门控条件，不复用被审计模块中的判定函数。"""
    metrics = res["metrics"]
    cases = res["cases"]
    variants = res["variants"]
    phase = res["phase"]
    contrib = res["contribution"]

    _require(set(variants["summary"]) == set(VARIANT_ARMS), "variants.summary keys mismatch")
    _require(isinstance(phase, list) and len(phase) == 6, "phase must contain 6 calendar offsets")
    _require([p["offset"] for p in phase] == list(range(1, 7)), "phase offsets must be 1..6")

    gates = {"observations": metrics["weeks"] >= 35}
    for scenario in ("base", "stress"):
        run = cases[scenario]
        pair = run.get("pair")
        a_sum, h_sum = run["summary"]["ai"], run["summary"]["half"]
        gates[scenario] = bool(
            pair
            and a_sum["net"] > 0
            and pair["excess"] > 0
            and pair["top_ai"]["ai"]["net"] > 0
            and pair["top_excess"]["excess"] > 0
            and a_sum["dd"] <= min(h_sum["dd"], 8.0)
        )

    stress = cases["stress"]
    a_stress, shuf_stress = stress["summary"]["ai"], stress["summary"]["shuffled"]
    gates["placebo"] = bool(a_stress["valid"] and shuf_stress["valid"] and a_stress["net"] > shuf_stress["net"])
    gates["breadth"] = sum(row["excess"] > 0 for row in stress.get("by_group", [])) >= 3
    gates["no_coin_dependency"] = bool(contrib and min(contrib["without_coin"].values()) > 0)
    gates["paired_interval"] = bool(stress.get("pair") and stress["pair"]["interval"][0] > 0)

    rotations = metrics["rotations"]
    gates["economic_rank"] = bool(rotations and mean(x["realized"] for x in rotations) > 0)
    gates["realized_downside"] = bool(rotations and mean(x["dip"] for x in rotations) <= 0)

    mse = metrics["mse"]
    for key in ("return", "dip"):
        gates[f"{key}_error"] = bool(mse and mse[key] < mse[f"flat_{key}"])

    for mode in ("net", "daily", "lag"):
        a_var = variants["summary"][f"ai_{mode}"]
        h_var = variants["summary"][f"half_{mode}"]
        gates[mode] = bool(a_var["valid"] and h_var["valid"] and a_var["net"] > max(h_var["net"], 0.0))

    gates["calendar"] = sum(p.get("pair", {}).get("excess", 0) > 0 for p in phase) >= 4
    return gates


def _audit_gates(res):
    """校验 screen 逐项门控及 eligible_for_blind 综合结论。"""
    expected_gates = _compute_expected_gates(res)
    stored_screen = res["screen"]
    _require(isinstance(stored_screen, dict), "results.screen must be a dict")
    _require(set(stored_screen) == set(expected_gates), "results.screen keys mismatch")
    for k, expected_val in expected_gates.items():
        actual_val = stored_screen[k]
        _require(isinstance(actual_val, bool), f"screen[{k}] must be bool")
        _require(actual_val is expected_val, f"screen[{k}] mismatch: got {actual_val}, expected {expected_val}")

    expected_eligible = all(expected_gates.values())
    _require(isinstance(res["eligible_for_blind"], bool), "eligible_for_blind must be bool")
    _require(
        res["eligible_for_blind"] is expected_eligible,
        f"eligible_for_blind mismatch: got {res['eligible_for_blind']}, expected {expected_eligible}",
    )


def audit():
    """执行只读全量审计并返回脱敏汇总字典。"""
    stored_manifest, manifest_raw = _load_pinned_json("manifest.json")
    models, _ = _load_pinned_json("models.json")
    res, _ = _load_pinned_json("results.json")

    _require(res.get("development_only") is True, "results.development_only must be True")
    _require(res.get("protocol") == LOCK, "results.protocol mismatch against LOCK")
    _require(res.get("manifest") == EXPECTED_HASHES["manifest.json"], "results.manifest digest mismatch")
    _require(res.get("models") == EXPECTED_HASHES["models.json"], "results.models digest mismatch")

    spec = plan()
    tape, manifest = read(spec)
    _require(manifest == stored_manifest, "Rebuilt manifest differs from manifest.json")
    _require(json_bytes(manifest) == manifest_raw, "Serialized manifest bytes differ from manifest.json")

    _audit_models(models)
    _audit_groups_and_decisions(tape, spec, models, res["groups"])
    ledger_summary = _audit_cases_and_ledgers(tape, spec, res["groups"], res["cases"])
    _audit_metrics_contrib_regimes(tape, res["groups"], res)
    _audit_gates(res)

    passed_gates = sum(1 for v in res["screen"].values() if v)
    return {
        "hashes_verified": True,
        "groups": len(res["groups"]),
        "weeks_per_group": EXPECTED_WEEKS,
        "cases": ledger_summary,
        "gates_passed": passed_gates,
        "gates_total": len(res["screen"]),
        "eligible_for_blind": res["eligible_for_blind"],
        "screen": res["screen"],
    }


def main():
    """CLI 入口：在 __main__ 注册无网络审计钩子并输出精简汇总。"""
    summary = audit()
    print(
        f"AUDIT PASS | groups={summary['groups']}x{summary['weeks_per_group']}w "
        f"| gates={summary['gates_passed']}/{summary['gates_total']} "
        f"| eligible_for_blind={summary['eligible_for_blind']}",
        flush=True,
    )
    for scenario, info in summary["cases"].items():
        nets = " ".join(
            f"{arm}={'INVALID' if val is None else f'{val:.2f}'}"
            for arm, val in info["mean_net"].items()
        )
        print(f"  {scenario}: fills={info['verified_fills']} | mean_net: {nets}", flush=True)
    print(f"  screen={summary['screen']}", flush=True)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    main()
