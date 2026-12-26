"""Recompute headline numbers from the released data, using just Python."""

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

DATA = Path(__file__).resolve().parents[1] / "data"
MODELS = ("D00", "D01", "D02", "D03", "D04")
METHODS = tuple(f"M{i:02}" for i in range(7))
BUDGETS = (100, 200)


def check(ok, where):
    if not ok:
        raise ValueError(f"Verification failed for {where}")


def close(a, b, where):
    check(
        math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-11),
        f"{where}: {a} vs {b}",
    )


def rows(name):
    op = gzip.open if name.endswith(".gz") else open
    with op(DATA / name, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def verify_main():
    limits = json.loads((DATA / "frozen_distortion_limits.json").read_text())["models"]
    groups = defaultdict(dict)
    for row in rows("main_trials.csv.gz"):
        m, method, b = row["model"], row["method_id"], int(row["budget"])
        i = int(row["sample"])
        bucket = groups[m, method, b]
        check(i not in bucket, ("duplicate", m, method, b, i))
        f, g = int(row["forward"]), int(row["vjp"])
        check(f >= 1 and g >= 0 and f + g <= b, ("budget", m, method, b, i))
        ok = row["stable_success"]
        check(
            ok in ("0", "1") and (ok == "1") == bool(row["stable_best_l2"]),
            ("flag", m, i),
        )
        r = float(row["stable_best_l2"]) if ok == "1" else math.inf
        check(r >= 0 and (ok == "0" or math.isfinite(r)), ("L2", m, i))
        bucket[i] = (r, f, g)
    expected = {(m, k, b) for m in MODELS for k in METHODS for b in BUDGETS}
    check(set(groups) == expected, "trial keys")
    scores = {}
    for row in rows("main_results.csv"):
        m, k, b = key = row["model"], row["method_id"], int(row["budget"])
        check(key in expected and key not in scores, key)
        samples = groups[key]
        n = len(samples)
        check(samples.keys() == groups[m, "M00", 100].keys(), ("paired samples", key))
        dist, fw, vjp = zip(*samples.values())
        cap = limits[m]["E_m"]
        valid = sorted(r for r in dist if math.isfinite(r))
        s = fmean(min(r, cap) / cap for r in dist)
        scores[key] = s
        values = dict(
            eligible_N=n,
            completed_N=n,
            missing_N=0,
            stable_success_N=len(valid),
            stable_ASR=len(valid) / n,
            conditional_distance_N=len(valid),
            E_m=cap,
            failure_aware_S=s,
            mean_forward=fmean(fw),
            mean_VJP=fmean(vjp),
            mean_propagation=fmean(fw) + fmean(vjp),
        )
        if valid:
            values["Mean_L2"] = fmean(valid)
            for name, q in (("Median_L2", 0.5), ("P90_L2", 0.9), ("P95_L2", 0.95)):
                pos = (len(valid) - 1) * q
                lo = math.floor(pos)
                values[name] = valid[lo] + (pos - lo) * (
                    valid[math.ceil(pos)] - valid[lo]
                )
        else:
            check(row["Mean_L2"] in ("", "nan", "NA"), ("undefined Mean_L2", key))
        for field, value in values.items():
            close(value, row[field], (key, field))
    check(scores.keys() == expected, "summary keys")
    total = sum(len(groups[m, "M00", 100]) for m in MODELS)
    check(total == 13162, "eligible count")
    print(
        f"Main experiment | {total:,} model-input pairs | {sum(map(len,groups.values())):,} trials | {len(scores)} rows"
    )
    return scores, groups


def verify_comparisons(scores):
    counts = json.loads((DATA / "result_counts.json").read_text())
    for b in BUDGETS:
        # The reported raw permutation p-values are inputs. Reapply Holm.
        family = sorted(
            (r for r in rows("main_paired_statistics.csv") if int(r["budget"]) == b),
            key=lambda r: float(r["p_value"]),
        )
        pairs = {(r["model"], r["second"]) for r in family}
        check(
            len(family) == 30
            and pairs == {(m, k) for m in MODELS for k in METHODS[1:]},
            "Holm family",
        )
        favorable = 0
        adjusted = 0.0
        for index, row in enumerate(family):
            m, k = row["model"], row["second"]
            check(
                row["first"] == "M00" and row["endpoint"] == "failure_aware_S",
                "contrast",
            )
            effect = scores[m, "M00", b] - scores[m, k, b]
            close(effect, row["effect"], (m, k, b, "mean difference"))
            adjusted = max(
                adjusted, min(1.0, (len(family) - index) * float(row["p_value"]))
            )
            close(adjusted, row["holm_p_value"], (m, k, b, "Holm"))
            favorable += int(effect < 0 and adjusted < 0.05)
        check(favorable == counts[str(b)]["favorable_holm"], ("favorable", b))
        wins = sum(
            scores[m, "M00", b] == min(scores[m, k, b] for k in METHODS) for m in MODELS
        )
        print(
            f"B={b} | lowest S on {wins}/5 models | favorable after Holm {favorable}/30"
        )


def verify_quality(groups):
    # Rebuild each empirical reference from the three independent baselines.
    high = defaultdict(dict)
    for row in rows("reference_trials.csv"):
        m, i, k = row["model"], int(row["sample"]), row["method_id"]
        check(row["budget"] == "2000" and k not in high[m, i], ("high budget", m, i, k))
        high[m, i][k] = float(row["stable_best_l2"] or "inf")
    refs = defaultdict(dict)
    for (m, i), radii in high.items():
        check(set(radii) == {"M01", "M03", "M04"}, ("reference methods", m, i))
        value = min(radii.values())
        check(0 < value < math.inf, ("reference", m, i))
        refs[m][i] = value
    check(
        set(refs) == set(MODELS) and all(len(r) == 200 for r in refs.values()),
        "reference counts",
    )

    # Integrate the survival staircase. Non-attainers contribute the full cap.
    curves = defaultdict(list)
    for row in rows("original_figure5_propagation_by_model.csv"):
        key = int(row["budget"]), float(row["gamma"]), row["method_id"], row["model"]
        check(int(row["denominator_N"]) == 200, key)
        curves[key].append((int(row["cost_node"]), int(row["attained_N"])))
    verified = set()
    for row in rows("quality_efficiency.csv"):
        b, g, k = key = int(row["source_budget"]), float(row["gamma"]), row["method_id"]
        check(key not in verified, key)
        verified.add(key)
        n = cost = 0
        for m in MODELS:
            points = sorted(curves[b, g, k, m])
            check(points and points[0] == (0, 0) and points[-1][0] == b, (key, m))
            for (left, a), (right, c) in zip(points, points[1:]):
                check(left < right and 0 <= a <= c <= 200, ("curve", key, m))
                cost += (right - left) * (200 - a)
            reached = sum(
                groups[m, k, b][i][0] <= g * ref for i, ref in refs[m].items()
            )
            check(
                reached == points[-1][1],
                ("independent attainment", m, k, b, g, reached, points[-1][1]),
            )
            n += reached
        close(n / 1000, row["Q"], (key, "quality"))
        close(cost / 1000, row["capped_propagations"], (key, "capped cost"))
        if b == 100 and g == 1.1 and k in METHODS[:3]:
            print(f"{k} | Q={n}/1000 | capped cost {cost/1000:.3f}")
    check(
        verified
        == {(b, g, k) for b in BUDGETS for g in (1.05, 1.1, 1.2) for k in METHODS},
        "quality keys",
    )


def verify_timing():
    times = defaultdict(dict)
    for row in rows("runtime_individual.csv"):
        key = row["model"], row["method_id"], int(row["budget"])
        sample = row["image_id"]
        t = float(row["Total_Time"])
        check(t > 0 and math.isfinite(t) and sample not in times[key], ("timing", key))
        times[key][sample] = t
    check(
        set(times) == {(m, k, b) for m in MODELS for k in METHODS[:6] for b in BUDGETS},
        "timing groups",
    )
    for (m, k, b), group in times.items():
        check(
            len(group) == 100 and group.keys() == times[m, "M00", 100].keys(),
            ("serial pairs", m, k, b),
        )
    for k in METHODS[:2]:
        print(
            f"D03 {k} | B=100 | mean serial time {fmean(times['D03',k,100].values()):.3f} s"
        )


def main():
    scores, groups = verify_main()
    verify_comparisons(scores)
    verify_quality(groups)
    verify_timing()
    print("All result checks passed.")


if __name__ == "__main__":
    main()
