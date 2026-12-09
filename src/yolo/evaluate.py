"""검증 정책을 저장하고 고정된 임계값으로 YOLO 영상 단위 검출을 평가한다."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRACTICE = HERE.parents[1] / "실행실습" / "실행실습"
sys.path.insert(0, str(PRACTICE))
import run_practice as practice


def same_predictions_interval(rows, name, threshold):
    """기존 검증 판정이 같은 임계값 구간의 양 끝을 구한다."""
    scores = [float(row[f"max_conf_{name}"]) for row in rows]
    candidates = [
        t for t in practice.THRESHOLDS
        if all((score >= t) == (score >= threshold) for score in scores)
    ]
    log_center = (math.log(candidates[0]) + math.log(candidates[-1])) / 2
    center = min(candidates, key=lambda t: abs(math.log(t) - log_center))
    return candidates[0], candidates[-1], center


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fit_thresholds(rows):
    baseline, screening, midpoint, intervals = {}, {}, {}, {}
    for name in practice.CLASSES:
        baseline[name], _ = practice.choose_threshold(rows, name, "f1")
        screening[name] = baseline[name]
        if name == "crack":
            screening[name], _ = practice.choose_threshold(rows, name, "recall_fp2")
            midpoint[name] = screening[name]
        else:
            low, high, midpoint[name] = same_predictions_interval(rows, name, baseline[name])
            intervals[name] = [low, high]
    return {
        "baseline_f1": baseline, "screening_fp2": screening,
        "midpoint": midpoint, "relative_gate": midpoint,
    }, intervals


def predict(row, name, threshold, rival_fraction):
    score = float(row[f"max_conf_{name}"])
    rival = max(float(row[f"max_conf_{other}"]) for other in practice.CLASSES if other != name)
    return int(score >= threshold and score >= rival_fraction * rival)


def evaluate_rows(rows, policies, rival_fractions):
    metrics, cases = [], []
    for policy, thresholds in policies.items():
        for name, t in thresholds.items():
            fraction = rival_fractions.get(policy, {}).get(name, 0.0)
            actual, predicted = [], []
            for row in rows:
                truth = int(row[f"gt_{name}"])
                pred = predict(row, name, t, fraction)
                actual.append(truth)
                predicted.append(pred)
                cases.append({
                    "policy": policy, "image": row["image"], "class": name, "GT_ON": truth,
                    "score": float(row[f"max_conf_{name}"]), "threshold": t,
                    "rival_fraction": fraction, "pred_ON": pred,
                    "outcome": (("TN", "FP"), ("FN", "TP"))[truth][pred],
                })
            result = practice.metrics(practice.np.array(actual), practice.np.array(predicted))
            metrics.append({"policy": policy, "class": name, "threshold": t, **result})
    return metrics, cases


def macro_f1(metrics, policy):
    scores = [r["f1"] for r in metrics if r["policy"] == policy]
    return sum(scores) / len(scores)


def grouped_validation(rows, rival_fractions):
    sites = sorted({row["image"].split("_")[0] for row in rows})
    heldout_cases = []
    for site in sites:
        train = [r for r in rows if r["image"].split("_")[0] != site]
        heldout = [r for r in rows if r["image"].split("_")[0] == site]
        policies, _ = fit_thresholds(train)
        candidates = {name: policies[name] for name in ("midpoint", "relative_gate")}
        _, cases = evaluate_rows(heldout, candidates, rival_fractions)
        heldout_cases.extend(cases)
    comparisons = []
    for policy in ("midpoint", "relative_gate"):
        for name in practice.CLASSES:
            pairs = [r for r in heldout_cases if r["class"] == name and r["policy"] == policy]
            actual = practice.np.array([r["GT_ON"] for r in pairs])
            predicted = practice.np.array([r["pred_ON"] for r in pairs])
            comparisons.append({"policy": policy, "class": name, **practice.metrics(actual, predicted)})
    return sites, comparisons, heldout_cases


def validate(output):
    source = practice.DATA / "yolo" / "val_scores.csv"
    rows = practice.read_csv(source)
    policies, intervals = fit_thresholds(rows)
    # 타 클래스가 월등히 강할 때 백태·박리의 작은 동반 점수를 억제한다.
    fractions = {"relative_gate": {"efflorescence": 0.1, "spall_detach": 0.1}}
    comparisons, _ = evaluate_rows(rows, policies, fractions)
    sites, grouped, grouped_cases = grouped_validation(rows, fractions)
    checks = {
        "full_validation": {p: macro_f1(comparisons, p) for p in ("midpoint", "relative_gate")},
        "leave_one_site_out": {p: macro_f1(grouped, p) for p in ("midpoint", "relative_gate")},
    }
    primary = "relative_gate" if all(m["relative_gate"] > m["midpoint"] for m in checks.values()) else "midpoint"

    crack_policies = []
    for objective in ("f1", "recall_fp0", "recall_fp1", "recall_fp2", "recall_fp3"):
        t, sweep = practice.choose_threshold(rows, "crack", objective)
        crack_policies.append({"objective": objective, "threshold": t, **practice.eval_at(rows, "crack", t)})
    practice.save_curve(sweep, policies[primary]["crack"], output / "validation_crack_curve.png")
    practice.write_csv(output / "validation_crack_policies.csv", crack_policies)
    practice.write_csv(output / "validation_metrics.csv", comparisons)
    practice.write_csv(output / "validation_heldout_metrics.csv", grouped)
    practice.write_csv(output / "validation_heldout_cases.csv", grouped_cases)
    write_json(output / "frozen_policy.json", {
        "primary": primary, "crack_validation_fp_budget": 2,
        "validation_rows": len(rows),
        "validation_csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "heldout_group_ids": sites, "validation_decision_macro_f1": checks,
        "rival_fractions": fractions,
        "noncrack_equivalent_intervals": intervals, "policies": policies,
    })


def test(output):
    frozen_file = output / "frozen_policy.json"
    frozen = json.loads(frozen_file.read_text(encoding="utf-8"))
    val_rows = practice.read_csv(practice.DATA / "yolo" / "val_scores.csv")
    rows = practice.read_csv(practice.DATA / "yolo" / "test_scores.csv")
    assert not ({r["image"] for r in val_rows} & {r["image"] for r in rows})
    metrics, cases = evaluate_rows(rows, frozen["policies"], frozen["rival_fractions"])
    macro = {policy: macro_f1(metrics, policy) for policy in frozen["policies"]}

    practice.write_csv(output / "test_metrics.csv", metrics)
    practice.write_csv(output / "test_cases.csv", cases)
    write_json(output / "test_summary.json", {
        "test_images": len(rows), "primary_policy": frozen["primary"],
        "policy_sha256": hashlib.sha256(frozen_file.read_bytes()).hexdigest(),
        "macro_f1": macro, "workbook_yolo_macro_f1": 0.883,
        "primary_minus_workbook": macro[frozen["primary"]] - 0.883,
        "primary_minus_reproduced": macro[frozen["primary"]] - macro["baseline_f1"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "test"))
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {"validate": validate, "test": test}[args.stage](args.output)


if __name__ == "__main__":
    main()
