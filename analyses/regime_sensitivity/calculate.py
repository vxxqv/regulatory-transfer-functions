"""Reweight the frozen paired simulation results across generator families."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIM = ROOT / "analyses/response_simulation"
OUT = HERE / "results"
NULL = "null_observability"
CANDIDATE = "calibrated_hgb"
REFERENCE = "ridge"
ORIGINAL_WEIGHT = 3 / 11
N_DRAWS = 10_000
BOOT_SEED = 202612062
MARGINS = (0.0, 5.0)
BLOBS = {
    "analyses/response_simulation/results/all_simulation_results.parquet": "73eca55d6c75e9feb5a415213088d044517f3f3c",
    "analyses/response_simulation/results/scenario_contrasts.csv": "566de1a310422e1d877cce35b9ea2efc197dabb9",
    "analyses/response_simulation/results/primary_comparisons.csv": "698dabbc3c8a73a774d6ba6a812d6065168bd7b4",
    "analyses/response_simulation/results/detection_diagnostics.csv": "7cd8963b00c2691d5d55e11ae1178503eb0623b0",
    "analyses/response_simulation/run_simulation.py": "4ede67370e6feaa585c7ec8e524861acbb837456",
    "analyses/response_simulation/run_production.py": "0b193e2cadf0e7d89d984a739a41417911560a5b",
    "config/response_scoring.yaml": "ad69f4b29436c4b752743bbcca342440ab70a1a8",
}


def verify_inputs():
    for name, expected in BLOBS.items():
        payload = (ROOT / name).read_bytes()
        if not name.endswith(".parquet"):
            payload = payload.replace(b"\r\n", b"\n")
        header = f"blob {len(payload)}\0".encode()
        if hashlib.sha1(header + payload).hexdigest() != expected:
            raise ValueError(f"Input has changed: {name}")


def inventory(data, cfg, n_repeats):
    spec = cfg["simulation"]
    keys = ["family", "severity", "replicate", "seed"]
    methods = cfg["methods"]
    expected = [
        (family, severity, repeat, spec["production_seed"] + repeat * 100 + 2 * i + j)
        for i, family in enumerate(spec["families"])
        for j, severity in enumerate(spec["severities"])
        for repeat in range(n_repeats)
    ]
    if len(set(data.seed)) != len(expected) or set(expected) != set(data[keys].itertuples(index=False, name=None)):
        raise ValueError("The production seed inventory has changed")
    counts = data.groupby("seed").method.nunique()
    if data.duplicated(["seed", "method"]).any() or not counts.eq(len(methods)).all() or set(data.method) != set(methods):
        raise ValueError("Each seed must contain all six distinct methods")

    all_failures = data.status.ne("complete").groupby([data.family, data.severity]).sum()
    paired = data[data.method.isin([CANDIDATE, REFERENCE])].copy()
    paired["valid_error"] = paired.selection_error.where(paired.status.eq("complete"))
    wide = paired.pivot(index=keys, columns="method", values="valid_error")
    paired_effect = (wide[REFERENCE] - wide[CANDIDATE]).mul(100)
    ref = pd.read_csv(SIM / "results/scenario_contrasts.csv")
    ref = ref[(ref.method == CANDIDATE) & (ref.comparator == REFERENCE)].set_index(["family", "severity"])
    ledger, strata = [], {}
    for family in spec["families"]:
        for severity in spec["severities"]:
            k = (family, severity)
            v = paired_effect.xs(k, level=["family", "severity"]).sort_index().dropna().to_numpy()
            archived = ref.loc[k]
            if len(v) != int(archived.n) or (len(v) and not np.isclose(v.mean(), 100 * archived.improvement, atol=1e-10, rtol=0)):
                raise ValueError(f"Archived contrast disagrees with paired seeds in {k}")
            is_null = family == NULL
            if is_null and len(v):
                raise ValueError("Constant truth cannot define a rank")
            group = "constant_truth" if is_null else ("detection" if family in spec["detection_families"] else "burden")
            ledger.append(dict(family=family, severity=severity, group=group, planned=n_repeats,
                               failed_method_rows=int(all_failures.loc[k]), paired_ranked=len(v),
                               estimate_pp=v.mean() if len(v) else np.nan))
            if not is_null:
                strata[k] = v
    return pd.DataFrame(ledger), strata


def family_estimates(strata):
    rng = np.random.default_rng(BOOT_SEED)
    observations, draws = {}, {}
    for (family, _severity), values in strata.items():
        sample = rng.integers(0, len(values), size=(N_DRAWS, len(values)))
        observations.setdefault(family, []).append(values.mean())
        draws.setdefault(family, []).append(values[sample].mean(axis=1))
    return ({f: float(np.mean(v)) for f, v in observations.items()},
            {f: np.mean(v, axis=0) for f, v in draws.items()})


def blend(burden, detection, weight):
    return (1 - weight) * burden + weight * detection


def crossing(burden, detection, margin):
    burden, detection = np.broadcast_arrays(np.asarray(burden, dtype=float), np.asarray(detection, dtype=float))
    supported = (detection != burden) & (np.minimum(burden, detection) <= margin) & (margin <= np.maximum(burden, detection))
    return np.divide(margin - burden, detection - burden, out=np.full(burden.shape, np.nan), where=supported)


def crossing_summary(burden, detection, burden_draws, detection_draws, margin):
    crossings = crossing(burden_draws, detection_draws, margin)
    finite = np.isfinite(crossings)
    lo, hi = np.quantile(crossings[finite], [0.025, 0.975]) if finite.any() else (np.nan, np.nan)
    return dict(margin_pp=margin, crossing_weight=float(crossing(burden, detection, margin)),
                conditional_ci_low=lo, conditional_ci_high=hi, draws_with_crossing=int(finite.sum()),
                draws=len(crossings), fraction_without_unique_crossing=(~finite).mean())


def group_effects(values, detection_families, omit=None):
    d = [v for f, v in values.items() if f != omit and f in detection_families]
    b = [v for f, v in values.items() if f != omit and f not in detection_families]
    return np.mean(b, axis=0), np.mean(d, axis=0)


def curve_table(b, d, b_draws, d_draws):
    max_deviation = np.maximum(np.abs(b_draws - b), np.abs(d_draws - d))
    half_band = np.quantile(max_deviation, 0.95)
    rows = []
    for w in np.unique(np.r_[np.arange(101) / 100, ORIGINAL_WEIGHT]):
        estimate = blend(b, d, w)
        lo, hi = np.quantile(blend(b_draws, d_draws, w), [0.025, 0.975])
        rows.append(dict(detection_weight=w, estimate_pp=estimate, ci_low_pp=lo, ci_high_pp=hi,
                         simultaneous_low_pp=estimate-half_band, simultaneous_high_pp=estimate+half_band,
                         original_mix=bool(w == ORIGINAL_WEIGHT)))
    return pd.DataFrame(rows)


def leave_family_out(observations, draws, detection_families):
    rows = []
    for f in observations:
        b, d = group_effects(observations, detection_families, omit=f)
        bs, ds = group_effects(draws, detection_families, omit=f)
        natural_weight = (len(detection_families) - int(f in detection_families)) / (len(observations) - 1)
        estimates = {}
        for name, weight in (("fixed", ORIGINAL_WEIGHT), ("remaining", natural_weight)):
            lo, hi = np.quantile(blend(bs, ds, weight), [0.025, 0.975])
            estimates.update({f"{name}_weight": weight, f"{name}_estimate_pp": blend(b, d, weight),
                              f"{name}_ci_low_pp": lo, f"{name}_ci_high_pp": hi})
        for margin in MARGINS:
            rows.append(dict(omitted_family=f, burden_endpoint_pp=b, detection_endpoint_pp=d,
                             **estimates, **crossing_summary(b, d, bs, ds, margin)))
    return pd.DataFrame(rows)


def main():
    verify_inputs()
    config = yaml.safe_load((ROOT / "config/response_scoring.yaml").read_text())
    extension = json.loads((SIM / "production_extension.json").read_text())
    data = pd.read_parquet(SIM / "results/all_simulation_results.parquet")
    scenarios, strata = inventory(data, config, extension["replicates"])
    OUT.mkdir(exist_ok=True)
    scenarios.to_csv(OUT / "scenario_inventory.csv", index=False)
    if any(len(v) != extension["replicates"] for v in strata.values()):
        raise ValueError("Incomplete nonconstant pairs; the complete-design curve is unresolved")

    groups = set(config["simulation"]["detection_families"])
    observed, draws = family_estimates(strata)
    b, d = group_effects(observed, groups)
    bs, ds = group_effects(draws, groups)
    curve = curve_table(b, d, bs, ds)
    thresholds = pd.DataFrame([crossing_summary(b, d, bs, ds, m) for m in MARGINS])
    leave = leave_family_out(observed, draws, groups)
    archive = pd.read_csv(SIM / "results/primary_comparisons.csv").set_index("endpoint").loc["known_truth_selection_error"]
    reconstructed = blend(b, d, ORIGINAL_WEIGHT)
    if not np.isclose(reconstructed, 100 * archive.estimate, atol=1e-10, rtol=0):
        raise ValueError("The historical equal-family estimate was not reproduced")
    if int(scenarios.paired_ranked.sum()) != archive.paired_datasets or set(pd.read_csv(HERE / "design_features.tsv", sep="\t").family) != set(scenarios.family):
        raise ValueError("Generator or eligible dataset denominator differs from the design")
    curve.to_csv(OUT / "weight_curve.csv", index=False)
    thresholds.to_csv(OUT / "crossings.csv", index=False)
    leave.to_csv(OUT / "leave_one_family_out.csv", index=False)
    slope_limits = np.quantile(ds-bs, [0.025, 0.975])
    checks = dict(datasets=len(data.seed.unique()), method_rows=len(data), failed_method_rows=int(data.status.ne("complete").sum()),
                  paired_nonconstant=int(scenarios.paired_ranked.sum()), constant_truth_datasets=int(scenarios.loc[scenarios.group.eq("constant_truth"), "planned"].sum()),
                  families=len(observed), count_families=len(observed)-len(groups), detection_families=len(groups), bootstrap_draws=N_DRAWS,
                  intercept_pp=b, slope_pp=d-b, slope_ci_low_pp=slope_limits[0], slope_ci_high_pp=slope_limits[1],
                  original_detection_weight=ORIGINAL_WEIGHT, original_pp=archive.estimate*100,
                  reconstructed_original_pp=reconstructed, source_checksum_verified=True)
    (OUT / "verification.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")
    return checks


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
