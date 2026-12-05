"""Extract panel tables from frozen analysis results."""
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analyses/response_figures/results"
STATES = ["Rest", "Stim8hr", "Stim48hr"]
METHODS = ["raw", "state", "efficacy", "ridge", "historical_hgb", "calibrated_hgb"]


def prioritisation_tables(read):
    performance = read("analyses/score_benchmark/results/held_state_performance.csv")
    effects = read("analyses/score_benchmark/results/paired_method_differences.csv")
    permutations = read("analyses/score_benchmark/results/state_permutation_tests.csv")
    delta = effects.loc[effects.metric.eq("ridge_adjusted_burden")].set_index("method").loc[METHODS].reset_index()
    return {
        "3_A": performance.loc[performance.metric.eq("log_burden")],
        "3_B": performance.loc[performance.metric.eq("ridge_adjusted_burden")],
        "3_C": delta, "3_D": delta, "3_permutations": permutations,
    }


def main():
    manifest = []

    def read(relative):
        path = ROOT / relative
        payload = path.read_bytes()
        mode = "binary" if path.suffix == ".parquet" else "lf_utf8"
        if mode == "lf_utf8":
            payload = payload.replace(b"\r\n", b"\n")
        manifest.append({"path": relative, "sha256": hashlib.sha256(payload).hexdigest(),
                         "hash_normalization": mode})
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        if path.suffix == ".json":
            return json.loads(payload)
        return pd.read_csv(path)

    primary = read("analyses/primary/results/transfer_phenotypes.parquet")
    scores = read("analyses/response_calibration/results/all_method_scores.parquet")
    metrics = read("analyses/response_calibration/results/prediction_metrics.csv")
    tails = read("analyses/primary/results/transfer_stability_summary.csv")
    bins = read("analyses/response_calibration/results/calibration_bins.csv")
    coverage = read("analyses/response_calibration/results/coverage_diagnostics.csv")
    prioritisation = prioritisation_tables(read)
    external = read("analyses/negative_transfer/results/all_target_diagnostics.parquet")
    strata = read("analyses/negative_transfer/results/stratum_effects.csv")
    influence = read("analyses/negative_transfer/results/target_influence.csv")
    external_summary = read("analyses/negative_transfer/results/summary.json")
    pairs = read("analyses/vectors/results/context_rerouting_pairs.parquet")
    distances = read("analyses/vectors/results/composition_sensitivity_summary.csv")
    candidate = scores.loc[scores.method.eq("calibrated_hgb")]
    evaluable = pairs.loc[pairs.pair_evaluable & pairs.module_js_divergence.notna() &
                          pairs.absolute_log2_gain_ratio.notna()]
    order = [("Rest", "Stim8hr"), ("Rest", "Stim48hr"), ("Stim8hr", "Stim48hr")]
    tables = {
        "1_A": primary[["cis_magnitude", "log1p_n_downstream", "culture_condition", "target_contrast"]],
        "1_B": primary[["target_contrast", "culture_condition", "transfer_residual"]],
        "1_C": metrics.set_index("method").loc[METHODS[1:]].reset_index(),
        "1_D": tails.loc[tails.metric.isin(["buffered_rank_retention", "amplified_rank_retention",
                                             "buffered_fixed_retention", "amplified_fixed_retention"])],
        "2_A": bins,
        "2_B": candidate[["target", "state", "lower_log_burden", "upper_log_burden"]],
        "2_C": coverage,
        "2_D": candidate.groupby("state", sort=False).outside_support.agg(["sum", "size"]).loc[STATES].reset_index(),
        **prioritisation,
        "4_A": external, "4_B": external[["target_gene", "squared_error_improvement"]],
        "4_C": strata.loc[strata.stratum_variable.eq("cis_quartile")].sort_values("quartile"),
        "4_D": influence,
        "4_D_reference": pd.DataFrame([{k: external_summary[k] for k in
                                       ("targets", "full_r2", "reduced_r2", "r2_improvement", "ci_low", "ci_high")}]),
        "5_A": evaluable,
        "5_B": pairs.groupby(["left_state", "right_state"]).pair_evaluable.agg(["sum", "size"]).reindex(order).reset_index(),
        "5_C": distances, "5_D": evaluable[["target_contrast", "left_state", "right_state", "response_cosine"]],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for panel, frame in tables.items():
        frame.to_csv(OUT / f"figure{panel}.csv", index=False)
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
