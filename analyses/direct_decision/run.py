"""Cross-fitted prediction of zero observed distal calls from two other conditions."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from analyses.endpoint_sensitivity import run as archive

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
MODELS = ["prevalence", "zero_history", "direct_logistic"]
METHODS = MODELS + archive.METHODS
FEATURES = PROTOCOL["features"]


def sha256(path):
    data = path.read_bytes()
    if path.suffix in {".csv", ".py", ".json", ".txt"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def check_frozen_inputs():
    for record in (HERE / "SHA256SUMS.txt").read_text().splitlines():
        expected, path = record.split("  ", 1)
        if sha256(ROOT / path) != expected:
            raise ValueError(f"Frozen source differs: {path}")


def source_features(raw, cis, expr):
    if raw.shape != cis.shape or raw.shape != expr.shape or raw.shape[1] != 3:
        raise ValueError("Expected three paired conditions on every input")
    if not all(np.isfinite(x).all() for x in (raw, cis, expr)) or (raw < 0).any():
        raise ValueError("Invalid complete-panel covariates")
    x = np.empty((*raw.shape, len(FEATURES)))
    for held in range(3):
        first, second = [j for j in range(3) if j != held]
        available = [first, second]
        x[:, held, :] = np.column_stack([
            raw[:, available].mean(axis=1),
            np.abs(raw[:, first] - raw[:, second]),
            (raw[:, available] == 0).mean(axis=1),
            np.abs(cis[:, available]).mean(axis=1),
            expr[:, available].mean(axis=1),
        ])
    return x


def history_probabilities(training_zeros, events, test_zeros):
    rate = (events.sum() + .5) / (len(events) + 1)
    sizes = np.bincount(training_zeros, minlength=3)
    hits = np.bincount(training_zeros, weights=events, minlength=3)
    conditional = np.where(sizes >= 10, (hits + .5) / (sizes + 1), rate)
    return float(rate), conditional[test_zeros], sizes[test_zeros]


def cross_fit(targets, folds, states, raw, cis, expr):
    features = source_features(raw, cis, expr)
    outcome = raw == 0.
    zeros = np.rint(features[:, :, 2] * 2).astype(int)
    n = len(targets)
    if len(set(targets)) != n or folds.shape != (n,) or len(set(states)) != 3:
        raise ValueError("Invalid target-fold map")
    state_names = np.broadcast_to(np.asarray(states), raw.shape)
    probabilities = np.full((n, 3, len(MODELS)), np.nan)
    history_n = np.full((n, 3), -1, dtype=int)
    audit = []
    for fold in np.unique(folds):
        test = folds == fold
        train = ~test
        train_ids, test_ids = set(targets[train]), set(targets[test])
        overlap = len(train_ids & test_ids)
        if overlap or not train_ids or not test_ids:
            raise ValueError("Training and validation target sets are invalid")
        start = perf_counter()
        for h in range(3):
            rate, conditional, size = history_probabilities(zeros[train, h], outcome[train, h],
                                                           zeros[test, h])
            probabilities[test, h, 0] = rate
            probabilities[test, h, 1] = conditional
            history_n[test, h] = size
        baseline_s = perf_counter() - start
        did_fit = np.unique(outcome[train]).size > 1
        start = perf_counter()
        scales = StandardScaler().fit(features[train].reshape(-1, len(FEATURES)))
        encoder = OneHotEncoder(sparse_output=False).fit(state_names[train].reshape(-1, 1))

        def design(mask):
            numeric = scales.transform(features[mask].reshape(-1, len(FEATURES)))
            names = encoder.transform(state_names[mask].reshape(-1, 1))
            return np.column_stack([numeric, names])

        coefs = None
        fit = None
        if did_fit:
            fit = LogisticRegression(C=1., solver="lbfgs", tol=1e-8, max_iter=1000)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                fit.fit(design(train), outcome[train].ravel())
            coefs = dict(zip(FEATURES + [f"held_{s}" for s in encoder.categories_[0]],
                             fit.coef_[0].tolist()))
        fit_s = perf_counter() - start
        start = perf_counter()
        if fit is None:
            probabilities[test, :, 2] = probabilities[test, :, 0]
        else:
            probabilities[test, :, 2] = fit.predict_proba(design(test))[:, 1].reshape(-1, 3)
        predict_s = perf_counter() - start
        audit.append({
            "fold": int(fold), "training_targets": len(train_ids), "test_targets": len(test_ids),
            "overlap_targets": overlap, "training_rows": int(3 * train.sum()),
            "training_events": int(outcome[train].sum()), "fit_status": "fit" if did_fit else "one_class_fallback",
            "intercept": float(fit.intercept_[0]) if did_fit else None,
            "iterations": int(fit.n_iter_[0]) if did_fit else 0, "coefficients": json.dumps(coefs),
            "numeric_means": json.dumps(scales.mean_.tolist()), "numeric_scales": json.dumps(scales.scale_.tolist()),
            "baseline_fit_predict_seconds": baseline_s, "logistic_fit_seconds": fit_s,
            "logistic_predict_seconds": predict_s,
        })
    if (history_n < 0).any() or not np.isfinite(probabilities).all() or not (
            (probabilities > 0.) & (probabilities < 1.)).all():
        raise ValueError("Missing predictions or nonfinite probability logits")
    return probabilities, history_n, audit


def fractional_selection(inverse, weights, budget):
    if budget <= 0.:
        return np.zeros_like(weights, dtype=float)
    mass = np.bincount(inverse, weights=weights, minlength=int(inverse.max()) + 1)
    running = np.cumsum(mass)
    if budget > running[-1] + 1e-10:
        raise ValueError("Shortlist exceeds eligible population")
    boundary = int(np.searchsorted(running, min(float(running[-1]), budget)))
    before = running[boundary - 1] if boundary else 0.
    fraction = (budget - before) / mass[boundary]
    return weights * np.where(inverse < boundary, 1., np.where(inverse == boundary, fraction, 0.))


def eligible(events, n):
    return min(events, n - events) >= 20


def calibration(probability, y, valid):
    result = dict(mean_prediction=float(probability.mean()), calibration_intercept=np.nan,
                  calibration_slope=np.nan, calibration_offset_intercept=np.nan,
                  calibration_status="event_gate")
    if not valid:
        return result
    x = logit(probability)
    result["calibration_offset_intercept"] = brentq(lambda a: expit(x + a).sum() - y.sum(), -100., 100.)
    if np.ptp(x) < 1e-10:
        result["calibration_status"] = "constant_score"
        return result
    x0, x1 = x[~y], x[y]
    if max(x0.min(), x1.min()) >= min(x0.max(), x1.max()):
        result["calibration_status"] = "nonoverlapping_class_score_ranges"
        return result
    centered = (x - x.mean()) / x.std()
    design = np.column_stack([np.ones_like(centered), centered])
    def objective(beta):
        lin = design @ beta
        grad = design.T @ (expit(lin) - y)
        return (np.logaddexp(0., lin) - y * lin).mean(), grad / len(y)
    fit = minimize(objective, [logit(y.mean()), 0.], jac=True, method="BFGS", options={"gtol": 1e-9})
    if not np.isfinite(fit.x).all() or np.max(np.abs(fit.jac)) > 1e-7:
        result["calibration_status"] = "fit_failed"
        return result
    slope = fit.x[1] / x.std()
    result.update(calibration_intercept=fit.x[0] - slope * x.mean(), calibration_slope=slope, calibration_status="estimated")
    return result


def score_groups(values):
    return np.unique(values, return_inverse=True)[1]


class DecisionRanks:
    def __init__(self, probabilities, cube, folds):
        n = len(folds)
        self.k = (n + 9) // 10
        self.index = [np.flatnonzero(folds == f) for f in np.unique(folds)]
        self.local = [[[(idx, score_groups(-probabilities[idx, h, p])) for idx in self.index]
                       for h in range(3)] for p in range(len(MODELS))]
        self.global_ = [[score_groups(-probabilities[:, h, p]) for h in range(3)] for p in range(len(MODELS))]
        self.archive = [[score_groups(score[:, h]) for h in range(3)] for score in cube]

    def credits(self, weights):
        n = len(weights)
        local = np.zeros((len(METHODS), n, 3))
        global_ = np.empty_like(local)
        for p in range(len(MODELS)):
            for h in range(3):
                credit = local[p, :, h]
                for idx, groups in self.local[p][h]:
                    w = weights[idx]
                    credit[idx] = fractional_selection(groups, w, self.k * w.sum() / n)
                global_[p, :, h] = fractional_selection(self.global_[p][h], weights, self.k)
        for m, groups in enumerate(self.archive, start=len(MODELS)):
            local[m] = archive.integer_selection(groups, weights, self.k)
        global_[len(MODELS):] = local[len(MODELS):]
        return local, global_


def population_metrics(y, losses, weights, credits, k):
    n = len(weights)
    brier = np.einsum("t,thm->mh", weights, losses) / n
    primary, global_ = [np.einsum("mth,th->mh", selection, y) / k for selection in credits]
    return brier, primary, global_


def ci(draws, valid):
    if not valid:
        return np.nan, np.nan
    return tuple(np.quantile(draws, [.025, .975]))


def analyse(cohort):
    targets, folds, cube, original, raw, _, cis, expr, _ = archive.load_inputs(cohort)
    states = PROTOCOL["cohorts"][cohort]["states"]
    n = len(targets)
    if n != PROTOCOL["cohorts"][cohort]["targets"] or len(set(folds)) != 10:
        raise ValueError("Prespecified population or ten-fold partition differs")
    np.testing.assert_allclose(raw, np.log1p(np.rint(np.expm1(raw))), atol=1e-12, rtol=0.)
    probabilities, history_n, audit = cross_fit(targets, folds, states, raw, cis, expr)
    x = source_features(raw, cis, expr)
    y = raw == 0.
    losses = (probabilities - y[:, :, None]) ** 2
    ranks = DecisionRanks(probabilities, cube, folds)
    k = ranks.k
    units = np.ones(n, dtype=int)
    initial = ranks.credits(units)
    np.testing.assert_array_equal(initial[0][len(MODELS):], original)
    for credit in initial:
        np.testing.assert_allclose(credit.sum(axis=1), k, rtol=0., atol=1e-8)
    point = population_metrics(y, losses, units, initial, k)
    np.testing.assert_allclose(point[1][0], y.mean(axis=0), rtol=0., atol=1e-12)
    b = PROTOCOL["bootstrap"]["replicates"]
    rng = np.random.default_rng(PROTOCOL["bootstrap"]["seed"])
    draws = [np.empty((b, *p.shape)) for p in point]
    start = perf_counter()
    for it in range(b):
        weights = np.bincount(rng.integers(0, n, size=n), minlength=n)
        credits = ranks.credits(weights)
        metrics = population_metrics(y, losses, weights, credits, k)
        for buf, values in zip(draws, metrics):
            buf[it] = values
    bootstrap_s = perf_counter() - start
    if not all(np.isfinite(d).all() for d in draws):
        raise ValueError("Incomplete bootstrap")
    outcomes = y.sum(axis=0)
    gated = [eligible(z, n) for z in outcomes]
    pooled_valid = all(gated)
    point = [np.column_stack([p, p.mean(axis=1)]) for p in point]
    draws = [np.concatenate([d, d.mean(axis=2, keepdims=True)], axis=2) for d in draws]
    records, contrasts = [], []
    for h, state in enumerate(states + ["All"]):
        pooled = h == 3
        valid = pooled_valid if pooled else gated[h]
        y_eval = y.ravel() if pooled else y[:, h]
        meta = dict(cohort=cohort, held_state=state, targets=n, target_state_rows=int(y_eval.size),
                    zero_count=int(y_eval.sum()), nonzero_count=int((~y_eval).sum()), budget_per_state=k,
                    eligible=bool(valid), random_yield=y_eval.mean())
        def contrast(method, comparator, endpoint):
            index = {"brier_gain": 0, "yield_gain": 1, "global_yield_gain": 2}[endpoint]
            i, j = METHODS.index(method), METHODS.index(comparator)
            sign = -1 if index == 0 else 1
            difference = sign * (point[index][i, h] - point[index][j, h])
            draws_difference = sign * (draws[index][:, i, h] - draws[index][:, j, h])
            lower, upper = ci(draws_difference, valid)
            contrasts.append(dict(**meta, method=method, comparator=comparator, metric=endpoint,
                                  benefit=difference, ci_low=lower, ci_high=upper))
        for m, method in enumerate(METHODS):
            row = dict(**meta, method=method, yield_fraction=point[1][m, h],
                       global_yield_fraction=point[2][m, h])
            row["yield_ci_low"], row["yield_ci_high"] = ci(draws[1][:, m, h], valid)
            row["global_yield_ci_low"], row["global_yield_ci_high"] = ci(draws[2][:, m, h], valid)
            if m < len(MODELS):
                pred = probabilities[:, :, m].ravel() if pooled else probabilities[:, h, m]
                row.update(calibration(pred, y_eval, valid))
                row["mean_brier"] = point[0][m, h]
                row["brier_ci_low"], row["brier_ci_high"] = ci(draws[0][:, m, h], valid)
            else:
                row["calibration_status"] = "rank_only"
            records.append(row)
        for model, reference in [("direct_logistic", "zero_history"), ("direct_logistic", "prevalence"),
                                 ("zero_history", "prevalence")]:
            contrast(model, reference, "brier_gain")
        for model in ["direct_logistic", "zero_history"]:
            for reference in (["zero_history"] if model == "direct_logistic" else []) + ["prevalence"] + archive.METHODS:
                contrast(model, reference, "yield_gain")
                contrast(model, reference, "global_yield_gain")
    source_rows = []
    for h, state in enumerate(states):
        available = [s for s in states if s != state]
        source = pd.DataFrame(x[:, h, :], columns=FEATURES)
        source["cohort"], source["target"], source["held_state"] = cohort, targets, state
        source["source_state_1"], source["source_state_2"] = available
        source["fold"], source["observed_zero"] = folds, y[:, h]
        source["held_distal_count"] = np.rint(np.expm1(raw[:, h])).astype(int)
        source["history_training_cell_n"] = history_n[:, h]
        for m, method in enumerate(METHODS):
            source[f"allocation_{method}"] = initial[0][m, :, h]
            if m < len(MODELS):
                source[f"prob_{method}"] = probabilities[:, h, m]
                source[f"global_allocation_{method}"] = initial[1][m, :, h]
        source_rows.append(source)
    perf = pd.DataFrame(records)
    source = pd.concat(source_rows, ignore_index=True)
    for (state, method), r in perf[perf.held_state.ne("All")].set_index(["held_state", "method"]).iterrows():
        part = source[source.held_state.eq(state)]
        np.testing.assert_allclose(np.average(part.observed_zero, weights=part[f"allocation_{method}"]),
                                   r.yield_fraction, rtol=0., atol=1e-12)
        if method in MODELS:
            np.testing.assert_allclose(np.mean((part[f"prob_{method}"] - part.observed_zero) ** 2),
                                       r.mean_brier, rtol=0., atol=1e-12)
    checks = {"cohort": cohort, "target_count": n, "states": states, "state_event_gate": dict(zip(states, map(bool, gated))),
              "archived_flags_exact": int(original.size), "bootstrap_n": b, "bootstrap_seconds": bootstrap_s,
              "crossfit_fits": sum(a["fit_status"] == "fit" for a in audit),
              "frozen_score_refits": 0, "verified_prediction_rows": int(len(source)),
              "verified_brier_levels": 3 * len(MODELS), "verified_primary_yields": 3 * len(METHODS)}
    return source, perf, pd.DataFrame(contrasts), pd.DataFrame(audit).assign(cohort=cohort), checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    check_frozen_inputs()
    args.out.mkdir(parents=True, exist_ok=True)
    blocks = [analyse(name) for name in PROTOCOL["cohorts"]]
    names = ["predictions.parquet", "performance.csv", "contrasts.csv", "fold_fits.csv"]
    for i, name in enumerate(names):
        frame = pd.concat([block[i] for block in blocks], ignore_index=True)
        if name.endswith(".parquet"):
            frame.to_parquet(args.out / name, index=False, compression="zstd")
        else:
            frame.to_csv(args.out / name, index=False, lineterminator="\n")
    report = {"input_freeze_sha256": sha256(HERE / "SHA256SUMS.txt"), "bootstrap_unit": "target",
              "cohorts": [block[4] for block in blocks], "versions": {"python": platform.python_version(),
              "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
              "output_sha256": {name: sha256(args.out / name) for name in names}}
    (args.out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(pd.concat([block[1] for block in blocks]).query("held_state == 'All' and method in @MODELS")[
        ["cohort", "method", "zero_count", "eligible", "mean_brier", "yield_fraction"]].to_string(index=False))


if __name__ == "__main__":
    main()
