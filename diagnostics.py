"""Reproduce the supplementary diagnostics from the archived inputs."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy.stats import pearsonr
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.generalized_estimating_equations import GEE


BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "results"
SEED = 20260827
BOOTSTRAPS = 10_000
PERMUTATIONS = 1_000


def write_csv(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def fit_gee(formula: str, frame: pd.DataFrame, family=Gaussian()) -> pd.DataFrame:
    data = frame.dropna().copy()
    fitted = GEE.from_formula(
        formula,
        groups=data["cluster_id"],
        data=data,
        family=family,
        cov_struct=Exchangeable(),
    ).fit()
    ci = fitted.conf_int()
    return pd.DataFrame(
        {
            "term": fitted.params.index,
            "estimate": fitted.params.values,
            "std_error": fitted.bse.values,
            "ci_low": ci.iloc[:, 0].values,
            "ci_high": ci.iloc[:, 1].values,
            "p_value": fitted.pvalues.values,
            "n_rows": len(data),
            "n_roots": data["cluster_id"].nunique(),
            "formula": formula,
        }
    )


def peer_pull_analysis(rng: np.random.Generator) -> None:
    mech = pd.read_csv(DATA / "mechanism_agent_round_dataset.csv")
    mech["cluster_id"] = mech["model"] + "::" + mech["root_id"]
    mech["own_confidence_centered"] = (
        mech["own_prior_confidence"] - mech["own_prior_confidence"].mean()
    ) / mech["own_prior_confidence"].std(ddof=0)
    base_controls = (
        "own_prior_stance + peer_unanimous + own_confidence_centered + "
        "C(topic_id) + C(info_condition) + C(set_id)"
    )
    specs: list[tuple[str, str, pd.DataFrame]] = [
        (
            "pooled",
            "discussion_minus_reflection_update ~ social_pull + "
            + base_controls
            + " + C(round) + C(model)",
            mech,
        )
    ]
    for model, group in mech.groupby("model"):
        specs.append(
            (
                f"model::{model}",
                "discussion_minus_reflection_update ~ social_pull + "
                + base_controls
                + " + C(round)",
                group,
            )
        )
    for round_no, group in mech.groupby("round"):
        specs.append(
            (
                f"round::{int(round_no)}",
                "discussion_minus_reflection_update ~ social_pull + "
                + base_controls
                + " + C(model)",
                group,
            )
        )
    fits = []
    for scope, formula, group in specs:
        fit = fit_gee(formula, group)
        fit.insert(0, "scope", scope)
        fits.append(fit)
    coefficients = pd.concat(fits, ignore_index=True)
    write_csv(coefficients, "peer_pull_gee.csv")

    # Shuffled-peer negative control. We use the same controls and compare the
    # actual partial-regression coefficient with peer means shuffled within
    # model/topic/information/round strata. Root clustering is used for the
    # reported real-peer OLS confidence interval; permutations test specificity.
    control_formula = (
        "1 + own_prior_stance + peer_unanimous + own_confidence_centered + "
        "C(model) + C(topic_id) + C(info_condition) + C(set_id) + C(round)"
    )
    X = np.asarray(patsy.dmatrix(control_formula, mech, return_type="dataframe"), float)
    y = mech["discussion_minus_reflection_update"].to_numpy(float)
    y_res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

    def partial_beta(gap: np.ndarray) -> float:
        g_res = gap - X @ np.linalg.lstsq(X, gap, rcond=None)[0]
        return float(g_res @ y_res / (g_res @ g_res))

    actual_gap = mech["social_pull"].to_numpy(float)
    actual_beta = partial_beta(actual_gap)
    strata = [idx.to_numpy() for _, idx in mech.groupby(
        ["model", "topic_id", "info_condition", "round"]
    ).groups.items()]
    peer_mean = mech["peer_mean_prior_stance"].to_numpy(float)
    own = mech["own_prior_stance"].to_numpy(float)
    null = np.empty(PERMUTATIONS)
    for p in range(PERMUTATIONS):
        shuffled = peer_mean.copy()
        for idx in strata:
            shuffled[idx] = rng.permutation(shuffled[idx])
        null[p] = partial_beta(shuffled - own)

    # Cluster-robust OLS is reported as a directly comparable real-peer check.
    ols = smf.ols(
        "discussion_minus_reflection_update ~ social_pull + "
        + base_controls
        + " + C(round) + C(model)",
        data=mech,
    ).fit(cov_type="cluster", cov_kwds={"groups": mech["cluster_id"]})
    ols_ci = ols.conf_int().loc["social_pull"]
    placebo_summary = pd.DataFrame(
        [
            {
                "permutations": PERMUTATIONS,
                "actual_partial_beta": actual_beta,
                "actual_cluster_ols_beta": ols.params["social_pull"],
                "actual_cluster_ols_ci_low": ols_ci.iloc[0],
                "actual_cluster_ols_ci_high": ols_ci.iloc[1],
                "null_mean": null.mean(),
                "null_sd": null.std(ddof=1),
                "null_p025": np.quantile(null, 0.025),
                "null_p975": np.quantile(null, 0.975),
                "one_sided_empirical_p": (1 + np.sum(null >= actual_beta)) / (PERMUTATIONS + 1),
                "matching_strata": "model x topic x information condition x round",
            }
        ]
    )
    write_csv(placebo_summary, "peer_shuffle_placebo_summary.csv")
    write_csv(pd.DataFrame({"permutation": np.arange(PERMUTATIONS), "beta": null}), "peer_shuffle_null.csv")


def reference_reachability_analysis(rng: np.random.Generator) -> None:
    mech = pd.read_csv(DATA / "mechanism_agent_round_dataset.csv")
    t1 = mech[mech["round"].eq(1)].copy()
    t1 = t1.drop_duplicates(["model", "root_id", "info_condition", "agent_id"])
    rows = []
    for (model, root_id), group in t1.groupby(["model", "root_id"]):
        balanced = group[group["info_condition"].eq("balanced")]
        if len(balanced) != 4:
            continue
        ref = balanced["own_prior_stance"].mean()
        for condition, direction in [("support_dominant", "support_dominant"), ("oppose_dominant", "oppose_dominant")]:
            skew = group[group["info_condition"].eq(condition)]
            if len(skew) != 4:
                continue
            lo, hi = skew["own_prior_stance"].min(), skew["own_prior_stance"].max()
            rows.append(
                {
                    "model": model,
                    "root_id": root_id,
                    "topic_id": skew["topic_id"].iloc[0],
                    "set_id": skew["set_id"].iloc[0],
                    "direction": direction,
                    "balanced_t1_mean": ref,
                    "skew_t1_min": lo,
                    "skew_t1_max": hi,
                    "reference_inside_t1_range": bool(lo <= ref <= hi),
                    "distance_to_range": max(lo - ref, ref - hi, 0.0),
                }
            )
    reach = pd.DataFrame(rows)
    root_metrics = pd.read_csv(DATA / "root_round_metrics.csv")
    root_metrics = root_metrics[root_metrics["process"].isin(["discussion", "reflection"])]
    detail = root_metrics.merge(
        reach,
        on=["model", "root_id", "topic_id", "set_id", "direction"],
        how="left",
        validate="many_to_one",
    )
    detail["cluster_id"] = detail["model"] + "::" + detail["root_id"]
    detail["corrected"] = detail["abs_correction"] > 0
    write_csv(detail, "reference_reachability_detail.csv")

    summary = (
        reach.groupby(["model", "direction"], as_index=False)
        .agg(
            n=("root_id", "size"),
            inside_share=("reference_inside_t1_range", "mean"),
            mean_distance_when_outside=("distance_to_range", lambda x: x[x > 0].mean() if (x > 0).any() else 0.0),
        )
    )
    write_csv(summary, "reference_reachability_summary.csv")
    correction_summary = (
        detail.groupby(["process", "round", "reference_inside_t1_range"], as_index=False)
        .agg(
            n=("root_id", "size"),
            mean_abs_correction=("abs_correction", "mean"),
            correction_share=("corrected", "mean"),
        )
    )
    write_csv(correction_summary, "reference_reachability_correction.csv")

    fits = []
    for process, group in detail.groupby("process"):
        formula = (
            "abs_correction ~ reference_inside_t1_range + distance_to_range + "
            "C(model) + C(topic_id) + C(direction) + C(round) + C(set_id)"
        )
        fit = fit_gee(formula, group)
        fit.insert(0, "process", process)
        fits.append(fit)
    write_csv(pd.concat(fits, ignore_index=True), "reference_reachability_gee.csv")


def metric_row(name: str, observed: np.ndarray, predicted: np.ndarray, baseline: np.ndarray) -> dict[str, float | str | int]:
    observed = np.asarray(observed, float)
    predicted = np.asarray(predicted, float)
    baseline = np.asarray(baseline, float)
    corr = pearsonr(observed, predicted).statistic if len(observed) > 2 and np.std(predicted) > 0 else math.nan
    base_corr = pearsonr(observed, baseline).statistic if len(observed) > 2 and np.std(baseline) > 0 else math.nan
    return {
        "outcome": name,
        "n": len(observed),
        "model_mae": np.mean(np.abs(observed - predicted)),
        "model_rmse": np.sqrt(np.mean((observed - predicted) ** 2)),
        "model_correlation": corr,
        "persistence_mae": np.mean(np.abs(observed - baseline)),
        "persistence_rmse": np.sqrt(np.mean((observed - baseline) ** 2)),
        "persistence_correlation": base_corr,
    }


def mean_pairwise(values: pd.Series | np.ndarray) -> float:
    x = np.asarray(values, float)
    return float(np.abs(x[:, None] - x[None, :])[np.triu_indices(len(x), 1)].mean())


def heldout_round_prediction() -> None:
    mech = pd.read_csv(DATA / "mechanism_agent_round_dataset.csv")
    mech["own_confidence_centered"] = (
        mech["own_prior_confidence"] - mech["own_prior_confidence"].mean()
    ) / mech["own_prior_confidence"].std(ddof=0)
    train = mech[mech["round"].isin([1, 2])].copy()
    test = mech[mech["round"].eq(3)].copy()
    formula = (
        "delta_discussion ~ social_pull + own_prior_stance + peer_unanimous + "
        "own_confidence_centered + C(model) + C(topic_id) + C(info_condition) + "
        "C(set_id) + C(round)"
    )
    fitted = smf.ols(formula, data=train).fit()
    # Patsy would reject an unseen round level. Rounds 1 and 2 are both in train;
    # map held-out round 3 to the most recent observed transition indicator (2).
    test_for_prediction = test.copy()
    test_for_prediction["round"] = 2
    test["predicted_delta"] = fitted.predict(test_for_prediction)
    test["predicted_stance"] = np.clip(test["own_prior_stance"] + test["predicted_delta"], -5, 5)
    test["persistence_stance"] = test["own_prior_stance"]
    write_csv(test, "heldout_r3_agent_predictions.csv")

    rows = [
        metric_row(
            "agent_stance",
            test["discussion_stance"],
            test["predicted_stance"],
            test["persistence_stance"],
        )
    ]
    keys = ["model", "root_id", "topic_id", "set_id", "info_condition"]
    grouped = test.groupby(keys).agg(
        observed_mean=("discussion_stance", "mean"),
        predicted_mean=("predicted_stance", "mean"),
        persistence_mean=("persistence_stance", "mean"),
    ).reset_index()
    pair_rows = []
    for key, group in test.groupby(keys):
        pair_rows.append(
            dict(
                zip(keys, key),
                observed_pairwise=mean_pairwise(group["discussion_stance"]),
                predicted_pairwise=mean_pairwise(group["predicted_stance"]),
                persistence_pairwise=mean_pairwise(group["persistence_stance"]),
            )
        )
    pair = pd.DataFrame(pair_rows)
    grouped = grouped.merge(pair, on=keys, validate="one_to_one")
    rows.append(metric_row("group_mean", grouped.observed_mean, grouped.predicted_mean, grouped.persistence_mean))
    rows.append(metric_row("group_pairwise_distance", grouped.observed_pairwise, grouped.predicted_pairwise, grouped.persistence_pairwise))

    mean_wide = grouped.pivot_table(
        index=["model", "root_id", "topic_id", "set_id"],
        columns="info_condition",
        values=["observed_mean", "predicted_mean", "persistence_mean"],
        aggfunc="first",
    ).dropna().reset_index()
    mean_wide.columns = ["_".join([str(x) for x in c if str(x)]) if isinstance(c, tuple) else c for c in mean_wide.columns]
    metrics = pd.read_csv(DATA / "root_round_metrics.csv")
    b1 = metrics[(metrics["process"].eq("discussion")) & (metrics["round"].eq(3))][
        ["model", "root_id", "direction", "b1"]
    ]
    correction_rows = []
    for _, row in mean_wide.iterrows():
        for direction, condition, sign in [
            ("support_dominant", "support_dominant", 1),
            ("oppose_dominant", "oppose_dominant", -1),
        ]:
            b = b1[(b1.model.eq(row.model)) & (b1.root_id.eq(row.root_id)) & (b1.direction.eq(direction))]
            if len(b) != 1:
                continue
            initial = float(b.b1.iloc[0])
            obs_bias = sign * (row[f"observed_mean_{condition}"] - row["observed_mean_balanced"])
            pred_bias = sign * (row[f"predicted_mean_{condition}"] - row["predicted_mean_balanced"])
            pers_bias = sign * (row[f"persistence_mean_{condition}"] - row["persistence_mean_balanced"])
            correction_rows.append(
                {
                    "model": row.model,
                    "root_id": row.root_id,
                    "topic_id": row.topic_id,
                    "direction": direction,
                    "observed_abs_correction": abs(initial) - abs(obs_bias),
                    "predicted_abs_correction": abs(initial) - abs(pred_bias),
                    "persistence_abs_correction": abs(initial) - abs(pers_bias),
                }
            )
    correction = pd.DataFrame(correction_rows)
    write_csv(correction, "heldout_r3_correction_predictions.csv")
    rows.append(
        metric_row(
            "absolute_correction",
            correction.observed_abs_correction,
            correction.predicted_abs_correction,
            correction.persistence_abs_correction,
        )
    )
    write_csv(pd.DataFrame(rows), "heldout_r3_prediction_summary.csv")


def bootstrap_root_ci(detail: pd.DataFrame, column: str, seed: int = 20260908) -> tuple[float, float]:
    """Resample complete roots, preserving their two correlated directions."""
    root_means = detail.groupby("root_id", sort=False)[column].mean().to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(root_means, size=(50_000, len(root_means)), replace=True).mean(axis=1)
    return tuple(float(value) for value in np.percentile(samples, [2.5, 97.5]))


def longer_reflection():
    detail = pd.read_csv(DATA / "root_direction_detail.csv")
    assert len(detail) == 48 and detail["root_id"].nunique() == 24
    field = "discussion_advantage_primary"
    values = detail[field]
    lo, hi = bootstrap_root_ci(detail, field)
    print(f"GLM longer reflection, R1 {values.mean():.5f} [{lo:.5f}, {hi:.5f}]")
    print("Discussion / reflection / ties", (values > 1e-9).sum(),
          (values < -1e-9).sum(), (values.abs() <= 1e-9).sum())
    tokens = pd.read_csv(DATA / "token_summary.csv")
    print("Reflection / discussion tokens", list(
        (tokens.token_reflection_tokens / tokens.discussion_tokens).round(4)))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    longer_reflection()
    heldout_round_prediction()
    print(pd.read_csv(OUT/'heldout_r3_prediction_summary.csv').to_string(index=False),flush=True)
    reference_reachability_analysis(np.random.default_rng(SEED))
    # Advance the legacy generator exactly as in the archived workflow before shuffling.
    rng=np.random.default_rng(SEED)
    table=pd.read_csv(DATA/'discussion_reflection_root_contrasts.csv')
    first=table[table['round']==1]
    for keys in [['model','direction','topic_id']]:
        sizes=[len(group) for _,group in first.groupby(keys)]
        for _ in range(BOOTSTRAPS):
            for n in sizes:
                rng.integers(n,size=n)
    for _,sub in first.groupby(['model','direction']):
        sizes=[len(group) for _,group in sub.groupby('topic_id')]
        for _ in range(BOOTSTRAPS):
            for n in sizes:
                rng.integers(n,size=n)
    peer_pull_analysis(rng)
    print(pd.read_csv(OUT/'peer_shuffle_placebo_summary.csv').to_string(index=False))
    print(pd.read_csv(OUT/'peer_pull_gee.csv').query("term=='social_pull'")[['scope','estimate','ci_low','ci_high']])
