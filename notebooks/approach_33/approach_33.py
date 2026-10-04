"""Approach 33: seven cutoff-safe Recruit-inspired LightGBM forecasts.

Run from the repository root. Reads organizer data, the existing A15 episode
builder (without running its experiments), and frozen A27 predictions.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

START_TIME = time.time()
SEED = 2026
np.random.seed(SEED)
ROOT = next((p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
             if (p / "dataset" / "train.csv").exists()), None)
assert ROOT is not None
OUT = ROOT / "notebooks" / "approach_33" / "artifacts"
OUT.mkdir(exist_ok=True, parents=True)
for stale_submission in OUT.glob("submission_*.csv"):
    stale_submission.unlink()

# Reuse the audited episode definition and fold boundaries, stopping before
# any A15 modeling or score-based selection. Output paths are redirected.
builder = (ROOT / "notebooks" / "approach_15" / "approach_15.py").read_text(encoding="utf-8")
builder = builder.split("historical_coverage = historical_pairs.observed_days")[0]
builder = builder.replace("'approach_15' / 'artifacts'", "'approach_33' / 'artifacts'")
exec(compile(builder, str(ROOT / "notebooks" / "approach_15" / "approach_15.py"), "exec"), globals())

def mase(rows, pred, weight=None):
    e = np.abs(rows.total_ticket.to_numpy(float) - np.asarray(pred, float)) / rows.scale.to_numpy(float)
    return float(np.average(e, weights=weight)) if weight is not None else float(e.mean())

def fold_rows(k):
    start, end = FOLD_STARTS[k - 1], FOLD_ENDS[k - 1]
    fit_groups = set(group_dates.index[group_dates.last_target.lt(start)])
    val_groups = set(group_dates.index[group_dates.first_d1.ge(start) & group_dates.first_d1.lt(end)])
    fit = historical.loc[historical.film_group.isin(fit_groups)].copy()
    val = historical.loc[historical.film_group.isin(val_groups)].copy()
    assert len(fit) and len(val) and not fit_groups & val_groups
    assert fit.date_show.max() < val.d1.min()
    return fit, val

def add_known_features(frame):
    x = frame.copy()
    tickets = x[[f"ticket_d{d}" for d in (1, 2, 3)]].to_numpy(float)
    shows = x[[f"shows_d{d}" for d in (1, 2, 3)]].to_numpy(float)
    occ = x[[f"occupancy_d{d}" for d in (1, 2, 3)]].to_numpy(float)
    x["ticket_std_3d"] = tickets.std(axis=1)
    x["ticket_median_3d"] = np.median(tickets, axis=1)
    x["weighted_recent_ticket"] = tickets @ np.array([.2, .3, .5])
    x["ticket_ratio_31"] = (tickets[:, 2] + 1) / (tickets[:, 0] + 1)
    for d in (1, 2, 3):
        x[f"log1p_ticket_d{d}"] = np.log1p(tickets[:, d - 1])
    x["occupancy_mean"] = occ.mean(axis=1)
    x["occupancy_std"] = occ.std(axis=1)
    x["occupancy_slope"] = (occ[:, 2] - occ[:, 0]) / 2
    x["show_mean"] = shows.mean(axis=1)
    x["show_std"] = shows.std(axis=1)
    x["show_slope"] = (shows[:, 2] - shows[:, 0]) / 2
    x["ticket_per_show_mean"] = np.mean(tickets / np.maximum(shows, 1), axis=1)
    implied = np.where((occ > 1) & (shows > 0), tickets / np.maximum(occ / 100, .01), np.nan)
    implied = np.where((implied > 0) & (implied < 100000), implied, np.nan)
    capacity = np.zeros(len(x))
    has_capacity = np.isfinite(implied).any(axis=1)
    capacity[has_capacity] = np.nanmedian(implied[has_capacity], axis=1)
    x["implied_capacity"] = capacity
    x["capacity_per_show"] = x.implied_capacity / np.maximum(x.show_mean, 1)
    x[["implied_capacity", "capacity_per_show"]] = x[["implied_capacity", "capacity_per_show"]].fillna(0)
    x["days_since_last_observed_ticket"] = x.horizon
    x["days_since_last_observed_show"] = x.horizon
    x["days_since_last_observed_occupancy"] = x.horizon
    x["target_age"] = x.horizon + 2
    x["opening_weekday_distance"] = (x.target_weekday - x.opening_weekday) % 7
    x["same_weekday_opening_ticket"] = np.where(x.opening_weekday_distance.eq(0), x.ticket_d1,
                                            np.where(x.opening_weekday_distance.eq(1), x.ticket_d2,
                                                     np.where(x.opening_weekday_distance.eq(2), x.ticket_d3, -1)))
    x["same_weekday_opening_show"] = np.where(x.opening_weekday_distance.eq(0), x.shows_d1,
                                           np.where(x.opening_weekday_distance.eq(1), x.shows_d2,
                                                    np.where(x.opening_weekday_distance.eq(2), x.shows_d3, -1)))
    x["target_week_of_year"] = x.date_show.dt.isocalendar().week.astype(int)
    return x

historical = add_known_features(historical)
forecast = add_known_features(forecast)
historical["target_norm"] = historical.total_ticket / historical.scale

# Organizer calendar covers all supplied test dates. Missing dates stay unknown.
calendar = holidays.set_index("date").sort_index()
assert historical.date_show.isin(calendar.index).all() and forecast.date_show.isin(calendar.index).all()
rest = calendar.holiday_tipe.eq("holiday") | calendar.index.dayofweek.isin([5, 6])
hol = calendar.holiday_tipe.eq("holiday")
hol_dates = calendar.index[hol]
blocks = pd.Series(0, index=calendar.index, dtype=int)
positions = pd.Series(0, index=calendar.index, dtype=int)
block_id = (rest.ne(rest.shift(fill_value=False))).cumsum()
for _, b in calendar.groupby(block_id):
    dates = b.index
    if bool(rest.loc[dates[0]]):
        blocks.loc[dates] = len(dates)
        positions.loc[dates] = np.arange(1, len(dates) + 1)

def add_calendar_detail(frame):
    x = frame.copy()
    dates = pd.DatetimeIndex(x.date_show)
    x["is_rest_day"] = rest.reindex(dates).to_numpy(int)
    x["day_before_holiday"] = hol.reindex(dates + pd.Timedelta(days=1)).fillna(False).to_numpy(int)
    x["day_after_holiday"] = hol.reindex(dates - pd.Timedelta(days=1)).fillna(False).to_numpy(int)
    x["rest_block_length"] = blocks.reindex(dates).to_numpy(int)
    x["rest_block_position"] = positions.reindex(dates).to_numpy(int)
    index = hol_dates.searchsorted(dates)
    before = np.maximum(index - 1, 0)
    after = np.minimum(index, len(hol_dates) - 1)
    x["days_since_holiday"] = np.where(index > 0, (dates - hol_dates[before]).days, 365)
    x["days_to_holiday"] = np.where(index < len(hol_dates), (hol_dates[after] - dates).days, 365)
    x[["days_since_holiday", "days_to_holiday"]] = x[["days_since_holiday", "days_to_holiday"]].clip(0, 365)
    x["effective_weekday"] = np.where(x.is_rest_day.eq(1), 6, x.target_weekday)
    x["calendar_regime"] = np.select([x.rest_block_length.ge(3), x.target_holiday.eq(1),
                                        x.target_weekend.eq(1), x.day_before_holiday.eq(1),
                                        x.day_after_holiday.eq(1)],
                                       ["long_rest", "holiday", "weekend", "before", "after"], "weekday")
    return x

historical = add_calendar_detail(historical)
forecast = add_calendar_detail(forecast)

# These are price ceilings for city/day classes, not observed transaction prices.
price_wide = prices.pivot(index="city_name", columns="price_day", values="ceil")
for frame in (historical, forecast):
    city_mean = frame.city_name.map(price_wide.mean(axis=1))
    weekday_price = frame.city_name.map(price_wide["Weekday"])
    weekend_price = frame.city_name.map(price_wide["Weekend"])
    frame["price_relative_city_mean"] = frame.ticket_price_ceiling / city_mean.clip(lower=1)
    frame["price_relative_weekday"] = frame.ticket_price_ceiling / weekday_price.clip(lower=1)
    frame["price_relative_weekend"] = frame.ticket_price_ceiling / weekend_price.clip(lower=1)
    frame["price_z_city"] = (frame.ticket_price_ceiling - city_mean) / frame.city_name.map(price_wide.std(axis=1)).clip(lower=1)
    frame["price_percentile_city"] = frame.apply(
        lambda r: float((price_wide.loc[r.city_name] <= r.ticket_price_ceiling).mean()), axis=1)
    frame["genre_primary"] = frame.genre.str.split(",").str[0].str.strip().fillna("UNKNOWN")
    frame["city_genre"] = frame.city_name.astype(str) + "|" + frame.genre_primary
    frame["cinema_genre"] = frame.cinema_ids.astype(str) + "|" + frame.genre_primary
    frame["cinema_weekday"] = frame.cinema_ids.astype(str) + "|" + frame.target_weekday.astype(str)
    frame["city_weekday"] = frame.city_name.astype(str) + "|" + frame.target_weekday.astype(str)
    frame["cinema_rest"] = frame.cinema_ids.astype(str) + "|" + frame.is_rest_day.astype(str)
    frame["cinema_holiday"] = frame.cinema_ids.astype(str) + "|" + frame.target_holiday.astype(str)

def prior_block(past, block):
    """Only completed older films; every statistic is horizon-specific."""
    result = pd.DataFrame(index=block.index)
    prior_keys = ["cinema_ids", "city_name", "genre_primary", "cinema_genre",
                  "city_genre", "cinema_weekday", "city_weekday", "cinema_rest", "cinema_holiday"]
    if past.empty:
        global_prior = .5
    else:
        global_prior = float(past.target_norm.median())
    result["prior_global"] = global_prior
    parent = np.full(len(block), global_prior)
    for key in prior_keys:
        if past.empty:
            stats = pd.DataFrame(columns=["mean", "median", "std", "min", "max", "count"])
        else:
            stats = past.groupby([key, "horizon"], observed=True).target_norm.agg(
                ["mean", "median", "std", "min", "max", "count"])
        idx = pd.MultiIndex.from_arrays([block[key].to_numpy(), block.horizon.to_numpy()])
        vals = stats.reindex(idx)
        count = vals["count"].fillna(0).to_numpy(float)
        mean = vals["mean"].fillna(0).to_numpy(float)
        result[f"prior_{key}_count"] = count
        result[f"prior_{key}_mean"] = (mean * count + 20 * parent) / (count + 20)
        for stat in ("median", "std", "min", "max"):
            raw_stat = vals[stat].to_numpy(float)
            result[f"prior_{key}_{stat}"] = np.where(np.isfinite(raw_stat), raw_stat,
                                                       parent if stat == "median" else 0)
        if key == "city_name":
            parent = result[f"prior_{key}_mean"].to_numpy(float)
    for key in ("cinema_ids", "city_name", "genre_primary", "city_genre"):
        for n in (3, 5, 10, 20):
            if past.empty:
                stats = pd.Series(dtype=float)
            else:
                per_film = (past.groupby([key, "horizon", "film_group", "d1"], observed=True)
                            .target_norm.mean().reset_index().sort_values("d1"))
                stats = per_film.groupby([key, "horizon"], observed=True).tail(n).groupby(
                    [key, "horizon"], observed=True).target_norm.mean()
            idx = pd.MultiIndex.from_arrays([block[key].to_numpy(), block.horizon.to_numpy()])
            result[f"{key}_last{n}_mean"] = stats.reindex(idx).fillna(global_prior).to_numpy(float)
    return result

last_target_map = group_dates.last_target
historical["last_film_target"] = historical.film_group.map(last_target_map)
prior_parts, audit = [], []
for film, block in historical.groupby("film_group", sort=False):
    cutoff = block.d1.min()
    past = historical.loc[historical.last_film_target.lt(cutoff)]
    prior_parts.append(prior_block(past, block))
    audit.append({"film_group": film, "d1": cutoff, "prior_rows": len(past),
                  "latest_prior_target": past.date_show.max() if len(past) else pd.NaT})
prior_data = pd.concat(prior_parts).sort_index()
historical[prior_data.columns] = prior_data
PRIOR_COLS = prior_data.columns.tolist()
audit = pd.DataFrame(audit)
assert (audit.loc[audit.latest_prior_target.notna(), "latest_prior_target"] <
        audit.loc[audit.latest_prior_target.notna(), "d1"]).all()
audit.to_csv(OUT / "historical_priors_audit.csv", index=False)

def recompute_validation_priors(fit, val):
    parts = []
    for _, block in val.groupby("film_group", sort=False):
        past = fit.loc[fit.last_film_target.lt(block.d1.min())]
        parts.append(prior_block(past, block))
    z = val.copy()
    z[PRIOR_COLS] = pd.concat(parts).sort_index()[PRIOR_COLS]
    return z

forecast_parts = []
for _, block in forecast.groupby("film_group", sort=False):
    past = historical.loc[historical.last_film_target.lt(block.d1.min())]
    forecast_parts.append(prior_block(past, block))
forecast[PRIOR_COLS] = pd.concat(forecast_parts).sort_index()[PRIOR_COLS]

OPENING = ([c for c in PAIR_NUM if c not in ("scale",)] +
           ["ticket_std_3d", "ticket_median_3d", "weighted_recent_ticket", "ticket_ratio_31"] +
           [f"log1p_ticket_d{d}" for d in (1, 2, 3)] +
           ["occupancy_mean", "occupancy_std", "occupancy_slope", "show_mean", "show_std",
            "show_slope", "ticket_per_show_mean", "implied_capacity", "capacity_per_show",
            "observed_days", "opening_weekday", "opening_weekday_distance",
            "same_weekday_opening_ticket", "same_weekday_opening_show"])
FAMILIES = {
    "cinema_priors": [c for c in PRIOR_COLS if c.startswith("prior_cinema_ids")],
    "city_genre_priors": [c for c in PRIOR_COLS if c.startswith(("prior_city_name", "prior_genre_primary",
                                                                "prior_cinema_genre", "prior_city_genre"))] +
                         ["prior_global"],
    "deep_history": [c for c in PRIOR_COLS if "_last" in c],
    "movie_context": MOVIE_NUM,
    "calendar": ["target_weekday", "target_friday", "target_weekend", "target_holiday",
                 "is_rest_day", "effective_weekday", "day_before_holiday", "day_after_holiday"],
    "holiday_distance": ["days_since_holiday", "days_to_holiday", "rest_block_length", "rest_block_position"],
    "price": ["ticket_price_ceiling", "price_relative_city_mean", "price_relative_weekday",
              "price_relative_weekend", "price_z_city", "price_percentile_city"],
    "metadata": ["genre_code", "age_rating_code"],
    "full_calendar": ["target_day_of_month", "target_month", "target_week_of_year",
                      "holiday_name_code", "holiday_tipe_code", "day_tipe_code"],
}

def feature_cols(h, stages=None):
    if stages is None:
        stages = list(FAMILIES)
    cols = OPENING + [f"ticket_lag_{h}", f"show_lag_{h}", f"occupancy_lag_{h}"]
    for name in stages:
        cols += FAMILIES[name]
    return list(dict.fromkeys(cols))

for frame in (historical, forecast):
    for h in range(1, 8):
        mask = frame.horizon.eq(h)
        for prefix, source in (("ticket", "ticket_d3"), ("show", "shows_d3"),
                               ("occupancy", "occupancy_d3")):
            frame[f"{prefix}_lag_{h}"] = frame[source].where(mask, -1)

manifest = []
for h in range(1, 8):
    tr_h = historical.loc[historical.horizon.eq(h)]
    te_h = forecast.loc[forecast.horizon.eq(h)]
    cols = feature_cols(h)
    assert tr_h[cols].notna().all().all() and te_h[cols].notna().all().all()
    assert np.isfinite(tr_h[cols].to_numpy(float)).all()
    assert np.isfinite(te_h[cols].to_numpy(float)).all()
    for c in cols:
        manifest.append({"dataset": f"dataset_D{h+3}", "feature": c,
                         "source": "D1-D3/past completed films/static known calendar or metadata",
                         "train_rows": len(tr_h), "test_rows": len(te_h)})
pd.DataFrame(manifest).to_csv(OUT / "horizon_feature_manifest.csv", index=False)

FOLD_CACHE = {}
for k in range(1, 6):
    tr, va = fold_rows(k)
    FOLD_CACHE[k] = (tr, recompute_validation_priors(tr, va))

CONFIGS = {
    "recruit": dict(objective="regression", num_leaves=255, max_depth=9,
                    min_child_samples=50, learning_rate=.007, colsample_bytree=.6,
                    subsample=.8, subsample_freq=1, n_estimators=360),
    "metric": dict(objective="regression_l1", num_leaves=63, max_depth=8,
                   min_child_samples=50, learning_rate=.03, colsample_bytree=.8,
                   subsample=.8, subsample_freq=1, n_estimators=160),
    "metric_small": dict(objective="regression_l1", num_leaves=31, max_depth=6,
                         min_child_samples=50, learning_rate=.03, colsample_bytree=.8,
                         subsample=.8, subsample_freq=1, n_estimators=160),
    "metric_large": dict(objective="regression_l1", num_leaves=127, max_depth=9,
                         min_child_samples=100, learning_rate=.015, colsample_bytree=.6,
                         subsample=.8, subsample_freq=1, n_estimators=260),
}

# Inner chronological stopping, using only films in outer fold 1's fitting
# period. The validation priors are rebuilt from inner-fit films only.
inner_pool = FOLD_CACHE[1][0]
inner_dates = inner_pool.groupby("film_group").d1.min().sort_values()
inner_cutoff = inner_dates.iloc[int(len(inner_dates) * .75)]
inner_fit_groups = set(group_dates.index[group_dates.last_target.lt(inner_cutoff)])
inner_fit = inner_pool.loc[inner_pool.film_group.isin(inner_fit_groups)].copy()
inner_val = inner_pool.loc[inner_pool.film_group.isin(inner_dates.index[inner_dates.ge(inner_cutoff)])].copy()
assert len(inner_fit) and len(inner_val) and inner_fit.date_show.max() < inner_val.d1.min()
inner_val = recompute_validation_priors(inner_fit, inner_val)
stopping_rows = []
EARLY_ROUNDS = {}
for config in ("metric_small", "metric", "metric_large"):
    for target in ("norm_l1", "log_l2"):
        best_rounds = []
        for h in range(1, 8):
            a = inner_fit.loc[inner_fit.horizon.eq(h)]
            b = inner_val.loc[inner_val.horizon.eq(h)]
            cols = feature_cols(h)
            cfg = CONFIGS[config].copy()
            cfg["n_estimators"] = 500
            cfg["objective"] = "regression" if target == "log_l2" else "regression_l1"
            model = lgb.LGBMRegressor(**cfg, random_state=SEED, n_jobs=4, verbosity=-1)
            ya = np.log1p(a.total_ticket) if target == "log_l2" else a.target_norm
            yb = np.log1p(b.total_ticket) if target == "log_l2" else b.target_norm
            model.fit(a[cols], ya, eval_set=[(b[cols], yb)],
                      eval_metric="l2" if target == "log_l2" else "l1",
                      callbacks=[lgb.early_stopping(35, verbose=False)])
            best_rounds.append(int(model.best_iteration_ or 500))
            stopping_rows.append({"config": config, "target": target, "horizon": h,
                                  "best_iteration": best_rounds[-1],
                                  "inner_train_rows": len(a), "inner_validation_rows": len(b)})
        EARLY_ROUNDS[(config, target)] = int(np.clip(np.median(best_rounds), 80, 500))
pd.DataFrame(stopping_rows).to_csv(OUT / "inner_early_stopping.csv", index=False)

def fit_predict(tr, va, config, target, stages=None, weighted=False, global_model=False,
                save_models=False):
    cfg = CONFIGS[config].copy()
    if (config, target) in EARLY_ROUNDS:
        cfg["n_estimators"] = EARLY_ROUNDS[(config, target)]
    if target == "log_l2":
        cfg["objective"] = "regression"
    pred = np.zeros(len(va))
    mods = {}
    horizons = [0] if global_model else range(1, 8)
    for h in horizons:
        train_h = tr if global_model else tr.loc[tr.horizon.eq(h)]
        mask = np.ones(len(va), bool) if global_model else va.horizon.eq(h).to_numpy()
        val_h = va.loc[mask]
        cols = list(dict.fromkeys(OPENING + sum((FAMILIES[s] for s in
            (list(FAMILIES) if stages is None else stages)), []))) + ["horizon"] if global_model else feature_cols(h, stages)
        train_x = train_h[cols].copy()
        val_x = val_h[cols].copy()
        capacity_caps = {}
        for capacity_col in ("implied_capacity", "capacity_per_show"):
            if capacity_col in cols:
                cap = float(train_x[capacity_col].quantile(.995))
                capacity_caps[capacity_col] = cap
                train_x[capacity_col] = train_x[capacity_col].clip(upper=cap)
                val_x[capacity_col] = val_x[capacity_col].clip(upper=cap)
        model = lgb.LGBMRegressor(**cfg, random_state=SEED, n_jobs=4, verbosity=-1)
        if target == "norm_l1":
            y = train_h.target_norm
        elif target == "log_l2":
            y = np.log1p(train_h.total_ticket)
        else:
            y = train_h.total_ticket
        weight = np.where(train_h.observed_days.eq(3), 3., 1.) if weighted else None
        model.fit(train_x, y, sample_weight=weight)
        raw = model.predict(val_x)
        values = raw * val_h.scale.to_numpy() if target == "norm_l1" else (np.expm1(raw) if target == "log_l2" else raw)
        pred[mask] = np.maximum(values, 0)
        mods[h] = (model, cols)
        if save_models:
            joblib.dump({"model": model, "features": cols, "capacity_caps": capacity_caps,
                         "target": target,
                         "config": config}, OUT / f"model_D{h+3}.joblib", compress=3)
            pd.DataFrame({"feature": cols, "gain": model.booster_.feature_importance("gain"),
                          "split": model.booster_.feature_importance("split")}).sort_values(
                              "gain", ascending=False).to_csv(OUT / f"feature_importance_D{h+3}.csv", index=False)
    return pred, mods

def evaluate(k, config, target, stages=None, weighted=False, global_model=False):
    tr, va = FOLD_CACHE[k]
    pred, _ = fit_predict(tr, va, config, target, stages, weighted, global_model)
    return mase(va, pred), len(va), pred

# Pilot choices use the first two folds. Fold 5 is not used for selection.
objective_rows = []
for k in (1, 2):
    for config, target in (("recruit", "raw_l2"), ("metric", "norm_l1"), ("metric", "log_l2")):
        objective_rows.append(dict(fold=k, config=config, target=target,
                                   **dict(zip(("mase", "rows", "pred"), evaluate(k, config, target)))))
objective = pd.DataFrame(objective_rows)
objective.drop(columns="pred").to_csv(OUT / "objective_ablation.csv", index=False)
obj_score = objective.loc[objective.config.eq("metric")].groupby("target").apply(
    lambda z: np.average(z.mase, weights=z.rows), include_groups=False)
METRIC_TARGET = obj_score.idxmin()
print("Metric target:", METRIC_TARGET, flush=True)

search_rows = []
for config in ("metric_small", "metric", "metric_large"):
    for k in (1, 2):
        score, n, _ = evaluate(k, config, METRIC_TARGET)
        search_rows.append({"config": config, "target": METRIC_TARGET, "fold": k,
                            "mase": score, "rows": n,
                            "n_estimators": EARLY_ROUNDS[(config, METRIC_TARGET)],
                            **{a: b for a, b in CONFIGS[config].items() if a != "n_estimators"}})
search = pd.DataFrame(search_rows)
search.to_csv(OUT / "parameter_search.csv", index=False)
metric_choice = (search.groupby("config").apply(lambda z: np.average(z.mase, weights=z.rows),
                                                 include_groups=False)).idxmin()
print("Metric config:", metric_choice, flush=True)

# Incremental family ablations on the two earliest folds, entirely before
# the latest diagnostic fold. Each row trains seven independent models.
stages = []
ablation_rows = []
for family in ("base", "cinema_priors", "city_genre_priors", "deep_history",
               "movie_context", "calendar", "holiday_distance", "price", "metadata", "full_calendar"):
    if family != "base":
        stages.append(family)
    for k in (1, 2):
        score, n, _ = evaluate(k, metric_choice, METRIC_TARGET, stages)
        ablation_rows.append({"family_added": family, "stages": "+".join(stages) or "base",
                              "fold": k, "mase": score, "rows": n})
ablation = pd.DataFrame(ablation_rows)
ablation.to_csv(OUT / "feature_ablation.csv", index=False)
ablation_avg = ablation.groupby("stages").apply(
    lambda z: np.average(z.mase, weights=z.rows), include_groups=False)
best_stages_name = ablation_avg.idxmin()
best_stages = [] if best_stages_name == "base" else best_stages_name.split("+")
print("Feature stages:", best_stages_name, flush=True)

weight_rows = []
for weighted in (False, True):
    for k in (1, 2):
        tr, va = FOLD_CACHE[k]
        pred, _ = fit_predict(tr, va, metric_choice, METRIC_TARGET, best_stages, weighted=weighted)
        weight_rows.append({"weighted_complete": weighted, "fold": k, "mase": mase(va, pred),
                            "complete_mase": mase(va.loc[va.observed_days.eq(3)],
                                                  pred[va.observed_days.eq(3)]), "rows": len(va)})
weighting = pd.DataFrame(weight_rows)
weighting.to_csv(OUT / "complete_weighting.csv", index=False)
weight_scores = weighting.groupby("weighted_complete").apply(
    lambda z: np.average(z.mase, weights=z.rows), include_groups=False)
WEIGHTED = bool(weight_scores[True] < weight_scores[False] and
                weighting.loc[weighting.weighted_complete].complete_mase.mean() <
                weighting.loc[~weighting.weighted_complete].complete_mase.mean())
print("Complete weighting selected:", WEIGHTED, flush=True)

# Compare five-fold OOF on exactly the same rows. Recruit is retained as an
# explicit source-inspired reference even if metric alignment wins.
oof_parts = []
for k in range(1, 6):
    tr, va = FOLD_CACHE[k]
    seven, _ = fit_predict(tr, va, metric_choice, METRIC_TARGET, best_stages, weighted=WEIGHTED)
    norm, _ = fit_predict(tr, va, metric_choice, "norm_l1", best_stages)
    recruit, _ = fit_predict(tr, va, "recruit", "raw_l2", best_stages)
    global_pred, _ = fit_predict(tr, va, metric_choice, "norm_l1", best_stages, global_model=True)
    part = va[["row_id", "film_group", "d1", "date_show", "horizon", "total_ticket", "scale",
               "observed_days", "ticket_d3", "occupancy_d3", "shows_d3", "city_name",
               "genre_primary", "target_weekday", "target_holiday", "is_rest_day", "calendar_regime",
               "rest_block_length", "prior_cinema_ids_count", "movie_ticket_sum_3d"]].copy()
    part["fold"] = k
    part["seven_pred"] = seven
    part["normalized_l1_pred"] = norm
    part["recruit_pred"] = recruit
    part["global_pred"] = global_pred
    oof_parts.append(part)
    print(f"Fold {k}: seven={mase(va, seven):.6f} recruit={mase(va, recruit):.6f} pooled={mase(va, global_pred):.6f}", flush=True)
oof = pd.concat(oof_parts).sort_values("row_id")
champ = pd.read_csv(ROOT / "notebooks" / "approach_27" / "artifacts" / "oof.csv")
champ["champion_pred"] = np.where(champ.anchor.le(0), 0, .8 * champ.anchor + .2 * champ.rolling_pred)
oof = oof.merge(champ[["row_id", "champion_pred", "domain_w5", "coverage_weight"]],
                on="row_id", validate="one_to_one")
assert len(oof) == len(champ) and oof.row_id.is_unique
oof.to_csv(OUT / "validation_predictions.csv", index=False)

def segment_scores(keys):
    rows = []
    for values, z in oof.groupby(keys, dropna=False, observed=True):
        values = (values,) if not isinstance(values, tuple) else values
        row = dict(zip(keys, values))
        row.update(rows=len(z), seven_mase=mase(z, z.seven_pred),
                   recruit_mase=mase(z, z.recruit_pred),
                   global_mase=mase(z, z.global_pred), champion_mase=mase(z, z.champion_pred))
        rows.append(row)
    return pd.DataFrame(rows)

oof["opening_scale"] = pd.cut(oof.scale, [-.01, 1, 20, 100, 500, np.inf],
                              labels=["<=1", "1-20", "20-100", "100-500", ">500"])
oof["cinema_history"] = pd.cut(oof.prior_cinema_ids_count, [-.01, 0, 3, 10, np.inf],
                               labels=["0", "1-3", "4-10", ">10"])
oof["d3_occupancy"] = pd.cut(oof.occupancy_d3, [-.01, 0, 25, 50, 75, 100, np.inf])
oof["d3_shows"] = pd.cut(oof.shows_d3, [-.01, 0, 2, 5, 10, np.inf])
for filename, keys in (("validation_by_fold.csv", ["fold"]),
                       ("validation_by_horizon.csv", ["horizon"]),
                       ("validation_by_scale.csv", ["opening_scale"]),
                       ("validation_by_calendar.csv", ["calendar_regime"])):
    segment_scores(keys).to_csv(OUT / filename, index=False)
for name, keys in (("complete", ["observed_days"]), ("city", ["city_name"]),
                   ("cinema_history", ["cinema_history"]), ("genre", ["genre_primary"]),
                   ("weekday", ["target_weekday"]), ("occupancy", ["d3_occupancy"]),
                   ("shows", ["d3_shows"])):
    segment_scores(keys).to_csv(OUT / f"validation_by_{name}.csv", index=False)

err_ch = (oof.champion_pred - oof.total_ticket) / oof.scale
err_seven = (oof.seven_pred - oof.total_ticket) / oof.scale
corr = float(np.corrcoef(err_ch, err_seven)[0, 1])
pd.DataFrame([{"signed_normalized_error_correlation": corr,
               "champion_mase": mase(oof, oof.champion_pred),
               "seven_mase": mase(oof, oof.seven_pred),
               "complete_champion": mase(oof.loc[oof.observed_days.eq(3)],
                                          oof.loc[oof.observed_days.eq(3), "champion_pred"]),
               "complete_seven": mase(oof.loc[oof.observed_days.eq(3)],
                                       oof.loc[oof.observed_days.eq(3), "seven_pred"])}]).to_csv(
                                           OUT / "champion_correlation.csv", index=False)

blend_rows = []
for weight in (0, .05, .1, .2, .3, .4, .5):
    normal = (1 - weight) * oof.champion_pred + weight * oof.seven_pred
    for zero_mask in (False, True):
        pred = np.where(oof.champion_pred.le(0), 0, normal) if zero_mask else normal
        row = {"weight": weight, "zero_mask": zero_mask, "all_mase": mase(oof, pred),
               "selection_mase": mase(oof.loc[oof.fold.le(4)], pred[oof.fold.le(4)]),
               "complete_mase": mase(oof.loc[oof.observed_days.eq(3)],
                                     pred[oof.observed_days.eq(3)]),
               "domain_mase": mase(oof, pred, oof.domain_w5),
               "latest_mase": mase(oof.loc[oof.fold.eq(5)], pred[oof.fold.eq(5)])}
        for k in range(1, 6):
            row[f"fold{k}_mase"] = mase(oof.loc[oof.fold.eq(k)], pred[oof.fold.eq(k)])
        blend_rows.append(row)
blend = pd.DataFrame(blend_rows)
blend.to_csv(OUT / "blend_search.csv", index=False)
champ_row = blend.loc[(blend.weight.eq(0)) & blend.zero_mask].iloc[0]
eligible = blend.loc[(blend.weight.gt(0)) & (blend.all_mase.lt(champ_row.all_mase)) &
                     (blend.complete_mase.lt(champ_row.complete_mase)) &
                     (blend.domain_mase.lt(champ_row.domain_mase)) &
                     (blend.latest_mase.lt(champ_row.latest_mase))].copy()
eligible["fold_wins"] = sum(eligible[f"fold{k}_mase"].lt(champ_row[f"fold{k}_mase"])
                            for k in range(1, 6)) if len(eligible) else pd.Series(dtype=int)
eligible = eligible.loc[eligible.fold_wins.ge(3)]
best_blend = eligible.sort_values("selection_mase").iloc[0] if len(eligible) else None

# Conservative event calibration uses folds 1-4 for tuning and fold 5 as a
# check. It is generated only when both improve versus the unadjusted model.
event_rows = []
for multiplier in (.9, .95, 1.0, 1.05, 1.1):
    pred = oof.seven_pred * np.where(oof.rest_block_length.ge(3), multiplier, 1)
    event_rows.append({"multiplier": multiplier,
                       "selection_mase": mase(oof.loc[oof.fold.le(4)], pred[oof.fold.le(4)]),
                       "latest_mase": mase(oof.loc[oof.fold.eq(5)], pred[oof.fold.eq(5)])})
event = pd.DataFrame(event_rows)
event.to_csv(OUT / "event_calibration.csv", index=False)
chosen_event = event.sort_values("selection_mase").iloc[0]
event_supported = (chosen_event.multiplier != 1 and
                   chosen_event.latest_mase < event.loc[event.multiplier.eq(1), "latest_mase"].iloc[0])

# Final seven models and sample-ordered predictions.
test_pred, _ = fit_predict(historical, forecast, metric_choice, METRIC_TARGET, best_stages,
                           weighted=WEIGHTED, save_models=True)
recruit_test, _ = fit_predict(historical, forecast, "recruit", "raw_l2", best_stages)
test_out = forecast[["id", "horizon", "date_show", "observed_days", "scale",
                     "calendar_regime", "rest_block_length"]].copy()
test_out["seven_pred"] = test_pred
test_out["recruit_pred"] = recruit_test
champ_submission = pd.read_csv(ROOT / "notebooks" / "approach_27" / "artifacts" / "submission.csv")
test_out = test_out.merge(champ_submission.rename(columns={"total_ticket": "champion_pred"}),
                          on="id", validate="one_to_one")
if best_blend is not None:
    mixed = (1 - best_blend.weight) * test_out.champion_pred + best_blend.weight * test_out.seven_pred
    test_out["blend_pred"] = np.where(test_out.champion_pred.le(0), 0, mixed) if best_blend.zero_mask else mixed
else:
    test_out["blend_pred"] = np.nan
test_out["event_pred"] = test_out.seven_pred * np.where(
    test_out.rest_block_length.ge(3), chosen_event.multiplier, 1)
test_out.to_csv(OUT / "test_predictions.csv", index=False)

def write_submission(name, values):
    table = sample[["id"]].merge(pd.DataFrame({"id": test_out.id, "total_ticket": values}),
                                 on="id", validate="one_to_one", sort=False)
    assert table.id.equals(sample.id) and len(table) == 72611 and table.id.is_unique
    assert np.isfinite(table.total_ticket).all() and table.total_ticket.ge(0).all()
    table.to_csv(OUT / name, index=False)

write_submission("submission_A.csv", recruit_test)
write_submission("submission_B.csv", test_pred)
if best_blend is not None:
    write_submission("submission_C.csv", test_out.blend_pred)
if event_supported:
    write_submission("submission_D.csv", test_out.event_pred)

summary = {"seed": SEED, "metric_config": metric_choice, "metric_target": METRIC_TARGET,
           "feature_stages": best_stages,
           "complete_weighting": WEIGHTED,
           "recruit_mase": mase(oof, oof.recruit_pred), "seven_mase": mase(oof, oof.seven_pred),
           "normalized_l1_mase": mase(oof, oof.normalized_l1_pred),
           "global_mase": mase(oof, oof.global_pred), "champion_mase": mase(oof, oof.champion_pred),
           "seven_complete_mase": mase(oof.loc[oof.observed_days.eq(3)],
                                       oof.loc[oof.observed_days.eq(3), "seven_pred"]),
           "signed_error_correlation": corr, "best_blend": None if best_blend is None else
           {"weight": float(best_blend.weight), "zero_mask": bool(best_blend.zero_mask),
            "mase": float(best_blend.all_mase),
            "selection_mase": float(best_blend.selection_mase)},
           "event_supported": bool(event_supported),
           "event_multiplier": float(chosen_event.multiplier),
           "submissions": sorted(p.name for p in OUT.glob("submission_*.csv")),
           "runtime_seconds": round(time.time() - START_TIME, 1)}
try:
    import psutil
    summary["working_set_mb"] = round(psutil.Process().memory_info().rss / 1e6, 1)
except ImportError:
    pass
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
