# %% [markdown]
# # Approach 6 — OOF residual correction of Approach 0
#
# Run this experiment from within the repository after installing the local
# requirements. The notebook contains the same code cells as this script.
# Historical cases and the base estimator reproduce Approach 0; validation
# groups all formats of an underlying film and uses three later time windows.

# %%
from pathlib import Path
from importlib.metadata import version
import hashlib
import json
import os
import pickle
import platform

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

SEED = 2026
np.random.seed(SEED)
KEY = ['movie_title', 'cinema_ids']
LAG_FIELDS = ['total_ticket', 'occupation_rate', 'total_show']
ROOT = next((p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
             if (p / 'dataset' / 'train.csv').is_file()), None)
assert ROOT is not None, 'Run from within the repository.'
DATA = ROOT / 'dataset'
OUT = ROOT / 'notebooks' / 'approach_6' / 'artifacts'
OUT.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATA / 'train.csv', parse_dates=['date_show'], dtype={'cinema_ids': str})
test_history = pd.read_csv(DATA / 'test_history.csv', parse_dates=['date_show'], dtype={'cinema_ids': str})
test = pd.read_csv(DATA / 'test.csv', parse_dates=['date_show'], dtype={'cinema_ids': str})
sample = pd.read_csv(DATA / 'sample_submission.csv')
movies = pd.read_csv(DATA / 'movies.csv')
holidays = pd.read_csv(DATA / 'holidays.csv', parse_dates=['date'])
prices = pd.read_csv(DATA / 'ticket_prices.csv')
for name, frame in [('train', train), ('test_history', test_history), ('test', test),
                    ('sample_submission', sample), ('movies', movies),
                    ('holidays', holidays), ('ticket_prices', prices)]:
    print(f'{name}: {len(frame):,} rows, {frame.isna().sum().sum():,} missing cells')
assert not train.duplicated(KEY + ['date_show']).any()
assert not test_history.duplicated(KEY + ['date_show']).any()
assert test.id.is_unique and sample.id.is_unique and set(test.id) == set(sample.id)
assert test.groupby(KEY).size().eq(7).all()
assert not holidays.date.duplicated().any()
assert not prices.duplicated(['city_name', 'price_day']).any()
assert train.total_ticket.ge(0).all() and test_history.total_ticket.ge(0).all()

def film_key(values):
    return (values.fillna('').astype(str).str.upper().str.strip()
            .str.replace(r'\s*\((?:IMAX\s+)?(?:2D|3D)\)\s*$', '', regex=True)
            .str.replace(r'\s+', ' ', regex=True).str.strip())

# %% [markdown]
# ## Historical cases and Approach 0 base
#
# For each exact title, D1 is the earliest recorded date across cinemas.
# Retain pairs seen on D1–D3, fill missing transaction dates with zeros, and
# predict seven D4–D10 rows. Exclude titles without complete target windows.
# The base's 15 inputs, target normalization, and hyperparameters match
# Approach 0. Casting cinema IDs to strings does not change its numeric inputs.

# %%
def make_pair_features(history, origins, pairs=None):
    origin_table = origins.rename('d1').rename_axis('movie_title').reset_index()
    observed = history.merge(origin_table, on='movie_title', how='inner', validate='many_to_one')
    observed['day'] = (observed.date_show - observed.d1).dt.days + 1
    observed = observed.loc[observed.day.between(1, 3)].copy()
    assert not observed.duplicated(KEY + ['day']).any()
    if pairs is None:
        pairs = observed.sort_values('date_show').drop_duplicates(KEY)[KEY + ['city_name']]
    else:
        pairs = pairs[KEY + ['city_name']].drop_duplicates(KEY)
    result = pairs.merge(origin_table, on='movie_title', how='left', validate='many_to_one')
    assert result.d1.notna().all()
    lag_columns = []
    for day in (1, 2, 3):
        names = {field: f'{field}_d{day}' for field in LAG_FIELDS}
        daily = observed.loc[observed.day.eq(day), KEY + LAG_FIELDS].rename(columns=names)
        result = result.merge(daily, on=KEY, how='left', validate='one_to_one')
        lag_columns.extend(names.values())
    result[lag_columns] = result[lag_columns].fillna(0)
    ticket_lags = [f'total_ticket_d{day}' for day in (1, 2, 3)]
    result['ticket_mean'] = result[ticket_lags].mean(axis=1)
    result['ticket_change'] = result.total_ticket_d3 - result.total_ticket_d1
    result['scale'] = result.ticket_mean.clip(lower=1)
    return result

train_origins = train.groupby('movie_title').date_show.min()
last_train_date = train.date_show.max()
eligible_origins = train_origins[train_origins + pd.Timedelta(days=9) <= last_train_date]
train_pairs = make_pair_features(train, eligible_origins)
historical = train_pairs.merge(pd.DataFrame({'horizon': range(1, 8)}), how='cross')
historical['date_show'] = historical.d1 + pd.to_timedelta(historical.horizon + 2, unit='D')
historical = historical.merge(train[KEY + ['date_show', 'total_ticket']],
                              on=KEY + ['date_show'], how='left', validate='one_to_one')
historical['total_ticket'] = historical.total_ticket.fillna(0)
assert historical.groupby(KEY).size().eq(7).all()

test_origins = test.groupby('movie_title').date_show.min() - pd.Timedelta(days=3)
test_pairs = make_pair_features(test_history, test_origins, test[KEY + ['city_name']])
forecast = test.merge(test_pairs.drop(columns='city_name'), on=KEY, how='left',
                      validate='many_to_one', sort=False)
forecast['horizon'] = (forecast.date_show - forecast.d1).dt.days - 2
assert len(forecast) == len(test) and forecast.horizon.between(1, 7).all()

def add_known_features(rows):
    result = rows.copy()
    calendar = holidays.rename(columns={'date': 'date_show'})[
        ['date_show', 'holiday_tipe', 'day_tipe', 'holiday_name']]
    result = result.merge(calendar, on='date_show', how='left', validate='many_to_one', sort=False)
    result['day_of_week'] = result.date_show.dt.dayofweek
    result['is_holiday'] = result.holiday_tipe.eq('holiday').astype(int)
    result['price_day'] = np.select(
        [result.day_of_week.eq(4), result.day_of_week.ge(5)],
        ['Friday', 'Weekend'], default='Weekday')
    price_table = prices.rename(columns={'ceil': 'ticket_price_ceiling'})
    result = result.merge(price_table, on=['city_name', 'price_day'],
                          how='left', validate='many_to_one', sort=False)
    result['ticket_price_ceiling'] = result.ticket_price_ceiling.fillna(prices.ceil.median())
    return result

BASE_FEATURES = (
    [f'{field}_d{day}' for field in LAG_FIELDS for day in (1, 2, 3)]
    + ['ticket_mean', 'ticket_change', 'horizon', 'day_of_week',
       'is_holiday', 'ticket_price_ceiling']
)
BASE_PARAMS = dict(loss='absolute_error', max_iter=120, max_leaf_nodes=15,
                   min_samples_leaf=40, learning_rate=0.08,
                   early_stopping=False, random_state=SEED)
historical = add_known_features(historical)
forecast = add_known_features(forecast)
assert historical[BASE_FEATURES].notna().all().all()
assert forecast[BASE_FEATURES].notna().all().all()
assert len(eligible_origins) == 227 and len(train_pairs) == 5137 and len(historical) == 35959
print('Historical titles/pairs/rows:', len(eligible_origins), len(train_pairs), len(historical))

# %% [markdown]
# ## D1–D3 context for correction only
#
# All aggregates are made separately for each exact title from its known
# opening three days. Historical labels, future occupation, future shows,
# movie title identity, and person names are never model inputs.

# %%
def opening_context(history, origins, pairs):
    origin_table = origins.rename('d1').rename_axis('movie_title').reset_index()
    observed = history.merge(origin_table, on='movie_title', validate='many_to_one')
    observed['day'] = (observed.date_show - observed.d1).dt.days + 1
    observed = observed.loc[observed.day.between(1, 3)].copy()
    assert (observed.date_show <= observed.d1 + pd.Timedelta(days=2)).all()
    result = pairs[KEY + ['city_name']].drop_duplicates(KEY).copy()
    for field, agg, prefix in [
        ('total_ticket', 'sum', 'movie_ticket'),
        ('total_show', 'sum', 'movie_show'),
        ('occupation_rate', 'mean', 'movie_occupancy'),
    ]:
        wide = (observed.pivot_table(index='movie_title', columns='day', values=field,
                                     aggfunc=agg, fill_value=0)
                .reindex(columns=[1, 2, 3], fill_value=0))
        wide.columns = [f'{prefix}_d{d}' for d in (1, 2, 3)]
        result = result.merge(wide.reset_index(), on='movie_title', validate='many_to_one')
    city = (observed.pivot_table(index=['movie_title', 'city_name'], columns='day',
                                 values='total_ticket', aggfunc='sum', fill_value=0)
            .reindex(columns=[1, 2, 3], fill_value=0))
    city.columns = [f'movie_city_ticket_d{d}' for d in (1, 2, 3)]
    result = result.merge(city.reset_index(), on=['movie_title', 'city_name'],
                          how='left', validate='many_to_one')
    city_cols = [f'movie_city_ticket_d{d}' for d in (1, 2, 3)]
    result[city_cols] = result[city_cols].fillna(0)
    ticket_cols = [f'movie_ticket_d{d}' for d in (1, 2, 3)]
    result['movie_ticket_sum_3d'] = result[ticket_cols].sum(axis=1)
    result['movie_ticket_mean_3d'] = result[ticket_cols].mean(axis=1)
    result['movie_ticket_slope'] = result.movie_ticket_d3 - result.movie_ticket_d1
    result['movie_ticket_ratio_21'] = (result.movie_ticket_d2 + 1) / (result.movie_ticket_d1 + 1)
    result['movie_ticket_ratio_32'] = (result.movie_ticket_d3 + 1) / (result.movie_ticket_d2 + 1)
    result['movie_city_ticket_sum_3d'] = result[city_cols].sum(axis=1)
    result['movie_city_ticket_slope'] = result.movie_city_ticket_d3 - result.movie_city_ticket_d1
    local = pairs[KEY + [f'total_ticket_d{d}' for d in (1, 2, 3)]].drop_duplicates(KEY)
    result = result.merge(local, on=KEY, validate='one_to_one')
    for d in (1, 2, 3):
        denominator = result[f'movie_ticket_d{d}'].clip(lower=1)
        result[f'cinema_share_movie_d{d}'] = result[f'total_ticket_d{d}'] / denominator
        result[f'city_share_movie_d{d}'] = result[f'movie_city_ticket_d{d}'] / denominator
    return result.drop(columns=[f'total_ticket_d{d}' for d in (1, 2, 3)] + ['city_name'])

train_context = opening_context(train, eligible_origins, train_pairs)
test_context = opening_context(test_history, test_origins, test_pairs)
historical = historical.merge(train_context, on=KEY, validate='many_to_one', sort=False)
forecast = forecast.merge(test_context, on=KEY, validate='many_to_one', sort=False)
metadata = movies[['original_title', 'genre', 'age_rating']].copy()
metadata['film_group'] = film_key(metadata.original_title)
assert metadata.film_group.is_unique
for frame in (historical, forecast):
    frame['film_group'] = film_key(frame.movie_title)
historical = historical.merge(metadata[['film_group', 'genre', 'age_rating']],
                              on='film_group', how='left', validate='many_to_one', sort=False)
forecast = forecast.merge(metadata[['film_group', 'genre', 'age_rating']],
                          on='film_group', how='left', validate='many_to_one', sort=False)
assert len(historical) == 35959 and len(forecast) == len(test)

CAT_FEATURES = ['cinema_ids', 'city_name', 'genre', 'age_rating',
                'day_tipe', 'holiday_tipe', 'holiday_name']
CONTEXT_FEATURES = (
    [f'movie_ticket_d{d}' for d in (1, 2, 3)]
    + ['movie_ticket_sum_3d', 'movie_ticket_mean_3d', 'movie_ticket_slope',
       'movie_ticket_ratio_21', 'movie_ticket_ratio_32']
    + [f'movie_show_d{d}' for d in (1, 2, 3)]
    + [f'movie_occupancy_d{d}' for d in (1, 2, 3)]
    + [f'movie_city_ticket_d{d}' for d in (1, 2, 3)]
    + ['movie_city_ticket_sum_3d', 'movie_city_ticket_slope']
    + [f'cinema_share_movie_d{d}' for d in (1, 2, 3)]
    + [f'city_share_movie_d{d}' for d in (1, 2, 3)]
)
RESIDUAL_B_FEATURES = ['base_normalized_prediction', 'base_ticket_prediction',
                       'horizon', 'scale', 'day_of_week', 'ticket_price_ceiling'] + CAT_FEATURES
RESIDUAL_C_FEATURES = RESIDUAL_B_FEATURES + CONTEXT_FEATURES
assert len(RESIDUAL_C_FEATURES) == len(set(RESIDUAL_C_FEATURES))
for frame in (historical, forecast):
    for col in CAT_FEATURES:
        frame[col] = frame[col].fillna('UNKNOWN').astype(str)
    assert np.isfinite(frame[CONTEXT_FEATURES].to_numpy(dtype=float)).all()
historical = historical.sort_values(['d1', 'movie_title', 'cinema_ids', 'horizon']).reset_index(drop=True)
historical['row_id'] = np.arange(len(historical))
print('Correction features B/C:', len(RESIDUAL_B_FEATURES), len(RESIDUAL_C_FEATURES))

# %% [markdown]
# ## Chronological base OOF for residual targets
#
# The inner windows make base predictions on films excluded from their own
# base training. An outer residual model may use an inner OOF row only when
# that film's last D4–D10 label is before the outer cutoff. Format variants
# share a film_group in both inner and outer splits.

# %%
def fit_base(rows):
    model = HistGradientBoostingRegressor(**BASE_PARAMS)
    model.fit(rows[BASE_FEATURES], rows.total_ticket / rows.scale)
    return model

def base_predictions(model, rows):
    normalized = np.asarray(model.predict(rows[BASE_FEATURES]), dtype=float)
    assert np.isfinite(normalized).all()
    tickets = np.rint(np.maximum(normalized * rows.scale.to_numpy(), 0)).astype('int64')
    return normalized, tickets

def mase(actual, predicted, scale):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted)) / np.asarray(scale)))

# Reproduce Approach 0's original single-holdout benchmark as a case/feature
# parity check. The experiment below uses different, format-grouped OOF folds.
movie_order = eligible_origins.sort_values(kind='stable')
original_cutoff = movie_order.iloc[int(len(movie_order) * 0.8)]
original_fit_titles = set(movie_order[movie_order + pd.Timedelta(days=9) < original_cutoff].index)
original_val_titles = set(movie_order[movie_order >= original_cutoff].index)
original_fit = historical.loc[historical.movie_title.isin(original_fit_titles)]
original_val = historical.loc[historical.movie_title.isin(original_val_titles)]
assert original_fit.date_show.max() < original_val.d1.min()
original_model = fit_base(original_fit)
_, original_tickets = base_predictions(original_model, original_val)
original_holdout_mase = mase(original_val.total_ticket, original_tickets, original_val.scale)
print(f'Approach 0 original holdout parity: {original_holdout_mase:.6f} '
      f'({len(original_val)} rows)')
del original_model

group_dates = historical.groupby('film_group').agg(first_d1=('d1', 'min'),
                                                   last_target=('date_show', 'max'))
INNER_STARTS = pd.to_datetime(['2025-05-01', '2025-05-15', '2025-06-01',
                               '2025-06-15', '2025-07-01', '2025-07-15', '2025-08-01'])
INNER_ENDS = list(INNER_STARTS[1:]) + [pd.Timestamp('2025-08-15')]
inner_parts = []
for inner_fold, (start, end) in enumerate(zip(INNER_STARTS, INNER_ENDS), 1):
    fit_groups = set(group_dates.index[group_dates.last_target < start])
    val_groups = set(group_dates.index[group_dates.first_d1.ge(start) & group_dates.first_d1.lt(end)])
    fit = historical.loc[historical.film_group.isin(fit_groups)]
    valid = historical.loc[historical.film_group.isin(val_groups)]
    assert len(fit) and len(valid) and not (fit_groups & val_groups)
    assert fit.date_show.max() < valid.d1.min()
    model = fit_base(fit)
    norm, tickets = base_predictions(model, valid)
    part = valid[['row_id', 'film_group', *KEY, 'city_name', 'date_show',
                  'horizon', 'scale', 'total_ticket']].copy()
    part['inner_fold'] = inner_fold
    part['base_normalized_prediction'] = norm
    part['base_ticket_prediction'] = tickets
    part['normalized_residual'] = valid.total_ticket.to_numpy() / valid.scale.to_numpy() - norm
    inner_parts.append(part)
    print(f'Inner {inner_fold}: {len(fit_groups)} fit films, {len(val_groups)} OOF films')
inner_oof = pd.concat(inner_parts, ignore_index=True)
assert inner_oof.row_id.is_unique
assert np.isfinite(inner_oof.normalized_residual).all()
inner_oof.to_csv(OUT / 'residual_training_oof.csv', index=False)

# %% [markdown]
# ## Outer validation and ablation
#
# Three disjoint later film windows match Approach 3's chronological design.
# For each outer window, fit the Approach 0 base on earlier complete episodes.
# Fit two shallow MAE CatBoost correction models on earlier inner OOF
# residuals: B uses base and static context; C adds movie/city opening context.
# Their fixed settings avoid using outer outcomes for early stopping.

# %%
RESIDUAL_PARAMS = dict(loss_function='MAE', iterations=350, depth=4,
                       learning_rate=0.035, l2_leaf_reg=20,
                       random_strength=1, random_seed=SEED, thread_count=4,
                       task_type='CPU', allow_writing_files=False, verbose=False)
OUTER_STARTS = pd.to_datetime(['2025-06-15', '2025-07-15', '2025-08-15'])
OUTER_ENDS = list(OUTER_STARTS[1:]) + [last_train_date + pd.Timedelta(days=1)]
outer_parts = []
for fold, (start, end) in enumerate(zip(OUTER_STARTS, OUTER_ENDS), 1):
    fit_groups = set(group_dates.index[group_dates.last_target < start])
    val_groups = set(group_dates.index[group_dates.first_d1.ge(start) & group_dates.first_d1.lt(end)])
    fit = historical.loc[historical.film_group.isin(fit_groups)]
    valid = historical.loc[historical.film_group.isin(val_groups)].copy()
    assert len(fit) and len(valid) and not (fit_groups & val_groups)
    assert fit.date_show.max() < valid.d1.min()
    base = fit_base(fit)
    valid['base_normalized_prediction'], valid['base_ticket_prediction'] = base_predictions(base, valid)

    eligible_oof_groups = set(group_dates.index[group_dates.last_target < start])
    eligible_oof = inner_oof.loc[inner_oof.film_group.isin(eligible_oof_groups)]
    correction_train = historical.merge(
        eligible_oof[['row_id', 'base_normalized_prediction', 'base_ticket_prediction',
                      'normalized_residual']], on='row_id', how='inner', validate='one_to_one')
    assert len(correction_train) and correction_train.film_group.isin(fit_groups).all()
    assert correction_train.date_show.max() < start
    for label, features in [('B', RESIDUAL_B_FEATURES), ('C', RESIDUAL_C_FEATURES)]:
        corrector = CatBoostRegressor(**RESIDUAL_PARAMS)
        corrector.fit(correction_train[features], correction_train.normalized_residual,
                      cat_features=CAT_FEATURES)
        valid[f'residual_{label}'] = corrector.predict(valid[features])
    part = valid[['row_id', 'film_group', *KEY, 'city_name', 'date_show',
                  'horizon', 'scale', 'total_ticket', 'base_normalized_prediction',
                  'base_ticket_prediction', 'residual_B', 'residual_C']].copy()
    part['fold'] = fold
    outer_parts.append(part)
    print(f'Outer {fold}: fit {len(fit_groups)} films, residual OOF {correction_train.film_group.nunique()} films, '
          f'validate {len(val_groups)} films; base MASE {mase(valid.total_ticket, valid.base_ticket_prediction, valid.scale):.6f}',
          flush=True)

outer_oof = pd.concat(outer_parts, ignore_index=True)
assert outer_oof.row_id.is_unique
outer_oof['normalized_residual'] = (outer_oof.total_ticket / outer_oof.scale
                                    - outer_oof.base_normalized_prediction)
outer_oof[['row_id', 'fold', 'film_group', *KEY, 'city_name', 'date_show',
           'horizon', 'scale', 'total_ticket', 'base_normalized_prediction',
           'base_ticket_prediction', 'normalized_residual']].to_csv(
               OUT / 'base_oof_predictions.csv', index=False)
outer_oof.to_csv(OUT / 'residual_oof_predictions.csv', index=False)

# %% [markdown]
# ## Official MASE, alpha search, and selection
#
# Score clipped and rounded ticket predictions, as Approach 0 submits.
# Select the feature set and global alpha using these OOF outer windows only.
# Require an improvement in pooled MASE and at least two of three folds;
# otherwise select alpha zero. No public leaderboard score enters selection.

# %%
ALPHAS = [0.0, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00]
def corrected_tickets(rows, residual_column, alpha):
    normalized = rows.base_normalized_prediction.to_numpy() + alpha * rows[residual_column].to_numpy()
    return np.rint(np.maximum(normalized * rows.scale.to_numpy(), 0)).astype('int64')

base_score = mase(outer_oof.total_ticket, outer_oof.base_ticket_prediction, outer_oof.scale)
base_fold = {int(fold): mase(group.total_ticket, group.base_ticket_prediction, group.scale)
             for fold, group in outer_oof.groupby('fold')}
alpha_records = []
for label in ('B', 'C'):
    for alpha in ALPHAS:
        prediction = corrected_tickets(outer_oof, f'residual_{label}', alpha)
        fold_scores = {int(fold): mase(group.total_ticket, prediction[group.index], group.scale)
                       for fold, group in outer_oof.groupby('fold')}
        score = mase(outer_oof.total_ticket, prediction, outer_oof.scale)
        alpha_records.append(dict(feature_set=label, alpha=alpha, pooled_mase=score,
                                  mean_fold_mase=float(np.mean(list(fold_scores.values()))),
                                  delta_vs_base=score - base_score,
                                  improved_folds=sum(fold_scores[f] < base_fold[f] for f in base_fold),
                                  **{f'fold_{f}': fold_scores[f] for f in fold_scores}))
alpha_search = pd.DataFrame(alpha_records)
alpha_search.to_csv(OUT / 'alpha_search.csv', index=False)
candidates = alpha_search.loc[(alpha_search.alpha > 0) &
                              (alpha_search.pooled_mase < base_score) &
                              (alpha_search.improved_folds >= 2)]
if len(candidates):
    selected = candidates.sort_values(['pooled_mase', 'mean_fold_mase', 'alpha']).iloc[0]
    selected_feature_set, selected_alpha = str(selected.feature_set), float(selected.alpha)
else:
    selected_feature_set, selected_alpha = 'B', 0.0
outer_oof['final_prediction'] = corrected_tickets(outer_oof, f'residual_{selected_feature_set}', selected_alpha)
outer_oof['raw_B_prediction'] = corrected_tickets(outer_oof, 'residual_B', 1.0)
outer_oof['raw_C_prediction'] = corrected_tickets(outer_oof, 'residual_C', 1.0)
outer_oof.to_csv(OUT / 'residual_oof_predictions.csv', index=False)

comparisons = {'A_base': 'base_ticket_prediction', 'B_raw': 'raw_B_prediction',
               'C_raw': 'raw_C_prediction', 'D_selected': 'final_prediction'}
ablation_records, fold_records, horizon_records, scale_records = [], [], [], []
outer_oof['scale_bucket'] = pd.cut(outer_oof.scale, bins=[0, 10, 50, 200, np.inf],
                                  labels=['<=10', '10-50', '50-200', '>200'])
for name, column in comparisons.items():
    score = mase(outer_oof.total_ticket, outer_oof[column], outer_oof.scale)
    per_fold = {}
    for fold, group in outer_oof.groupby('fold'):
        fold_score = mase(group.total_ticket, group[column], group.scale)
        per_fold[int(fold)] = fold_score
        fold_records.append(dict(approach=name, fold=int(fold), rows=len(group),
                                 mase=fold_score, delta_vs_base=fold_score - base_fold[int(fold)]))
    ablation_records.append(dict(approach=name, pooled_mase=score,
                                 mean_fold_mase=float(np.mean(list(per_fold.values()))),
                                 delta_vs_base=score - base_score,
                                 **{f'fold_{f}': per_fold[f] for f in per_fold}))
    for horizon, group in outer_oof.groupby('horizon'):
        score_h = mase(group.total_ticket, group[column], group.scale)
        base_h = mase(group.total_ticket, group.base_ticket_prediction, group.scale)
        horizon_records.append(dict(approach=name, horizon=int(horizon) + 3,
                                    rows=len(group), mase=score_h, delta_vs_base=score_h - base_h))
    for bucket, group in outer_oof.groupby('scale_bucket', observed=True):
        score_s = mase(group.total_ticket, group[column], group.scale)
        base_s = mase(group.total_ticket, group.base_ticket_prediction, group.scale)
        scale_records.append(dict(approach=name, scale_bucket=str(bucket), rows=len(group),
                                  mase=score_s, delta_vs_base=score_s - base_s))
ablation = pd.DataFrame(ablation_records)
ablation.to_csv(OUT / 'ablation_results.csv', index=False)
pd.DataFrame(fold_records).to_csv(OUT / 'validation_by_fold.csv', index=False)
pd.DataFrame(horizon_records).to_csv(OUT / 'validation_by_horizon.csv', index=False)
pd.DataFrame(scale_records).to_csv(OUT / 'validation_by_scale.csv', index=False)
print('Alpha search:\n', alpha_search.round(6).to_string(index=False))
print('Ablation:\n', ablation.round(6).to_string(index=False))
print(f'Selected {selected_feature_set}, alpha={selected_alpha:.2f}; base {base_score:.6f}, '
      f'final {ablation.loc[ablation.approach.eq("D_selected"), "pooled_mase"].iloc[0]:.6f}')

# %% [markdown]
# ## Final fit and submission
#
# Refit the unchanged base on all eligible historical cases. Train the final
# corrector exclusively on inner OOF residuals, with the selected feature set.
# Predict test.csv rows in sample_submission.csv order. Save both models and
# verify the exact submission schema and all prediction values.

# %%
final_base = fit_base(historical)
forecast['base_normalized_prediction'], forecast['base_ticket_prediction'] = base_predictions(final_base, forecast)
final_correction_train = historical.merge(
    inner_oof[['row_id', 'base_normalized_prediction', 'base_ticket_prediction',
               'normalized_residual']], on='row_id', how='inner', validate='one_to_one')
selected_features = RESIDUAL_B_FEATURES if selected_feature_set == 'B' else RESIDUAL_C_FEATURES
final_corrector = CatBoostRegressor(**RESIDUAL_PARAMS)
final_corrector.fit(final_correction_train[selected_features],
                    final_correction_train.normalized_residual, cat_features=CAT_FEATURES)
forecast['residual_prediction'] = final_corrector.predict(forecast[selected_features])
forecast['prediction'] = corrected_tickets(forecast, 'residual_prediction', selected_alpha)
with (OUT / 'approach_6_base.pkl').open('wb') as handle:
    pickle.dump({'model': final_base, 'features': BASE_FEATURES, 'seed': SEED}, handle)
final_corrector.save_model(str(OUT / 'approach_6_residual.cbm'))
assert (OUT / 'approach_6_base.pkl').stat().st_size < 200_000_000
assert (OUT / 'approach_6_residual.cbm').stat().st_size < 200_000_000
with (OUT / 'approach_6_base.pkl').open('rb') as handle:
    reloaded_base = pickle.load(handle)['model']
assert np.array_equal(base_predictions(reloaded_base, forecast)[1],
                      forecast.base_ticket_prediction.to_numpy())
reloaded_corrector = CatBoostRegressor()
reloaded_corrector.load_model(str(OUT / 'approach_6_residual.cbm'))
assert np.allclose(reloaded_corrector.predict(forecast[selected_features]),
                   forecast.residual_prediction.to_numpy())

test_audit = forecast[['id', *KEY, 'city_name', 'date_show', 'horizon', 'scale',
                       'base_normalized_prediction', 'base_ticket_prediction',
                       'residual_prediction', 'prediction']].copy()
test_audit.to_csv(OUT / 'test_predictions.csv', index=False)
submission = sample[['id']].merge(forecast[['id', 'prediction']].rename(
    columns={'prediction': 'total_ticket'}), on='id', how='left',
    sort=False, validate='one_to_one')
assert list(submission.columns) == ['id', 'total_ticket']
assert len(submission) == len(sample) == len(test) == 72611
assert submission.id.equals(sample.id) and submission.id.is_unique
assert submission.total_ticket.notna().all()
assert np.isfinite(submission.total_ticket.to_numpy(dtype=float)).all()
assert submission.total_ticket.ge(0).all()
submission['total_ticket'] = submission.total_ticket.astype('int64')
submission_path = OUT / 'approach_6_submission.csv'
submission.to_csv(submission_path, index=False)
saved = pd.read_csv(submission_path)
assert saved.equals(submission)
print('Submission:', submission_path, len(submission), 'rows')

# %%
importance = pd.DataFrame({'feature': selected_features,
                           'importance': final_corrector.get_feature_importance(
                               type='PredictionValuesChange')}).sort_values('importance', ascending=False)
importance.to_csv(OUT / 'feature_importance.csv', index=False)
print('Top residual features:\n', importance.head(12).round(3).to_string(index=False))
summary = {
    'seed': SEED, 'python': platform.python_version(),
    'versions': {name: version(name) for name in ['numpy', 'pandas', 'scikit-learn', 'catboost']},
    'base_parameters': BASE_PARAMS, 'residual_parameters': RESIDUAL_PARAMS,
    'base_features': BASE_FEATURES, 'residual_B_features': RESIDUAL_B_FEATURES,
    'residual_C_features': RESIDUAL_C_FEATURES,
    'historical_rows': len(historical), 'inner_oof_rows': len(inner_oof),
    'outer_oof_rows': len(outer_oof), 'approach_0_original_holdout_mase': original_holdout_mase,
    'selected_feature_set': selected_feature_set,
    'selected_alpha': selected_alpha, 'base_oof_mase': base_score,
    'selected_oof_mase': float(ablation.loc[ablation.approach.eq('D_selected'), 'pooled_mase'].iloc[0]),
    'ablation': ablation.to_dict('records'),
    'alpha_search': alpha_search.to_dict('records'),
    'top_residual_features': importance.head(12).to_dict('records'),
    'submission_rows': len(submission),
    'input_sha256': {f'{name}.csv': hashlib.sha256((DATA / f'{name}.csv').read_bytes()).hexdigest()
                     for name in ['train', 'test_history', 'test', 'sample_submission',
                                  'movies', 'holidays', 'ticket_prices']},
}
(OUT / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
