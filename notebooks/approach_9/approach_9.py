# %% [markdown]
# # Approach 9 — Time-Aware Mixture of Experts
#
# Source companion to the fully expanded notebook. Run from anywhere within
# the repository after installing this folder's requirements. All files this
# experiment creates stay under notebooks/approach_9/artifacts/.
#
# Earlier experiments: Approach 0 HGB reached 0.909230 on one late local
# holdout and 0.54384 publicly. Approach 3 CatBoost scored 0.814542 on three
# grouped local folds and approximately 0.7 publicly. Approach 6's residual
# correction selected alpha zero and reproduced Approach 0. Approaches 1, 2,
# and 4 are placeholders. Those local scores use different splits; this
# notebook re-evaluates the Approach 0 model on the same folds as every expert.

# %%
from pathlib import Path
from importlib.metadata import version
import hashlib
import itertools
import json
import os
import pickle
import platform

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, RobustScaler

SEED = 2026
np.random.seed(SEED)
ROOT = next((p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
             if (p / 'dataset' / 'train.csv').is_file()), None)
assert ROOT is not None, 'Run from within the project repository.'
DATA = ROOT / 'dataset'
OUT = ROOT / 'notebooks' / 'approach_9' / 'artifacts'
OUT.mkdir(parents=True, exist_ok=True)
KEY = ['movie_title', 'cinema_ids']

train = pd.read_csv(DATA / 'train.csv', parse_dates=['date_show'], dtype={'cinema_ids': str})
test_history = pd.read_csv(DATA / 'test_history.csv', parse_dates=['date_show'], dtype={'cinema_ids': str})
test = pd.read_csv(DATA / 'test.csv', parse_dates=['date_show'], dtype={'cinema_ids': str})
sample = pd.read_csv(DATA / 'sample_submission.csv')
movies = pd.read_csv(DATA / 'movies.csv')
holidays = pd.read_csv(DATA / 'holidays.csv', parse_dates=['date'])
prices = pd.read_csv(DATA / 'ticket_prices.csv')
for name, table in [('train', train), ('test_history', test_history), ('test', test),
                    ('sample_submission', sample), ('movies', movies),
                    ('holidays', holidays), ('ticket_prices', prices)]:
    print(f'{name}: {len(table):,} rows; {int(table.isna().sum().sum()):,} missing cells')
assert not train.duplicated(KEY + ['date_show']).any()
assert not test_history.duplicated(KEY + ['date_show']).any()
assert test.id.is_unique and sample.id.is_unique and set(test.id) == set(sample.id)
assert test.groupby(KEY).size().eq(7).all()
assert train.total_ticket.ge(0).all() and test_history.total_ticket.ge(0).all()
assert not holidays.date.duplicated().any()
assert not prices.duplicated(['city_name', 'price_day']).any()

def film_key(values):
    return (values.fillna('').astype(str).str.upper().str.strip()
            .str.replace(r'\s*\((?:IMAX\s+)?(?:2D|3D)\)\s*$', '', regex=True)
            .str.replace(r'\s+', ' ', regex=True).str.strip())

metadata = movies[['original_title', 'genre', 'age_rating']].copy()
metadata['film_group'] = film_key(metadata.original_title)
assert metadata.film_group.is_unique

# %% [markdown]
# ## Episode construction and feature audit
#
# D1 is the first recorded date of each exact historical title across all
# cinemas. Historical pairs must appear at least once on D1–D3; truly absent
# transaction dates are filled with zero. D10 must lie within train.csv.
# Test D1 comes from test.csv's D4 date minus three days; the test pair set is
# fixed by test.csv. Format variants share validation groups but retain their
# exact title when constructing episodes. No D4–D10 sale, occupancy, or show
# data enters any input feature. Historical data start on 1 April 2025, so
# titles already running then may have an approximate D1.

# %%
def build_pairs(history, origins, requested_pairs=None):
    origin_table = origins.rename('d1').rename_axis('movie_title').reset_index()
    observed = history.merge(origin_table, on='movie_title', validate='many_to_one')
    observed['day'] = (observed.date_show - observed.d1).dt.days + 1
    observed = observed.loc[observed.day.between(1, 3)].copy()
    assert (observed.date_show <= observed.d1 + pd.Timedelta(days=2)).all()
    assert not observed.duplicated(KEY + ['day']).any()
    if requested_pairs is None:
        pairs = observed.sort_values('date_show').drop_duplicates(KEY)[KEY + ['city_name']]
    else:
        pairs = requested_pairs[KEY + ['city_name']].drop_duplicates(KEY)
    pair = pairs.merge(origin_table, on='movie_title', how='left', validate='many_to_one')
    assert pair.d1.notna().all()
    count = observed.groupby(KEY).size().rename('observed_days').reset_index()
    pair = pair.merge(count, on=KEY, how='left', validate='one_to_one')
    assert pair.observed_days.notna().all()
    for d in (1, 2, 3):
        daily = observed.loc[observed.day.eq(d), KEY + ['total_ticket', 'occupation_rate', 'total_show']]
        daily = daily.rename(columns={'total_ticket': f'ticket_d{d}',
                                      'occupation_rate': f'occupancy_d{d}',
                                      'total_show': f'shows_d{d}'})
        pair = pair.merge(daily, on=KEY, how='left', validate='one_to_one')
    lag_cols = [f'{prefix}_d{d}' for prefix in ['ticket', 'occupancy', 'shows'] for d in (1, 2, 3)]
    pair[lag_cols] = pair[lag_cols].fillna(0)
    ts = pair[[f'ticket_d{d}' for d in (1, 2, 3)]]
    pair['ticket_sum_3d'] = ts.sum(axis=1)
    pair['ticket_mean_3d'] = ts.mean(axis=1)
    pair['ticket_max_3d'] = ts.max(axis=1)
    pair['ticket_min_3d'] = ts.min(axis=1)
    pair['diff_21'] = pair.ticket_d2 - pair.ticket_d1
    pair['diff_32'] = pair.ticket_d3 - pair.ticket_d2
    pair['ratio_21'] = (pair.ticket_d2 + 1) / (pair.ticket_d1 + 1)
    pair['ratio_32'] = (pair.ticket_d3 + 1) / (pair.ticket_d2 + 1)
    pair['ratio_d3_d1'] = (pair.ticket_d3 + 1) / (pair.ticket_d1 + 1)
    pair['slope_3d'] = (pair.ticket_d3 - pair.ticket_d1) / 2
    pair['acceleration'] = pair.diff_32 - pair.diff_21
    pair['opening_zero_count'] = ts.eq(0).sum(axis=1)
    pair['scale'] = pair.ticket_mean_3d.clip(lower=1)
    for d in (1, 2, 3):
        pair[f'ticket_per_show_d{d}'] = pair[f'ticket_d{d}'] / pair[f'shows_d{d}'].clip(lower=1)
        pair[f'ticket_per_occupancy_d{d}'] = pair[f'ticket_d{d}'] / (pair[f'occupancy_d{d}'] + 1)

    # All observed opening cinemas contribute movie and city context, even
    # when the requested test target pairs are a subset of history pairs.
    for field, agg, prefix in [('total_ticket', 'sum', 'movie_ticket'),
                               ('total_show', 'sum', 'movie_show'),
                               ('occupation_rate', 'mean', 'movie_occupancy'),
                               ('cinema_ids', 'nunique', 'active_cinemas'),
                               ('city_name', 'nunique', 'active_cities')]:
        wide = (observed.pivot_table(index='movie_title', columns='day', values=field,
                                     aggfunc=agg, fill_value=0)
                .reindex(columns=[1, 2, 3], fill_value=0))
        wide.columns = [f'{prefix}_d{d}' for d in (1, 2, 3)]
        pair = pair.merge(wide.reset_index(), on='movie_title', validate='many_to_one')
    city = (observed.pivot_table(index=['movie_title', 'city_name'], columns='day',
                                 values='total_ticket', aggfunc='sum', fill_value=0)
            .reindex(columns=[1, 2, 3], fill_value=0))
    city.columns = [f'city_ticket_d{d}' for d in (1, 2, 3)]
    pair = pair.merge(city.reset_index(), on=['movie_title', 'city_name'],
                      how='left', validate='many_to_one')
    city_cols = [f'city_ticket_d{d}' for d in (1, 2, 3)]
    pair[city_cols] = pair[city_cols].fillna(0)
    pair['movie_ticket_sum_3d'] = pair[[f'movie_ticket_d{d}' for d in (1, 2, 3)]].sum(axis=1)
    pair['movie_ticket_slope'] = pair.movie_ticket_d3 - pair.movie_ticket_d1
    pair['movie_ticket_ratio_21'] = (pair.movie_ticket_d2 + 1) / (pair.movie_ticket_d1 + 1)
    pair['movie_ticket_ratio_32'] = (pair.movie_ticket_d3 + 1) / (pair.movie_ticket_d2 + 1)
    for d in (1, 2, 3):
        denom = pair[f'movie_ticket_d{d}'].clip(lower=1)
        pair[f'cinema_share_movie_d{d}'] = pair[f'ticket_d{d}'] / denom
        pair[f'city_share_movie_d{d}'] = pair[f'city_ticket_d{d}'] / denom
    pair['share_mean'] = pair[[f'cinema_share_movie_d{d}' for d in (1, 2, 3)]].mean(axis=1)
    pair['share_last'] = pair.cinema_share_movie_d3
    pair['share_trend'] = pair.cinema_share_movie_d3 - pair.cinema_share_movie_d1
    pair['film_group'] = film_key(pair.movie_title)
    pair = pair.merge(metadata[['film_group', 'genre', 'age_rating']], on='film_group',
                      how='left', validate='many_to_one')
    return pair

origins = train.groupby('movie_title').date_show.min()
last_train_date = train.date_show.max()
eligible_origins = origins[origins + pd.Timedelta(days=9) <= last_train_date]
historical_pairs = build_pairs(train, eligible_origins)
historical = historical_pairs.merge(pd.DataFrame({'horizon': range(1, 8)}), how='cross')
historical['date_show'] = historical.d1 + pd.to_timedelta(historical.horizon + 2, unit='D')
historical = historical.merge(train[KEY + ['date_show', 'total_ticket']],
                              on=KEY + ['date_show'], how='left', validate='one_to_one')
historical['total_ticket'] = historical.total_ticket.fillna(0)
test_origins = test.groupby('movie_title').date_show.min() - pd.Timedelta(days=3)
forecast_pairs = build_pairs(test_history, test_origins, test)
forecast = test.merge(forecast_pairs.drop(columns='city_name'), on=KEY, how='left',
                      validate='many_to_one', sort=False)
forecast['horizon'] = (forecast.date_show - forecast.d1).dt.days - 2
assert forecast.horizon.between(1, 7).all()
assert len(historical) == 35959 and len(forecast) == len(test) == 72611

def add_calendar(rows):
    result = rows.copy()
    calendar = holidays.rename(columns={'date': 'date_show'})[
        ['date_show', 'day_tipe', 'holiday_tipe', 'holiday_name']]
    result = result.merge(calendar, on='date_show', how='left', validate='many_to_one', sort=False)
    result['target_weekday'] = result.date_show.dt.dayofweek
    result['target_day_of_month'] = result.date_show.dt.day
    result['target_month'] = result.date_show.dt.month
    result['target_friday'] = result.target_weekday.eq(4).astype(int)
    result['target_weekend'] = result.target_weekday.ge(5).astype(int)
    result['target_holiday'] = result.holiday_tipe.eq('holiday').astype(int)
    result['opening_weekday'] = result.d1.dt.dayofweek
    result['price_day'] = np.select([result.target_friday.eq(1), result.target_weekend.eq(1)],
                                    ['Friday', 'Weekend'], default='Weekday')
    result = result.merge(prices.rename(columns={'ceil': 'ticket_price_ceiling'}),
                          on=['city_name', 'price_day'], how='left',
                          validate='many_to_one', sort=False)
    result['ticket_price_ceiling'] = result.ticket_price_ceiling.fillna(prices.ceil.median())
    result['holiday_name'] = result.holiday_name.fillna('NONE').astype(str)
    result['holiday_tipe'] = result.holiday_tipe.fillna('UNKNOWN').astype(str)
    result['day_tipe'] = result.day_tipe.fillna('UNKNOWN').astype(str)
    return result

historical = add_calendar(historical)
forecast = add_calendar(forecast)
for frame in [historical, forecast]:
    for col in ['genre', 'age_rating']:
        frame[col] = frame[col].fillna('UNKNOWN').astype(str)
historical = historical.sort_values(['d1', 'movie_title', 'cinema_ids', 'horizon']).reset_index(drop=True)
historical['row_id'] = np.arange(len(historical))
assert historical.groupby(KEY).size().eq(7).all()
assert forecast.id.is_unique

# Exact Approach 0 numeric inputs, model, target, clipping, and rounding.
for frame in [historical, forecast]:
    frame['ticket_change'] = frame.ticket_d3 - frame.ticket_d1
BASE_FEATURES = ([f'{f}_d{d}' for f in ['ticket', 'occupancy', 'shows'] for d in (1, 2, 3)]
                 + ['ticket_mean_3d', 'ticket_change', 'horizon', 'target_weekday',
                    'target_holiday', 'ticket_price_ceiling'])
BASE_PARAMS = dict(loss='absolute_error', max_iter=120, max_leaf_nodes=15,
                   min_samples_leaf=40, learning_rate=0.08,
                   early_stopping=False, random_state=SEED)

PAIR_NUM = ([f'{prefix}_d{d}' for prefix in ['ticket', 'occupancy', 'shows'] for d in (1, 2, 3)]
            + ['observed_days', 'ticket_sum_3d', 'ticket_mean_3d', 'ticket_max_3d',
               'ticket_min_3d', 'diff_21', 'diff_32', 'ratio_21', 'ratio_32',
               'ratio_d3_d1', 'slope_3d', 'acceleration', 'opening_zero_count',
               'scale', 'ticket_change']
            + [f'ticket_per_show_d{d}' for d in (1, 2, 3)]
            + [f'ticket_per_occupancy_d{d}' for d in (1, 2, 3)])
MOVIE_NUM = ([f'{prefix}_d{d}' for prefix in ['movie_ticket', 'movie_show',
                                             'movie_occupancy', 'active_cinemas',
                                             'active_cities'] for d in (1, 2, 3)]
             + ['movie_ticket_sum_3d', 'movie_ticket_slope',
                'movie_ticket_ratio_21', 'movie_ticket_ratio_32']
             + [f'{prefix}_d{d}' for prefix in ['cinema_share_movie',
                                               'city_share_movie'] for d in (1, 2, 3)]
             + ['share_mean', 'share_last', 'share_trend'])
CAL_NUM = ['horizon', 'target_weekday', 'target_day_of_month', 'target_month',
           'target_friday', 'target_weekend', 'target_holiday',
           'opening_weekday', 'ticket_price_ceiling']
CAT_RAW = ['cinema_ids', 'city_name', 'genre', 'age_rating',
           'holiday_tipe', 'day_tipe', 'holiday_name']
for col in CAT_RAW:
    values = pd.concat([historical[col].astype(str), forecast[col].astype(str)]).drop_duplicates()
    mapping = {value: i for i, value in enumerate(sorted(values))}
    for frame in [historical, forecast]:
        frame[f'{col}_code'] = frame[col].astype(str).map(mapping).astype('int32')
CAT_CODES = [f'{col}_code' for col in CAT_RAW]
A_FEATURES = list(dict.fromkeys(PAIR_NUM + MOVIE_NUM + CAL_NUM + CAT_CODES))
assert len(A_FEATURES) == len(set(A_FEATURES))
assert not set(A_FEATURES) & {'movie_title', 'total_ticket', 'film_group', 'director', 'casts'}
assert historical[A_FEATURES].notna().all().all() and forecast[A_FEATURES].notna().all().all()
assert np.isfinite(historical[A_FEATURES].to_numpy(dtype=float)).all()
assert np.isfinite(forecast[A_FEATURES].to_numpy(dtype=float)).all()
print('Historical titles/pairs/target rows:', len(eligible_origins), len(historical_pairs), len(historical))
print('Test titles/pairs/target rows:', len(test_origins), len(forecast_pairs), len(forecast))
print('Complete D1-D3 pair fraction: historical', round(historical_pairs.observed_days.eq(3).mean(), 4),
      'test', round(forecast_pairs.observed_days.eq(3).mean(), 4))

# %% [markdown]
# ## Five chronological folds and test-coverage audit
#
# Validation films are later than the fitting films. A fitting film is allowed
# only when all its D4–D10 labels precede the fold cutoff. Standard and format
# variants share a film_group. We report unweighted official MASE. Selection
# also uses a clearly labeled diagnostic weighted to the observed 1/2/3-day
# coverage of test_history; this addresses the 34.9% versus 91.1% complete
# opening mismatch without looking at any test labels.

# %%
group_dates = historical.groupby('film_group').agg(first_d1=('d1', 'min'),
                                                   last_target=('date_show', 'max'))
FOLD_STARTS = pd.to_datetime(['2025-05-15', '2025-06-01', '2025-06-15',
                              '2025-07-15', '2025-08-15'])
FOLD_ENDS = list(FOLD_STARTS[1:]) + [last_train_date + pd.Timedelta(days=1)]
FOLDS = []
for fold, (start, end) in enumerate(zip(FOLD_STARTS, FOLD_ENDS), 1):
    fit_groups = set(group_dates.index[group_dates.last_target < start])
    val_groups = set(group_dates.index[group_dates.first_d1.ge(start) &
                                       group_dates.first_d1.lt(end)])
    fit = historical.loc[historical.film_group.isin(fit_groups)].copy()
    valid = historical.loc[historical.film_group.isin(val_groups)].copy()
    assert len(fit) and len(valid) and not (fit_groups & val_groups)
    assert fit.date_show.max() < valid.d1.min()
    FOLDS.append((fold, start, fit, valid))
    print(f'Fold {fold}: {len(fit_groups)} prior films, {len(val_groups)} validation films, '
          f'{len(valid):,} target rows')

historical_coverage = historical_pairs.observed_days.value_counts(normalize=True)
test_coverage = forecast_pairs.observed_days.value_counts(normalize=True)
coverage_weights = {int(days): float(test_coverage.get(days, 0) / historical_coverage[days])
                    for days in historical_coverage.index}
print('Coverage weights (1/2/3 observed days):', coverage_weights)

def ticket_from_norm(prediction, scale, round_tickets=False):
    ticket = np.maximum(np.asarray(prediction, dtype=float), 0) * np.asarray(scale, dtype=float)
    return np.rint(ticket) if round_tickets else ticket

def official_mase(actual, prediction, scale, weights=None):
    error = np.abs(np.asarray(actual) - np.asarray(prediction)) / np.asarray(scale)
    return float(np.mean(error) if weights is None else np.average(error, weights=weights))

def score_norm(rows, prediction, test_matched=False):
    weights = rows.observed_days.map(coverage_weights).to_numpy() if test_matched else None
    return official_mase(rows.total_ticket, ticket_from_norm(prediction, rows.scale),
                         rows.scale, weights=weights)

def inner_chrono_split(rows):
    dates = rows.groupby('film_group').agg(first=('d1', 'min'), last=('date_show', 'max'))
    ordered = dates.sort_values('first')
    cutoff = ordered['first'].iloc[max(1, int(len(ordered) * .78))]
    older = set(dates.index[dates['last'] < cutoff])
    newer = set(dates.index[dates['first'] >= cutoff])
    left = rows.loc[rows.film_group.isin(older)]
    right = rows.loc[rows.film_group.isin(newer)]
    assert not (older & newer)
    if len(left) and len(right):
        assert left.date_show.max() < right.d1.min()
    return left, right

def fit_base(rows):
    model = HistGradientBoostingRegressor(**BASE_PARAMS)
    model.fit(rows[BASE_FEATURES], rows.total_ticket / rows.scale)
    return model

# Parity with Approach 0's original validation confirms the renamed columns
# and extra context have not silently changed its training case construction.
movie_order = eligible_origins.sort_values(kind='stable')
original_cutoff = movie_order.iloc[int(len(movie_order) * .8)]
fit_titles = set(movie_order[movie_order + pd.Timedelta(days=9) < original_cutoff].index)
val_titles = set(movie_order[movie_order >= original_cutoff].index)
original_fit = historical.loc[historical.movie_title.isin(fit_titles)]
original_val = historical.loc[historical.movie_title.isin(val_titles)]
original_base = fit_base(original_fit)
original_prediction = ticket_from_norm(original_base.predict(original_val[BASE_FEATURES]),
                                       original_val.scale, round_tickets=True)
original_score = official_mase(original_val.total_ticket, original_prediction, original_val.scale)
print(f'Approach 0 original holdout parity: {original_score:.6f} on {len(original_val):,} rows')
assert abs(original_score - .9092296224988977) < 1e-4
del original_base

# %% [markdown]
# ## Expert A: seven direct LightGBM models
#
# Fit the normalized MAE target separately for each horizon. Compare three
# small, predeclared configurations: moderate leaves on all pairs, larger
# leaves on all pairs, and moderate leaves trained on complete opening pairs.
# Within each fitting window, choose tree count by an earlier chronological
# holdout and then refit on all eligible fitting films. Outer-fold outcomes
# are used only for the configuration comparison.

# %%
A_CONFIGS = [
    dict(name='all15', min_observed=1, num_leaves=15, min_child_samples=40),
    dict(name='all31', min_observed=1, num_leaves=31, min_child_samples=60),
    dict(name='complete15', min_observed=3, num_leaves=15, min_child_samples=20),
]
def make_lgb_reg(params, n_estimators=400):
    return lgb.LGBMRegressor(objective='regression_l1', n_estimators=n_estimators,
                             learning_rate=.045, num_leaves=params['num_leaves'],
                             min_child_samples=params['min_child_samples'],
                             colsample_bytree=.85, subsample=.9, subsample_freq=1,
                             reg_alpha=.05, reg_lambda=2.0, max_bin=127,
                             random_state=SEED, n_jobs=4, verbosity=-1)

def fit_reg_with_early_stop(rows, features, target, params, categorical=()):
    older, newer = inner_chrono_split(rows)
    best_iter = 180
    if len(older) >= 60 and len(newer) >= 20:
        probe = make_lgb_reg(params)
        probe.fit(older[features], target.loc[older.index],
                  eval_set=[(newer[features], target.loc[newer.index])],
                  eval_metric='l1', categorical_feature=list(categorical),
                  callbacks=[lgb.early_stopping(30, verbose=False)])
        best_iter = max(30, int(probe.best_iteration_ or 180))
    model = make_lgb_reg(params, n_estimators=best_iter)
    model.fit(rows[features], target, categorical_feature=list(categorical))
    return model, best_iter

def fit_a_models(fit, config):
    available = fit.loc[fit.observed_days.ge(config['min_observed'])]
    models, iterations = {}, {}
    for h in range(1, 8):
        subset = available.loc[available.horizon.eq(h)]
        target = subset.total_ticket / subset.scale
        models[h], iterations[h] = fit_reg_with_early_stop(
            subset, A_FEATURES, target, config, categorical=CAT_CODES)
    return models, iterations

def predict_a(models, rows):
    result = np.empty(len(rows), dtype=float)
    for h, model in models.items():
        mask = rows.horizon.to_numpy() == h
        if mask.any():
            result[mask] = model.predict(rows.loc[mask, A_FEATURES])
    return np.maximum(result, 0)

# %% [markdown]
# ## Expert B: movie total, then cinema allocation
#
# The movie model forecasts target tickets summed over the eligible pair
# universe for each exact title and horizon. Its scale is the sum of those
# pairs' opening ticket means, keeping training and test universes aligned.
# Cinema allocation compares D3 shares, weighted three-day shares, and a
# learned share model. Shares are nonnegative and sum to one over the eligible
# target pairs of each title and horizon. All share inputs are D1–D3 or known
# target-calendar information.

# %%
B_MOVIE_FEATURES = ([f'{p}_d{d}' for p in ['movie_ticket', 'movie_show',
                                           'movie_occupancy', 'active_cinemas',
                                           'active_cities'] for d in (1, 2, 3)]
                    + ['movie_ticket_sum_3d', 'movie_ticket_slope',
                       'movie_ticket_ratio_21', 'movie_ticket_ratio_32',
                       'movie_pair_scale', 'selected_cinemas', 'horizon',
                       'target_weekday', 'target_day_of_month', 'target_month',
                       'target_friday', 'target_weekend', 'target_holiday',
                       'opening_weekday', 'genre_code', 'age_rating_code'])
B_MOVIE_CAT = ['genre_code', 'age_rating_code']
B_SHARE_FEATURES = ([f'{p}_d{d}' for p in ['cinema_share_movie', 'city_share_movie']
                     for d in (1, 2, 3)]
                    + ['share_mean', 'share_last', 'share_trend',
                       'ticket_d1', 'ticket_d2', 'ticket_d3', 'observed_days',
                       'scale', 'horizon', 'target_weekday', 'target_holiday',
                       'ticket_price_ceiling', 'cinema_ids_code', 'city_name_code'])
B_SHARE_CAT = ['cinema_ids_code', 'city_name_code']
B_MOVIE_PARAMS = dict(num_leaves=7, min_child_samples=8)
B_SHARE_PARAMS = dict(num_leaves=15, min_child_samples=45)

def movie_table(rows, labeled):
    pair_opening = (rows.loc[rows.horizon.eq(1)]
                    .groupby('movie_title').agg(opening_sum=('ticket_sum_3d', 'sum'),
                                                selected_cinemas=('cinema_ids', 'nunique'))
                    .reset_index())
    pair_opening['movie_pair_scale'] = (pair_opening.opening_sum / 3).clip(lower=1)
    first = rows[['movie_title', 'horizon', 'film_group', 'd1', 'date_show',
                  *[c for c in B_MOVIE_FEATURES if c not in
                    {'movie_pair_scale', 'selected_cinemas', 'horizon'}]]]
    first = first.drop_duplicates(['movie_title', 'horizon'])
    result = first.merge(pair_opening[['movie_title', 'movie_pair_scale', 'selected_cinemas']],
                         on='movie_title', validate='many_to_one')
    if labeled:
        actual = rows.groupby(['movie_title', 'horizon'], as_index=False).total_ticket.sum()
        result = result.merge(actual, on=['movie_title', 'horizon'], validate='one_to_one')
    return result

def fit_b_movie(fit):
    movie = movie_table(fit, labeled=True)
    models, iterations = {}, {}
    for h in range(1, 8):
        subset = movie.loc[movie.horizon.eq(h)]
        target = subset.total_ticket / subset.movie_pair_scale
        models[h], iterations[h] = fit_reg_with_early_stop(
            subset, B_MOVIE_FEATURES, target, B_MOVIE_PARAMS,
            categorical=B_MOVIE_CAT)
    return models, iterations

def predict_b_movie(models, rows):
    movie = movie_table(rows, labeled=False)
    estimate = np.empty(len(movie), dtype=float)
    for h, model in models.items():
        mask = movie.horizon.to_numpy() == h
        estimate[mask] = model.predict(movie.loc[mask, B_MOVIE_FEATURES])
    movie['predicted_movie_tickets'] = np.maximum(estimate, 0) * movie.movie_pair_scale
    aligned = rows[['movie_title', 'horizon']].merge(
        movie[['movie_title', 'horizon', 'predicted_movie_tickets']],
        on=['movie_title', 'horizon'], how='left', sort=False, validate='many_to_one')
    assert len(aligned) == len(rows) and aligned.predicted_movie_tickets.notna().all()
    return aligned.predicted_movie_tickets.to_numpy()

def normalize_group_share(rows, raw, fallback=None):
    x = pd.DataFrame({'movie_title': rows.movie_title.to_numpy(),
                      'horizon': rows.horizon.to_numpy(),
                      'value': np.maximum(np.asarray(raw, dtype=float), 0)})
    total = x.groupby(['movie_title', 'horizon']).value.transform('sum').to_numpy()
    count = x.groupby(['movie_title', 'horizon']).value.transform('size').to_numpy()
    share = np.divide(x.value.to_numpy(), total, out=np.zeros(len(x)), where=total > 0)
    if fallback is not None:
        fallback = np.asarray(fallback, dtype=float)
        share = np.where(total > 0, share, fallback)
    else:
        share = np.where(total > 0, share, 1 / count)
    assert np.isfinite(share).all() and (share >= 0).all()
    return share

def opening_share_candidates(rows):
    weighted_open = .2 * rows.ticket_d1 + .3 * rows.ticket_d2 + .5 * rows.ticket_d3
    weighted = normalize_group_share(rows, weighted_open)
    d3 = normalize_group_share(rows, rows.ticket_d3, fallback=weighted)
    return {'d3': d3, 'weighted': weighted}

def fit_b_share(fit):
    total = fit.groupby(['movie_title', 'horizon']).total_ticket.transform('sum')
    target = (fit.total_ticket / total.clip(lower=1)).astype(float)
    return fit_reg_with_early_stop(fit, B_SHARE_FEATURES, target,
                                   B_SHARE_PARAMS, categorical=B_SHARE_CAT)

def predict_b_shares(model, rows):
    choices = opening_share_candidates(rows)
    choices['learned'] = normalize_group_share(
        rows, model.predict(rows[B_SHARE_FEATURES]), fallback=choices['weighted'])
    return choices

def b_pair_norm(rows, movie_tickets, shares):
    return np.maximum(movie_tickets * shares / rows.scale.to_numpy(), 0)

# %% [markdown]
# ## Expert C: past-film analog trajectories
#
# Fit a robust scaler and nearest-neighbor index on fitting pairs only.
# Neighbor outcomes form seven-day normalized trajectories. For each later
# film, compare k = 5, 10, 20, 30 and distance-weighted mean versus median.
# Validation and test queries never retrieve a film from their own period or
# the future. Film variants stay together in the chronological folds.

# %%
ANALOG_K = [5, 10, 20, 30]
ANALOG_CATEGORICAL = ['city_name', 'genre', 'age_rating', 'cinema_ids']
ANALOG_NUMERIC = ['norm_d1', 'norm_d2', 'norm_d3', 'norm_diff_21',
                  'norm_diff_32', 'norm_acceleration', 'ratio_21', 'ratio_32',
                  'occupancy_d1', 'occupancy_d2', 'occupancy_d3',
                  'shows_d1_log', 'shows_d2_log', 'shows_d3_log',
                  'movie_opening_log', 'scale_log', 'share_mean', 'share_last',
                  'share_trend', 'city_share_movie_d3', 'observed_days',
                  'opening_weekday']

def analog_pairs(rows):
    pair = rows.loc[rows.horizon.eq(1)].copy()
    for d in (1, 2, 3):
        pair[f'norm_d{d}'] = pair[f'ticket_d{d}'] / pair.scale
        pair[f'shows_d{d}_log'] = np.log1p(pair[f'shows_d{d}'])
    pair['norm_diff_21'] = pair.diff_21 / pair.scale
    pair['norm_diff_32'] = pair.diff_32 / pair.scale
    pair['norm_acceleration'] = pair.acceleration / pair.scale
    pair['movie_opening_log'] = np.log1p(pair.movie_ticket_sum_3d)
    pair['scale_log'] = np.log1p(pair.scale)
    pair[['ratio_21', 'ratio_32']] = pair[['ratio_21', 'ratio_32']].clip(upper=20)
    assert pair[ANALOG_NUMERIC].notna().all().all()
    return pair

def analog_matrix(train_pairs, query_pairs):
    scaler = RobustScaler(quantile_range=(15, 85))
    train_num = np.clip(scaler.fit_transform(train_pairs[ANALOG_NUMERIC]), -6, 6)
    query_num = np.clip(scaler.transform(query_pairs[ANALOG_NUMERIC]), -6, 6)
    onehot = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
    train_cat = onehot.fit_transform(train_pairs[ANALOG_CATEGORICAL])
    query_cat = onehot.transform(query_pairs[ANALOG_CATEGORICAL])
    train_x = np.hstack([train_num.astype(np.float32), .6 * train_cat])
    query_x = np.hstack([query_num.astype(np.float32), .6 * query_cat])
    return train_x, query_x, scaler, onehot

def historical_curves(rows, pairs):
    wide = rows.pivot(index=KEY, columns='horizon', values='total_ticket')
    matrix = wide.reindex(pd.MultiIndex.from_frame(pairs[KEY])).reindex(columns=range(1, 8))
    assert matrix.notna().all().all()
    return matrix.to_numpy() / pairs.scale.to_numpy()[:, None]

def weighted_trajectory_median(values, weights):
    order = np.argsort(values, axis=1)
    sorted_values = np.take_along_axis(values, order, axis=1)
    repeated_weights = np.broadcast_to(weights[:, :, None], values.shape)
    sorted_weights = np.take_along_axis(repeated_weights, order, axis=1)
    cumulative = np.cumsum(sorted_weights, axis=1)
    halfway = sorted_weights.sum(axis=1)[:, None, :] / 2
    index = (cumulative >= halfway).argmax(axis=1)
    return np.take_along_axis(sorted_values, index[:, None, :], axis=1)[:, 0, :]

def align_curves(pairs, rows, curves):
    long = pairs[KEY].loc[pairs.index.repeat(7)].reset_index(drop=True)
    long['horizon'] = np.tile(np.arange(1, 8), len(pairs))
    long['forecast_normalized'] = curves.reshape(-1)
    aligned = rows[KEY + ['horizon']].merge(long, on=KEY + ['horizon'],
                                            how='left', sort=False, validate='one_to_one')
    assert len(aligned) == len(rows) and aligned.forecast_normalized.notna().all()
    return aligned.forecast_normalized.to_numpy()

def analog_candidates(fit, valid):
    fit_pair = analog_pairs(fit).reset_index(drop=True)
    val_pair = analog_pairs(valid).reset_index(drop=True)
    fit_x, val_x, scaler, onehot = analog_matrix(fit_pair, val_pair)
    curve = historical_curves(fit, fit_pair)
    kmax = min(max(ANALOG_K), len(fit_pair))
    near = NearestNeighbors(n_neighbors=kmax, metric='euclidean', algorithm='auto', n_jobs=4)
    near.fit(fit_x)
    distances, indices = near.kneighbors(val_x)
    outputs = {}
    for k in ANALOG_K:
        kk = min(k, kmax)
        neighbor_curves = curve[indices[:, :kk], :]
        weights = 1 / (distances[:, :kk] + .25)
        mean = (neighbor_curves * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1)[:, None]
        median = weighted_trajectory_median(neighbor_curves, weights)
        outputs[f'k{k}_mean'] = align_curves(val_pair, valid, np.maximum(mean, 0))
        outputs[f'k{k}_median'] = align_curves(val_pair, valid, np.maximum(median, 0))
    return outputs, dict(median_nearest_distance=float(np.median(distances[:, 0])),
                         fit_pairs=len(fit_pair), query_pairs=len(val_pair))

# %% [markdown]
# ## OOF predictions for every expert and a zero classifier
#
# Every predicted row belongs to a held-out later film group. The zero
# classifier is only a candidate gate: probability times regression is not
# used because the competition is scored by absolute error.

# %%
def fit_zero_classifier(fit):
    params = dict(objective='binary', n_estimators=220, learning_rate=.05,
                  num_leaves=15, min_child_samples=45, colsample_bytree=.85,
                  subsample=.9, subsample_freq=1, reg_lambda=2,
                  random_state=SEED, n_jobs=4, verbosity=-1)
    older, newer = inner_chrono_split(fit)
    best_iter = 150
    if len(older) >= 100 and len(newer) >= 50:
        probe = lgb.LGBMClassifier(**params)
        probe.fit(older[A_FEATURES], older.total_ticket.gt(0).astype(int),
                  eval_set=[(newer[A_FEATURES], newer.total_ticket.gt(0).astype(int))],
                  eval_metric='binary_logloss', categorical_feature=CAT_CODES,
                  callbacks=[lgb.early_stopping(25, verbose=False)])
        best_iter = max(30, int(probe.best_iteration_ or 150))
    params['n_estimators'] = best_iter
    model = lgb.LGBMClassifier(**params)
    model.fit(fit[A_FEATURES], fit.total_ticket.gt(0).astype(int),
              categorical_feature=CAT_CODES)
    return model, best_iter

oof_parts = []
iteration_log = []
for fold, start, fit, valid in FOLDS:
    part = valid[['row_id', *KEY, 'film_group', 'city_name', 'date_show',
                  'horizon', 'scale', 'observed_days', 'total_ticket']].copy()
    part['fold'] = fold
    base = fit_base(fit)
    part['p0'] = (ticket_from_norm(base.predict(valid[BASE_FEATURES]),
                                   valid.scale, round_tickets=True) / valid.scale.to_numpy())
    for config in A_CONFIGS:
        models, its = fit_a_models(fit, config)
        part[f'pA_{config["name"]}'] = predict_a(models, valid)
        iteration_log.append(dict(fold=fold, expert=f'A_{config["name"]}', **{
            f'D{h+3}': its[h] for h in range(1, 8)}))
    movie_models, movie_its = fit_b_movie(fit)
    movie_tickets = predict_b_movie(movie_models, valid)
    share_model, share_iter = fit_b_share(fit)
    for method, share in predict_b_shares(share_model, valid).items():
        part[f'pB_{method}'] = b_pair_norm(valid, movie_tickets, share)
    iteration_log.append(dict(fold=fold, expert='B_movie', **{
        f'D{h+3}': movie_its[h] for h in range(1, 8)}))
    iteration_log.append(dict(fold=fold, expert='B_share', iterations=share_iter))
    analog, diagnostics = analog_candidates(fit, valid)
    for name, prediction in analog.items():
        part[f'pC_{name}'] = prediction
    part['analog_nearest_median_distance'] = diagnostics['median_nearest_distance']
    zero_model, zero_iter = fit_zero_classifier(fit)
    part['p_positive'] = zero_model.predict_proba(valid[A_FEATURES])[:, 1]
    iteration_log.append(dict(fold=fold, expert='zero', iterations=zero_iter))
    assert part.row_id.is_unique and part.filter(regex='^p[0ABC_]|^p_positive$').notna().all().all()
    oof_parts.append(part)
    print(f'Fold {fold} finished: A(all15) {score_norm(valid, part.pA_all15.to_numpy()):.5f}; '
          f'B(weighted) {score_norm(valid, part.pB_weighted.to_numpy()):.5f}; '
          f'C(k10 median) {score_norm(valid, part.pC_k10_median.to_numpy()):.5f}; '
          f'Approach 0 {score_norm(valid, part.p0.to_numpy()):.5f}', flush=True)
oof = pd.concat(oof_parts, ignore_index=True)
assert oof.row_id.is_unique and oof.groupby('film_group').fold.nunique().eq(1).all()
assert np.isfinite(oof.filter(regex='^p').select_dtypes(include=[np.number])).all().all()

historical['scale_bucket'] = pd.cut(historical.scale, [0, 10, 50, 200, np.inf],
                                    labels=['<=10', '10-50', '50-200', '>200'])
zero_rate = (historical.groupby(['horizon', 'scale_bucket'], observed=True)
             .agg(rows=('total_ticket', 'size'), zero_fraction=('total_ticket',
                  lambda x: float(x.eq(0).mean()))).reset_index())
zero_rate['target_day'] = zero_rate.horizon + 3
zero_rate.to_csv(OUT / 'zero_rate_by_horizon_scale.csv', index=False)
pd.DataFrame(iteration_log).to_csv(OUT / 'training_iterations.csv', index=False)
print('OOF rows:', len(oof))

# %% [markdown]
# ## Compare the experts on the same rows
#
# The ordinary score is the official MASE on these reconstructed historical
# episodes. The test-coverage-matched score reweights by the observed-day
# distribution of test_history, with no target information. It is a diagnostic
# for model selection, not an official competition score.

# %%
def evaluate_oof(prediction, rows=oof):
    rows = rows.reset_index(drop=True)
    prediction = np.asarray(prediction, dtype=float)
    overall = score_norm(rows, prediction)
    matched = score_norm(rows, prediction, test_matched=True)
    fold_official, fold_matched = {}, {}
    for fold, group in rows.groupby('fold'):
        at = group.index.to_numpy()
        fold_official[int(fold)] = score_norm(group, prediction[at])
        fold_matched[int(fold)] = score_norm(group, prediction[at], True)
    return dict(oof_mase=overall, test_coverage_mase=matched,
                fold_mean=float(np.mean(list(fold_official.values()))),
                fold_median=float(np.median(list(fold_official.values()))),
                fold_std=float(np.std(list(fold_official.values()), ddof=0)),
                worst_fold=float(max(fold_official.values())),
                fold_scores=fold_official, matched_fold_scores=fold_matched)

base_eval = evaluate_oof(oof.p0.to_numpy())
def candidate_table(prefix):
    records = []
    for col in [c for c in oof.columns if c.startswith(prefix)]:
        result = evaluate_oof(oof[col].to_numpy())
        records.append(dict(candidate=col, **{k: v for k, v in result.items()
                                               if k not in ['fold_scores', 'matched_fold_scores']},
                            improved_folds=sum(result['matched_fold_scores'][f] <
                                               base_eval['matched_fold_scores'][f]
                                               for f in base_eval['matched_fold_scores'])))
    return pd.DataFrame(records).sort_values(['test_coverage_mase', 'fold_std'])

a_candidates = candidate_table('pA_')
b_candidates = candidate_table('pB_')
c_candidates = candidate_table('pC_')
selected_a = a_candidates.iloc[0].candidate
selected_b = b_candidates.iloc[0].candidate
selected_c = c_candidates.iloc[0].candidate
oof['pA'] = oof[selected_a]
oof['pB'] = oof[selected_b]
oof['pC'] = oof[selected_c]
pd.concat([a_candidates, b_candidates, c_candidates]).to_csv(
    OUT / 'expert_candidate_search.csv', index=False)
c_candidates.to_csv(OUT / 'analog_diagnostics.csv', index=False)
print('Selected expert variants:', selected_a, selected_b, selected_c)
print('Approach 0:', base_eval['oof_mase'], 'test-coverage-matched:', base_eval['test_coverage_mase'])
print('Expert A candidates:\n', a_candidates[['candidate', 'oof_mase', 'test_coverage_mase',
                                               'improved_folds']].round(5).to_string(index=False))
print('Expert B candidates:\n', b_candidates[['candidate', 'oof_mase', 'test_coverage_mase',
                                               'improved_folds']].round(5).to_string(index=False))
print('Expert C candidates:\n', c_candidates[['candidate', 'oof_mase', 'test_coverage_mase',
                                               'improved_folds']].round(5).to_string(index=False))

expert_records = []
for name, col in [('Approach 0', 'p0'), ('Expert A', 'pA'),
                  ('Expert B', 'pB'), ('Expert C', 'pC')]:
    report = evaluate_oof(oof[col].to_numpy())
    expert_records.append(dict(expert=name, selected_column=col,
                               variant={'pA': selected_a, 'pB': selected_b,
                                        'pC': selected_c}.get(col, 'exact Approach 0'),
                               **{k: v for k, v in report.items()
                                  if k not in ['fold_scores', 'matched_fold_scores']},
                               delta_vs_approach0=report['oof_mase'] - base_eval['oof_mase'],
                               **{f'fold_{f}': report['fold_scores'][f]
                                  for f in report['fold_scores']}))
expert_scores = pd.DataFrame(expert_records)
expert_scores.to_csv(OUT / 'expert_scores.csv', index=False)

correlation_rows = []
for first, second in itertools.combinations(['p0', 'pA', 'pB', 'pC'], 2):
    y = oof.total_ticket.to_numpy() / oof.scale.to_numpy()
    a, b = oof[first].to_numpy(), oof[second].to_numpy()
    correlation_rows.append(dict(first=first, second=second,
                                 prediction_correlation=float(np.corrcoef(a, b)[0, 1]),
                                 signed_error_correlation=float(np.corrcoef(y - a, y - b)[0, 1]),
                                 absolute_error_correlation=float(np.corrcoef(
                                     np.abs(y - a), np.abs(y - b))[0, 1])))
correlations = pd.DataFrame(correlation_rows)
correlations.to_csv(OUT / 'prediction_correlation.csv', index=False)

# %% [markdown]
# ## Nonnegative convex blending, regime checks, and zero gate
#
# Search a small 0.1-spaced simplex over Approach 0, A, B, and C. Only OOF
# predictions determine weights. A candidate must improve the test-coverage
# diagnostic in at least three of five folds and keep official historical
# MASE within 0.03 of Approach 0; otherwise retain the baseline. Horizon and
# scale regimes face the same fold-consistency check against the global blend.
# A zero gate is retained only if it clears the same check.

# %%
EXPERT_COLUMNS = ['p0', 'pA', 'pB', 'pC']
WEIGHT_GRID = np.array([np.array(w) / 10 for w in itertools.product(range(11), repeat=4)
                        if sum(w) == 10], dtype=float)
assert len(WEIGHT_GRID) == 286
Y_NORM = oof.total_ticket.to_numpy() / oof.scale.to_numpy()
PRED_MATRIX = oof[EXPERT_COLUMNS].to_numpy(dtype=float)
OOF_COVERAGE = oof.observed_days.map(coverage_weights).to_numpy()

def score_grid(rows, grid=WEIGHT_GRID):
    pair_preds = rows[EXPERT_COLUMNS].to_numpy(dtype=float) @ grid.T
    truth = rows.total_ticket.to_numpy() / rows.scale.to_numpy()
    weights = rows.observed_days.map(coverage_weights).to_numpy()
    errors = np.abs(truth[:, None] - pair_preds)
    official = errors.mean(axis=0)
    matched = np.average(errors, weights=weights, axis=0)
    return official, matched

grid_official, grid_matched = score_grid(oof)
grid_records = []
for i, weight in enumerate(WEIGHT_GRID):
    prediction = PRED_MATRIX @ weight
    fold_matched = {int(f): score_norm(group, prediction[group.index.to_numpy()], True)
                    for f, group in oof.groupby('fold')}
    fold_official = {int(f): score_norm(group, prediction[group.index.to_numpy()])
                     for f, group in oof.groupby('fold')}
    grid_records.append(dict(grid_id=i, w0=weight[0], wA=weight[1],
                             wB=weight[2], wC=weight[3],
                             oof_mase=grid_official[i],
                             test_coverage_mase=grid_matched[i],
                             mean_fold=float(np.mean(list(fold_official.values()))),
                             median_fold=float(np.median(list(fold_official.values()))),
                             std_fold=float(np.std(list(fold_official.values()))),
                             worst_fold=float(max(fold_official.values())),
                             improved_folds=sum(fold_matched[f] <
                                                base_eval['matched_fold_scores'][f]
                                                for f in fold_matched),
                             **{f'fold_{f}': fold_official[f] for f in fold_official},
                             **{f'matched_fold_{f}': fold_matched[f] for f in fold_matched}))
ensemble_search = pd.DataFrame(grid_records)
ensemble_search.to_csv(OUT / 'ensemble_search.csv', index=False)

def robust_choice(table, reference, min_improved=3, official_slack=.03):
    candidates = table.loc[(table.test_coverage_mase < reference['test_coverage_mase']) &
                           (table.improved_folds >= min_improved) &
                           (table.oof_mase <= reference['oof_mase'] + official_slack)]
    if len(candidates):
        return candidates.sort_values(['test_coverage_mase', 'std_fold']).iloc[0]
    return None

selected_grid_row = robust_choice(ensemble_search, base_eval)
selected_grid_id = (int(selected_grid_row.grid_id) if selected_grid_row is not None
                    else int(ensemble_search.loc[ensemble_search.w0.eq(1), 'grid_id'].iloc[0]))
global_weights = WEIGHT_GRID[selected_grid_id]
global_pred = PRED_MATRIX @ global_weights
global_eval = evaluate_oof(global_pred)

# Evaluate seven horizon-specific weight vectors and three broad scale groups.
# The groups each contain many OOF rows, but adding regimes still requires a
# pooled gain and at least three fold-level gains over global weights.
def best_subgroup_weights(frame):
    _, matched = score_grid(frame)
    return WEIGHT_GRID[int(np.argmin(matched))]

def regime_candidate(kind):
    candidate = np.empty(len(oof), dtype=float)
    choices = {}
    if kind == 'horizon':
        groups = [(str(h), oof.horizon.eq(h).to_numpy()) for h in range(1, 8)]
    else:
        groups = [
            ('small', oof.scale.le(50).to_numpy()),
            ('medium', oof.scale.gt(50).to_numpy() & oof.scale.le(200).to_numpy()),
            ('large', oof.scale.gt(200).to_numpy()),
        ]
    for name, mask in groups:
        weight = best_subgroup_weights(oof.loc[mask])
        candidate[mask] = PRED_MATRIX[mask] @ weight
        choices[name] = weight.tolist()
    return candidate, choices

regime_results = []
for kind in ['horizon', 'scale']:
    prediction, choices = regime_candidate(kind)
    report = evaluate_oof(prediction)
    better = sum(report['matched_fold_scores'][f] <
                 global_eval['matched_fold_scores'][f]
                 for f in global_eval['matched_fold_scores'])
    accepted = (report['test_coverage_mase'] < global_eval['test_coverage_mase'] and
                report['oof_mase'] <= global_eval['oof_mase'] + .01 and better >= 3)
    regime_results.append(dict(regime=kind, oof_mase=report['oof_mase'],
                               test_coverage_mase=report['test_coverage_mase'],
                               improved_folds=better, accepted=accepted,
                               weights=json.dumps(choices)))
regimes = pd.DataFrame(regime_results)
regimes.to_csv(OUT / 'regime_search.csv', index=False)
selected_regime = next((row.regime for row in regimes.itertuples() if row.accepted), 'global')
if selected_regime != 'global':
    regime_accepted = regimes.loc[regimes.accepted].sort_values('test_coverage_mase').iloc[0]
    selected_regime = str(regime_accepted.regime)
    selected_pred, regime_weights = regime_candidate(selected_regime)
else:
    selected_pred, regime_weights = global_pred, {}

# Preserve floating ticket forecasts unless rounding demonstrates a stable
# OOF gain. Approach 0 alone remains exactly rounded for parity.
rounded_pred = np.rint(ticket_from_norm(selected_pred, oof.scale)) / oof.scale.to_numpy()
float_eval = evaluate_oof(selected_pred)
rounded_eval = evaluate_oof(rounded_pred)
round_better = sum(rounded_eval['matched_fold_scores'][f] < float_eval['matched_fold_scores'][f]
                   for f in float_eval['matched_fold_scores'])
selected_rounding = (rounded_eval['test_coverage_mase'] < float_eval['test_coverage_mase']
                     and round_better >= 3)
pre_gate_pred = rounded_pred if selected_rounding else selected_pred
pre_gate_eval = evaluate_oof(pre_gate_pred)

gate_records = []
for threshold in [0.0, .10, .20, .30, .40, .50, .60]:
    prediction = np.where(oof.p_positive.to_numpy() < threshold, 0, pre_gate_pred)
    report = evaluate_oof(prediction)
    gate_records.append(dict(threshold=threshold,
                             gated_fraction=float(np.mean(oof.p_positive.to_numpy() < threshold)),
                             oof_mase=report['oof_mase'],
                             test_coverage_mase=report['test_coverage_mase'],
                             mean_fold=report['fold_mean'], std_fold=report['fold_std'],
                             improved_folds=sum(report['matched_fold_scores'][f] <
                                                pre_gate_eval['matched_fold_scores'][f]
                                                for f in pre_gate_eval['matched_fold_scores']),
                             **{f'fold_{f}': report['fold_scores'][f]
                                for f in report['fold_scores']}))
zero_gate_results = pd.DataFrame(gate_records)
zero_gate_results.to_csv(OUT / 'zero_gate_results.csv', index=False)
gate_choice = zero_gate_results.loc[(zero_gate_results.threshold.gt(0)) &
                                    (zero_gate_results.test_coverage_mase <
                                     pre_gate_eval['test_coverage_mase']) &
                                    (zero_gate_results.oof_mase <=
                                     pre_gate_eval['oof_mase'] + .01) &
                                    (zero_gate_results.improved_folds >= 3)]
selected_gate = float(gate_choice.sort_values('test_coverage_mase').iloc[0].threshold) if len(gate_choice) else 0.0
final_oof_pred = np.where(oof.p_positive.to_numpy() < selected_gate, 0, pre_gate_pred)
final_eval = evaluate_oof(final_oof_pred)
oof['best_blend'] = pre_gate_pred
oof['best_blend_gated'] = final_oof_pred
print('Global weights p0/A/B/C:', global_weights.tolist())
print('Regime:', selected_regime, '; rounded:', selected_rounding,
      '; zero gate:', selected_gate)
print('Final OOF official / test-matched:', final_eval['oof_mase'],
      final_eval['test_coverage_mase'])

# %% [markdown]
# ## Required ablations and error slices
#
# Named mixtures use nonnegative weights and require each named component to
# receive at least 0.1. This prevents an A+B row from quietly becoming A
# alone. Their weights are chosen from the same small OOF grid; the final
# selection above applies fold and official-score guardrails. Report both
# ordinary MASE and the test-coverage diagnostic for every comparison.

# %%
ABLATION_SETS = [
    ('Approach 0', ['p0']), ('Expert A', ['pA']),
    ('Expert B', ['pB']), ('Expert C', ['pC']),
    ('A + B', ['pA', 'pB']), ('A + C', ['pA', 'pC']),
    ('A + B + C', ['pA', 'pB', 'pC']),
    ('Approach0 + A', ['p0', 'pA']),
    ('Approach0 + A + B', ['p0', 'pA', 'pB']),
    ('Approach0 + A + B + C', ['p0', 'pA', 'pB', 'pC']),
]
ablation_records = []
diagnostic_predictions = {}
for name, selected in ABLATION_SETS:
    allowed = [EXPERT_COLUMNS.index(x) for x in selected]
    mask = np.all(WEIGHT_GRID[:, [i for i in range(4) if i not in allowed]] == 0, axis=1)
    if len(allowed) > 1:
        mask &= np.all(WEIGHT_GRID[:, allowed] >= .1, axis=1)
    candidate_ids = np.where(mask)[0]
    best_id = candidate_ids[int(np.argmin(grid_matched[candidate_ids]))]
    weight = WEIGHT_GRID[best_id]
    prediction = PRED_MATRIX @ weight
    diagnostic_predictions[name] = prediction
    report = evaluate_oof(prediction)
    ablation_records.append(dict(approach=name, weights=json.dumps(weight.tolist()),
                                 oof_mase=report['oof_mase'],
                                 test_coverage_mase=report['test_coverage_mase'],
                                 change_vs_approach0=report['oof_mase'] - base_eval['oof_mase'],
                                 fold_mean=report['fold_mean'], fold_std=report['fold_std'],
                                 fold_median=report['fold_median'], worst_fold=report['worst_fold']))
for name, prediction in [('best blend', pre_gate_pred),
                         ('best blend + zero gate', final_oof_pred)]:
    diagnostic_predictions[name] = prediction
    report = evaluate_oof(prediction)
    ablation_records.append(dict(approach=name,
                                 weights=json.dumps(global_weights.tolist()) if
                                 selected_regime == 'global' else f'{selected_regime} regimes',
                                 oof_mase=report['oof_mase'],
                                 test_coverage_mase=report['test_coverage_mase'],
                                 change_vs_approach0=report['oof_mase'] - base_eval['oof_mase'],
                                 fold_mean=report['fold_mean'], fold_std=report['fold_std'],
                                 fold_median=report['fold_median'], worst_fold=report['worst_fold']))
ablation = pd.DataFrame(ablation_records)
ablation.to_csv(OUT / 'ablation_results.csv', index=False)

slice_predictions = {
    'Approach 0': oof.p0.to_numpy(), 'Expert A': oof.pA.to_numpy(),
    'Expert B': oof.pB.to_numpy(), 'Expert C': oof.pC.to_numpy(),
    'best blend': pre_gate_pred, 'best blend + zero gate': final_oof_pred,
}
fold_rows, horizon_rows, scale_rows = [], [], []
oof['scale_bucket'] = pd.cut(oof.scale, [0, 10, 50, 200, np.inf],
                             labels=['<=10', '10-50', '50-200', '>200'])
for name, prediction in slice_predictions.items():
    for fold, group in oof.groupby('fold'):
        at = group.index.to_numpy()
        fold_rows.append(dict(approach=name, fold=int(fold), rows=len(group),
                              mase=score_norm(group, prediction[at]),
                              test_coverage_mase=score_norm(group, prediction[at], True),
                              change_vs_approach0=score_norm(group, prediction[at]) -
                              score_norm(group, oof.p0.to_numpy()[at])))
    for horizon, group in oof.groupby('horizon'):
        at = group.index.to_numpy()
        horizon_rows.append(dict(approach=name, target_day=int(horizon) + 3,
                                 rows=len(group), mase=score_norm(group, prediction[at]),
                                 test_coverage_mase=score_norm(group, prediction[at], True)))
    for band, group in oof.groupby('scale_bucket', observed=True):
        at = group.index.to_numpy()
        scale_rows.append(dict(approach=name, scale_bucket=str(band), rows=len(group),
                               mase=score_norm(group, prediction[at]),
                               test_coverage_mase=score_norm(group, prediction[at], True)))
pd.DataFrame(fold_rows).to_csv(OUT / 'validation_by_fold.csv', index=False)
pd.DataFrame(horizon_rows).to_csv(OUT / 'validation_by_horizon.csv', index=False)
pd.DataFrame(scale_rows).to_csv(OUT / 'validation_by_scale.csv', index=False)
oof.to_csv(OUT / 'oof_all_experts.csv', index=False)
print('Ablations:\n', ablation[['approach', 'oof_mase', 'test_coverage_mase',
                                'change_vs_approach0', 'fold_mean', 'fold_std']]
      .round(5).to_string(index=False))

os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'notebooks' / 'approach_9' / '.cache' / 'matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fold_plot = pd.DataFrame(fold_rows).pivot(index='fold', columns='approach', values='mase')
fig, ax = plt.subplots(figsize=(7, 4))
for label, color in [('Approach 0', '#45678a'), ('best blend + zero gate', '#d2673c')]:
    ax.plot(fold_plot.index, fold_plot[label], marker='o', label=label, color=color)
ax.set(xlabel='Chronological validation fold', ylabel='Official MASE',
       title='Held-out error across later films')
ax.set_xticks(range(1, 6))
ax.grid(alpha=.2)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / 'fold_comparison.png', dpi=150)
plt.close(fig)

horizon_plot = pd.DataFrame(horizon_rows).pivot(index='target_day', columns='approach', values='mase')
fig, ax = plt.subplots(figsize=(7, 4))
for label, color in [('Approach 0', '#45678a'), ('best blend + zero gate', '#d2673c')]:
    ax.plot(horizon_plot.index, horizon_plot[label], marker='o', label=label, color=color)
ax.set(xlabel='Target day', ylabel='Official MASE', title='Error by forecast horizon')
ax.set_xticks(range(4, 11))
ax.grid(alpha=.2)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / 'horizon_comparison.png', dpi=150)
plt.close(fig)
print('Saved fold and horizon comparison charts')

# %% [markdown]
# ## Final models and verified submission
#
# All choices above are frozen. Refit selected experts on all 227 eligible
# historical titles. The analog index contains only train.csv films. Test
# shares use the target-pair universe from test.csv and D1–D3 information from
# test_history.csv. Apply frozen scale/horizon/global weights, the OOF-selected
# rounding rule, and the OOF-selected zero gate. No public score is consulted.

# %%
final_base = fit_base(historical)
with (OUT / 'approach_9_base.pkl').open('wb') as handle:
    pickle.dump({'model': final_base, 'features': BASE_FEATURES, 'seed': SEED}, handle)
forecast['p0'] = (ticket_from_norm(final_base.predict(forecast[BASE_FEATURES]),
                                  forecast.scale, round_tickets=True) / forecast.scale.to_numpy())

chosen_a_config = next(x for x in A_CONFIGS if x['name'] == selected_a.removeprefix('pA_'))
final_a_models, final_a_iterations = fit_a_models(historical, chosen_a_config)
forecast['pA'] = predict_a(final_a_models, forecast)
for h, model in final_a_models.items():
    model.booster_.save_model(str(OUT / f'expert_a_D{h+3}.txt'))

final_b_models, final_b_iterations = fit_b_movie(historical)
final_movie_tickets = predict_b_movie(final_b_models, forecast)
if selected_b == 'pB_learned':
    final_share_model, final_share_iter = fit_b_share(historical)
    share = predict_b_shares(final_share_model, forecast)['learned']
    final_share_model.booster_.save_model(str(OUT / 'expert_b_share.txt'))
else:
    share = opening_share_candidates(forecast)[selected_b.removeprefix('pB_')]
forecast['pB'] = b_pair_norm(forecast, final_movie_tickets, share)
for h, model in final_b_models.items():
    model.booster_.save_model(str(OUT / f'expert_b_movie_D{h+3}.txt'))

# Save the analog feature transform, past-film trajectories, and neighbor index
# for reproduction. This model state never contains validation or test labels.
analog_fit_pairs = analog_pairs(historical).reset_index(drop=True)
analog_test_pairs = analog_pairs(forecast).reset_index(drop=True)
analog_train_x, analog_test_x, analog_scaler, analog_onehot = analog_matrix(
    analog_fit_pairs, analog_test_pairs)
analog_train_curves = historical_curves(historical, analog_fit_pairs)
analog_k = int(selected_c.removeprefix('pC_k').split('_')[0])
analog_method = selected_c.split('_')[-1]
analog_neighbors = NearestNeighbors(n_neighbors=analog_k, metric='euclidean',
                                    algorithm='auto', n_jobs=4)
analog_neighbors.fit(analog_train_x)
analog_distances, analog_indices = analog_neighbors.kneighbors(analog_test_x)
analog_weights = 1 / (analog_distances + .25)
analog_found = analog_train_curves[analog_indices]
if analog_method == 'median':
    analog_test_curves = weighted_trajectory_median(analog_found, analog_weights)
else:
    analog_test_curves = (analog_found * analog_weights[:, :, None]).sum(axis=1) / analog_weights.sum(axis=1)[:, None]
forecast['pC'] = align_curves(analog_test_pairs, forecast, np.maximum(analog_test_curves, 0))
with (OUT / 'expert_c_analog.pkl').open('wb') as handle:
    pickle.dump({'scaler': analog_scaler, 'onehot': analog_onehot,
                 'neighbors': analog_neighbors, 'curves': analog_train_curves,
                 'features': ANALOG_NUMERIC, 'categorical': ANALOG_CATEGORICAL,
                 'k': analog_k, 'method': analog_method}, handle)

final_zero_model, final_zero_iterations = fit_zero_classifier(historical)
forecast['p_positive'] = final_zero_model.predict_proba(forecast[A_FEATURES])[:, 1]
final_zero_model.booster_.save_model(str(OUT / 'zero_classifier.txt'))
test_matrix = forecast[EXPERT_COLUMNS].to_numpy(dtype=float)
if selected_regime == 'global':
    forecast['blend_normalized'] = test_matrix @ global_weights
elif selected_regime == 'horizon':
    output = np.empty(len(forecast), dtype=float)
    for h in range(1, 8):
        mask = forecast.horizon.to_numpy() == h
        output[mask] = test_matrix[mask] @ np.asarray(regime_weights[str(h)])
    forecast['blend_normalized'] = output
else:
    scale = forecast.scale.to_numpy()
    output = np.empty(len(forecast), dtype=float)
    for name, mask in [('small', scale <= 50),
                       ('medium', (scale > 50) & (scale <= 200)),
                       ('large', scale > 200)]:
        output[mask] = test_matrix[mask] @ np.asarray(regime_weights[name])
    forecast['blend_normalized'] = output

forecast['blend_tickets'] = ticket_from_norm(forecast.blend_normalized, forecast.scale,
                                              round_tickets=selected_rounding)
forecast['prediction'] = np.where(forecast.p_positive.to_numpy() < selected_gate,
                                   0, forecast.blend_tickets.to_numpy())
assert np.isfinite(forecast[['p0', 'pA', 'pB', 'pC', 'p_positive',
                             'blend_normalized', 'prediction']].to_numpy()).all()
assert forecast.prediction.ge(0).all()

test_audit = forecast[['id', *KEY, 'city_name', 'date_show', 'horizon', 'scale',
                       'observed_days', 'p0', 'pA', 'pB', 'pC', 'p_positive',
                       'blend_normalized', 'blend_tickets', 'prediction']]
test_audit.to_csv(OUT / 'test_predictions.csv', index=False)
submission = sample[['id']].merge(forecast[['id', 'prediction']].rename(
    columns={'prediction': 'total_ticket'}), on='id', how='left', sort=False,
    validate='one_to_one')
assert list(submission.columns) == ['id', 'total_ticket']
assert len(submission) == len(sample) == len(test) == 72611
assert submission.id.equals(sample.id) and submission.id.is_unique
assert submission.total_ticket.notna().all()
assert np.isfinite(submission.total_ticket.to_numpy(dtype=float)).all()
assert submission.total_ticket.ge(0).all()
if selected_rounding:
    submission['total_ticket'] = submission.total_ticket.astype('int64')
submission_path = OUT / 'approach_9_submission.csv'
submission.to_csv(submission_path, index=False)
saved = pd.read_csv(submission_path)
assert saved.equals(submission)
print('Submission:', submission_path, '; rows:', len(submission))
prior_path = ROOT / 'outputs' / 'submissions' / 'approach_0_submission.csv'
if prior_path.is_file():
    prior = pd.read_csv(prior_path)
    assert prior.id.equals(saved.id)
    print('Rows differing from prior Approach 0 submission:',
          int((saved.total_ticket != prior.total_ticket).sum()))

# %% [markdown]
# ## Interpretation and run record
#
# Split-count feature importance describes what the fitted LightGBM models
# used; it does not establish causation. The run record captures all selected
# choices, fold scores, package versions, and exact organizer input hashes.

# %%
importance_a = pd.DataFrame({'feature': A_FEATURES,
                             'importance': sum(model.feature_importances_
                                               for model in final_a_models.values())})
importance_a = importance_a.sort_values('importance', ascending=False)
importance_a.to_csv(OUT / 'expert_a_feature_importance.csv', index=False)
importance_b = pd.DataFrame({'feature': B_MOVIE_FEATURES,
                             'importance': sum(model.feature_importances_
                                               for model in final_b_models.values())})
importance_b = importance_b.sort_values('importance', ascending=False)
importance_b.to_csv(OUT / 'expert_b_feature_importance.csv', index=False)
print('Top A features:\n', importance_a.head(10).to_string(index=False))
print('Top B movie features:\n', importance_b.head(10).to_string(index=False))

summary = {
    'seed': SEED, 'python': platform.python_version(),
    'versions': {package: version(package) for package in
                 ['numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm']},
    'historical_rows': len(historical), 'historical_titles': historical.movie_title.nunique(),
    'historical_film_groups': historical.film_group.nunique(),
    'oof_rows': len(oof), 'test_rows': len(submission),
    'folds': [{'fold': fold, 'start': start.date().isoformat(),
               'fit_rows': len(fit), 'valid_rows': len(valid),
               'last_fit_target': fit.date_show.max().date().isoformat()}
              for fold, start, fit, valid in FOLDS],
    'observed_day_distributions': {
        'historical': {str(k): float(v) for k, v in historical_coverage.items()},
        'test': {str(k): float(v) for k, v in test_coverage.items()}},
    'coverage_weights': coverage_weights,
    'approach_0_original_holdout_mase': original_score,
    'selected_expert_variants': {'A': selected_a, 'B': selected_b, 'C': selected_c},
    'approach_0_oof_mase': base_eval['oof_mase'],
    'approach_0_test_coverage_mase': base_eval['test_coverage_mase'],
    'expert_oof_scores': expert_scores.to_dict('records'),
    'global_weights_p0_A_B_C': global_weights.tolist(),
    'selected_regime': selected_regime, 'regime_weights_p0_A_B_C': regime_weights,
    'round_tickets': selected_rounding, 'zero_gate_threshold': selected_gate,
    'best_blend_oof_mase': pre_gate_eval['oof_mase'],
    'best_blend_test_coverage_mase': pre_gate_eval['test_coverage_mase'],
    'final_oof_mase': final_eval['oof_mase'],
    'final_test_coverage_mase': final_eval['test_coverage_mase'],
    'final_fold_scores': final_eval['fold_scores'],
    'final_matched_fold_scores': final_eval['matched_fold_scores'],
    'ablation': ablation.to_dict('records'),
    'top_a_features': importance_a.head(10).to_dict('records'),
    'top_b_features': importance_b.head(10).to_dict('records'),
    'error_correlations': correlations.to_dict('records'),
    'final_a_iterations': final_a_iterations,
    'final_b_iterations': final_b_iterations,
    'zero_iterations': final_zero_iterations,
    'test_zero_gate_fraction': float((forecast.p_positive < selected_gate).mean()),
    'input_sha256': {f'{name}.csv': hashlib.sha256((DATA / f'{name}.csv').read_bytes()).hexdigest()
                     for name in ['train', 'test_history', 'test', 'sample_submission',
                                  'movies', 'holidays', 'ticket_prices']},
}
(OUT / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
for path in [OUT / 'approach_9_base.pkl', OUT / 'expert_c_analog.pkl']:
    assert path.stat().st_size < 200_000_000
print('Final OOF MASE:', round(final_eval['oof_mase'], 6),
      '; Approach 0:', round(base_eval['oof_mase'], 6),
      '; relative improvement:', round(100 * (base_eval['oof_mase'] -
          final_eval['oof_mase']) / base_eval['oof_mase'], 2), '%')
