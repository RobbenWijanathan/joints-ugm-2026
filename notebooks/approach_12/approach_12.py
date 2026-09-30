# %% [markdown]
# # Approach 12 — Distribution-shift and intermediate-signal experiment
#
# Source companion to the fully expanded notebook. Run from anywhere within
# the repository after installing this folder's requirements. All files this
# experiment creates stay under notebooks/approach_12/artifacts/.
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
OUT = ROOT / 'notebooks' / 'approach_12' / 'artifacts'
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

# %% [markdown]
# # Approach 12: independent, chronological improvement pass
# All prior Approach 9 predictions are read as immutable comparison data.

# %%
import time
from collections import defaultdict

START_TIME = time.time()
A9 = ROOT / 'notebooks' / 'approach_9' / 'artifacts'
oof9 = pd.read_csv(A9 / 'oof_all_experts.csv')
test9 = pd.read_csv(A9 / 'test_predictions.csv')
assert oof9.row_id.is_unique and test9.id.is_unique
assert (historical.loc[oof9.row_id, 'total_ticket'].to_numpy() == oof9.total_ticket.to_numpy()).all()
assert np.allclose(historical.loc[oof9.row_id, 'scale'].to_numpy(), oof9.scale.to_numpy())
assert test9.id.equals(test.id)

def mase(rows, norm, matched=False):
    norm = np.asarray(norm, float)
    truth = rows.total_ticket.to_numpy(float) / rows.scale.to_numpy(float)
    error = np.abs(truth - np.maximum(norm, 0))
    if matched:
        return float(np.average(error, weights=rows.observed_days.map(coverage_weights)))
    return float(error.mean())

def metric_row(name, rows, pred, test_pred=None):
    pred = np.asarray(pred, float)
    fold_scores = [mase(g, pred[g.index.to_numpy()]) for _, g in rows.groupby('fold')]
    full = rows.observed_days.eq(3)
    out = dict(candidate=name, oof_mase=mase(rows, pred),
               complete_mase=mase(rows.loc[full], pred[full.to_numpy()]),
               matched_mase=mase(rows, pred, True),
               fold_mean=float(np.mean(fold_scores)), fold_median=float(np.median(fold_scores)),
               worst_fold=float(np.max(fold_scores)), fold_std=float(np.std(fold_scores)),
               oof_zero_pct=100 * float(np.mean(np.rint(ticket_from_norm(pred, rows.scale)) == 0)),
               **{f'fold_{i+1}': score for i, score in enumerate(fold_scores)})
    if test_pred is not None:
        out['test_zero_pct'] = 100 * float(np.mean(np.rint(ticket_from_norm(test_pred, test9.scale)) == 0))
    return out

cheap = {}
cheap_test = {}
for name, threshold in [('gate_050', .50), ('gate_045', .45), ('gate_040', .40),
                        ('gate_035', .35), ('no_gate', 0.0)]:
    cheap[name] = np.where(oof9.p_positive.to_numpy() < threshold, 0, oof9.best_blend.to_numpy())
    cheap_test[name] = np.where(test9.p_positive.to_numpy() < threshold, 0,
                                test9.blend_tickets.to_numpy() / test9.scale.to_numpy())
for weight in [.9, .8, .7]:
    name = f'A9_{round(weight*100)}_A0_{round((1-weight)*100)}'
    cheap[name] = weight * cheap['gate_050'] + (1-weight) * oof9.p0.to_numpy()
    cheap_test[name] = weight * cheap_test['gate_050'] + (1-weight) * test9.p0.to_numpy()

cheap_records = [metric_row(name, oof9, pred, cheap_test[name]) for name, pred in cheap.items()]
pd.DataFrame(cheap_records).to_csv(OUT / 'cheap_variants.csv', index=False)
cheap_slices = []
for name, pred in cheap.items():
    for dimension, buckets in [('horizon', oof9.horizon),
                               ('scale', pd.cut(oof9.scale, [0,10,50,200,np.inf],
                                                labels=['<=10','10-50','50-200','>200']))]:
        for value in buckets.drop_duplicates():
            at = np.flatnonzero(buckets.eq(value).to_numpy())
            cheap_slices.append(dict(candidate=name, dimension=dimension, bucket=str(value),
                                     rows=len(at), mase=mase(oof9.iloc[at], pred[at])))
pd.DataFrame(cheap_slices).to_csv(OUT / 'cheap_slices.csv', index=False)
print('Cheap variants:\n', pd.DataFrame(cheap_records)[['candidate','oof_mase','complete_mase',
      'matched_mase','oof_zero_pct','test_zero_pct']].round(4).to_string(index=False), flush=True)

# %% [markdown]
# ## Labels and features known at prediction time
# Historical future shows and occupancy are labels for two auxiliary models.
# They are never direct ticket-model inputs.

# %%
extra_labels = train[KEY + ['date_show', 'total_show', 'occupation_rate']].rename(
    columns={'total_show': 'future_shows', 'occupation_rate': 'future_occupancy'})
historical = historical.merge(extra_labels, on=KEY + ['date_show'], how='left',
                              validate='one_to_one', sort=False)
historical[['future_shows','future_occupancy']] = historical[['future_shows','future_occupancy']].fillna(0)
assert historical.row_id.equals(pd.Series(np.arange(len(historical))))

def add_capacity(frame):
    for d in (1,2,3):
        ticket = frame[f'ticket_d{d}'].to_numpy(float)
        occupancy = frame[f'occupancy_d{d}'].to_numpy(float)
        shows = frame[f'shows_d{d}'].to_numpy(float)
        seats = np.divide(ticket * 100, occupancy, out=np.full(len(frame), np.nan),
                          where=occupancy > 0)
        capacity = np.divide(seats, shows, out=np.full(len(frame), np.nan),
                             where=shows > 0)
        frame[f'available_seats_d{d}'] = np.where(np.isfinite(seats), seats, np.nan)
        frame[f'capacity_per_show_d{d}'] = np.where(np.isfinite(capacity), capacity, np.nan)
    cap = frame[[f'capacity_per_show_d{d}' for d in (1,2,3)]].to_numpy(float)
    seat = frame[[f'available_seats_d{d}' for d in (1,2,3)]].to_numpy(float)
    with np.errstate(all='ignore'):
        frame['capacity_per_show_estimate'] = np.nanmedian(cap, axis=1)
        frame['seat_capacity_estimate'] = np.nanmedian(seat, axis=1)
        frame['capacity_stability'] = np.nanmax(cap, axis=1) - np.nanmin(cap, axis=1)
    frame['show_slope'] = frame.shows_d3 - frame.shows_d1
    frame['show_acceleration'] = frame.shows_d3 - 2*frame.shows_d2 + frame.shows_d1
    frame['occupancy_slope'] = frame.occupancy_d3 - frame.occupancy_d1
    frame['occupancy_acceleration'] = frame.occupancy_d3 - 2*frame.occupancy_d2 + frame.occupancy_d1
    frame['cinema_share_slope'] = frame.cinema_share_movie_d3 - frame.cinema_share_movie_d1
    frame['city_share_slope'] = frame.city_share_movie_d3 - frame.city_share_movie_d1
    frame['month_sin'] = np.sin(2*np.pi*frame.target_month/12)
    frame['month_cos'] = np.cos(2*np.pi*frame.target_month/12)
    frame['scale_bucket_code'] = np.searchsorted([10,50,200], frame.scale.to_numpy(), side='right')
    return frame

historical = add_capacity(historical)
forecast = add_capacity(forecast)
CAP_FEATURES = ([f'available_seats_d{d}' for d in (1,2,3)] +
                [f'capacity_per_show_d{d}' for d in (1,2,3)] +
                ['capacity_per_show_estimate','seat_capacity_estimate','capacity_stability',
                 'show_slope','show_acceleration','occupancy_slope','occupancy_acceleration',
                 'cinema_share_slope','city_share_slope'])
CAP_CLIP = [x for x in CAP_FEATURES if 'seat' in x or 'capacity' in x]
CAT_GENERIC = ['cinema_ids_code','city_name_code','genre_code','age_rating_code',
               'holiday_tipe_code','day_tipe_code']
CORE_GENERIC = list(dict.fromkeys(PAIR_NUM + MOVIE_NUM + [
    'horizon','target_weekday','target_friday','target_weekend','target_holiday',
    'opening_weekday','ticket_price_ceiling'] + CAT_GENERIC))
CORE_FULL = list(dict.fromkeys(CORE_GENERIC + ['target_month','target_day_of_month',
                                               'holiday_name_code']))
CORE_NO_MONTH = list(dict.fromkeys(CORE_GENERIC + ['target_day_of_month',
                                                   'holiday_name_code']))
CORE_CYCLICAL = list(dict.fromkeys(CORE_GENERIC + ['month_sin','month_cos']))

# Priors use a completed film only if its last target predates the query film's
# first opening. Validation gets one frozen snapshot from its outer fit set.
PRIOR_KEYS = [('cinema', ['cinema_ids','horizon']), ('city', ['city_name','horizon']),
              ('genre', ['genre','horizon']), ('scale', ['scale_bucket_code','horizon']),
              ('cinema_weekday', ['cinema_ids','target_weekday'])]
PRIOR_VALUES = ['norm_ticket','show_decay','occupancy_decay']
PRIOR_FEATURES = [f'prior_{name}_{value}' for name, _ in PRIOR_KEYS for value in PRIOR_VALUES]
PRIOR_FEATURES += [f'prior_{name}_count' for name, _ in PRIOR_KEYS]
historical['norm_ticket'] = historical.total_ticket / historical.scale
historical['show_decay'] = historical.future_shows / historical[
    ['shows_d1','shows_d2','shows_d3']].mean(axis=1).clip(lower=1)
historical['occupancy_decay'] = historical.future_occupancy / historical[
    ['occupancy_d1','occupancy_d2','occupancy_d3']].mean(axis=1).clip(lower=1)
historical['last_film_target'] = historical.film_group.map(group_dates.last_target)

def priors_for(source, query):
    out = pd.DataFrame(index=query.index)
    fallback = {v: float(source[v].median()) if len(source) else 0.0 for v in PRIOR_VALUES}
    for name, keys in PRIOR_KEYS:
        if len(source):
            agg = source.groupby(keys, observed=True)[PRIOR_VALUES].agg(['median','size'])
            agg.columns = ['_'.join(c) for c in agg.columns]
            selected = query[keys].merge(agg.reset_index(), on=keys, how='left', sort=False)
            counts = selected[f'{PRIOR_VALUES[0]}_size'].fillna(0).to_numpy(float)
            for value in PRIOR_VALUES:
                median = selected[f'{value}_median'].fillna(fallback[value]).to_numpy(float)
                out[f'prior_{name}_{value}'] = (counts*median + 20*fallback[value])/(counts+20)
            out[f'prior_{name}_count'] = counts
        else:
            for value in PRIOR_VALUES:
                out[f'prior_{name}_{value}'] = fallback[value]
            out[f'prior_{name}_count'] = 0.0
    return out

print('Building strictly earlier-film historical priors...', flush=True)
prior_parts = []
for film, block in historical.groupby('film_group', sort=False):
    earlier = historical.loc[historical.last_film_target < block.d1.min()]
    prior_parts.append(priors_for(earlier, block))
historical.loc[:, PRIOR_FEATURES] = pd.concat(prior_parts).sort_index()[PRIOR_FEATURES]
assert historical[PRIOR_FEATURES].notna().all().all()
print('Prior features finished:', len(PRIOR_FEATURES), flush=True)

# %% [markdown]
# ## Cross-fitted future-show and future-occupancy estimates
# The first 20% of films have a deterministic D3 fallback; later training
# films receive predictions from models fitted to completed earlier films.

# %%
def clip_capacity(fit, query):
    fit, query = fit.copy(), query.copy()
    for col in CAP_CLIP:
        upper = fit[col].quantile(.99)
        upper = max(float(upper), 1.0) if np.isfinite(upper) else 1.0
        fit[col] = fit[col].clip(lower=0, upper=upper)
        query[col] = query[col].clip(lower=0, upper=upper)
    return fit, query

def prepare_fold(fit, valid):
    fit, valid = clip_capacity(fit, valid)
    frozen = priors_for(fit, valid)
    valid.loc[:, PRIOR_FEATURES] = frozen[PRIOR_FEATURES].to_numpy(float)
    assert fit[PRIOR_FEATURES].notna().all().all()
    assert valid[PRIOR_FEATURES].notna().all().all()
    return fit, valid

AUX_FEATURES = list(dict.fromkeys(CORE_GENERIC + CAP_FEATURES + PRIOR_FEATURES))
AUX_CAT = [x for x in CAT_GENERIC if x in AUX_FEATURES]

def fit_aux(rows, label):
    if label == 'future_shows':
        target = np.log1p(rows[label].to_numpy(float))
    else:
        target = rows[label].to_numpy(float)
    model = lgb.LGBMRegressor(objective='regression_l1', n_estimators=135,
        learning_rate=.05, num_leaves=15, min_child_samples=35,
        colsample_bytree=.85, reg_lambda=2, random_state=SEED, n_jobs=4,
        verbosity=-1)
    model.fit(rows[AUX_FEATURES], target, categorical_feature=AUX_CAT)
    return model

def predict_aux(model, rows, label):
    pred = model.predict(rows[AUX_FEATURES])
    if label == 'future_shows':
        return np.clip(np.expm1(pred), 0, None)
    return np.clip(pred, 0, 100)

def add_aux_features(frame, show, occ, structural_cap=None):
    frame = frame.copy()
    frame['predicted_future_show'] = np.maximum(show, 0)
    frame['predicted_future_occupancy'] = np.clip(occ, 0, 100)
    frame['predicted_show_decay'] = frame.predicted_future_show / frame[
        ['shows_d1','shows_d2','shows_d3']].mean(axis=1).clip(lower=1)
    frame['predicted_occupancy_decay'] = frame.predicted_future_occupancy / frame[
        ['occupancy_d1','occupancy_d2','occupancy_d3']].mean(axis=1).clip(lower=1)
    cap = frame.capacity_per_show_estimate.to_numpy(float)
    cap = np.nan_to_num(cap, nan=0, posinf=0, neginf=0)
    structural = np.asarray(show) * cap * np.asarray(occ) / 100
    frame['structural_norm'] = np.clip(structural / frame.scale.to_numpy(), 0,
                                       structural_cap if structural_cap is not None else 30)
    return frame

def crossfit_aux(fit):
    fit = fit.copy()
    show = fit.shows_d3.to_numpy(float).copy()
    occ = fit.occupancy_d3.to_numpy(float).copy()
    mode = np.full(len(fit), 'D3_fallback', dtype=object)
    dates = fit.groupby('film_group').agg(first=('d1','min'), last=('date_show','max'))
    unique_dates = np.sort(dates['first'].unique())
    cuts = [unique_dates[min(len(unique_dates)-1, int(len(unique_dates)*q))]
            for q in [.20,.40,.60,.80]]
    bounds = cuts + [pd.Timestamp.max]
    for start, end in zip(bounds[:-1], bounds[1:]):
        old_groups = set(dates.index[dates['last'] < start])
        new_groups = set(dates.index[(dates['first'] >= start) & (dates['first'] < end)])
        left = fit.loc[fit.film_group.isin(old_groups)]
        right = fit.loc[fit.film_group.isin(new_groups)]
        if len(left) < 100 or not len(right):
            continue
        assert left.date_show.max() < right.d1.min()
        left, right = clip_capacity(left, right)
        at = np.flatnonzero(fit.film_group.isin(new_groups).to_numpy())
        show_model = fit_aux(left, 'future_shows')
        occ_model = fit_aux(left, 'future_occupancy')
        show[at] = predict_aux(show_model, right, 'future_shows')
        occ[at] = predict_aux(occ_model, right, 'future_occupancy')
        mode[at] = 'OOF_model'
    result = add_aux_features(fit, show, occ)
    result['aux_mode'] = mode
    return result

def outer_aux(fit, valid):
    train_aux = crossfit_aux(fit)
    show_model = fit_aux(fit, 'future_shows')
    occ_model = fit_aux(fit, 'future_occupancy')
    valid_show = predict_aux(show_model, valid, 'future_shows')
    valid_occ = predict_aux(occ_model, valid, 'future_occupancy')
    valid_aux = add_aux_features(valid, valid_show, valid_occ)
    structural_cap = max(1.0, float(train_aux.structural_norm.quantile(.995)))
    train_aux['structural_norm'] = train_aux.structural_norm.clip(upper=structural_cap)
    valid_aux['structural_norm'] = valid_aux.structural_norm.clip(upper=structural_cap)
    return train_aux, valid_aux, show_model, occ_model

SHOW_FEATURES = ['predicted_future_show','predicted_show_decay']
OCC_FEATURES = ['predicted_future_occupancy','predicted_occupancy_decay']
STRUCT_FEATURES = ['structural_norm']

def make_ticket_model(kind='lgb', horizon_specific=False):
    if kind == 'hgb':
        return HistGradientBoostingRegressor(loss='absolute_error', max_iter=140,
            max_leaf_nodes=15, min_samples_leaf=35, learning_rate=.06,
            early_stopping=False, random_state=SEED)
    return lgb.LGBMRegressor(objective='regression_l1', n_estimators=155,
        learning_rate=.05, num_leaves=19 if horizon_specific else 15,
        min_child_samples=30 if horizon_specific else 40,
        colsample_bytree=.85, reg_lambda=2, random_state=SEED,
        n_jobs=4, verbosity=-1)

def fit_ticket(train_rows, valid_rows, features, route='all', kind='lgb',
               horizon_specific=False, save_models=False):
    predictions = np.full(len(valid_rows), np.nan)
    models = {}
    routes = [('all', train_rows, np.ones(len(valid_rows), bool))]
    if route == 'specialist':
        routes = [('partial', train_rows, valid_rows.observed_days.to_numpy() < 3),
                  ('complete', train_rows.loc[train_rows.observed_days.eq(3)],
                   valid_rows.observed_days.to_numpy() == 3)]
    horizons = list(range(1,8)) if horizon_specific else [None]
    for route_name, source, route_mask in routes:
        for h in horizons:
            train = source if h is None else source.loc[source.horizon.eq(h)]
            mask = route_mask if h is None else route_mask & valid_rows.horizon.eq(h).to_numpy()
            if not mask.any():
                continue
            model = make_ticket_model(kind, horizon_specific)
            target = train.total_ticket.to_numpy(float) / train.scale.to_numpy(float)
            categorical = [c for c in CAT_CODES if c in features]
            if kind == 'lgb':
                model.fit(train[features], target, categorical_feature=categorical)
            else:
                model.fit(train[features].fillna(-1), target)
            part = valid_rows.iloc[np.flatnonzero(mask)]
            x = part[features] if kind == 'lgb' else part[features].fillna(-1)
            predictions[mask] = np.maximum(model.predict(x), 0)
            if save_models:
                models[(route_name,h)] = model
    assert np.isfinite(predictions).all()
    return predictions, models

MODEL_SETS = {
    'core_all': (CORE_GENERIC, 'all', 'lgb', False),
    'core_capacity_all': (CORE_GENERIC + CAP_FEATURES, 'all', 'lgb', False),
    'core_priors_all': (CORE_GENERIC + PRIOR_FEATURES, 'all', 'lgb', False),
    'core_capacity_priors_all': (CORE_GENERIC + CAP_FEATURES + PRIOR_FEATURES, 'all', 'lgb', False),
    'specialist_no_intermediate': (CORE_GENERIC + CAP_FEATURES + PRIOR_FEATURES,
                                   'specialist', 'lgb', False),
    'specialist_show': (CORE_GENERIC + CAP_FEATURES + PRIOR_FEATURES + SHOW_FEATURES,
                        'specialist', 'lgb', False),
    'specialist_occupancy': (CORE_GENERIC + CAP_FEATURES + PRIOR_FEATURES + OCC_FEATURES,
                             'specialist', 'lgb', False),
    'specialist_both': (CORE_GENERIC + CAP_FEATURES + PRIOR_FEATURES + SHOW_FEATURES +
                        OCC_FEATURES, 'specialist', 'lgb', False),
    'specialist_both_structural': (CORE_GENERIC + CAP_FEATURES + PRIOR_FEATURES +
                                   SHOW_FEATURES + OCC_FEATURES + STRUCT_FEATURES,
                                   'specialist', 'lgb', False),
    'calendar_full': (CORE_FULL + CAP_FEATURES + PRIOR_FEATURES + SHOW_FEATURES +
                      OCC_FEATURES, 'specialist', 'lgb', False),
    'calendar_no_month': (CORE_NO_MONTH + CAP_FEATURES + PRIOR_FEATURES + SHOW_FEATURES +
                          OCC_FEATURES, 'specialist', 'lgb', False),
    'calendar_cyclical': (CORE_CYCLICAL + CAP_FEATURES + PRIOR_FEATURES + SHOW_FEATURES +
                          OCC_FEATURES, 'specialist', 'lgb', False),
    'horizon_lgb': (CORE_GENERIC + CAP_FEATURES + PRIOR_FEATURES + SHOW_FEATURES +
                    OCC_FEATURES, 'specialist', 'lgb', True),
    'horizon_hgb': (CORE_GENERIC + CAP_FEATURES + PRIOR_FEATURES + SHOW_FEATURES +
                    OCC_FEATURES, 'specialist', 'hgb', True),
}
for name, (features, *_) in MODEL_SETS.items():
    assert len(features) == len(set(features)), name

# %% [markdown]
# ## Chronological outer folds and model ablations

# %%
all_predictions = {name: np.full(len(historical), np.nan) for name in MODEL_SETS}
all_predictions['structural_alone'] = np.full(len(historical), np.nan)
aux_validation = []
for fold, start, old_fit, old_valid in FOLDS:
    fit = historical.loc[historical.row_id.isin(old_fit.row_id)]
    valid = historical.loc[historical.row_id.isin(old_valid.row_id)]
    fit, valid = prepare_fold(fit, valid)
    fit, valid, _, _ = outer_aux(fit, valid)
    assert valid.date_show.min() > fit.date_show.max()
    for name, (features, route, kind, by_horizon) in MODEL_SETS.items():
        pred, _ = fit_ticket(fit, valid, features, route, kind, by_horizon)
        all_predictions[name][valid.row_id.to_numpy()] = pred
    all_predictions['structural_alone'][valid.row_id.to_numpy()] = valid.structural_norm.to_numpy()
    aux_validation.append(valid[['row_id','fold' if 'fold' in valid else 'horizon',
                                   'future_shows','future_occupancy',
                                   'predicted_future_show','predicted_future_occupancy',
                                   'shows_d3','occupancy_d3','observed_days']].assign(fold=fold))
    print(f'Fold {fold} complete in {(time.time()-START_TIME)/60:.1f} min; '
          f'generic specialist={mase(valid, all_predictions["specialist_both"][valid.row_id]):.5f}',
          flush=True)

oof_new = oof9[['row_id','movie_title','cinema_ids','date_show','horizon','scale',
                'observed_days','total_ticket','fold','p0','best_blend',
                'best_blend_gated','p_positive']].copy()
oof_new['scale_bucket'] = pd.cut(oof_new.scale, [0,10,50,200,np.inf],
                                 labels=['<=10','10-50','50-200','>200'])
for name, full_pred in all_predictions.items():
    oof_new[name] = full_pred[oof_new.row_id.to_numpy()]
    assert np.isfinite(oof_new[name]).all(), name
oof_new.to_csv(OUT / 'oof_predictions.csv', index=False)

aux_valid = pd.concat(aux_validation, ignore_index=True)
aux_valid = aux_valid.loc[:,~aux_valid.columns.duplicated()]
aux_valid['show_abs_error'] = np.abs(aux_valid.future_shows - aux_valid.predicted_future_show)
aux_valid['occ_abs_error'] = np.abs(aux_valid.future_occupancy - aux_valid.predicted_future_occupancy)
aux_valid['show_d3_abs_error'] = np.abs(aux_valid.future_shows - aux_valid.shows_d3)
aux_valid['occ_d3_abs_error'] = np.abs(aux_valid.future_occupancy - aux_valid.occupancy_d3)
aux_valid.to_csv(OUT / 'intermediate_oof.csv', index=False)
aux_quality = aux_valid.groupby('fold').agg(
    rows=('row_id','size'), show_mae=('show_abs_error','mean'),
    show_d3_mae=('show_d3_abs_error','mean'),
    occupancy_mae=('occ_abs_error','mean'),
    occupancy_d3_mae=('occ_d3_abs_error','mean')).reset_index()
aux_quality.loc[len(aux_quality)] = ['pooled',len(aux_valid),
    aux_valid.show_abs_error.mean(),aux_valid.show_d3_abs_error.mean(),
    aux_valid.occ_abs_error.mean(),aux_valid.occ_d3_abs_error.mean()]
aux_quality.to_csv(OUT / 'intermediate_quality.csv', index=False)

model_records = [metric_row('A9_submitted', oof_new, oof_new.best_blend_gated)]
model_records += [metric_row('A0', oof_new, oof_new.p0)]
model_records += [metric_row(name, oof_new, oof_new[name]) for name in all_predictions]
model_table = pd.DataFrame(model_records).sort_values('matched_mase')
model_table.to_csv(OUT / 'model_ablation.csv', index=False)
slice_rows = []
for name in ['A9_submitted','A0'] + list(all_predictions):
    pred = (oof_new.best_blend_gated if name=='A9_submitted' else
            oof_new.p0 if name=='A0' else oof_new[name]).to_numpy()
    for dimension, series in [('horizon',oof_new.horizon),('scale',oof_new.scale_bucket)]:
        for value in series.drop_duplicates():
            at = np.flatnonzero(series.eq(value).to_numpy())
            slice_rows.append(dict(candidate=name,dimension=dimension,bucket=str(value),
                                   rows=len(at),mase=mase(oof_new.iloc[at],pred[at]),
                                   matched_mase=mase(oof_new.iloc[at],pred[at],True)))
pd.DataFrame(slice_rows).to_csv(OUT / 'model_slices.csv', index=False)
print('Model ablations:\n',model_table[['candidate','oof_mase','complete_mase',
    'matched_mase','fold_mean','worst_fold']].round(5).to_string(index=False),flush=True)
print('Intermediate accuracy:\n',aux_quality.round(4).to_string(index=False),flush=True)

# A low-dimensional blend grid; every row is evaluated on the same OOF rows.
score9 = metric_row('A9_submitted',oof_new,oof_new.best_blend_gated)
eligible_names = [n for n in MODEL_SETS if n not in ('horizon_hgb',)]
candidate_rows = model_table.loc[model_table.candidate.isin(eligible_names)].copy()
candidate_rows['matched_folds_better_than_A9'] = candidate_rows.apply(
    lambda r: sum(r[f'fold_{i}'] < score9[f'fold_{i}'] for i in range(1,6)),axis=1)
guarded = candidate_rows.loc[(candidate_rows.oof_mase <= score9['oof_mase']+.05) &
                             (candidate_rows.matched_folds_better_than_A9 >= 3)]
selection_pool = guarded if len(guarded) else candidate_rows
selected_name = str(selection_pool.sort_values(['matched_mase','oof_mase']).iloc[0].candidate)
selected_spec = MODEL_SETS[selected_name]
new_base = oof_new[selected_name].to_numpy()
new_gate = {t: np.where(oof_new.p_positive.to_numpy() < t, 0,new_base)
            for t in [0,.35,.4,.45,.5]}
new_gate_table = pd.DataFrame([metric_row(f'{selected_name}_gate_{t:.2f}',oof_new,p)
                               for t,p in new_gate.items()])
new_gate_table.to_csv(OUT / 'new_gate_variants.csv',index=False)
chosen_gate = float(new_gate_table.sort_values(['matched_mase','oof_mase']).iloc[0]
                    .candidate.rsplit('_',1)[-1])
new_selected = new_gate[chosen_gate]

structural_gate = np.where(oof_new.p_positive.to_numpy()<.5,0,
                           oof_new.structural_alone.to_numpy())
structural_gate040 = np.where(oof_new.p_positive.to_numpy()<.4,0,
                              oof_new.structural_alone.to_numpy())
baseline_matched_folds = {
    i:mase(oof_new.loc[oof_new.fold.eq(i)],
           oof_new.loc[oof_new.fold.eq(i),'best_blend_gated'],True)
    for i in range(1,6)}
def matched_wins(pred):
    return sum(mase(oof_new.loc[oof_new.fold.eq(i)],
                    np.asarray(pred)[oof_new.fold.eq(i).to_numpy()],True)
               < baseline_matched_folds[i] for i in range(1,6))

pure_rows = []
pure_preds = {}
for step in range(1,10):
    wnew = step/10
    wstruct = 1-wnew
    name = f'pure_new_{step}_{10-step}'
    pred = wnew*new_selected+wstruct*structural_gate
    pure_preds[name] = pred
    pure_rows.append(dict(weights_new=wnew,weights_struct=wstruct,
                          matched_folds_better_than_A9=matched_wins(pred),
                          **metric_row(name,oof_new,pred)))
pure_table = pd.DataFrame(pure_rows)
pure_table.to_csv(OUT / 'pure_new_blend_grid.csv',index=False)
pure_guard = pure_table.loc[(pure_table.matched_folds_better_than_A9>=4) &
                             (pure_table.oof_mase<=score9['oof_mase']+.01)]
pure_choice = (pure_guard if len(pure_guard) else pure_table).sort_values(
    ['matched_mase','oof_mase']).iloc[0]
pure_weights = {'new':float(pure_choice.weights_new),
                'struct':float(pure_choice.weights_struct)}
pure_new_oof = pure_preds[str(pure_choice.candidate)]
pure_new_gate040 = (pure_weights['new']*new_gate[.4]+pure_weights['struct']*structural_gate040)

blend_rows = []
blend_preds = {}
for w0_step in range(0,3):
    for w9_step in range(2,7):
        for wnew_step in range(2,8):
            wstruct_step = 10-w0_step-w9_step-wnew_step
            if wstruct_step<2: continue
            w0,w9,wnew,wstruct = [x/10 for x in
                                  (w0_step,w9_step,wnew_step,wstruct_step)]
            name = f'blend_{w0_step}_{w9_step}_{wnew_step}_{wstruct_step}'
            pred = (w0*oof_new.p0.to_numpy()+w9*oof_new.best_blend_gated.to_numpy()+
                    wnew*new_selected+wstruct*structural_gate)
            blend_preds[name] = pred
            blend_rows.append(dict(weights_A0=w0,weights_A9=w9,weights_new=wnew,
                weights_struct=wstruct,matched_folds_better_than_A9=matched_wins(pred),
                **metric_row(name,oof_new,pred)))
blend_table = pd.DataFrame(blend_rows)
blend_table.to_csv(OUT / 'blend_grid.csv',index=False)
blend_guard = blend_table.loc[(blend_table.matched_folds_better_than_A9==5) &
                               (blend_table.oof_mase < score9['oof_mase'])]
blend_pool = blend_guard if len(blend_guard) else blend_table
best_blend = blend_pool.sort_values(['matched_mase','oof_mase']).iloc[0]
blend_weights = {k:float(best_blend[f'weights_{k}']) for k in
                 ['A0','A9','new','struct']}
blend_oof = blend_preds[str(best_blend.candidate)]

correlation_sources = {'A0':oof_new.p0.to_numpy(),
    'A9':oof_new.best_blend_gated.to_numpy(),
    'complete_specialist':oof_new.specialist_no_intermediate.to_numpy(),
    'predicted_show_model':oof_new.specialist_show.to_numpy(),
    'structural_capacity':structural_gate,
    'new_final_GBDT':new_selected}
truth_norm = oof_new.total_ticket.to_numpy()/oof_new.scale.to_numpy()
correlations = []
for first, second in itertools.combinations(correlation_sources,2):
    e1 = truth_norm-correlation_sources[first]
    e2 = truth_norm-correlation_sources[second]
    correlations.append(dict(first=first,second=second,
        signed_error_correlation=float(np.corrcoef(e1,e2)[0,1]),
        prediction_correlation=float(np.corrcoef(correlation_sources[first],
                                                  correlation_sources[second])[0,1])))
pd.DataFrame(correlations).to_csv(OUT / 'error_correlations.csv',index=False)
print('Selected new:',selected_name,'gate',chosen_gate,'score',
      metric_row('new',oof_new,new_selected)['matched_mase'],flush=True)
print('Selected pure new weights:',pure_weights,'score',pure_choice.matched_mase,flush=True)
print('Selected blend weights:',blend_weights,'score',best_blend.matched_mase,
      'matched folds improved',best_blend.matched_folds_better_than_A9,flush=True)

# %% [markdown]
# ## Final refit and a small, verified submission pack
# Model and gate choices above use chronological OOF only. Public scores do
# not enter selection. Refit auxiliaries and the selected ticket model on all
# eligible historical films; test features use only D1-D3 observations.

# %%
final_fit, final_test = prepare_fold(historical, forecast)
final_fit, final_test, final_show_model, final_occ_model = outer_aux(final_fit, final_test)
features, route, kind, by_horizon = selected_spec
new_test_base, final_ticket_models = fit_ticket(final_fit, final_test, features,
    route, kind, by_horizon, save_models=True)
with (OUT / 'final_models.pkl').open('wb') as handle:
    pickle.dump(dict(ticket=final_ticket_models, future_show=final_show_model,
        future_occupancy=final_occ_model, features=features, route=route,
        kind=kind, horizon_specific=by_horizon, seed=SEED), handle)

test_new = np.where(test9.p_positive.to_numpy() < chosen_gate,0,new_test_base)
test_structural = np.where(test9.p_positive.to_numpy()<.5,0,
                           final_test.structural_norm.to_numpy())
test_structural040 = np.where(test9.p_positive.to_numpy()<.4,0,
                              final_test.structural_norm.to_numpy())
test_pure = pure_weights['new']*test_new+pure_weights['struct']*test_structural
test_blend = (blend_weights['A0']*test9.p0.to_numpy()+
              blend_weights['A9']*cheap_test['gate_050']+
              blend_weights['new']*test_new+
              blend_weights['struct']*test_structural)
test_gate040 = (pure_weights['new']*np.where(test9.p_positive.to_numpy()<.4,0,new_test_base)+
                pure_weights['struct']*test_structural040)
test_no_gate = new_test_base

test_audit = final_test[['id','movie_title','cinema_ids','date_show','horizon',
    'scale','observed_days','predicted_future_show','predicted_future_occupancy',
    'structural_norm']].copy()
test_audit['new_base_norm'] = new_test_base
test_audit['new_selected_norm'] = test_new
test_audit['structural_gated_norm'] = test_structural
test_audit['pure_new_norm'] = test_pure
test_audit['blend_norm'] = test_blend
test_audit['gate040_norm'] = test_gate040
test_audit.to_csv(OUT / 'test_predictions.csv',index=False)

sub_specs = [('submission_A.csv',test_pure),('submission_B.csv',test_blend),
             ('submission_C.csv',test_gate040)]
no_gate_report = metric_row('new_no_gate',oof_new,new_gate[0])
selected_report = metric_row('pure_new',oof_new,pure_new_oof)
if (no_gate_report['matched_mase'] < selected_report['matched_mase'] and
    no_gate_report['oof_mase'] <= selected_report['oof_mase']+.01):
    sub_specs.append(('submission_D.csv',test_no_gate))

submission_info = []
for filename, norm in sub_specs:
    tickets = np.rint(ticket_from_norm(norm,final_test.scale)).astype(np.int64)
    submission = sample[['id']].merge(pd.DataFrame({'id':final_test.id,
        'total_ticket':tickets}),on='id',how='left',sort=False,validate='one_to_one')
    assert submission.id.equals(sample.id)
    assert len(submission)==len(sample)==len(test)==72611
    assert submission.total_ticket.notna().all()
    assert np.isfinite(submission.total_ticket.to_numpy(float)).all()
    assert submission.total_ticket.ge(0).all()
    assert list(submission.columns)==['id','total_ticket']
    submission.to_csv(OUT / filename,index=False)
    submission_info.append(dict(file=filename,rows=len(submission),
        zero_pct=100*float(submission.total_ticket.eq(0).mean())))

oof_new['selected_new'] = new_selected
oof_new['structural_gated'] = structural_gate
oof_new['pure_new'] = pure_new_oof
oof_new['selected_blend'] = blend_oof
oof_new.to_csv(OUT / 'oof_predictions.csv',index=False)
final_selection = pd.DataFrame([
    metric_row('A9_submitted',oof_new,oof_new.best_blend_gated,cheap_test['gate_050']),
    metric_row('new_selected',oof_new,new_selected,test_new),
    metric_row('structural_gated',oof_new,structural_gate,test_structural),
    metric_row('pure_new',oof_new,pure_new_oof,test_pure),
    metric_row('selected_blend',oof_new,blend_oof,test_blend),
    metric_row('pure_new_gate040',oof_new,pure_new_gate040,test_gate040),
    metric_row('new_no_gate',oof_new,new_gate[0],test_no_gate)])
final_selection.to_csv(OUT / 'final_selection.csv',index=False)
final_preds = {'A9_submitted':oof_new.best_blend_gated.to_numpy(),
               'submission_A':pure_new_oof,'submission_B':blend_oof,
               'submission_C':pure_new_gate040}
final_slices = []
final_matched_folds = []
for name, pred in final_preds.items():
    for dimension, series in [('horizon',oof_new.horizon),('scale',oof_new.scale_bucket)]:
        for value in series.drop_duplicates():
            at = np.flatnonzero(series.eq(value).to_numpy())
            final_slices.append(dict(candidate=name,dimension=dimension,bucket=str(value),
                rows=len(at),mase=mase(oof_new.iloc[at],pred[at]),
                matched_mase=mase(oof_new.iloc[at],pred[at],True)))
    for fold, group in oof_new.groupby('fold'):
        at = group.index.to_numpy()
        final_matched_folds.append(dict(candidate=name,fold=int(fold),rows=len(group),
            mase=mase(group,pred[at]),matched_mase=mase(group,pred[at],True),
            complete_mase=mase(group.loc[group.observed_days.eq(3)],
                pred[at][group.observed_days.eq(3).to_numpy()])))
pd.DataFrame(final_slices).to_csv(OUT / 'final_slices.csv',index=False)
pd.DataFrame(final_matched_folds).to_csv(OUT / 'final_folds.csv',index=False)

summary = dict(seed=SEED, public_reference=dict(approach_0=.54384,approach_9=.51756),
    selected_new_model=selected_name, selected_gate=chosen_gate,
    selected_pure_new_weights=pure_weights, selected_blend_weights=blend_weights,
    auxiliary_quality=aux_quality.to_dict(orient='records'),
    final_selection=final_selection.to_dict(orient='records'),
    submissions=submission_info, elapsed_minutes=(time.time()-START_TIME)/60)
(OUT / 'run_summary.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
print('Submission pack:',submission_info,flush=True)
print('Final selection:\n',final_selection[['candidate','oof_mase',
    'complete_mase','matched_mase','fold_mean','worst_fold','test_zero_pct']]
    .round(5).to_string(index=False),flush=True)
print(f'Completed in {summary["elapsed_minutes"]:.1f} minutes.',flush=True)

