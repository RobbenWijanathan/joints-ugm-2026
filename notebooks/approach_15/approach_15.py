# %% [markdown]
# # Approach 15 — Test-Matched Domain Adaptation + Canonical Launch Curves
#
# Standalone reproducible script. All outputs stay in this folder's artifacts.
# Approach 9 artifacts are read only and serve as a frozen benchmark.

# %%
from pathlib import Path
import json
import os
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np
import pandas as pd
import lightgbm as lgb

SEED = 2026
np.random.seed(SEED)
ROOT = next((p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
             if (p / 'dataset' / 'train.csv').is_file()), None)
assert ROOT is not None, 'Run from within the project repository.'
DATA = ROOT / 'dataset'
OUT = ROOT / 'notebooks' / 'approach_15' / 'artifacts'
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

# Pair-level opening change.
for frame in [historical, forecast]:
    frame['ticket_change'] = frame.ticket_d3 - frame.ticket_d1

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

# %% [markdown]
# ## Phase 0: exact-title versus canonical-film opening
# Only explicit terminal format markers are removed. An unmatched or ambiguous
# metadata title is never fuzzy-joined. Two distinct cuts are retained for audit.

# %%
title_map = pd.DataFrame({'movie_title': pd.concat([
    train.movie_title, test_history.movie_title, test.movie_title]).drop_duplicates()})
title_map['film_group'] = film_key(title_map.movie_title)
title_map['format'] = np.select([
    title_map.movie_title.str.contains(r'\(IMAX\s*3D\)\s*$', case=False, regex=True),
    title_map.movie_title.str.contains(r'\(IMAX\s*2D\)\s*$', case=False, regex=True),
    title_map.movie_title.str.contains(r'\(3D\)\s*$', case=False, regex=True),
    title_map.movie_title.str.contains(r'\(2D\)\s*$', case=False, regex=True)],
    ['IMAX 3D', 'IMAX 2D', '3D', '2D'], default='STANDARD')
title_map['metadata_match'] = title_map.film_group.isin(metadata.film_group)
assert title_map.metadata_match.all(), 'Review unmatched film titles before canonicalizing.'
title_dates = train.groupby('movie_title').date_show.min().rename('exact_d1').reset_index()
title_dates = title_dates.merge(title_map, on='movie_title', validate='one_to_one')
title_dates['canonical_d1'] = title_dates.groupby('film_group').exact_d1.transform('min')
title_dates['offset_days'] = (title_dates.exact_d1 - title_dates.canonical_d1).dt.days
title_dates.to_csv(OUT / 'title_audit.csv', index=False)
test_title_dates = test.groupby('movie_title').date_show.min().rename('d4').reset_index()
test_title_dates = test_title_dates.merge(title_map, on='movie_title', validate='one_to_one')
test_title_dates['test_d1'] = test_title_dates.d4 - pd.Timedelta(days=3)
test_title_dates.to_csv(OUT / 'test_title_audit.csv', index=False)
format_rows = []
for label, frame in [('historical', historical_pairs), ('test', forecast_pairs)]:
    counted = frame[KEY].merge(title_map[['movie_title','format']],
                               on='movie_title', validate='many_to_one')
    for fmt, count in counted['format'].value_counts().items():
        format_rows.append({'population':label, 'format':fmt,
                            'pairs':int(count), 'fraction':float(count/len(counted))})
pd.DataFrame(format_rows).to_csv(OUT / 'format_distribution.csv', index=False)
canonical_origins = title_dates.set_index('movie_title').canonical_d1
canonical_eligible = canonical_origins[canonical_origins + pd.Timedelta(days=9) <= last_train_date]
canonical_pairs = build_pairs(train, canonical_eligible)
canonical = canonical_pairs.merge(pd.DataFrame({'horizon': range(1, 8)}), how='cross')
canonical['date_show'] = canonical.d1 + pd.to_timedelta(canonical.horizon + 2, unit='D')
canonical = canonical.merge(train[KEY + ['date_show', 'total_ticket']],
                            on=KEY + ['date_show'], how='left', validate='one_to_one')
canonical['total_ticket'] = canonical.total_ticket.fillna(0)
canonical = add_calendar(canonical)
for col in ['genre', 'age_rating']:
    canonical[col] = canonical[col].fillna('UNKNOWN').astype(str)
canonical = canonical.sort_values(['d1', 'movie_title', 'cinema_ids', 'horizon']).reset_index(drop=True)
canonical['row_id'] = np.arange(len(canonical))
canonical['ticket_change'] = canonical.ticket_d3 - canonical.ticket_d1

# The canonical candidate also receives D1–D3 context pooled across genuine
# format variants, while preserving the original exact-title pair targets.
CANON_FEATURES = ([f'canon_movie_ticket_d{d}' for d in (1, 2, 3)] +
                  [f'canon_active_cinemas_d{d}' for d in (1, 2, 3)] +
                  [f'canon_share_d{d}' for d in (1, 2, 3)])
def add_canonical_context(frame, history, origins_by_title):
    opening = history.merge(origins_by_title.rename('d1').rename_axis('movie_title').reset_index(),
                            on='movie_title', validate='many_to_one')
    opening['day'] = (opening.date_show-opening.d1).dt.days+1
    opening = opening.loc[opening.day.between(1,3)].copy()
    opening['film_group'] = film_key(opening.movie_title)
    context = opening.groupby(['film_group','day']).agg(
        canon_movie_ticket=('total_ticket','sum'),
        canon_active_cinemas=('cinema_ids','nunique')).reset_index()
    result = frame.copy()
    for d in [1,2,3]:
        daily = context.loc[context.day.eq(d), ['film_group','canon_movie_ticket',
                                                 'canon_active_cinemas']].rename(columns={
            'canon_movie_ticket': f'canon_movie_ticket_d{d}',
            'canon_active_cinemas': f'canon_active_cinemas_d{d}'})
        result = result.merge(daily, on='film_group', how='left', validate='many_to_one', sort=False)
        result[f'canon_movie_ticket_d{d}'] = result[f'canon_movie_ticket_d{d}'].fillna(0)
        result[f'canon_active_cinemas_d{d}'] = result[f'canon_active_cinemas_d{d}'].fillna(0)
        result[f'canon_share_d{d}'] = result[f'ticket_d{d}']/result[f'canon_movie_ticket_d{d}'].clip(lower=1)
    return result
canonical = add_canonical_context(canonical, train, canonical_origins)
forecast = add_canonical_context(forecast, test_history, test_origins)
for col in CAT_RAW:
    mapping = {value: i for i, value in enumerate(sorted(pd.concat([
        historical[col], canonical[col], forecast[col]]).astype(str).unique()))}
    for frame in [historical, canonical, forecast]:
        frame[f'{col}_code'] = frame[col].astype(str).map(mapping).astype('int32')

def population_profile(label, pairs):
    out = {'population': label, 'pairs': len(pairs),
           'complete_pct': pairs.observed_days.eq(3).mean(),
           'mean_observed_days': pairs.observed_days.mean(),
           'median_scale': pairs.scale.median(),
           'zero_d3_pct': pairs.ticket_d3.eq(0).mean(),
           'mean_active_cinemas_d3': pairs.active_cinemas_d3.mean(),
           'median_movie_ticket_d3': pairs.movie_ticket_d3.median(),
           'median_share_d3': pairs.share_last.median(),
           'median_ratio_21': pairs.ratio_21.median(),
           'median_ratio_32': pairs.ratio_32.median()}
    for day in [1, 2, 3]:
        out[f'observed_{day}_pct'] = pairs.observed_days.eq(day).mean()
    return out

profiles = pd.DataFrame([population_profile('exact', historical_pairs),
                         population_profile('canonical', canonical_pairs),
                         population_profile('test', forecast_pairs)])
profiles.to_csv(OUT / 'episode_population_comparison.csv', index=False)
test_profile = profiles.set_index('population').loc['test']
comparison_features = ['complete_pct', 'mean_observed_days', 'zero_d3_pct',
                       'mean_active_cinemas_d3', 'median_scale',
                       'median_movie_ticket_d3', 'median_share_d3',
                       'median_ratio_21', 'median_ratio_32']
distance = {}
for definition in ['exact', 'canonical']:
    val = profiles.set_index('population').loc[definition]
    distance[definition] = float(np.mean([abs(np.log1p(val[c]) - np.log1p(test_profile[c]))
                                          for c in comparison_features]))
chosen_definition = min(distance, key=distance.get)
print('Launch audit:', distance, 'selected:', chosen_definition,
      'historical nonzero offsets:', int(title_dates.offset_days.gt(0).sum()), flush=True)

# %% [markdown]
# ## Distribution shift; group-held-out classifier and cross-fitted weights

# %%
DOMAIN_FEATURES = [c for c in dict.fromkeys(A_FEATURES + ['opening_zero_count'])
                   if c not in ['target_month', 'target_day_of_month', 'holiday_name_code']]
domain_pairs = pd.concat([historical.drop_duplicates(KEY).assign(domain=0),
                          forecast.drop_duplicates(KEY).assign(domain=1)], ignore_index=True)
for col in CAT_RAW:
    domain_pairs[f'{col}_code'] = domain_pairs[col].astype(str).map({
        value: i for i, value in enumerate(sorted(pd.concat([
            historical[col], forecast[col]]).astype(str).unique()))}).astype('int32')
DOMAIN_FEATURES = [x for x in DOMAIN_FEATURES if x in domain_pairs]
domain_pairs['domain_group'] = domain_pairs.film_group
splitter = GroupKFold(n_splits=5)
domain_oof = np.full(len(domain_pairs), np.nan)
domain_aucs = []
domain_importance = []
def domain_model():
    return lgb.LGBMClassifier(n_estimators=100, learning_rate=.05, num_leaves=15,
        min_child_samples=80, colsample_bytree=.8, reg_lambda=3,
        random_state=SEED, n_jobs=4, verbosity=-1)
for tr, va in splitter.split(domain_pairs, domain_pairs.domain, domain_pairs.domain_group):
    mod = domain_model()
    mod.fit(domain_pairs.iloc[tr][DOMAIN_FEATURES], domain_pairs.iloc[tr].domain)
    domain_oof[va] = mod.predict_proba(domain_pairs.iloc[va][DOMAIN_FEATURES])[:, 1]
    domain_aucs.append(roc_auc_score(domain_pairs.iloc[va].domain, domain_oof[va]))
    domain_importance.append(mod.feature_importances_)
domain_auc = roc_auc_score(domain_pairs.domain, domain_oof)
domain_final = domain_model().fit(domain_pairs[DOMAIN_FEATURES], domain_pairs.domain)
pd.DataFrame({'feature': DOMAIN_FEATURES,
              'importance': np.mean(domain_importance, axis=0)}).sort_values(
                  'importance', ascending=False).to_csv(OUT / 'domain_importance.csv', index=False)
domain_pairs['domain_probability_oof'] = domain_oof
domain_pairs[['film_group', 'domain', 'domain_probability_oof']].to_csv(
    OUT / 'domain_probability_audit.csv', index=False)
pair_domain = domain_pairs.iloc[:len(historical_pairs)][KEY + ['domain_probability_oof']]
historical = historical.merge(pair_domain, on=KEY, validate='many_to_one', sort=False)
canonical = canonical.merge(pair_domain, on=KEY, how='left', validate='many_to_one', sort=False)
for frame in [historical, canonical]:
    p = frame.domain_probability_oof.clip(.01, .99).to_numpy()
    raw = p / (1-p)
    for cap in [3, 5, 10]:
        w = np.minimum(raw, cap)
        frame[f'domain_w{cap}'] = w / w.mean()
test_domain_probability = domain_oof[len(historical_pairs):]
forecast = forecast.merge(domain_pairs.iloc[len(historical_pairs):][KEY + ['domain_probability_oof']],
                          on=KEY, validate='many_to_one', sort=False)
print('Domain AUC:', round(domain_auc, 5), 'folds:', np.round(domain_aucs, 4), flush=True)

def psi(reference, current):
    a, b = np.asarray(reference, float), np.asarray(current, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    bins = np.unique(np.quantile(np.r_[a, b], np.linspace(0, 1, 11)))
    if len(bins) < 3:
        return 0.0
    bins[0], bins[-1] = -np.inf, np.inf
    x, y = np.histogram(a, bins=bins)[0]/len(a), np.histogram(b, bins=bins)[0]/len(b)
    x, y = np.clip(x, .0001, 1), np.clip(y, .0001, 1)
    return float(np.sum((x-y)*np.log(x/y)))
shift = pd.DataFrame([{'feature': c, 'historical_median': historical[c].median(),
                       'test_median': forecast[c].median(),
                       'psi': psi(historical[c], forecast[c])}
                      for c in DOMAIN_FEATURES if pd.api.types.is_numeric_dtype(historical[c])])
shift.sort_values('psi', ascending=False).to_csv(OUT / 'distribution_shift.csv', index=False)

# %% [markdown]
# ## Strict past-only cinema/city priors
# A film contributes only after all seven targets have passed. Smoothed medians
# use row counts as support, with city/global backoff. No future label is input.

# %%
PRIOR_KEYS = {'cinema': ['cinema_ids', 'horizon'],
              'city': ['city_name', 'horizon'],
              'cinema_weekday': ['cinema_ids', 'target_weekday', 'horizon'],
              'city_weekday': ['city_name', 'target_weekday', 'horizon'],
              'cinema_scale': ['cinema_ids', 'scale_bucket', 'horizon']}
PRIOR_VALUES = ['target_norm', 'target_ratio', 'occupation_rate_future', 'ticket_per_show_future']
PRIOR_COLS = [f'prior_{name}_{value}' for name in PRIOR_KEYS for value in PRIOR_VALUES]
PRIOR_COLS += [f'prior_{name}_support' for name in PRIOR_KEYS]
historical['target_norm'] = historical.total_ticket / historical.scale
historical['target_ratio'] = historical.total_ticket / historical.ticket_d3.clip(lower=1)
canonical['target_norm'] = canonical.total_ticket / canonical.scale
canonical['target_ratio'] = canonical.total_ticket / canonical.ticket_d3.clip(lower=1)
for frame in [historical, canonical, forecast]:
    frame['scale_bucket'] = np.searchsorted([10, 50, 200], frame.scale.to_numpy(), side='right')
future_aux = train[KEY + ['date_show', 'occupation_rate', 'total_show']].rename(
    columns={'occupation_rate': 'occupation_rate_future', 'total_show': 'future_shows'})
historical = historical.merge(future_aux, on=KEY + ['date_show'], how='left', validate='one_to_one')
historical['occupation_rate_future'] = historical.occupation_rate_future.fillna(0)
historical['ticket_per_show_future'] = historical.total_ticket / historical.future_shows.fillna(0).clip(lower=1)
historical['last_film_target'] = historical.film_group.map(group_dates.last_target)

def prior_values(source, query):
    result = pd.DataFrame(index=query.index)
    global_med = {v: float(source[v].median()) if len(source) else 0.0 for v in PRIOR_VALUES}
    for name, keys in PRIOR_KEYS.items():
        if len(source):
            grouped = source.groupby(keys, observed=True)[PRIOR_VALUES].agg(['median', 'size'])
            grouped.columns = ['_'.join(x) for x in grouped.columns]
            matched = query[keys].merge(grouped.reset_index(), on=keys, how='left', sort=False)
            support = matched[f'{PRIOR_VALUES[0]}_size'].fillna(0).to_numpy(float)
            for value in PRIOR_VALUES:
                local = matched[f'{value}_median'].fillna(global_med[value]).to_numpy(float)
                result[f'prior_{name}_{value}'] = (support*local + 30*global_med[value])/(support+30)
            result[f'prior_{name}_support'] = support
        else:
            for value in PRIOR_VALUES:
                result[f'prior_{name}_{value}'] = global_med[value]
            result[f'prior_{name}_support'] = 0.0
    return result

prior_chunks = []
for film, block in historical.groupby('film_group', sort=False):
    earlier = historical.loc[historical.last_film_target < block.d1.min()]
    prior_chunks.append(prior_values(earlier, block))
historical[PRIOR_COLS] = pd.concat(prior_chunks).sort_index()[PRIOR_COLS]
assert historical[PRIOR_COLS].notna().all().all()
print('Past-only priors built.', flush=True)

MODEL_FEATURES = [c for c in A_FEATURES if c not in ['target_month', 'target_day_of_month']]
MODEL_FEATURES = list(dict.fromkeys(MODEL_FEATURES + PRIOR_COLS + ['scale_bucket']))
CORE_FEATURES = [c for c in MODEL_FEATURES if c not in PRIOR_COLS]
CAT_FEATURES = [c for c in CAT_CODES if c in MODEL_FEATURES]
PARAMS = {'objective': 'regression_l1', 'n_estimators': 90, 'learning_rate': .06,
          'num_leaves': 15, 'min_child_samples': 45, 'colsample_bytree': .85,
          'reg_alpha': .1, 'reg_lambda': 3, 'random_state': SEED,
          'n_jobs': 4, 'verbosity': -1}
SMALL_LEAF_PARAMS = PARAMS | {'num_leaves': 9, 'min_child_samples': 60,
                               'colsample_bytree': .75, 'reg_lambda': 5}
LARGE_LEAF_PARAMS = PARAMS | {'num_leaves': 23, 'min_child_samples': 60,
                               'n_estimators': 120, 'learning_rate': .04,
                               'colsample_bytree': .85, 'reg_alpha': .5,
                               'reg_lambda': 5}

def prepare_fit(fit, valid, use_priors=True):
    if not use_priors:
        cols = CORE_FEATURES + CANON_FEATURES if CANON_FEATURES[0] in fit else CORE_FEATURES
        return fit, valid, cols
    prior = prior_values(fit, valid)
    valid = valid.copy()
    valid[PRIOR_COLS] = prior[PRIOR_COLS].to_numpy()
    return fit, valid, MODEL_FEATURES

def fit_direct(fit, valid, target='target_norm', weight_cap=None,
               complete=False, keep_fraction=1.0, use_priors=True, params=None):
    fit, valid, cols = prepare_fit(fit, valid, use_priors)
    if complete:
        fit = fit.loc[fit.observed_days.eq(3)]
    if keep_fraction < 1:
        cutoff = fit.domain_probability_oof.quantile(1-keep_fraction)
        fit = fit.loc[fit.domain_probability_oof.ge(cutoff)]
    result = np.zeros(len(valid))
    models = {}
    for horizon in range(1, 8):
        tr = fit.loc[fit.horizon.eq(horizon)]
        va = valid.loc[valid.horizon.eq(horizon)]
        if not len(va):
            continue
        model = lgb.LGBMRegressor(**(params or PARAMS))
        weights = tr[f'domain_w{weight_cap}'] if weight_cap else None
        model.fit(tr[cols], tr[target], sample_weight=weights,
                  categorical_feature=[c for c in CAT_FEATURES if c in cols])
        raw = np.maximum(model.predict(va[cols]), 0)
        predicted = raw*va.scale.to_numpy() if target == 'target_norm' else raw*va.ticket_d3.to_numpy()
        result[np.flatnonzero(valid.horizon.eq(horizon))] = predicted
        models[horizon] = model
    return result, models

def fit_hurdle(fit, valid, threshold=.50):
    fit, valid, cols = prepare_fit(fit, valid)
    out = np.zeros(len(valid)); probabilities = np.zeros(len(valid))
    positive_prediction = np.zeros(len(valid))
    models = {}
    for h in range(1, 8):
        tr, va = fit.loc[fit.horizon.eq(h)], valid.loc[valid.horizon.eq(h)]
        if not len(va):
            continue
        classifier = lgb.LGBMClassifier(n_estimators=75, learning_rate=.06, num_leaves=11,
            min_child_samples=60, reg_lambda=3, random_state=SEED, n_jobs=4, verbosity=-1)
        zero = tr.total_ticket.eq(0).astype(int)
        if zero.nunique() == 1:
            pzero = np.full(len(va), float(zero.iloc[0]))
            classifier = None
        else:
            classifier.fit(tr[cols], zero, categorical_feature=[c for c in CAT_FEATURES if c in cols])
            pzero = classifier.predict_proba(va[cols])[:, 1]
        positive = tr.loc[tr.total_ticket.gt(0)]
        reg = lgb.LGBMRegressor(**PARAMS)
        reg.fit(positive[cols], positive.target_norm,
                categorical_feature=[c for c in CAT_FEATURES if c in cols])
        pred = np.maximum(reg.predict(va[cols]), 0)*va.scale.to_numpy()
        at = np.flatnonzero(valid.horizon.eq(h))
        out[at] = np.where(pzero >= threshold, 0, pred)
        probabilities[at] = pzero
        positive_prediction[at] = pred
        models[h] = (classifier, reg)
    return out, probabilities, models, positive_prediction

def movie_table(rows, labeled):
    group = ['movie_title', 'horizon']
    take = ['film_group', 'd1', 'date_show', 'movie_ticket_d1', 'movie_ticket_d2',
            'movie_ticket_d3', 'movie_show_d3', 'movie_occupancy_d3',
            'active_cinemas_d3', 'active_cities_d3', 'genre_code',
            'age_rating_code', 'target_weekday', 'target_holiday', 'horizon']
    film = rows.groupby(group, sort=False).first().reset_index()
    film['movie_scale'] = film[['movie_ticket_d1', 'movie_ticket_d2', 'movie_ticket_d3']].mean(axis=1).clip(lower=1)
    if labeled:
        total = rows.groupby(group, sort=False).total_ticket.sum().rename('movie_target').reset_index()
        film = film.merge(total, on=group, validate='one_to_one')
        film['movie_target_norm'] = film.movie_target / film.movie_scale
    return film

MOVIE_FEATURES = ['movie_ticket_d1', 'movie_ticket_d2', 'movie_ticket_d3',
    'movie_show_d3', 'movie_occupancy_d3', 'active_cinemas_d3', 'active_cities_d3',
    'genre_code', 'age_rating_code', 'target_weekday', 'target_holiday', 'movie_scale']

def fit_movie(fit, valid, share='d3'):
    train_movie, val_movie = movie_table(fit, True), movie_table(valid, False)
    movie_pred = np.zeros(len(val_movie)); models = {}
    for h in range(1, 8):
        tr = train_movie.loc[train_movie.horizon.eq(h)]
        va = val_movie.loc[val_movie.horizon.eq(h)]
        if not len(va): continue
        mod = lgb.LGBMRegressor(**(PARAMS | {'num_leaves': 9, 'min_child_samples': 12}))
        mod.fit(tr[MOVIE_FEATURES], tr.movie_target_norm)
        movie_pred[np.flatnonzero(val_movie.horizon.eq(h))] = np.maximum(
            mod.predict(va[MOVIE_FEATURES]), 0)*va.movie_scale.to_numpy()
        models[h] = mod
    val_movie['pred_movie_total'] = movie_pred
    work = valid[['movie_title', 'horizon', 'ticket_d1', 'ticket_d2', 'ticket_d3',
                  'cinema_ids', 'city_name']].merge(
        val_movie[['movie_title', 'horizon', 'pred_movie_total']],
        on=['movie_title', 'horizon'], validate='many_to_one', sort=False)
    if share == 'd3':
        raw_share = work.ticket_d3.to_numpy(float) + .01
    elif share == 'weighted':
        raw_share = (.2*work.ticket_d1 + .3*work.ticket_d2 + .5*work.ticket_d3).to_numpy(float) + .01
    else:
        strength = fit.groupby('cinema_ids').target_norm.median().to_dict()
        raw_share = (.8*work.ticket_d3 + .2*work.cinema_ids.map(strength).fillna(0)).to_numpy(float) + .01
    work['raw_share'] = raw_share
    denom = work.groupby(['movie_title', 'horizon']).raw_share.transform('sum').clip(lower=.01)
    return (work.pred_movie_total*work.raw_share/denom).to_numpy(), models

def weighted_mase(rows, prediction, weights=None):
    err = np.abs(rows.total_ticket.to_numpy()-np.asarray(prediction))/rows.scale.to_numpy()
    return float(np.average(err, weights=weights)) if len(err) else np.nan

def score_set(rows, pred):
    return {'ordinary_oof': weighted_mase(rows, pred),
            'complete_oof': weighted_mase(rows.loc[rows.observed_days.eq(3)],
                np.asarray(pred)[rows.observed_days.eq(3).to_numpy()]),
            'domain_weighted_oof': weighted_mase(rows, pred, rows.domain_w5),
            'test_coverage_oof': weighted_mase(rows, pred, rows.observed_days.map(coverage_weights))}

# Approach 9 OOF is aligned by immutable target keys; its existing model is not retrained.
frozen_oof = pd.read_csv(ROOT / 'notebooks' / 'approach_9' / 'artifacts' / 'oof_all_experts.csv',
                         dtype={'cinema_ids': str}, parse_dates=['date_show'])
frozen_oof['E0'] = np.maximum(frozen_oof.best_blend_gated, 0)*frozen_oof.scale
frozen_test = pd.read_csv(ROOT / 'notebooks' / 'approach_9' / 'artifacts' / 'test_predictions.csv')
assert frozen_test.id.equals(test.id)
historical = historical.merge(frozen_oof[KEY + ['date_show', 'E0', 'fold']],
                              on=KEY + ['date_show'], how='left', validate='one_to_one', sort=False)

# Folds 1–4 drive numerical selection. Fold 5 is a late diagnostic. During
# development it revealed that blending could destroy Approach 9's zeros, so
# the final blend design also tests a zero-preserving variant. Its late score
# must no longer be described as an untouched confirmatory estimate.
EXPERIMENTS = {
    'exact_unweighted': dict(kind='direct', weight_cap=None, complete=False, keep_fraction=1),
    'exact_smallleaf': dict(kind='direct', weight_cap=None, complete=False,
                            keep_fraction=1, params=SMALL_LEAF_PARAMS),
    'exact_largeleaf': dict(kind='direct', weight_cap=None, complete=False,
                            keep_fraction=1, params=LARGE_LEAF_PARAMS),
    'exact_weight3': dict(kind='direct', weight_cap=3, complete=False, keep_fraction=1),
    'exact_weight5': dict(kind='direct', weight_cap=5, complete=False, keep_fraction=1),
    'exact_weight10': dict(kind='direct', weight_cap=10, complete=False, keep_fraction=1),
    'exact_complete': dict(kind='direct', weight_cap=None, complete=True, keep_fraction=1),
    'exact_complete_weight5': dict(kind='direct', weight_cap=5, complete=True, keep_fraction=1),
    'exact_filter90': dict(kind='direct', weight_cap=None, complete=False, keep_fraction=.90),
    'exact_filter75': dict(kind='direct', weight_cap=None, complete=False, keep_fraction=.75),
    'exact_filter50': dict(kind='direct', weight_cap=None, complete=False, keep_fraction=.50),
    'exact_ratio': dict(kind='ratio'),
    'canonical_norm': dict(kind='canonical'),
    'hurdle_050': dict(kind='hurdle'),
    'movie_d3': dict(kind='movie', share='d3'),
    'movie_weighted': dict(kind='movie', share='weighted'),
    'movie_smoothed': dict(kind='movie', share='smoothed')}

def fold_blocks(frame, fold):
    start, end = FOLD_STARTS[fold-1], FOLD_ENDS[fold-1]
    dates = frame.groupby('film_group').agg(first=('d1', 'min'), last=('date_show', 'max'))
    fitting = set(dates.index[dates['last'] < start])
    validation = set(dates.index[dates['first'].ge(start) & dates['first'].lt(end)])
    fit = frame.loc[frame.film_group.isin(fitting)]
    val = frame.loc[frame.film_group.isin(validation)]
    assert fit.date_show.max() < val.d1.min()
    return fit, val

def predict_experiment(name, fit, valid):
    settings = EXPERIMENTS[name]
    kind = settings['kind']
    if kind == 'direct':
        return fit_direct(fit, valid, **{k:v for k,v in settings.items() if k != 'kind'})[0]
    if kind == 'ratio':
        return fit_direct(fit, valid, target='target_ratio')[0]
    if kind == 'hurdle':
        threshold = float(name.split('_')[-1])/100
        return fit_hurdle(fit, valid, threshold=threshold)[0]
    if kind == 'movie':
        return fit_movie(fit, valid, settings['share'])[0]
    if kind == 'canonical':
        return fit_direct(fit, valid, use_priors=False)[0]
    raise ValueError(name)

def evaluate(name, folds):
    frame = canonical if name == 'canonical_norm' else historical
    parts = []
    for fold in folds:
        fit, val = fold_blocks(frame, fold)
        if name == 'hurdle_050':
            pred, pzero, _, positive = fit_hurdle(fit, val)
        else:
            pred = predict_experiment(name, fit, val)
        part = val[KEY + ['date_show', 'row_id', 'film_group', 'd1', 'horizon',
                          'city_name', 'scale', 'observed_days', 'total_ticket',
                          'domain_w5', 'E0'] if 'E0' in val else
                          KEY + ['date_show', 'row_id', 'film_group', 'd1', 'horizon',
                          'city_name', 'scale', 'observed_days', 'total_ticket', 'domain_w5']].copy()
        part['fold'] = fold
        part['candidate'] = name
        part['prediction'] = pred
        if name == 'hurdle_050':
            part['pzero'] = pzero
            part['positive_prediction'] = positive
        parts.append(part)
        print(name, 'fold', fold, 'MASE', round(weighted_mase(val, pred), 5), flush=True)
    return pd.concat(parts, ignore_index=True)

selection_parts = []
for candidate in EXPERIMENTS:
    selection_parts.append(evaluate(candidate, range(1, 5)))
for threshold in [.40, .45, .55, .60]:
    variant = selection_parts[[p.candidate.iloc[0] for p in selection_parts].index('hurdle_050')].copy()
    name = f'hurdle_{int(round(threshold*100)):03d}'
    EXPERIMENTS[name] = dict(kind='hurdle')
    variant['candidate'] = name
    variant['prediction'] = np.where(variant.pzero >= threshold, 0, variant.positive_prediction)
    selection_parts.append(variant)
selection_oof = pd.concat(selection_parts, ignore_index=True)
OOF_SAVE_COLUMNS = ['candidate', 'row_id', 'fold', 'horizon', 'scale',
    'observed_days', 'total_ticket', 'domain_w5', 'E0', 'prediction',
    'pzero', 'positive_prediction']
selection_oof.reindex(columns=OOF_SAVE_COLUMNS).to_csv(OUT / 'selection_oof.csv', index=False)

# %% [markdown]
# ## Candidate choice on folds 1–4 only; late fold is a one-time audit

# %%
def aligned_a9(rows):
    if 'E0' in rows and rows.E0.notna().all():
        return rows
    result = rows.drop(columns='E0', errors='ignore').merge(
        frozen_oof[KEY + ['date_show', 'E0']], on=KEY + ['date_show'],
        how='left', validate='many_to_one', sort=False)
    return result

selection_rows = []
for name, rows in selection_oof.groupby('candidate', sort=False):
    rows = aligned_a9(rows)
    pred = rows.prediction.to_numpy()
    metrics = score_set(rows, pred)
    fold_scores = [weighted_mase(block, block.prediction) for _, block in rows.groupby('fold')]
    correlation = np.nan
    common = rows.E0.notna().to_numpy()
    if common.sum() > 100:
        new_error = (rows.total_ticket.to_numpy()-pred)[common]/rows.scale.to_numpy()[common]
        old_error = (rows.total_ticket.to_numpy()-rows.E0.to_numpy())[common]/rows.scale.to_numpy()[common]
        correlation = float(np.corrcoef(new_error, old_error)[0, 1])
    selection_rows.append({'candidate': name, **metrics, 'fold_mean': np.mean(fold_scores),
        'worst_fold': np.max(fold_scores), 'fold4': fold_scores[-1],
        'error_corr_A9': correlation})
selection_summary = pd.DataFrame(selection_rows)
selection_summary['selection_objective'] = (.4*selection_summary.fold4 +
    .3*selection_summary.domain_weighted_oof + .2*selection_summary.complete_oof +
    .1*selection_summary.ordinary_oof)
selection_summary.sort_values('selection_objective').to_csv(OUT / 'candidate_selection.csv', index=False)
eligible = selection_summary.loc[selection_summary.candidate.ne('canonical_norm')]
selected_new = eligible.sort_values('selection_objective').candidate.iloc[0]
canonical_gap = float(selection_summary.set_index('candidate').loc['canonical_norm', 'selection_objective'] -
                      selection_summary.set_index('candidate').loc[selected_new, 'selection_objective'])
print('Chosen before shadow:', selected_new, 'canonical gap:', round(canonical_gap, 5), flush=True)

# Strict convex blend grid uses only matching folds 1–4.
selected_rows = aligned_a9(selection_oof.loc[selection_oof.candidate.eq(selected_new)].copy())
assert selected_rows.E0.notna().all(), 'Frozen Approach 9 OOF alignment failed.'
grid = []
for weight in np.arange(0, 1.0001, .1):
    pred = weight*selected_rows.prediction + (1-weight)*selected_rows.E0
    fold_scores = [weighted_mase(block, pred[block.index]) for _, block in selected_rows.groupby('fold')]
    grid.append({'new_weight': round(float(weight), 3), **score_set(selected_rows, pred),
                 'fold4': fold_scores[-1], 'worst_fold': max(fold_scores)})
blend_grid = pd.DataFrame(grid)
blend_grid['selection_objective'] = (.4*blend_grid.fold4 + .3*blend_grid.domain_weighted_oof +
    .2*blend_grid.complete_oof + .1*blend_grid.ordinary_oof)
coarse = float(blend_grid.sort_values('selection_objective').new_weight.iloc[0])
for weight in np.arange(max(0, coarse-.1), min(1, coarse+.1)+.0001, .025):
    if np.isclose(blend_grid.new_weight, weight).any(): continue
    pred = weight*selected_rows.prediction + (1-weight)*selected_rows.E0
    fold_scores = [weighted_mase(block, pred[block.index]) for _, block in selected_rows.groupby('fold')]
    blend_grid.loc[len(blend_grid)] = {'new_weight': round(float(weight), 3),
        **score_set(selected_rows, pred), 'fold4': fold_scores[-1],
        'worst_fold': max(fold_scores), 'selection_objective':
        .4*fold_scores[-1] + .3*weighted_mase(selected_rows, pred, selected_rows.domain_w5) +
        .2*weighted_mase(selected_rows.loc[selected_rows.observed_days.eq(3)],
            pred[selected_rows.observed_days.eq(3).to_numpy()]) +
        .1*weighted_mase(selected_rows, pred)}
blend_grid.sort_values('selection_objective').to_csv(OUT / 'blend_grid.csv', index=False)
a9_select = score_set(selected_rows, selected_rows.E0)
safe_blends = blend_grid.loc[(blend_grid.ordinary_oof <= a9_select['ordinary_oof']+.03) &
                             (blend_grid.worst_fold <= blend_grid.loc[blend_grid.new_weight.eq(0),
                                                                      'worst_fold'].iloc[0]+.10)]
blend_weight = float(safe_blends.sort_values('selection_objective').new_weight.iloc[0]) if len(safe_blends) else 0.0
blend_expert = selected_new
blend_gate = False
# Search one additional expert at a time on the same strict OOF rows. This
# matters because a weaker but less correlated movie expert can help A9.
other_blends = []
for expert in ['movie_d3', 'movie_smoothed', 'hurdle_040', 'exact_complete_weight5']:
    rows = aligned_a9(selection_oof.loc[selection_oof.candidate.eq(expert)].copy())
    baseline = score_set(rows, rows.E0)
    old_worst = max(weighted_mase(x, x.E0) for _, x in rows.groupby('fold'))
    for preserve_zero in [False, True]:
        for weight in np.arange(.025, .501, .025):
            pred = (1-weight)*rows.E0.to_numpy()+weight*rows.prediction.to_numpy()
            if preserve_zero:
                pred = np.where(rows.E0.to_numpy()<=0, 0, pred)
            metric = score_set(rows, pred)
            folds = [weighted_mase(x, pred[np.isin(rows.index, x.index)])
                     for _, x in rows.groupby('fold')]
            objective = (.4*folds[-1]+.3*metric['domain_weighted_oof']+
                         .2*metric['complete_oof']+.1*metric['ordinary_oof'])
            if metric['ordinary_oof'] <= baseline['ordinary_oof']+.03 and max(folds) <= old_worst+.10:
                other_blends.append({'expert': expert, 'new_weight': round(float(weight),3),
                                     'preserve_a9_zeros': preserve_zero,
                                     **metric, 'fold4': folds[-1], 'worst_fold':max(folds),
                                     'selection_objective': objective})
other_blends = pd.DataFrame(other_blends)
other_blends.to_csv(OUT / 'diverse_blend_grid.csv', index=False)
best_other = other_blends.sort_values('selection_objective').iloc[0]
if best_other.selection_objective < blend_grid.loc[blend_grid.new_weight.eq(blend_weight),
                                                     'selection_objective'].iloc[0]:
    blend_expert = best_other.expert
    blend_weight = float(best_other.new_weight)
    blend_gate = bool(best_other.preserve_a9_zeros)
    selected_rows = aligned_a9(selection_oof.loc[selection_oof.candidate.eq(blend_expert)].copy())
print('Selected blend:', blend_expert, 'new weight:', blend_weight,
      'preserve A9 zeros:', blend_gate, flush=True)

# The score on fold 5 is a development diagnostic, not fresh confirmation.
shadow_parts = []
for name in list(EXPERIMENTS):
    if name.startswith('hurdle_') and name != 'hurdle_050':
        continue
    shadow_parts.append(evaluate(name, [5]))
base_hurdle_shadow = next(x for x in shadow_parts if x.candidate.iloc[0] == 'hurdle_050')
for threshold in [.40, .45, .55, .60]:
    variant = base_hurdle_shadow.copy()
    variant['candidate'] = f'hurdle_{int(round(threshold*100)):03d}'
    variant['prediction'] = np.where(variant.pzero >= threshold, 0, variant.positive_prediction)
    shadow_parts.append(variant)
shadow_oof = pd.concat(shadow_parts, ignore_index=True)
shadow_oof.reindex(columns=OOF_SAVE_COLUMNS).to_csv(OUT / 'shadow_oof.csv', index=False)

all_oof = pd.concat([selection_oof, shadow_oof], ignore_index=True)
report_rows = []
for name, all_rows in all_oof.groupby('candidate', sort=False):
    train_rows, shadow = (aligned_a9(x.copy()) for x in [
        all_rows.loc[all_rows.fold.ne(5)], all_rows.loc[all_rows.fold.eq(5)]])
    metrics = score_set(train_rows, train_rows.prediction)
    fold_scores = [weighted_mase(x, x.prediction) for _, x in train_rows.groupby('fold')]
    common = train_rows.E0.notna().to_numpy()
    if common.sum()>100:
        new_error = ((train_rows.total_ticket-train_rows.prediction)/train_rows.scale).to_numpy()[common]
        old_error = ((train_rows.total_ticket-train_rows.E0)/train_rows.scale).to_numpy()[common]
        corr = float(np.corrcoef(new_error, old_error)[0, 1])
    else: corr = np.nan
    report_rows.append({'candidate': name, **metrics,
        'latest_shadow_test': weighted_mase(shadow, shadow.prediction),
        'fold_mean': np.mean(fold_scores), 'worst_fold': max(fold_scores),
        'error_corr_A9': corr,
        'validation_zero_rate': float(train_rows.prediction.eq(0).mean())})
ablation = pd.DataFrame(report_rows)
a9_valid = aligned_a9(selection_oof.loc[selection_oof.candidate.eq('exact_unweighted')].copy())
a9_shadow = aligned_a9(shadow_oof.loc[shadow_oof.candidate.eq('exact_unweighted')].copy())
ablation.loc[len(ablation)] = {'candidate': 'Approach 9 frozen', **score_set(a9_valid, a9_valid.E0),
    'latest_shadow_test': weighted_mase(a9_shadow, a9_shadow.E0),
    'fold_mean': np.mean([weighted_mase(x, x.E0) for _, x in a9_valid.groupby('fold')]),
    'worst_fold': max(weighted_mase(x, x.E0) for _, x in a9_valid.groupby('fold')),
    'error_corr_A9': 1.0,
    'validation_zero_rate': float(a9_valid.E0.eq(0).mean())}
blend_valid = selected_rows.copy()
blend_valid['prediction'] = blend_weight*blend_valid.prediction+(1-blend_weight)*blend_valid.E0
if blend_gate:
    blend_valid['prediction'] = np.where(blend_valid.E0.le(0), 0, blend_valid.prediction)
shadow_best = aligned_a9(shadow_oof.loc[shadow_oof.candidate.eq(blend_expert)].copy())
shadow_blend = blend_weight*shadow_best.prediction+(1-blend_weight)*shadow_best.E0
if blend_gate:
    shadow_blend = np.where(shadow_best.E0.le(0), 0, shadow_blend)
ablation.loc[len(ablation)] = {'candidate': 'selected_blend',
    **score_set(blend_valid, blend_valid.prediction),
    'latest_shadow_test': weighted_mase(shadow_best, shadow_blend),
    'fold_mean': np.mean([weighted_mase(x, x.prediction) for _,x in blend_valid.groupby('fold')]),
    'worst_fold': max(weighted_mase(x, x.prediction) for _,x in blend_valid.groupby('fold')),
    'validation_zero_rate': float(blend_valid.prediction.eq(0).mean()),
    'error_corr_A9': float(np.corrcoef(
        ((blend_valid.total_ticket-blend_valid.prediction)/blend_valid.scale),
        ((blend_valid.total_ticket-blend_valid.E0)/blend_valid.scale))[0,1])}

# Slice diagnostics and error correlations for all strict OOF experts.
slices = []
for name, rows in all_oof.groupby('candidate'):
    for dimension, series in [('horizon', rows.horizon),
                              ('scale', pd.cut(rows.scale, [0,10,50,200,np.inf],
                                 labels=['<=10','10-50','50-200','>200']))]:
        for value in series.dropna().unique():
            block = rows.loc[series.eq(value)]
            slices.append({'candidate': name, 'dimension': dimension, 'value': str(value),
                           'rows': len(block), 'mase': weighted_mase(block, block.prediction)})
pd.DataFrame(slices).to_csv(OUT / 'expert_slices.csv', index=False)

# %% [markdown]
# ## Fit full historical set and produce strictly checked submission pack

# %%
def final_prediction(name):
    if name == 'canonical_norm':
        return fit_direct(canonical, forecast, use_priors=False)[0]
    if name.startswith('hurdle_'):
        return fit_hurdle(historical, forecast, threshold=float(name.split('_')[-1])/100)[0]
    return predict_experiment(name, historical, forecast)

single_test = final_prediction(selected_new)
single_test = np.maximum(np.rint(single_test), 0)
frozen_test_tickets = frozen_test.prediction.to_numpy(float)
assert np.isfinite(frozen_test_tickets).all()
blend_expert_test = single_test if blend_expert == selected_new else final_prediction(blend_expert)
blend_test = blend_weight*blend_expert_test+(1-blend_weight)*frozen_test_tickets
if blend_gate:
    blend_test = np.where(frozen_test_tickets<=0, 0, blend_test)
blend_test = np.maximum(np.rint(blend_test), 0)
hurdle_choices = selection_summary.loc[selection_summary.candidate.str.startswith('hurdle_')]
alternative_hurdle = hurdle_choices.sort_values('selection_objective').candidate.iloc[0]
if alternative_hurdle == selected_new and len(hurdle_choices)>1:
    alternative_hurdle = hurdle_choices.sort_values('selection_objective').candidate.iloc[1]
hurdle_test = np.maximum(np.rint(final_prediction(alternative_hurdle)), 0)

def save_submission(name, values):
    submission = sample[['id']].copy()
    assert submission.id.equals(test.id)
    submission['total_ticket'] = np.asarray(values, float)
    assert len(submission)==72611 and submission.id.is_unique
    assert submission.total_ticket.notna().all() and np.isfinite(submission.total_ticket).all()
    assert submission.total_ticket.ge(0).all()
    submission.to_csv(OUT / f'submission_{name}.csv', index=False)
    check = pd.read_csv(OUT / f'submission_{name}.csv')
    assert check.id.equals(sample.id) and check.total_ticket.notna().all()
    return float(submission.total_ticket.eq(0).mean())

test_zero = {'A': save_submission('A', single_test),
             'B': save_submission('B', blend_test),
             'C': save_submission('C', hurdle_test)}
for name, value in [('selected_blend', test_zero['B']),
                    (alternative_hurdle, test_zero['C'])]:
    ablation.loc[ablation.candidate.eq(name), 'test_zero_rate'] = value
ablation.loc[ablation.candidate.eq(selected_new), 'test_zero_rate'] = test_zero['A']
ablation.loc[ablation.candidate.eq('Approach 9 frozen'), 'test_zero_rate'] = float(
    np.mean(frozen_test_tickets == 0))
ablation.sort_values('latest_shadow_test').to_csv(OUT / 'ablation_table.csv', index=False)

# Comparison of public A9 and A12-B prediction behavior, without hidden labels.
a12 = pd.read_csv(OUT / 'reference_A12_B.csv')
assert a12.id.equals(test.id)
post = forecast[['id', 'horizon', 'scale', 'city_name', 'cinema_ids', 'observed_days']].copy()
post['A9'] = frozen_test_tickets
post['A12_B'] = a12.total_ticket.to_numpy(float)
post['signed_change'] = post.A12_B-post.A9
post['absolute_change'] = post.signed_change.abs()
post['zero_flip'] = post.A9.eq(0) != post.A12_B.eq(0)
post['scale_bucket'] = pd.cut(post.scale, [0,10,50,200,np.inf],
                              labels=['<=10','10-50','50-200','>200'])
post.sort_values('absolute_change', ascending=False).head(1000).to_csv(
    OUT / 'public_prediction_largest_differences.csv', index=False)
post_summary = []
for dimension in ['horizon', 'scale_bucket', 'city_name', 'cinema_ids', 'observed_days']:
    grouped = post.groupby(dimension, observed=True).agg(
        rows=('id','size'), mean_absolute_change=('absolute_change','mean'),
        mean_signed_change=('signed_change','mean'), zero_flip_rate=('zero_flip','mean'))
    grouped = grouped.reset_index().rename(columns={dimension:'value'})
    grouped['dimension'] = dimension
    post_summary.append(grouped)
pd.concat(post_summary, ignore_index=True).to_csv(OUT / 'public_prediction_postmortem.csv', index=False)

summary = {'seed': SEED, 'public_reference_only': {'A0': .54384, 'A9': .51756,
    'A12_B': .52650}, 'canonical_distance': distance, 'selected_definition_audit': chosen_definition,
    'changed_title_origins': int(title_dates.offset_days.gt(0).sum()),
    'domain_auc': domain_auc, 'domain_auc_folds': domain_aucs,
    'top_shifted_features': shift.sort_values('psi', ascending=False).head(15).feature.tolist(),
    'selected_new': selected_new, 'selected_blend_expert': blend_expert,
    'selected_blend_new_weight': blend_weight,
    'selected_blend_preserves_a9_zeros': blend_gate,
    'alternative_hurdle': alternative_hurdle, 'test_zero_rates': test_zero,
    'shadow_scores': ablation.set_index('candidate').latest_shadow_test.to_dict(),
    'selection_uses_shadow_labels': False,
    'holdout_was_inspected_during_blend_design': True}
with open(OUT / 'run_summary.json', 'w') as handle:
    json.dump(summary, handle, indent=2)
print('Final selected:', selected_new, 'blend:', blend_weight,
      'test zero rates:', test_zero, flush=True)
