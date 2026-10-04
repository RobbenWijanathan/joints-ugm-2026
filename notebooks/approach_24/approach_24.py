# %% [markdown]
# # Approach 24: Structural cinema operations forecasting
# Predict future show activity, conditional show counts and occupancy from
# D1-D3 information, then combine them with capacity inferred from D1-D3.
# All outputs stay in this folder. Prior approaches are frozen/read-only.

# %%
from pathlib import Path
import hashlib
import json
import os
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

SEED = 2026
np.random.seed(SEED)
START = time.time()
ROOT = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
            if (p / 'dataset' / 'train.csv').is_file())
HERE = ROOT / 'notebooks' / 'approach_24'
OUT = HERE / 'artifacts'
OUT.mkdir(parents=True, exist_ok=True)
A15 = ROOT / 'notebooks' / 'approach_15'

# Reuse the proven, read-only opening episode builder. This prefix contains no
# Approach 15 model fitting, target priors or domain model. A source hash makes
# a changed dependency fail clearly rather than silently changing episodes.
source = (A15 / 'approach_15.py').read_text(encoding='utf-8')
source_hash = hashlib.sha256(source.encode()).hexdigest()
assert source_hash == 'b4e2d81025c032acd0ac4fb5fb809f2ac03453ec0295becfb1cc3a66513f0ab6'
prefix = source.split('historical_coverage = historical_pairs.observed_days')[0]
old_out = "OUT = ROOT / 'notebooks' / 'approach_15' / 'artifacts'"
assert prefix.count(old_out) == 1
context = {'__name__': 'frozen_opening_preparation'}
exec(compile(prefix.replace(old_out, "OUT = ROOT / 'notebooks' / 'approach_24' / 'artifacts'"),
             str(A15 / 'approach_15.py'), 'exec'), context)
historical, forecast = context['historical'].copy(), context['forecast'].copy()
train, sample = context['train'], context['sample']
KEY = context['KEY']
group_dates = context['group_dates']
FOLD_STARTS, FOLD_ENDS = context['FOLD_STARTS'], context['FOLD_ENDS']
assert len(historical) == 35959 and len(forecast) == 72611
assert historical.row_id.is_unique and forecast.id.equals(sample.id)

# %% [markdown]
# ## Opening capacity, calculated only from known D1-D3 observations
# A cinema can have different effective screen capacity between films. Estimate
# the pair's seats/show from opening tickets, shows and occupancy. Shrink sparse
# or unstable estimates toward cinema/city medians from earlier completed films.
# The fallback value is a fixed prior, not estimated using later films.

# %%
for frame in [historical, forecast]:
    daily_caps = []
    for day in (1, 2, 3):
        denom = frame[f'shows_d{day}'] * frame[f'occupancy_d{day}'] / 100
        daily_caps.append((frame[f'ticket_d{day}'] / denom.where(denom > 0)).rename(f'cap_d{day}'))
    capacity = pd.concat(daily_caps, axis=1)
    frame['capacity_raw'] = capacity.median(axis=1)
    frame['capacity_valid_days'] = capacity.notna().sum(axis=1)
    frame['capacity_spread'] = ((capacity.max(axis=1)-capacity.min(axis=1)) /
                                frame.capacity_raw.replace(0, np.nan)).fillna(0).clip(0, 10)
    frame['opening_show_mean'] = frame[[f'shows_d{d}' for d in (1, 2, 3)]].mean(axis=1)
    frame['opening_occupancy_mean'] = frame[[f'occupancy_d{d}' for d in (1, 2, 3)]].mean(axis=1)
    frame['opening_capacity'] = frame.capacity_raw.fillna(150).clip(30, 450)
    frame['complete'] = frame.observed_days.eq(3)
    frame['scale_group'] = pd.cut(frame.scale, [0, 50, 200, np.inf],
                                  labels=['small', 'medium', 'large']).astype(str)
historical['last_target'] = historical.film_group.map(group_dates.last_target)
historical['first_d1'] = historical.film_group.map(group_dates.first_d1)
pair_caps = historical.drop_duplicates(KEY)[KEY + ['city_name', 'd1',
    'film_group', 'last_target', 'capacity_raw']].copy()
assert len(pair_caps) == 5137

def earlier_capacity(query, completed_pairs):
    """Lookup only film groups completed before each query's D1."""
    result = pd.DataFrame(index=query.index, columns=['capacity_prior', 'capacity_prior_support'], dtype=float)
    for day, block in query.groupby('d1', sort=True):
        earlier = completed_pairs.loc[completed_pairs.last_target.lt(day) &
                                      completed_pairs.capacity_raw.notna()]
        if len(earlier):
            by_cinema = earlier.groupby('cinema_ids').capacity_raw.agg(['median', 'count'])
            by_city = earlier.groupby('city_name').capacity_raw.median()
            cinema = block.cinema_ids.map(by_cinema['median'])
            city = block.city_name.map(by_city)
            value = cinema.fillna(city).fillna(150).clip(30, 450)
            support = block.cinema_ids.map(by_cinema['count']).fillna(0)
        else:
            value = pd.Series(150., index=block.index)
            support = pd.Series(0., index=block.index)
        result.loc[block.index, 'capacity_prior'] = value.to_numpy()
        result.loc[block.index, 'capacity_prior_support'] = support.to_numpy()
    return result.astype(float)

for frame in [historical, forecast]:
    lookup = earlier_capacity(frame.drop_duplicates(KEY), pair_caps)
    key_prior = frame.drop_duplicates(KEY)[KEY].copy()
    key_prior[['capacity_prior', 'capacity_prior_support']] = lookup.to_numpy()
    joined = frame[KEY].merge(key_prior, on=KEY, validate='many_to_one', sort=False)
    frame[['capacity_prior', 'capacity_prior_support']] = joined[
        ['capacity_prior', 'capacity_prior_support']].to_numpy()
    # Three reliable opening days use almost all pair evidence; a single
    # unstable day borrows more strength from the causal cinema prior.
    quality = frame.capacity_valid_days / (frame.capacity_valid_days + 1)
    quality = quality / (1 + frame.capacity_spread.clip(0, 2))
    frame['capacity_shrunk'] = (quality * frame.opening_capacity +
                                (1-quality) * frame.capacity_prior).clip(30, 450)
    assert np.isfinite(frame[['capacity_prior', 'capacity_shrunk']].to_numpy()).all()
assert historical.row_id.equals(pd.Series(np.arange(len(historical))))

future = train[KEY + ['date_show', 'total_show', 'occupation_rate']].rename(
    columns={'total_show': 'actual_show', 'occupation_rate': 'actual_occ'})
historical = historical.merge(future, on=KEY + ['date_show'], how='left',
                              validate='one_to_one', sort=False)
historical[['actual_show', 'actual_occ']] = historical[['actual_show', 'actual_occ']].fillna(0)
historical['active'] = historical.actual_show.gt(0).astype(int)
assert historical.row_id.equals(pd.Series(np.arange(len(historical))))
assert not {'actual_show', 'actual_occ', 'active'} & set(forecast.columns)

positive = historical.actual_show.gt(0) & historical.actual_occ.gt(0) & historical.total_ticket.gt(0)
implied_future_capacity = 100 * historical.loc[positive, 'total_ticket'] / (
    historical.loc[positive, 'actual_show'] * historical.loc[positive, 'actual_occ'])
capacity_ratio = implied_future_capacity / historical.loc[positive, 'opening_capacity']
oracle_ticket = historical.capacity_shrunk * historical.actual_show * historical.actual_occ / 100
audit = {'historical_rows': len(historical), 'positive_future_rows': int(positive.sum()),
         'test_complete_opening_fraction': float(forecast.complete.mean()),
         'history_complete_opening_fraction': float(historical.complete.mean()),
         'opening_capacity_valid_fraction': float(historical.capacity_valid_days.gt(0).mean()),
         'test_capacity_valid_fraction': float(forecast.capacity_valid_days.gt(0).mean()),
         'capacity_ratio_median': float(capacity_ratio.median()),
         'capacity_ratio_p10': float(capacity_ratio.quantile(.1)),
         'capacity_ratio_p90': float(capacity_ratio.quantile(.9)),
         'capacity_ratio_within_10pct': float(capacity_ratio.between(.9,1.1).mean()),
         'oracle_operations_proxy_mase': float((abs(historical.total_ticket-oracle_ticket)/
                                                historical.scale).mean()),
         'oracle_caution': 'Uses actual future operations only for an audit, never a test feature.'}
(OUT / 'capacity_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
pd.DataFrame({'row_id': historical.row_id, 'capacity_raw': historical.capacity_raw,
              'capacity_prior': historical.capacity_prior, 'capacity_shrunk': historical.capacity_shrunk,
              'implied_future_capacity': (100*historical.total_ticket /
                  (historical.actual_show*historical.actual_occ).replace(0,np.nan))}).to_csv(
                      OUT / 'capacity_audit_rows.csv', index=False)
print('Capacity audit:', audit, flush=True)

# %% [markdown]
# ## Frozen A15-B benchmark and inference feature contract
# Codes and opening aggregates come from the read-only Approach 15 builder.
# There are no D4-D10 operational labels in the student feature list.

# %%
STABLE = [c for c in context['A_FEATURES'] if c not in
          ['target_month', 'target_day_of_month', 'holiday_name_code']]
FEATURES = list(dict.fromkeys(STABLE + [f'city_ticket_d{d}' for d in (1,2,3)] +
    ['capacity_raw', 'capacity_valid_days', 'capacity_spread', 'opening_show_mean',
     'opening_occupancy_mean', 'opening_capacity', 'capacity_prior',
     'capacity_prior_support', 'capacity_shrunk']))
CAT = [c for c in context['CAT_CODES'] if c in FEATURES]
assert not set(FEATURES) & {'total_ticket', 'actual_show', 'actual_occ', 'active',
    'movie_title', 'film_group', 'row_id', 'date_show', 'd1', 'last_target'}
for frame in [historical, forecast]:
    assert np.isfinite(frame[FEATURES].fillna(0).to_numpy(float)).all()
    frame['capacity_raw'] = frame.capacity_raw.fillna(frame.capacity_prior)
    assert frame[FEATURES].notna().all().all()
(OUT / 'feature_contract.json').write_text(json.dumps({
    'features': FEATURES, 'categorical_codes': CAT, 'seed': SEED,
    'test_uses_future_operations': False, 'prior_rule': 'Only earlier completed films'}, indent=2),
    encoding='utf-8')

parts = []
for filename in ['selection_oof.csv', 'shadow_oof.csv']:
    table = pd.read_csv(A15 / 'artifacts' / filename)
    parts.append(table.loc[table.candidate.eq('movie_smoothed')])
reference = pd.concat(parts, ignore_index=True).sort_values('row_id').reset_index(drop=True)
oof = historical.merge(reference[['row_id', 'fold', 'domain_w5', 'E0', 'prediction']],
                       on='row_id', validate='one_to_one', sort=False).rename(
                           columns={'E0': 'A9', 'prediction': 'movie_expert'})
assert len(oof) == 25571 and oof.row_id.is_unique
oof['A15_B'] = np.where(oof.A9.le(0), 0, .6*oof.A9 + .4*oof.movie_expert)
champion = pd.read_csv(A15 / 'artifacts' / 'submission_B.csv')
assert champion.id.equals(sample.id)
assert forecast.id.equals(sample.id)
anchor_test = champion.total_ticket.to_numpy(float)
SELECTION = oof.fold.le(4).to_numpy()

# %% [markdown]
# ## Chronological operation models
# Three horizon-specific LightGBM models: P(show>0), conditional show count,
# conditional occupancy. All fitting labels belong to earlier completed films.
# The occupancy model does not see future show counts, true or predicted.

# %%
REG = dict(objective='regression_l1', n_estimators=125, learning_rate=.05,
           num_leaves=15, min_child_samples=35, colsample_bytree=.9,
           reg_alpha=.1, reg_lambda=3, random_state=SEED, n_jobs=4,
           verbosity=-1, deterministic=True, force_col_wise=True)
CLS = dict(objective='binary', n_estimators=125, learning_rate=.05,
           num_leaves=15, min_child_samples=35, colsample_bytree=.9,
           reg_alpha=.1, reg_lambda=3, random_state=SEED, n_jobs=4,
           verbosity=-1, deterministic=True, force_col_wise=True)
IMPORTANCE = []

def predict_operations(fit, query, tag, save=False):
    p = np.full(len(query), np.nan)
    count = np.full(len(query), np.nan)
    occ = np.full(len(query), np.nan)
    models_dir = OUT / 'models' if save else None
    if models_dir:
        models_dir.mkdir(parents=True, exist_ok=True)
    for horizon in range(1, 8):
        fit_mask = fit.horizon.eq(horizon).to_numpy()
        query_mask = query.horizon.eq(horizon).to_numpy()
        if not query_mask.any():
            continue
        tr = fit.loc[fit_mask]
        va = query.loc[query_mask]
        pos = tr.active.eq(1).to_numpy()
        assert len(tr) >= 100 and pos.sum() >= 40 and pos.sum() < len(tr)
        active_model = lgb.LGBMClassifier(**CLS)
        active_model.fit(tr[FEATURES], tr.active,
                         categorical_feature=CAT)
        show_model = lgb.LGBMRegressor(**REG)
        show_model.fit(tr.loc[pos, FEATURES], np.log1p(tr.loc[pos, 'actual_show']),
                       categorical_feature=CAT)
        occ_model = lgb.LGBMRegressor(**REG)
        occ_model.fit(tr.loc[pos, FEATURES], tr.loc[pos, 'actual_occ'],
                      categorical_feature=CAT)
        p[query_mask] = np.clip(active_model.predict_proba(va[FEATURES])[:,1], 0, 1)
        count[query_mask] = np.maximum(np.expm1(show_model.predict(va[FEATURES])), 1)
        occ[query_mask] = np.clip(occ_model.predict(va[FEATURES]), 0, 100)
        if tag in ['fold1','final']:
            for label, model in [('active',active_model),('show',show_model),('occupancy',occ_model)]:
                IMPORTANCE.extend({'fit':tag,'horizon':horizon,'target':label,'feature':feature,
                                   'gain':float(gain)} for feature,gain in zip(
                    FEATURES, model.booster_.feature_importance('gain')))
        if models_dir:
            for label, model in [('active',active_model),('show',show_model),('occupancy',occ_model)]:
                model.booster_.save_model(str(models_dir / f'{label}_h{horizon}.txt'))
    assert np.isfinite(p).all() and np.isfinite(count).all() and np.isfinite(occ).all()
    return {'p_active':p, 'show_if_active':count, 'occ_if_active':occ}

def structural_predictions(frame, operation):
    p, count, occ = (operation[k] for k in ['p_active','show_if_active','occ_if_active'])
    raw = frame.opening_capacity.to_numpy()*count*occ/100
    shrunk = frame.capacity_shrunk.to_numpy()*count*occ/100
    return {'struct_expected':np.maximum(p*shrunk,0),
            'struct_hard':np.maximum((p>=.5)*shrunk,0),
            'struct_rawcap':np.maximum(p*raw,0)}

OPERATIONS = {k:np.full(len(oof),np.nan) for k in ['p_active','show_if_active','occ_if_active']}
CAUSAL_ACTIVITY_PRIOR = np.full(len(oof),np.nan)
PRED = {'A15_B':oof.A15_B.to_numpy(float),
        'A9':oof.A9.to_numpy(float), 'movie_expert':oof.movie_expert.to_numpy(float)}
for name in ['struct_expected','struct_hard','struct_rawcap']:
    PRED[name] = np.full(len(oof),np.nan)
chronology = []
for fold, cutoff in enumerate(FOLD_STARTS, 1):
    fit = historical.loc[historical.last_target.lt(cutoff)]
    valid_mask = oof.fold.eq(fold).to_numpy()
    valid = oof.loc[valid_mask]
    assert fit.date_show.max() < valid.d1.min()
    assert not set(fit.film_group) & set(valid.film_group)
    ops = predict_operations(fit,valid,f'fold{fold}')
    for key in OPERATIONS:
        OPERATIONS[key][valid_mask] = ops[key]
    CAUSAL_ACTIVITY_PRIOR[valid_mask] = fit.active.mean()
    for name, values in structural_predictions(valid,ops).items():
        PRED[name][valid_mask] = values
    chronology.append({'fold':fold,'cutoff':str(cutoff.date()),
        'fit_rows':len(fit),'valid_rows':len(valid),
        'fit_max_target':str(fit.date_show.max().date()),
        'valid_min_d1':str(valid.d1.min().date()),'overlapping_film_groups':0})
    print(f'Operations fold {fold}: {len(fit):,} earlier rows -> {len(valid):,} validation rows',flush=True)
assert all(np.isfinite(values).all() for values in [*OPERATIONS.values(),*PRED.values()])
assert np.isfinite(CAUSAL_ACTIVITY_PRIOR).all()
pd.DataFrame(chronology).to_csv(OUT / 'chronology_audit.csv',index=False)

# %% [markdown]
# ## Intermediate forecast audit and experiment gate
# D3 persistence is an explicit baseline. Occupancy is reported both on
# genuinely active days and on all days after multiplying by P(show>0).
# Candidate selection uses first four folds; the last fold is a diagnostic,
# already inspected by earlier approaches, not an untouched holdout.

# %%
def ticket_metrics(values, mask=None):
    use = np.ones(len(oof),dtype=bool) if mask is None else np.asarray(mask,bool)
    r = oof.loc[use]
    pred = np.asarray(values)[use]
    err = abs(r.total_ticket.to_numpy()-pred)/r.scale.to_numpy()
    fold = pd.Series(err).groupby(r.fold.to_numpy()).mean()
    complete = r.complete.to_numpy(bool)
    return {'ordinary_oof':float(err.mean()),'complete_oof':float(err[complete].mean()),
            'domain_oof':float(np.average(err,weights=r.domain_w5)),
            'latest_fold':float(fold.iloc[-1]),'fold_mean':float(fold.mean()),
            'fold_std':float(fold.std(ddof=0)),'worst_fold':float(fold.max()),
            'fold_wins_vs_A15_B':int((fold < pd.Series(
                abs(r.total_ticket.to_numpy()-PRED['A15_B'][use])/r.scale.to_numpy()
                ).groupby(r.fold.to_numpy()).mean()).sum())}

active = oof.active.to_numpy(bool)
show_true = oof.actual_show.to_numpy(float)
occ_true = oof.actual_occ.to_numpy(float)
p = OPERATIONS['p_active']
show_expected = p*OPERATIONS['show_if_active']
occ_expected = p*OPERATIONS['occ_if_active']
show_persist = oof.shows_d3.to_numpy(float)
occ_persist = oof.occupancy_d3.to_numpy(float)
operation_audit = {
    'active_rate':float(active.mean()),
    'active_brier':float(brier_score_loss(active,p)),
    'active_earlier_film_rate_brier':float(brier_score_loss(active,CAUSAL_ACTIVITY_PRIOR)),
    'show_mae_expected':float(abs(show_true-show_expected).mean()),
    'show_mae_persist_D3':float(abs(show_true-show_persist).mean()),
    'show_mae_active':float(abs(show_true[active]-OPERATIONS['show_if_active'][active]).mean()),
    'show_mae_active_persist_D3':float(abs(show_true[active]-show_persist[active]).mean()),
    'occ_mae_expected':float(abs(occ_true-occ_expected).mean()),
    'occ_mae_persist_D3':float(abs(occ_true-occ_persist).mean()),
    'occ_mae_active':float(abs(occ_true[active]-OPERATIONS['occ_if_active'][active]).mean()),
    'occ_mae_active_persist_D3':float(abs(occ_true[active]-occ_persist[active]).mean()),
}
for fold in range(1,6):
    mask = oof.fold.eq(fold).to_numpy()
    operation_audit[f'fold{fold}_show_mae'] = float(abs(show_true[mask]-show_expected[mask]).mean())
    operation_audit[f'fold{fold}_show_persist_mae'] = float(abs(show_true[mask]-show_persist[mask]).mean())
    operation_audit[f'fold{fold}_occ_active_mae'] = float(abs(occ_true[mask&active]-OPERATIONS['occ_if_active'][mask&active]).mean())
    operation_audit[f'fold{fold}_occ_active_persist_mae'] = float(abs(occ_true[mask&active]-occ_persist[mask&active]).mean())
(OUT/'operation_audit.json').write_text(json.dumps(operation_audit,indent=2),encoding='utf-8')
print('Operation audit:',operation_audit,flush=True)

# Frozen A15-B zeros are the primary blend mask. Keep unmasked counterparts
# as a diagnostic; no zero classifier or public-score tuning is added.
PRED['struct_expected_anchor_zero'] = np.where(PRED['A15_B']<=0,0,PRED['struct_expected'])
PRED['struct_hard_anchor_zero'] = np.where(PRED['A15_B']<=0,0,PRED['struct_hard'])
BLENDS = {}
for structural in ['struct_expected','struct_hard','struct_rawcap']:
    for weight in [.1,.2,.3,.4,.5]:
        for preserve in [True,False]:
            name = f'{structural}_w{weight:.1f}_'+('zero' if preserve else 'free')
            value = (1-weight)*PRED['A15_B']+weight*PRED[structural]
            PRED[name] = np.where(PRED['A15_B']<=0,0,value) if preserve else value
            BLENDS[name] = {'structural':structural,'weight':weight,'preserve_zero':preserve}

rows, correlations, segments = [],[],[]
truth = oof.total_ticket.to_numpy(float)
scale = oof.scale.to_numpy(float)
for name,pred in PRED.items():
    score = ticket_metrics(pred)
    selected = ticket_metrics(pred,SELECTION)
    err = (truth-pred)/scale
    for anchor in ['A15_B','A9','movie_expert']:
        ref = (truth-PRED[anchor])/scale
        corr = float(np.corrcoef(err,ref)[0,1])
        correlations.append({'candidate':name,'reference':anchor,'signed_error_correlation':corr})
        if anchor=='A15_B':
            score['error_correlation_A15_B']=corr
    rows.append({'candidate':name,**score,
                 'selection_score':float(.5*(selected['complete_oof']+selected['domain_oof'])),
                 'selection_ordinary':selected['ordinary_oof'],
                 'selection_complete':selected['complete_oof'],
                 'selection_domain':selected['domain_oof']})
    if name in ['A15_B','struct_expected','struct_hard','struct_rawcap','struct_expected_anchor_zero']:
        for field in ['horizon','scale_group','complete']:
            for value in oof[field].unique():
                mask = oof[field].eq(value).to_numpy()
                segments.append({'candidate':name,'segment':field,'value':value,
                    'rows':int(mask.sum()),'mase':float(abs(err[mask]).mean())})
table = pd.DataFrame(rows).sort_values('selection_score')
table.to_csv(OUT/'ablation.csv',index=False)
pd.DataFrame(correlations).to_csv(OUT/'error_correlation.csv',index=False)
pd.DataFrame(segments).to_csv(OUT/'segment_scores.csv',index=False)
pd.DataFrame(IMPORTANCE).to_csv(OUT/'feature_importance.csv',index=False)
zero_target = truth == 0
decomposition = []
for name in ['A15_B','struct_expected','struct_hard','struct_expected_anchor_zero']:
    error = abs(truth-PRED[name])/scale
    decomposition.append({'candidate':name,'zero_target_fraction':float(zero_target.mean()),
        'zero_target_mase':float(error[zero_target].mean()),
        'positive_target_mase':float(error[~zero_target].mean()),
        'ordinary_oof':float(error.mean())})
pd.DataFrame(decomposition).to_csv(OUT/'error_decomposition.csv',index=False)
oof[['row_id','fold','total_ticket','scale','horizon','film_group','observed_days',
     'domain_w5','actual_show','actual_occ','active']].assign(**OPERATIONS,**PRED).to_csv(
         OUT/'oof_predictions.csv',index=False)

# An operations component must beat D3 persistence. A public challenger must
# have broad, meaningful OOF gains. These rules are predeclared in code and
# never use the public score to pick a candidate.
operation_supported = (operation_audit['show_mae_expected'] < operation_audit['show_mae_persist_D3']
    and operation_audit['occ_mae_active'] < operation_audit['occ_mae_active_persist_D3'])
base = table.set_index('candidate').loc['A15_B']
eligible = []
for name in BLENDS:
    r = table.set_index('candidate').loc[name]
    if (operation_supported and BLENDS[name]['preserve_zero'] and
        base.ordinary_oof-r.ordinary_oof>=.005 and
        base.complete_oof-r.complete_oof>=.003 and
        base.domain_oof-r.domain_oof>=.003 and
        base.latest_fold-r.latest_fold>=.003 and
        r.fold_wins_vs_A15_B>=3):
        eligible.append(name)
eligible.sort(key=lambda n: table.set_index('candidate').loc[n,'selection_score'])
print('Strict structural gate:',operation_supported,'submission-eligible blends:',eligible,flush=True)

# %% [markdown]
# ## Final fitting and checked output
# Save all 21 operation models, even if no submission passes. This provides an
# end-to-end reproducible structural result without fabricating an improvement.

# %%
test_ops = predict_operations(historical,forecast,'final',save=True)
# Round-trip every saved operation model through LightGBM's inference API.
reloaded = {k:np.full(len(forecast),np.nan) for k in test_ops}
for horizon in range(1,8):
    mask = forecast.horizon.eq(horizon).to_numpy()
    features = forecast.loc[mask,FEATURES]
    folder = OUT/'models'
    reloaded['p_active'][mask] = np.clip(lgb.Booster(model_file=str(
        folder/f'active_h{horizon}.txt')).predict(features),0,1)
    reloaded['show_if_active'][mask] = np.maximum(np.expm1(lgb.Booster(model_file=str(
        folder/f'show_h{horizon}.txt')).predict(features)),1)
    reloaded['occ_if_active'][mask] = np.clip(lgb.Booster(model_file=str(
        folder/f'occupancy_h{horizon}.txt')).predict(features),0,100)
for key in test_ops:
    np.testing.assert_allclose(reloaded[key],test_ops[key],rtol=1e-10,atol=1e-8)
test_struct = structural_predictions(forecast,test_ops)
test_pred = {'A15_B':anchor_test,**test_struct}
test_pred['struct_expected_anchor_zero'] = np.where(anchor_test<=0,0,test_struct['struct_expected'])
test_pred['struct_hard_anchor_zero'] = np.where(anchor_test<=0,0,test_struct['struct_hard'])
for name,info in BLENDS.items():
    value = (1-info['weight'])*anchor_test+info['weight']*test_struct[info['structural']]
    test_pred[name] = np.where(anchor_test<=0,0,value) if info['preserve_zero'] else value
assert all(np.isfinite(x).all() and (x>=0).all() for x in test_pred.values())
pd.DataFrame({'id':sample.id,**test_ops,**test_pred}).to_csv(OUT/'test_predictions.csv',index=False)
pd.DataFrame(IMPORTANCE).to_csv(OUT/'feature_importance.csv',index=False)

# One primary blend, plus at most two genuinely different challengers if the
# predeclared gate passes. This run may correctly produce zero submissions.
selected = []
if eligible:
    selected.append(eligible[0])
    for name in eligible[1:]:
        old = BLENDS[selected[0]]
        new = BLENDS[name]
        if new['structural'] != old['structural'] and len(selected)<3:
            selected.append(name)
    for name in eligible[1:]:
        if len(selected)>=3:
            break
        if name not in selected and abs(BLENDS[name]['weight']-BLENDS[selected[0]]['weight'])>=.2:
            selected.append(name)
checks = []
for letter,name in zip('ABC',selected):
    path = OUT/f'submission_{letter}.csv'
    submission = pd.DataFrame({'id':sample.id,
        'total_ticket':np.rint(test_pred[name]).astype('int64')})
    assert submission.id.equals(sample.id) and submission.id.is_unique
    assert len(submission)==72611 and submission.total_ticket.ge(0).all()
    assert submission.loc[champion.total_ticket.eq(0),'total_ticket'].eq(0).all()
    submission.to_csv(path,index=False)
    pd.testing.assert_frame_equal(pd.read_csv(path),submission)
    checks.append({'file':path.name,'candidate':name,'rows':len(submission),
        'zero_rate':float(submission.total_ticket.eq(0).mean()),
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
pd.DataFrame(checks,columns=['file','candidate','rows','zero_rate','sha256']).to_csv(
    OUT/'submission_checks.csv',index=False)

summary = {'seed':SEED,'source_A15_sha256':source_hash,'public_champion_A15_B':.50631,
    'public_A21_blends':{'weight_0.10':.50704,'weight_0.20':.50894},
    'operation_supported':operation_supported,'eligible_blends':eligible,
    'selected_submissions':checks,'historical_rows':len(historical),
    'validation_rows':len(oof),'test_rows':len(forecast),
    'selection':'Folds 1-4 selection score; five-fold and latest-fold improvement gates.',
    'latest_fold_caution':'Previously inspected by earlier approaches; not a pristine holdout.',
    'no_automl':True,'saved_models_inference_verified':True,
    'elapsed_seconds':time.time()-START}
(OUT/'run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
inputs = [*sorted((ROOT/'dataset').glob('*.csv')),A15/'approach_15.py',
          A15/'artifacts'/'selection_oof.csv',A15/'artifacts'/'shadow_oof.csv',
          A15/'artifacts'/'submission_B.csv']
(OUT/'input_fingerprints.json').write_text(json.dumps({str(path.relative_to(ROOT)):
    hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},indent=2),encoding='utf-8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
short = table.set_index('candidate')
zero_split = pd.DataFrame(decomposition).set_index('candidate')
segment_lookup = {(row['candidate'],row['segment'],str(row['value'])):row for row in segments}
fig,ax = plt.subplots(figsize=(8,4),layout='constrained')
names = ['A15_B','movie_expert','struct_expected','struct_hard','struct_expected_anchor_zero']
values = short.loc[names,'ordinary_oof'].to_numpy()
bars = ax.barh(names,values,color=['#2563eb','#64748b','#f59e0b','#f59e0b','#059669'])
ax.bar_label(bars,fmt='%.3f',padding=3)
ax.set_xlim(0,max(values)*1.14)
ax.set_xlabel('Chronological OOF MASE (lower is better)')
ax.invert_yaxis()
fig.savefig(OUT/'ticket_comparison.png',dpi=160)
plt.close(fig)

result_lines = ['# Approach 24 measured results','',
    '**Public champion:** A15-B = 0.50631. No Approach 24 public score is known.','',
    '## Audit','',
    f'- Opening capacity within 10% of future implied capacity on {audit["capacity_ratio_within_10pct"]:.1%} of positive historical rows.',
    f'- Capacity with actual future operations (audit only): {audit["oracle_operations_proxy_mase"]:.6f} historical MASE.',
    f'- Show MAE, model versus D3 persistence: {operation_audit["show_mae_expected"]:.4f} versus {operation_audit["show_mae_persist_D3"]:.4f}.',
    f'- Occupancy MAE on active days, model versus D3 persistence: {operation_audit["occ_mae_active"]:.4f} versus {operation_audit["occ_mae_active_persist_D3"]:.4f}.',
    f'- Active-show Brier: {operation_audit["active_brier"]:.4f}; earlier-film rate baseline {operation_audit["active_earlier_film_rate_brier"]:.4f}.',
    '- Fold 3 is a failure case: both show and active-day occupancy forecasts lose to D3 persistence there.','',
    '## Why ticket reconstruction fails','',
    f'- Zero-sale days: {zero_split.loc["A15_B","zero_target_fraction"]:.1%} of validation rows.',
    f'- Scaled error on zero-sale days: structural {zero_split.loc["struct_expected","zero_target_mase"]:.6f} versus A15-B {zero_split.loc["A15_B","zero_target_mase"]:.6f}.',
    f'- Scaled error on positive-sale days: structural {zero_split.loc["struct_expected","positive_target_mase"]:.6f} versus A15-B {zero_split.loc["A15_B","positive_target_mase"]:.6f}.',
    'Structural reconstruction helps on selling days, but its soft activity probability leaves nonzero forecasts '
    'on too many zero days. A hard activity threshold and preserving A15-B zeros were tested; neither closes the total error gap.','',
    '## Ticket validation','',
    '| Candidate | Ordinary | Complete history | Domain weighted | Latest fold | Fold wins vs A15-B | Error correlation with A15-B |',
    '|---|---:|---:|---:|---:|---:|---:|',
    *[f'| {n} | {short.loc[n,"ordinary_oof"]:.6f} | {short.loc[n,"complete_oof"]:.6f} | '
      f'{short.loc[n,"domain_oof"]:.6f} | {short.loc[n,"latest_fold"]:.6f} | '
      f'{int(short.loc[n,"fold_wins_vs_A15_B"])} | {short.loc[n,"error_correlation_A15_B"]:.4f} |'
      for n in ['A15_B','movie_expert','struct_expected','struct_hard','struct_rawcap',
                'struct_expected_anchor_zero',*selected]],'',
    f'**Operation support gate:** {operation_supported}. **Submission candidates passing all ticket gates:** {len(eligible)}.','',
    'Submission gates: show and active-day occupancy beat D3 persistence; ordinary OOF gains at least 0.005; '
    'complete, domain and latest-fold gains at least 0.003 each; and at least three of five folds beat A15-B.','',
    ('**First candidate:** '+checks[0]['file']+' ('+checks[0]['candidate']+')') if checks else
    '**Decision:** No submission passed the preset gates. Keep A15-B as the public champion.','',
    'All forecasts use D1-D3 and known calendar/metadata only. Capacity priors use earlier completed films. '
    'Five validation folds contain later film groups than their fitting data. The latest fold was inspected by '
    'earlier experiments, so it is diagnostic rather than an independent holdout.','',
    'The frozen movie-total/share expert was compared through its A15 saved OOF predictions. '
    'It is already an A15-B component; the experiment did not claim it as a novel independent expert.','',
    '## Horizon and opening-scale detail','',
    '| Segment | Rows | A15-B MASE | Structural expected MASE |',
    '|---|---:|---:|---:|',
    *[f'| D{h+3} | {segment_lookup[("A15_B","horizon",str(h))]["rows"]} | '
      f'{segment_lookup[("A15_B","horizon",str(h))]["mase"]:.6f} | '
      f'{segment_lookup[("struct_expected","horizon",str(h))]["mase"]:.6f} |'
      for h in range(1,8)],
    *[f'| Opening {scale_group} | {segment_lookup[("A15_B","scale_group",scale_group)]["rows"]} | '
      f'{segment_lookup[("A15_B","scale_group",scale_group)]["mase"]:.6f} | '
      f'{segment_lookup[("struct_expected","scale_group",scale_group)]["mase"]:.6f} |'
      for scale_group in ['small','medium','large']],
    '',
    '![Ticket model comparison](ticket_comparison.png)','']
(OUT/'results.md').write_text('\n'.join(result_lines),encoding='utf-8')
print('\n'.join(result_lines[:24]),flush=True)
print('Finished in seconds:',round(time.time()-START,1),flush=True)
