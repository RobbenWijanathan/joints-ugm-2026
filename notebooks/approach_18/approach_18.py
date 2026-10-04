"""Approach 18: segment-aware refinement of the submitted A9/A15 movie blend.

Run from the repository root. Previous approach folders are read only.
"""

from pathlib import Path
import hashlib
import json
import os

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

SEED = 2026
np.random.seed(SEED)
ROOT = next((p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
             if (p / 'dataset' / 'train.csv').is_file()), None)
assert ROOT is not None, 'Run from within the project repository.'
OUT = ROOT / 'notebooks' / 'approach_18' / 'artifacts'
OUT.mkdir(parents=True, exist_ok=True)
A15 = ROOT / 'notebooks' / 'approach_15'
A9 = ROOT / 'notebooks' / 'approach_9'

# %% [markdown]
# ## Frozen experts and exact Approach 15-B parity
# Approach 15 saved its movie expert OOF predictions but not its raw test
# predictions. Recreate the latter with the exact same preparation and model
# function, then freeze it here. This never writes to a previous approach.
# %%
source = (A15 / 'approach_15.py').read_text(encoding='utf-8')
source_hash = hashlib.sha256(source.encode('utf-8')).hexdigest()
EXPECTED_A15_SHA256 = 'b4e2d81025c032acd0ac4fb5fb809f2ac03453ec0295becfb1cc3a66513f0ab6'
assert source_hash == EXPECTED_A15_SHA256, 'Approach 15 source changed; audit frozen expert parity.'
marker = '# Approach 9 OOF is aligned by immutable target keys;'
assert source.count(marker) == 1
prefix = source.split(marker)[0]
old_out = "OUT = ROOT / 'notebooks' / 'approach_15' / 'artifacts'"
new_out = "OUT = ROOT / 'notebooks' / 'approach_18' / 'artifacts'"
assert prefix.count(old_out) == 1
context = {'__name__': 'approach_15_frozen_preparation'}
exec(compile(prefix.replace(old_out, new_out), str(A15 / 'approach_15.py'), 'exec'), context)
historical, forecast = context['historical'], context['forecast']
assert historical.row_id.is_unique and forecast.id.is_unique

base_test = pd.read_csv(A9 / 'artifacts' / 'test_predictions.csv')
anchor_test = pd.read_csv(A15 / 'artifacts' / 'submission_B.csv')
sample = pd.read_csv(ROOT / 'dataset' / 'sample_submission.csv')
assert base_test.id.equals(sample.id) and anchor_test.id.equals(sample.id)
base_test_pred = base_test.prediction.to_numpy(float)
anchor_test_pred = anchor_test.total_ticket.to_numpy(float)
movie_path = OUT / 'frozen_movie_expert_test.csv'
if movie_path.is_file():
    movie_test = pd.read_csv(movie_path)
    assert movie_test.id.equals(sample.id)
    movie_test_pred = movie_test.movie_expert_prediction.to_numpy(float)
else:
    movie_test_pred, _ = context['fit_movie'](historical, forecast, 'smoothed')
    pd.DataFrame({'id': sample.id, 'movie_expert_prediction': movie_test_pred}).to_csv(
        movie_path, index=False)
assert len(movie_test_pred) == len(sample) and np.isfinite(movie_test_pred).all()

def blend(base, movie, weight, preserve_zero=True, rounded=False):
    prediction = (1-weight)*np.asarray(base, float)+weight*np.asarray(movie, float)
    if preserve_zero:
        prediction = np.where(np.asarray(base)<=0, 0, prediction)
    prediction = np.maximum(prediction, 0)
    return np.rint(prediction) if rounded else prediction

reproduced_anchor = blend(base_test_pred, movie_test_pred, .40, rounded=True)
parity_rows = int(np.count_nonzero(reproduced_anchor != anchor_test_pred))
parity_max_delta = float(np.max(np.abs(reproduced_anchor-anchor_test_pred)))
assert parity_rows == 0, (parity_rows, parity_max_delta)
print('Approach 15-B test parity: exact on 72,611 rows.', flush=True)

oof_files = [A15 / 'artifacts' / 'selection_oof.csv',
             A15 / 'artifacts' / 'shadow_oof.csv']
parts = []
for path in oof_files:
    part = pd.read_csv(path)
    part = part.loc[part.candidate.eq('movie_smoothed')].copy()
    parts.append(part)
oof = pd.concat(parts, ignore_index=True).sort_values('row_id').reset_index(drop=True)
assert oof.row_id.is_unique and oof.fold.between(1, 5).all()
assert oof[['E0', 'prediction', 'total_ticket', 'scale', 'domain_w5']].notna().all().all()
assert len(oof)==25571
oof = oof.rename(columns={'E0': 'A9', 'prediction': 'movie_expert'})

segment_cols = ['row_id', 'date_show', 'd1', 'city_name', 'cinema_ids', 'genre',
    'occupancy_d3', 'shows_d3', 'movie_ticket_d3', 'share_last', 'target_weekday']
oof = oof.merge(historical[segment_cols], on='row_id', validate='one_to_one', sort=False)
test_rows = forecast[['id', 'date_show', 'd1', 'city_name', 'cinema_ids', 'genre',
    'occupancy_d3', 'shows_d3', 'movie_ticket_d3', 'share_last', 'target_weekday',
    'scale', 'horizon', 'observed_days']].copy()
assert test_rows.id.equals(sample.id)
test_rows['A9'] = base_test_pred
test_rows['movie_expert'] = movie_test_pred

start = pd.Timestamp('2025-05-15')
early = context['train'].loc[context['train'].date_show.lt(start)]
city_cinemas = early.groupby('city_name').cinema_ids.nunique()
major_threshold = float(city_cinemas.quantile(.75))
major_cities = set(city_cinemas[city_cinemas.ge(major_threshold)].index)
city_volume = early.groupby('city_name').total_ticket.sum()
for frame in [oof, test_rows]:
    frame['scale_group'] = pd.cut(frame.scale, [0,50,200,np.inf],
                                  labels=['<=50', '50-200', '>200'])
    frame['scale_group_2'] = np.where(frame.scale.le(200), '<=200', '>200')
    frame['horizon_group'] = pd.cut(frame.horizon, [0,2,4,7],
                                    labels=['early D4-D5','middle D6-D7','late D8-D10'])
    frame['major_city'] = frame.city_name.isin(major_cities)
    frame['city_volume'] = frame.city_name.map(city_volume).fillna(0)
    frame['complete_history'] = frame.observed_days.eq(3)

def mase(rows, prediction, weights=None):
    errors = np.abs(rows.total_ticket.to_numpy()-np.asarray(prediction))/rows.scale.to_numpy()
    return float(np.average(errors, weights=weights)) if weights is not None else float(errors.mean())

def metrics(prediction, rows=oof, reference=None):
    pred = np.asarray(prediction, float)
    assert len(pred)==len(rows) and np.isfinite(pred).all() and (pred>=0).all()
    complete = rows.complete_history.to_numpy()
    folds = [mase(rows.loc[rows.fold.eq(f)], pred[rows.fold.eq(f).to_numpy()])
             for f in range(1,6)]
    horizon_scores = [mase(rows.loc[rows.horizon.eq(h)], pred[rows.horizon.eq(h).to_numpy()])
                      for h in range(1,8)]
    result = {'ordinary_oof': mase(rows, pred),
              'complete_oof': mase(rows.loc[complete], pred[complete]),
              'domain_oof': mase(rows, pred, rows.domain_w5),
              'latest_fold': folds[4], 'fold_mean': float(np.mean(folds)),
              'fold_std': float(np.std(folds)), 'worst_fold': float(max(folds)),
              'fold_scores': folds, 'horizon_scores': horizon_scores}
    if reference is not None:
        old = metrics(reference, rows)
        result['folds_beating_anchor'] = int(sum(a<b for a,b in zip(folds, old['fold_scores'])))
        result['horizons_beating_anchor'] = int(sum(a<b for a,b in zip(horizon_scores, old['horizon_scores'])))
        result['worst_fold_deterioration'] = float(max(a-b for a,b in zip(folds, old['fold_scores'])))
    return result

anchor_oof = blend(oof.A9, oof.movie_expert, .40)
base_oof = oof.A9.to_numpy(float)
anchor_metrics = metrics(anchor_oof)

def compact_metrics(name, pred, test_pred, weights=''):
    measured = metrics(pred, reference=anchor_oof)
    return {'candidate':name, 'weights':weights,
        **{k:v for k,v in measured.items() if k not in ['fold_scores','horizon_scores']},
        'test_zero_rate':float(np.mean(test_pred==0)),
        'rows_changed_vs_A15B':int(np.count_nonzero(test_pred != anchor_test_pred)),
        'mean_abs_test_delta':float(np.mean(np.abs(test_pred-anchor_test_pred)))}

records = [compact_metrics('A9', base_oof, base_test_pred, 'movie 0.00'),
           compact_metrics('A15-B anchor', anchor_oof, anchor_test_pred, 'movie 0.40')]

# %% [markdown]
# ## Where the movie expert differs
# %%
DELTA_DIMS = ['scale_group', 'horizon', 'city_name', 'cinema_ids', 'target_weekday',
              'genre', 'occupancy_d3_bin', 'shows_d3_bin', 'movie_ticket_d3_bin',
              'share_last_bin', 'complete_history', 'major_city']

def add_delta_bins(frame):
    frame = frame.copy()
    frame['delta'] = frame.movie_expert-frame.A9
    frame['abs_delta'] = frame.delta.abs()
    frame['relative_delta'] = frame.abs_delta/frame.A9.clip(lower=1)
    frame['occupancy_d3_bin'] = pd.cut(frame.occupancy_d3,
        [-.01,20,40,60,80,100,np.inf], include_lowest=True)
    frame['shows_d3_bin'] = pd.cut(frame.shows_d3,
        [-.01,2,5,10,20,np.inf], include_lowest=True)
    frame['movie_ticket_d3_bin'] = pd.cut(frame.movie_ticket_d3,
        [-.01,1000,5000,15000,50000,np.inf], include_lowest=True)
    frame['share_last_bin'] = pd.cut(frame.share_last,
        [-.01,.001,.005,.01,.02,.05,.1,1,np.inf], include_lowest=True)
    return frame

oof = add_delta_bins(oof)
test_rows = add_delta_bins(test_rows)
delta_summary = []
for population, frame in [('OOF',oof),('test',test_rows)]:
    for dim in DELTA_DIMS:
        for value, block in frame.groupby(dim, observed=True, dropna=False):
            if len(block)==0: continue
            delta_summary.append({'population':population, 'dimension':dim,
                'segment':str(value), 'rows':len(block),
                'mean_A9':float(block.A9.mean()),
                'mean_movie':float(block.movie_expert.mean()),
                'mean_delta':float(block.delta.mean()),
                'mean_abs_delta':float(block.abs_delta.mean()),
                'p95_abs_delta':float(block.abs_delta.quantile(.95)),
                'median_relative_delta':float(block.relative_delta.median()),
                'A9_zero_rate':float(block.A9.eq(0).mean())})
pd.DataFrame(delta_summary).to_csv(OUT/'segment_delta_analysis.csv',index=False)

# %% [markdown]
# ## Residuals by prediction magnitude
# OOF residuals by A9 prediction magnitude. These are true held-out expert
# predictions; test labels never enter a segment metric.
# %%
nonzero = oof.loc[oof.A9.gt(0)].copy()
nonzero['A9_bin'] = pd.cut(nonzero.A9,[0,25,50,100,250,500,np.inf],
                           labels=['0-25','25-50','50-100','100-250','250-500','500+'])
residual_rows = []
for value, block in nonzero.groupby('A9_bin',observed=True):
    aa = block.A9.to_numpy(); mm = block.movie_expert.to_numpy()
    yy = block.total_ticket.to_numpy(); ss = block.scale.to_numpy()
    residual_rows.append({'prediction_bin':str(value),'rows':len(block),
        'mean_A9':float(aa.mean()), 'mean_movie':float(mm.mean()),
        'mean_movie_minus_A9':float((mm-aa).mean()),
        'A9_MASE':float(np.mean(np.abs(yy-aa)/ss)),
        'movie_MASE':float(np.mean(np.abs(yy-mm)/ss)),
        'anchor_MASE':float(np.mean(np.abs(yy-(.6*aa+.4*mm))/ss))})
pd.DataFrame(residual_rows).to_csv(OUT/'prediction_magnitude_residuals.csv',index=False)

def slice_scores(candidate, pred):
    result=[]
    for dim in ['horizon','scale_group']:
        for value, block in oof.groupby(dim,observed=True):
            mask=oof[dim].eq(value).to_numpy()
            result.append({'candidate':candidate,'dimension':dim,'segment':str(value),
                           'rows':len(block),'MASE':mase(block,np.asarray(pred)[mask])})
    return result

slice_rows = []
slice_rows.extend(slice_scores('A9',base_oof))
slice_rows.extend(slice_scores('A15-B anchor',anchor_oof))

def selection_score(pred, weight_penalty=0):
    result=metrics(pred)
    return (.35*result['complete_oof']+.30*result['domain_oof']+
            .20*result['latest_fold']+.15*result['ordinary_oof']+weight_penalty)

# %% [markdown]
# ## Fine global blend search
# %%
GLOBAL_WEIGHTS = [.20,.25,.30,.325,.35,.375,.40,.425,.45,.475,.50,.55,.60]
global_candidates=[]
for weight in GLOBAL_WEIGHTS:
    name=f'global_{weight:.3f}'
    pred=blend(oof.A9,oof.movie_expert,weight)
    test_pred=blend(base_test_pred,movie_test_pred,weight,rounded=True)
    row=compact_metrics(name,pred,test_pred,f'movie {weight:.3f}')
    row['selection_score']=selection_score(pred)
    global_candidates.append(row)
    records.append(row)
    slice_rows.extend(slice_scores(name,pred))
global_table=pd.DataFrame(global_candidates).sort_values('selection_score')
global_table.to_csv(OUT/'global_weight_search.csv',index=False)
best_global_row=global_table.iloc[0]
best_global_weight=float(best_global_row.candidate.split('_')[1])
best_global_oof=blend(oof.A9,oof.movie_expert,best_global_weight)
best_global_test=blend(base_test_pred,movie_test_pred,best_global_weight,rounded=True)
print('Best global weight:',best_global_weight,
      'selection score:',round(float(best_global_row.selection_score),6),flush=True)

# %% [markdown]
# ## Small scale segment searches
# %%
SEGMENT_WEIGHTS=np.array([0,.10,.20,.30,.40,.50,.60])
def segment_prediction(frame, mapping, segment_col, rounded=False):
    weights=frame[segment_col].astype(str).map(mapping).fillna(.40).to_numpy(float)
    return blend(frame.A9,frame.movie_expert,weights,rounded=rounded)

def scale_grid(segment_col):
    groups=['<=50','50-200','>200'] if segment_col=='scale_group' else ['<=200','>200']
    all_rows=[]
    from itertools import product
    for combo in product(SEGMENT_WEIGHTS,repeat=len(groups)):
        mapping=dict(zip(groups,combo))
        pred=segment_prediction(oof,mapping,segment_col)
        row={'segment_type':segment_col,'weights':json.dumps(mapping,sort_keys=True),
             'selection_score':selection_score(pred,
                .002*np.mean(np.abs(np.asarray(combo)-best_global_weight))),
             **{k:v for k,v in metrics(pred,reference=anchor_oof).items()
                if k not in ['fold_scores','horizon_scores']}}
        all_rows.append(row)
    table=pd.DataFrame(all_rows).sort_values('selection_score')
    return table

grid3=scale_grid('scale_group')
grid2=scale_grid('scale_group_2')
pd.concat([grid2,grid3],ignore_index=True).to_csv(OUT/'scale_weight_search.csv',index=False)
def parse_weights(row): return {k:float(v) for k,v in json.loads(row.weights).items()}
best2,best3=grid2.iloc[0],grid3.iloc[0]
# Two bands win ties within 0.002 MASE on the composite diagnostic.
chosen_scale_type='scale_group_2' if best2.selection_score<=best3.selection_score+.002 else 'scale_group'
chosen_scale_row=best2 if chosen_scale_type=='scale_group_2' else best3
chosen_scale_weights=parse_weights(chosen_scale_row)
scale_oof=segment_prediction(oof,chosen_scale_weights,chosen_scale_type)
scale_test=segment_prediction(test_rows,chosen_scale_weights,chosen_scale_type,rounded=True)
scale_record=compact_metrics('scale_aware',scale_oof,scale_test,
                             json.dumps(chosen_scale_weights,sort_keys=True))
records.append(scale_record)
slice_rows.extend(slice_scores('scale_aware',scale_oof))
print('Scale choice:',chosen_scale_type,chosen_scale_weights,flush=True)

# %% [markdown]
# ## One city-size interaction, based on cinema counts before the first fold
# %%
high=oof.scale.gt(200)
high_major=int((high&oof.major_city).sum())
high_other=int((high&~oof.major_city).sum())
city_supported=high_major>=500 and high_other>=500
city_rows=[]
city_candidate=None
if city_supported:
    from itertools import product
    low_weight=float(chosen_scale_weights['<=200']) if chosen_scale_type=='scale_group_2' else None
    for major_weight,other_weight in product(SEGMENT_WEIGHTS,repeat=2):
        # Retain the selected scale model at low/mid scale.
        pred=scale_oof.copy()
        for status,weight in [(True,major_weight),(False,other_weight)]:
            mask=(oof.scale.gt(200)&oof.major_city.eq(status)).to_numpy()
            pred[mask]=blend(oof.A9.to_numpy()[mask],
                             oof.movie_expert.to_numpy()[mask],weight)
        metric=metrics(pred,reference=anchor_oof)
        city_rows.append({'major_weight':float(major_weight),
            'other_weight':float(other_weight),
            'selection_score':selection_score(pred,
                .002*(abs(major_weight-.4)+abs(other_weight-.4))),
            **{k:v for k,v in metric.items() if k not in ['fold_scores','horizon_scores']}})
    city_grid=pd.DataFrame(city_rows).sort_values('selection_score')
    city_grid.to_csv(OUT/'city_interaction_search.csv',index=False)
    choice=city_grid.iloc[0]
    city_oof=scale_oof.copy()
    city_test=scale_test.copy()
    for frame,pred,status,weight in [(oof,city_oof,True,choice.major_weight),
                                     (oof,city_oof,False,choice.other_weight),
                                     (test_rows,city_test,True,choice.major_weight),
                                     (test_rows,city_test,False,choice.other_weight)]:
        mask=(frame.scale.gt(200)&frame.major_city.eq(status)).to_numpy()
        pred[mask]=blend(frame.A9.to_numpy()[mask],
                         frame.movie_expert.to_numpy()[mask],weight,
                         rounded=frame is test_rows)
    city_row=compact_metrics('scale_plus_major_city',city_oof,city_test,
        f'low={chosen_scale_weights}; high-major={choice.major_weight:.2f}; '
        f'high-other={choice.other_weight:.2f}')
    records.append(city_row)
    slice_rows.extend(slice_scores('scale_plus_major_city',city_oof))
    city_gain=float(selection_score(scale_oof)-selection_score(city_oof))
    city_supported=(city_gain>=.003 and
        city_row['folds_beating_anchor']>=3 and
        city_row['latest_fold']<=scale_record['latest_fold']+.003)
    if city_supported: city_candidate=(city_oof,city_test,city_row)
else:
    pd.DataFrame(columns=['major_weight','other_weight','selection_score']).to_csv(
        OUT/'city_interaction_search.csv',index=False)
print('City interaction supported:',city_supported,
      'high major/other rows:',high_major,high_other,flush=True)

# %% [markdown]
# ## Broad-horizon interaction
# Each cell shrinks toward the proven 0.40 movie weight.
# %%
horizon_map={}
horizon_support=[]
for scale_name in ['<=200','>200']:
    for horizon_name in ['early D4-D5','middle D6-D7','late D8-D10']:
        mask=(oof.scale_group_2.eq(scale_name)&
              oof.horizon_group.astype(str).eq(horizon_name)).to_numpy()
        block=oof.loc[mask]
        if len(block)<500:
            weight=.4
        else:
            candidates=[]
            for w in SEGMENT_WEIGHTS:
                p=blend(block.A9,block.movie_expert,w)
                complete=block.complete_history.to_numpy()
                score=(.45*mase(block.loc[complete],p[complete])+
                       .35*mase(block,p,block.domain_w5)+.20*mase(block,p)+
                       .012*(500/len(block))*abs(w-.4))
                candidates.append((score,float(w)))
            weight=min(candidates)[1]
        key=f'{scale_name} / {horizon_name}'
        horizon_map[key]=weight
        horizon_support.append({'segment':key,'rows':len(block),'movie_weight':weight})
pd.DataFrame(horizon_support).to_csv(OUT/'horizon_interaction_support.csv',index=False)
def horizon_prediction(frame,rounded=False):
    keys=frame.scale_group_2.astype(str)+' / '+frame.horizon_group.astype(str)
    weights=keys.map(horizon_map).fillna(.4).to_numpy(float)
    return blend(frame.A9,frame.movie_expert,weights,rounded=rounded)
horizon_oof=horizon_prediction(oof)
horizon_test=horizon_prediction(test_rows,rounded=True)
horizon_row=compact_metrics('scale_plus_broad_horizon',horizon_oof,horizon_test,
                            json.dumps(horizon_map,sort_keys=True))
records.append(horizon_row)
horizon_supported=(selection_score(scale_oof)-selection_score(horizon_oof)>=.003 and
    horizon_row['folds_beating_anchor']>=3 and
    horizon_row['latest_fold']<=scale_record['latest_fold']+.003)
print('Broad-horizon interaction supported:',horizon_supported,flush=True)

# %% [markdown]
# ## Conservative correction caps on nonzero A9 predictions
# %%
calibration_rows=[]
calibration_candidates=[]
def capped_blend(frame,cap_kind,cap,rounded=False):
    a=frame.A9.to_numpy(float); correction=frame.movie_expert.to_numpy(float)-a
    bound=cap*a if cap_kind=='relative' else np.full(len(frame),cap)
    correction=np.clip(correction,-bound,bound)
    result=np.where(a<=0,0,np.maximum(a+.4*correction,0))
    return np.rint(result) if rounded else result
for kind,caps in [('relative',[.25,.50,.75]),('absolute',[25,50,100,200])]:
    for cap in caps:
        pred=capped_blend(oof,kind,cap)
        test_pred=capped_blend(test_rows,kind,cap,rounded=True)
        name=f'{kind}_cap_{cap}'
        row=compact_metrics(name,pred,test_pred,f'anchor 0.40; {kind} cap={cap}')
        row['selection_score']=selection_score(pred)
        records.append(row);calibration_rows.append(row)
        calibration_candidates.append((name,pred,test_pred,row))
pd.DataFrame(calibration_rows).to_csv(OUT/'calibration_search.csv',index=False)
best_calibration=min(calibration_candidates,key=lambda x:x[3]['selection_score'])
eligible_caps=[x for x in calibration_candidates if
    x[3]['folds_beating_anchor']>=3 and x[3]['horizons_beating_anchor']>=3 and
    x[3]['latest_fold']<=anchor_metrics['latest_fold']-.002 and
    x[3]['selection_score']<=selection_score(anchor_oof)-.001]
# Among supported caps choose the one closest to the proven public anchor.
robust_cap=min(eligible_caps,key=lambda x:x[3]['mean_abs_test_delta']) if eligible_caps else None
calibration_supported=robust_cap is not None
print('Correction cap supported:',calibration_supported,
      'conservative:',robust_cap[0] if robust_cap else None,flush=True)

# %% [markdown]
# ## Strict chronological depth-2 alpha model
# %%
META_FEATURES=['log_scale','horizon','occupancy_d3','shows_d3','log_movie_total',
               'share_last','log_city_volume','complete_history']
for frame in [oof,test_rows]:
    frame['log_scale']=np.log1p(frame.scale)
    frame['log_movie_total']=np.log1p(frame.movie_ticket_d3)
    frame['log_city_volume']=np.log1p(frame.city_volume)

def fit_alpha(rows):
    delta=(rows.movie_expert-rows.A9).to_numpy(float)
    usable=rows.A9.gt(0).to_numpy()&(np.abs(delta)>2)
    actual=rows.total_ticket.to_numpy(float)
    target=np.divide(actual-rows.A9.to_numpy(float),delta,
                     out=np.full(len(rows),.4),where=np.abs(delta)>2)
    target=np.clip(target,0,.7)
    weights=np.clip(np.abs(delta)/rows.scale.to_numpy(float),.05,10)
    model=DecisionTreeRegressor(max_depth=2,min_samples_leaf=400,
        criterion='absolute_error',random_state=SEED)
    model.fit(rows.loc[usable,META_FEATURES].astype(float),target[usable],
              sample_weight=weights[usable])
    return model

alpha_oof=np.full(len(oof),.4)
for fold in range(2,6):
    fit_rows=oof.loc[oof.fold.lt(fold)]
    if len(fit_rows)<500: continue
    model=fit_alpha(fit_rows)
    mask=oof.fold.eq(fold).to_numpy()
    alpha_oof[mask]=np.clip(model.predict(oof.loc[mask,META_FEATURES].astype(float)),0,.7)
alpha_final=fit_alpha(oof.loc[oof.fold.le(4)])
alpha_test=np.clip(alpha_final.predict(test_rows[META_FEATURES].astype(float)),0,.7)
learned_oof=blend(oof.A9,oof.movie_expert,alpha_oof)
learned_test=blend(test_rows.A9,test_rows.movie_expert,alpha_test,rounded=True)
learned_row=compact_metrics('learned_alpha',learned_oof,learned_test,
                            'depth-2 tree; alpha [0,0.7]')
records.append(learned_row)
pd.DataFrame({'fold':oof.fold,'alpha':alpha_oof}).groupby('fold').alpha.agg(
    ['size','mean','median','min','max']).to_csv(OUT/'learned_alpha_audit.csv')
learned_supported=(learned_row['folds_beating_anchor']>=3 and
    learned_row['latest_fold']<=anchor_metrics['latest_fold']-.002 and
    selection_score(learned_oof)<=selection_score(anchor_oof)-.002 and
    np.quantile(alpha_oof,.95)<.67)
print('Learned alpha supported:',learned_supported,
      'alpha 5/50/95:',np.quantile(alpha_oof,[.05,.5,.95]),flush=True)

# %% [markdown]
# ## Submission pack and integrity checks
# A city-specific file exists only if that interaction passes its validation.
# %%
def save_submission(letter,prediction):
    arr=np.asarray(prediction,float)
    assert len(arr)==len(sample)==72611
    assert np.isfinite(arr).all() and (arr>=0).all()
    assert np.array_equal(arr[base_test_pred==0],np.zeros(np.sum(base_test_pred==0)))
    output=sample[['id']].copy()
    output['total_ticket']=arr
    path=OUT/f'submission_{letter}.csv'
    output.to_csv(path,index=False)
    check=pd.read_csv(path)
    assert check.id.equals(sample.id) and check.total_ticket.notna().all()
    return path

submission_map={
    'A':('best fine global blend',best_global_oof,best_global_test,
         f'global movie weight {best_global_weight:.3f}'),
    'B':('best scale-aware blend',scale_oof,scale_test,
         json.dumps(chosen_scale_weights,sort_keys=True)),
}
if city_candidate is not None:
    submission_map['C']=('scale + major-city interaction',*city_candidate[:2],
        city_candidate[2]['weights'])
if robust_cap is not None:
    submission_map['D']=('conservative correction cap',robust_cap[1],robust_cap[2],
        robust_cap[3]['weights'])
else:
    conservative_weight=.375
    submission_map['D']=('conservative global blend',
        blend(oof.A9,oof.movie_expert,conservative_weight),
        blend(base_test_pred,movie_test_pred,conservative_weight,rounded=True),
        f'global movie weight {conservative_weight:.3f}')

manifest=[]
oof_selected=oof[['row_id','fold','total_ticket','scale','horizon']].copy()
oof_selected['A9']=base_oof
oof_selected['movie_expert']=oof.movie_expert.to_numpy(float)
oof_selected['A15_B']=anchor_oof
oof_selected['delta']=oof.delta.to_numpy(float)
oof_selected['abs_delta']=oof.abs_delta.to_numpy(float)
oof_selected['relative_delta']=oof.relative_delta.to_numpy(float)
test_selected=test_rows[['id','scale','horizon','scale_group','city_name','major_city']].copy()
test_selected['A9']=base_test_pred
test_selected['movie_expert']=movie_test_pred
test_selected['A15_B']=anchor_test_pred
test_selected['delta']=test_rows.delta.to_numpy(float)
test_selected['abs_delta']=test_rows.abs_delta.to_numpy(float)
test_selected['relative_delta']=test_rows.relative_delta.to_numpy(float)
for letter,(description,pred,test_pred,weights) in submission_map.items():
    save_submission(letter,test_pred)
    oof_selected[f'submission_{letter}']=pred
    test_selected[f'submission_{letter}']=test_pred
    measured=compact_metrics(f'submission_{letter}',pred,test_pred,weights)
    manifest.append({'file':f'submission_{letter}.csv','description':description,
        'weights':weights,**{k:v for k,v in measured.items()
        if k not in ['candidate','weights']},
        'mean_prediction':float(np.mean(test_pred)),
        'median_prediction':float(np.median(test_pred)),
        'p95_prediction':float(np.quantile(test_pred,.95)),
        'p99_prediction':float(np.quantile(test_pred,.99))})
oof_selected.to_csv(OUT/'selected_oof_predictions.csv',index=False)
test_selected.to_csv(OUT/'selected_test_predictions.csv',index=False)
pd.DataFrame(manifest).to_csv(OUT/'submission_manifest.csv',index=False)
pd.DataFrame(records).to_csv(OUT/'required_candidate_table.csv',index=False)
pd.DataFrame(slice_rows).to_csv(OUT/'candidate_slices.csv',index=False)

summary={'seed':SEED,'source_approach15_sha256':source_hash,
    'anchor_parity_rows_different':parity_rows,
    'public_reference_only':{'A9':.51756,'A12_B':.52650,'A15_B':.50631},
    'best_global_weight':best_global_weight,
    'best_three_scale_weights':parse_weights(best3),
    'selected_scale_type':chosen_scale_type,
    'selected_scale_weights':chosen_scale_weights,
    'major_city_rule':'top quartile of unique cinemas before 2025-05-15',
    'major_city_threshold':major_threshold,
    'major_city_count':len(major_cities),
    'major_city_interaction_supported':bool(city_supported),
    'broad_horizon_interaction_supported':bool(horizon_supported),
    'correction_cap_supported':bool(calibration_supported),
    'conservative_cap':robust_cap[0] if robust_cap else None,
    'learned_alpha_supported':bool(learned_supported),
    'submission_files':[x['file'] for x in manifest],
    'recommended_first':'submission_D.csv',
    'recommended_second_if_first_improves':'submission_A.csv',
    'note':'C is intentionally absent when the city interaction lacks support.'}
(OUT/'run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('Created submissions:',summary['submission_files'],flush=True)



