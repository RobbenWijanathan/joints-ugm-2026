"""M5 first-place architecture adapted to seven-day movie-cinema launches.

Run from repository root. Reads only organizer data and frozen A27 predictions.
The source's three structural ideas are nested pooling, direct plus recursive
forecasts, and an initially unweighted six-expert mean.
"""
from pathlib import Path
import hashlib
import json
import os
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

START_TIME = time.monotonic()
SEED = 2026
np.random.seed(SEED)
ROOT = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
            if (p / 'dataset' / 'train.csv').is_file())
OUT = ROOT / 'notebooks' / 'approach_30' / 'artifacts'
OUT.mkdir(parents=True, exist_ok=True)

# Reuse the exact-title launch definition and immutable row IDs of A15/A27.
source_path = ROOT / 'notebooks' / 'approach_15' / 'approach_15.py'
source = source_path.read_text(encoding='utf-8')
prefix = source.split('historical_coverage = historical_pairs.observed_days')[0]
assert 'FOLDS.append((fold, start, fit, valid))' in prefix
prefix = prefix.replace("OUT = ROOT / 'notebooks' / 'approach_15' / 'artifacts'",
                        "OUT = ROOT / 'notebooks' / 'approach_30' / 'artifacts'")
exec(compile(prefix, str(source_path), 'exec'), globals())

historical['target_norm'] = historical.total_ticket / historical.scale
for frame in (historical, forecast):
    frame['genre_primary'] = frame.genre.astype(str).str.split(',').str[0].str.strip()
    frame['genre_group'] = frame.genre_primary.map({
        'Horror':'Suspense','Thriller':'Suspense','Mystery':'Suspense',
        'Drama':'Drama','Romance':'Drama',
        'Animation':'Family','Family':'Family',
        'Comedy':'Comedy',
        'Action':'Action','Adventure':'Action','Sci-Fi':'Action'
    }).fillna('Other')
    frame['age_rating'] = frame.age_rating.astype(str)
    frame['scale_bucket'] = pd.cut(frame.scale, [0, 10, 50, 200, np.inf],
                                   labels=['small', 'medium', 'large', 'huge']).astype(str)
    ts = frame[['ticket_d1','ticket_d2','ticket_d3']].to_numpy(float)
    frame['ticket_std_3d'] = ts.std(axis=1)
    frame['ewma_3d'] = .2*ts[:,0] + .3*ts[:,1] + .5*ts[:,2]
    frame['rolling_mean_2'] = ts[:,1:].mean(axis=1)
    frame['rolling_std_2'] = ts[:,1:].std(axis=1)
    frame['show_trend'] = frame.shows_d3 - frame.shows_d1
    frame['occupancy_trend'] = frame.occupancy_d3 - frame.occupancy_d1
    frame['recent_ratio'] = (frame.ticket_d3+1)/(frame.ticket_d2+1)
    frame['days_since_release'] = frame.horizon + 2

# ticket_prices.csv lists three static day categories per city. There is no
# temporal price history and therefore no meaningful price momentum feature.
price_stats = prices.groupby('city_name').ceil.agg(['min','max','mean','std']).reset_index()
price_stats.columns = ['city_name','price_min','price_max','price_mean','price_std']
price_pivot = prices.pivot(index='city_name', columns='price_day', values='ceil')
price_pivot = price_pivot.reindex(columns=['Weekday','Friday','Weekend'])
price_pivot.columns = ['price_weekday','price_friday','price_weekend']
price_table = price_stats.merge(price_pivot.reset_index(), on='city_name', validate='one_to_one')
price_table['price_weekend_ratio'] = price_table.price_weekend / price_table.price_weekday.clip(lower=1)
price_table['city_price_percentile'] = price_table.price_mean.rank(pct=True)
for name in ('historical', 'forecast'):
    frame = globals()[name].merge(price_table, on='city_name', how='left', validate='many_to_one', sort=False)
    frame['price_relative_city'] = frame.ticket_price_ceiling / frame.price_mean.clip(lower=1)
    frame['price_normalized'] = (frame.ticket_price_ceiling-frame.price_min) / (frame.price_max-frame.price_min).clip(lower=1)
    frame['price_relative_weekday'] = frame.ticket_price_ceiling / frame.price_weekday.clip(lower=1)
    for col in price_table.columns.drop('city_name'):
        frame[col] = frame[col].fillna(price_table[col].median())
    globals()[name] = frame

NEW_NUM = ['ticket_std_3d','ewma_3d','rolling_mean_2','rolling_std_2',
           'show_trend','occupancy_trend','recent_ratio','days_since_release',
           'price_min','price_max','price_mean','price_std','price_weekday',
           'price_friday','price_weekend','price_weekend_ratio',
           'city_price_percentile','price_relative_city','price_normalized',
           'price_relative_weekday']
COMMON = [c for c in A_FEATURES if c not in
          {'target_month','target_day_of_month','holiday_name_code'}] + NEW_NUM
assert historical[COMMON].notna().all().all() and forecast[COMMON].notna().all().all()

# The 1/2/3 levels form a genuinely nested city or cinema hierarchy. A genre
# means its first listed genre, since 123 exact multi-genre strings are sparse.
def levels(frame, basis):
    root = frame[basis].astype(str)
    return [root, root+'|'+frame.genre_group.astype(str),
            root+'|'+frame.genre_group.astype(str)+'|'+frame.age_rating.astype(str)]

support_rows = []
for basis in ['cinema_ids','city_name']:
    for level, key in enumerate(levels(historical_pairs.assign(
            genre_primary=historical_pairs.genre.astype(str).str.split(',').str[0].str.strip(),
            genre_group=historical_pairs.genre.astype(str).str.split(',').str[0].str.strip().map({
                'Horror':'Suspense','Thriller':'Suspense','Mystery':'Suspense',
                'Drama':'Drama','Romance':'Drama','Animation':'Family','Family':'Family',
                'Comedy':'Comedy','Action':'Action','Adventure':'Action','Sci-Fi':'Action'}).fillna('Other'),
            age_rating=historical_pairs.age_rating.astype(str)), basis), 1):
        pair = historical_pairs.copy()
        pair['pool'] = key.to_numpy()
        counts = pair.groupby('pool').agg(films=('film_group','nunique'),
                                          pairs=('movie_title','size'))
        test_key = levels(forecast, basis)[level-1]
        test_counts = test_key.value_counts()
        for pool, row in counts.iterrows():
            support_rows.append({'basis':basis,'level':level,'pool':pool,
                'historical_films':int(row.films),'historical_target_rows':int(row.pairs*7),
                'test_rows':int(test_counts.get(pool,0)),
                'fallback_at_10_films':bool(row.films < 10)})
support = pd.DataFrame(support_rows)
support.to_csv(OUT/'pool_support.csv', index=False)
print('Pool audit:', support.groupby(['basis','level']).agg(
    groups=('pool','size'),median_films=('historical_films','median'),
    median_rows=('historical_target_rows','median'),min_films=('historical_films','min'),
    test_rows=('test_rows','sum')).to_string(), flush=True)

PARAMS = dict(boosting_type='gbdt', learning_rate=.035, num_leaves=31,
              min_child_samples=45, subsample=.5, subsample_freq=1,
              colsample_bytree=.5, max_bin=100, reg_lambda=3,
              n_estimators=100, random_state=SEED, n_jobs=4, verbosity=-1)
def make_model(objective='regression_l1', n_estimators=None):
    p = PARAMS.copy()
    p['objective'] = objective
    if n_estimators is not None: p['n_estimators'] = n_estimators
    if objective == 'tweedie':
        p.update(tweedie_variance_power=1.1, boost_from_average=False)
    return lgb.LGBMRegressor(**p)

def mase(rows, pred):
    return float(np.mean(np.abs(rows.total_ticket.to_numpy(float)-np.asarray(pred)) /
                         rows.scale.to_numpy(float)))

def categorical_code(train_values, other_values):
    values = pd.concat([train_values.astype(str), other_values.astype(str)]).unique()
    mapper = {v:i for i,v in enumerate(sorted(values))}
    return train_values.astype(str).map(mapper).astype('int32'), other_values.astype(str).map(mapper).astype('int32')

# Five-fold pilot uses only available opening inputs. It compares city versus
# cinema grouping before the expensive six-expert training and never sees test labels.
def fold_rows(fold):
    start,end = FOLD_STARTS[fold-1],FOLD_ENDS[fold-1]
    fit_groups = set(group_dates.index[group_dates.last_target.lt(start)])
    val_groups = set(group_dates.index[group_dates.first_d1.ge(start) &
                                       group_dates.first_d1.lt(end)])
    fit = historical.loc[historical.film_group.isin(fit_groups)].copy()
    valid = historical.loc[historical.film_group.isin(val_groups)].copy()
    assert len(fit) and len(valid) and not fit_groups & val_groups
    assert fit.date_show.max() < valid.d1.min()
    return fit,valid

pilot = []
for fold in range(1,6):
    fit,valid = fold_rows(fold)
    for basis in ['cinema_ids','city_name']:
        tr = fit.copy(); va = valid.copy()
        tr['pool_code'], va['pool_code'] = categorical_code(tr[basis], va[basis])
        cols = [c for c in COMMON if c not in {'cinema_ids_code','city_name_code'}] + ['pool_code']
        mod = make_model()
        mod.fit(tr[cols], tr.target_norm, categorical_feature=['pool_code'])
        pred = np.maximum(mod.predict(va[cols]),0)*va.scale.to_numpy()
        pilot.append({'fold':fold,'basis':basis,'mase':mase(va,pred),'rows':len(va)})
pilot = pd.DataFrame(pilot)
pilot.to_csv(OUT/'hierarchy_pilot.csv',index=False)
pilot_select = pilot.loc[pilot.fold.le(4)].groupby('basis').apply(
    lambda x: np.average(x.mase,weights=x.rows), include_groups=False)
BASIS = pilot_select.idxmin()
print('Hierarchy pilot:',pilot.to_string(index=False),'selected',BASIS,flush=True)

for frame in (historical, forecast):
    for i,key in enumerate(levels(frame,BASIS),1): frame[f'pool{i}'] = key.to_numpy()

# A past-only encoding for each film uses only groups with D10 before its D1.
# Validation encodings are separately recomputed from outer-fold fitting films.
ENC_KEYS = ['pool1','pool2','pool3','genre_primary','scale_bucket']
def prior_block(past, block):
    out = pd.DataFrame(index=block.index)
    if len(past):
        global_by_h = past.groupby('horizon').target_norm.agg(['sum','count'])
        global_mean = (global_by_h['sum']/global_by_h['count']).to_dict()
        out['prior_global'] = block.horizon.map(global_mean).fillna(0.5)
    else:
        out['prior_global'] = 0.5
    parent = out.prior_global.to_numpy(float)
    for i,key in enumerate(ENC_KEYS):
        name = f'prior_{i+1}'
        if len(past):
            grouped = past.groupby([key,'horizon']).target_norm.agg(['sum','count'])
            ix = pd.MultiIndex.from_arrays([block[key].to_numpy(),block.horizon.to_numpy()])
            stat = grouped.reindex(ix)
            sum_ = stat['sum'].fillna(0).to_numpy(float)
            count = stat['count'].fillna(0).to_numpy(float)
        else:
            sum_ = np.zeros(len(block)); count = np.zeros(len(block))
        out[name] = (sum_+30*parent)/(count+30)
        out[name+'_count'] = count
        if i < 3: parent = out[name].to_numpy(float)
    for i in range(1,4):
        key = f'pool{i}'
        counts = past.groupby(key).film_group.nunique() if len(past) else pd.Series(dtype=int)
        out[f'pool{i}_films'] = block[key].map(counts).fillna(0).to_numpy(int)
    return out

last_target_map = group_dates.last_target
historical['last_film_target'] = historical.film_group.map(last_target_map)
prior_parts = []
prior_audit = []
for film, block in historical.groupby('film_group',sort=False):
    cutoff = block.d1.min()
    past = historical.loc[historical.last_film_target.lt(cutoff)]
    prior_parts.append(prior_block(past,block))
    prior_audit.append({'film_group':film,'d1':cutoff,'earlier_rows':len(past),
        'latest_prior_target':past.date_show.max() if len(past) else pd.NaT})
prior_data = pd.concat(prior_parts).sort_index()
historical[prior_data.columns] = prior_data
audit = pd.DataFrame(prior_audit)
assert (audit.latest_prior_target.dropna() < audit.loc[audit.latest_prior_target.notna(),'d1']).all()
audit.to_csv(OUT/'historical_encodings_audit.csv',index=False)
PRIOR_COLS = prior_data.columns.tolist()

def prepare_fold(fit, valid):
    tr = fit.copy(); va = valid.copy()
    parts = []
    for _,block in va.groupby('film_group',sort=False):
        past = tr.loc[tr.last_film_target.lt(block.d1.min())]
        parts.append(prior_block(past,block))
    va[pd.concat(parts).sort_index().columns] = pd.concat(parts).sort_index()
    return tr,va

def apply_routes(tr,va,level,thresholds=(10,5,5)):
    # Training route support is past-only; validation support comes from the
    # fitting films, with no validation film affecting another's support.
    def route(frame):
        labels = np.full(len(frame),'GLOBAL',dtype=object)
        for i in range(1,level+1):
            enough = frame[f'pool{i}_films'].to_numpy() >= thresholds[i-1]
            labels = np.where(enough,frame[f'pool{i}'].to_numpy(str),labels)
        return pd.Series(labels,index=frame.index)
    tr = tr.copy();va = va.copy()
    tr_route = route(tr); va_route = route(va)
    tr['route_code'],va['route_code'] = categorical_code(tr_route,va_route)
    return tr,va,tr_route,va_route

BASE_FEATURES = [c for c in COMMON if c not in
                 {'cinema_ids_code','city_name_code','genre_code','age_rating_code'}]
REC_FEATURES = ['lag1','lag2','lag3','lag_mean2','lag_mean3','lag_std3',
                'lag_slope','lag_ratio','lag_zero_count']
def features(level,calendar='minimal',recursive=False):
    cols = BASE_FEATURES.copy()
    if calendar == 'minimal':
        cols = [c for c in cols if c not in {'holiday_tipe_code','day_tipe_code'}]
    cols += ['prior_global']
    for i in range(1,level+1):
        cols += [f'prior_{i}',f'prior_{i}_count']
    cols += ['prior_4','prior_4_count','prior_5','prior_5_count']
    cols += ['route_code']
    if recursive: cols += REC_FEATURES
    return list(dict.fromkeys(cols))

def dynamic_from_lags(lag1,lag2,lag3):
    return pd.DataFrame({'lag1':lag1,'lag2':lag2,'lag3':lag3,
        'lag_mean2':(lag1+lag2)/2,'lag_mean3':(lag1+lag2+lag3)/3,
        'lag_std3':np.std(np.stack([lag1,lag2,lag3]),axis=0),
        'lag_slope':lag1-lag3,'lag_ratio':(lag1+1)/(lag2+1),
        'lag_zero_count':(lag1==0).astype(int)+(lag2==0).astype(int)+(lag3==0).astype(int)})

assert historical.groupby(KEY).size().eq(7).all()
assert historical.horizon.to_numpy().reshape(-1,7).tolist()[0] == list(range(1,8))
opening = historical[['ticket_d1','ticket_d2','ticket_d3']].to_numpy(float).reshape(-1,7,3)[:,0,:]
future = historical.total_ticket.to_numpy(float).reshape(-1,7)
trajectory = np.concatenate([opening,future],axis=1)
pair_index = np.repeat(np.arange(len(opening)),7)
h = historical.horizon.to_numpy(int)
dyn = dynamic_from_lags(trajectory[pair_index,h+1],
                        trajectory[pair_index,h],trajectory[pair_index,h-1])
historical[REC_FEATURES] = dyn.to_numpy()
assert np.allclose(historical.loc[historical.horizon.eq(1),'lag1'],
                   historical.loc[historical.horizon.eq(1),'ticket_d3'])

def recursive_rollout(model,rows,cols):
    work = rows.reset_index(drop=True).copy()
    result = np.zeros(len(work))
    pair = work.loc[work.horizon.eq(1)]
    assert len(pair)*7 == len(work)
    pair_ids = pd.MultiIndex.from_frame(pair[KEY])
    assert all(pd.MultiIndex.from_frame(work.loc[work.horizon.eq(k),KEY]).equals(pair_ids)
               for k in range(1,8))
    lag1 = pair.ticket_d3.to_numpy(float)
    lag2 = pair.ticket_d2.to_numpy(float)
    lag3 = pair.ticket_d1.to_numpy(float)
    for horizon in range(1,8):
        loc = np.flatnonzero(work.horizon.eq(horizon).to_numpy())
        step = work.iloc[loc].copy()
        step[REC_FEATURES] = dynamic_from_lags(lag1,lag2,lag3).to_numpy()
        pred = np.maximum(model.predict(step[cols]),0)*step.scale.to_numpy(float)
        result[loc] = pred
        lag3,lag2,lag1 = lag2,lag1,pred
    return result

def fit_direct(tr,va,level,objective,calendar,n_estimators):
    cols = features(level,calendar)
    models = {}
    pred = np.zeros(len(va))
    for horizon in range(1,8):
        tr_h = tr.loc[tr.horizon.eq(horizon)]
        va_mask = va.horizon.eq(horizon).to_numpy()
        va_h = va.loc[va_mask]
        mod = make_model(objective,n_estimators)
        mod.fit(tr_h[cols],tr_h.target_norm,categorical_feature=['route_code'])
        pred[va_mask] = np.maximum(mod.predict(va_h[cols]),0)*va_h.scale.to_numpy(float)
        models[horizon] = mod
    return pred,models

def fit_recursive(tr,va,level,objective,calendar,n_estimators):
    cols = features(level,calendar,recursive=True)
    mod = make_model(objective,n_estimators)
    mod.fit(tr[cols],tr.target_norm,categorical_feature=['route_code'])
    return recursive_rollout(mod,va,cols),mod

# A single earlier chronological inner split determines a conservative tree
# count; no outer validation film is used for early stopping.
first_fit,_ = fold_rows(1)
inner_dates = first_fit.groupby('film_group').d1.min().sort_values()
inner_cutoff = inner_dates.iloc[max(1,int(len(inner_dates)*.75))]
inner_train_groups = set(group_dates.index[group_dates.last_target.lt(inner_cutoff)])
inner_val_groups = set(inner_dates.index[inner_dates.ge(inner_cutoff)])
inner_train = first_fit.loc[first_fit.film_group.isin(inner_train_groups)]
inner_valid = first_fit.loc[first_fit.film_group.isin(inner_val_groups)]
assert len(inner_train) and len(inner_valid)
inner_train,inner_valid = prepare_fold(inner_train,inner_valid)
inner_train,inner_valid,_,_ = apply_routes(inner_train,inner_valid,1)
EARLY_STOP = {}
for objective in ['regression_l1','tweedie']:
    cols = features(1)
    model = make_model(objective,240)
    model.fit(inner_train[cols],inner_train.target_norm,
              eval_set=[(inner_valid[cols],inner_valid.target_norm)],
              eval_metric='l1',callbacks=[lgb.early_stopping(18,verbose=False)],
              categorical_feature=['route_code'])
    EARLY_STOP[objective] = int(np.clip(model.best_iteration_,55,160))
print('Inner chronological iteration counts:',EARLY_STOP,flush=True)

# The objective comparison uses the same two early outer folds and exact
# target rows for direct and truly rolled-out recursive forecasts.
ablation = []
for fold in (1,2):
    fit,valid = fold_rows(fold)
    fit,valid = prepare_fold(fit,valid)
    fit,valid,_,_ = apply_routes(fit,valid,1)
    for objective in ['regression_l1','tweedie']:
        d,_ = fit_direct(fit,valid,1,objective,'minimal',EARLY_STOP[objective])
        r,_ = fit_recursive(fit,valid,1,objective,'minimal',EARLY_STOP[objective])
        ablation += [{'fold':fold,'objective':objective,'family':'direct',
                      'mase':mase(valid,d),'rows':len(valid)},
                     {'fold':fold,'objective':objective,'family':'recursive',
                      'mase':mase(valid,r),'rows':len(valid)}]
ablation = pd.DataFrame(ablation)
ablation.to_csv(OUT/'objective_ablation.csv',index=False)
objective_score = ablation.groupby('objective').apply(
    lambda x:np.average(x.mase,weights=x.rows),include_groups=False)
MAIN_OBJECTIVE = objective_score.idxmin()
print('Objective ablation:',ablation.to_string(index=False),'chosen',MAIN_OBJECTIVE,flush=True)

# Full calendar retains the day/holiday categories. Minimal drops them and
# month/day-of-month was excluded earlier because A15 found temporal shift.
cal_ablation = []
for fold in (1,2):
    fit,valid = fold_rows(fold)
    fit,valid = prepare_fold(fit,valid)
    fit,valid,_,_ = apply_routes(fit,valid,1)
    for calendar in ['minimal','full']:
        pred,_ = fit_direct(fit,valid,1,MAIN_OBJECTIVE,calendar,EARLY_STOP[MAIN_OBJECTIVE])
        cal_ablation.append({'fold':fold,'calendar':calendar,'mase':mase(valid,pred),'rows':len(valid)})
cal_ablation = pd.DataFrame(cal_ablation)
cal_ablation.to_csv(OUT/'calendar_ablation.csv',index=False)
CALENDAR = cal_ablation.groupby('calendar').apply(
    lambda x:np.average(x.mase,weights=x.rows),include_groups=False).idxmin()
print('Calendar ablation:',cal_ablation.to_string(index=False),'chosen',CALENDAR,flush=True)

# Count before fitting: one routed P1/P2/P3 model per direct horizon plus one
# recursive model per level and fold. Sparse groups are routes, not models.
planned_counts = {f'P{level}':{'direct_per_fold':7,'recursive_per_fold':1,
                              'five_fold_models':40,'final_models':8}
                  for level in range(1,4)}
print('Planned model count:',planned_counts,flush=True)

frozen = pd.read_csv(ROOT/'notebooks/approach_27/artifacts/oof.csv')
assert frozen.row_id.is_unique
frozen['champion'] = np.where(frozen.anchor.le(0),0,
                              .8*frozen.anchor+.2*frozen.rolling_pred)
assert len(frozen)==25571
oof_parts = []
model_counts = {f'P{i}':0 for i in range(1,4)}
route_audit = []
last_models = {}
for fold in range(1,6):
    fit,valid = fold_rows(fold)
    fit,valid = prepare_fold(fit,valid)
    block = valid[['row_id','film_group','d1','date_show','horizon','scale',
                   'observed_days','total_ticket']].copy()
    block['fold'] = fold
    for level in range(1,4):
        tr,va,tr_route,va_route = apply_routes(fit,valid,level)
        for threshold in [5,10,20]:
            # Support comes only from the fitting films. This audit quantifies
            # the alternative fallback rates without selecting on public score.
            support_col = f'pool{level}_films'
            route_audit.append({'fold':fold,'level':level,'threshold':threshold,
                'validation_rows':len(va),'fallback_fraction':float(
                    va[support_col].lt(threshold).mean()),
                'supported_pools':int(va.loc[va[support_col].ge(threshold),
                                          f'pool{level}'].nunique())})
        d,dm = fit_direct(tr,va,level,MAIN_OBJECTIVE,CALENDAR,EARLY_STOP[MAIN_OBJECTIVE])
        r,rm = fit_recursive(tr,va,level,MAIN_OBJECTIVE,CALENDAR,EARLY_STOP[MAIN_OBJECTIVE])
        block[f'D{level}'] = d
        block[f'R{level}'] = r
        model_counts[f'P{level}'] += 8
        if fold==5: last_models[level] = (dm,rm)
        print(f'Fold {fold} P{level}: D={mase(va,d):.6f} R={mase(va,r):.6f}',flush=True)
    oof_parts.append(block)

pd.DataFrame(route_audit).to_csv(OUT/'fallback_audit.csv',index=False)
oof = pd.concat(oof_parts,ignore_index=True).merge(
    frozen[['row_id','fold','champion','anchor']],on=['row_id','fold'],validate='one_to_one')
assert len(oof)==len(frozen) and oof.champion.notna().all()
EXPERTS = ['R1','R2','R3','D1','D2','D3']
oof['M5_MEAN'] = oof[EXPERTS].mean(axis=1)
oof['M5_MEDIAN'] = oof[EXPERTS].median(axis=1)
oof['MEAN_DIRECT'] = oof[['D1','D2','D3']].mean(axis=1)
oof['MEAN_RECURSIVE'] = oof[['R1','R2','R3']].mean(axis=1)
oof.to_csv(OUT/'oof_six_experts.csv',index=False)

def score(name,pred,frame=oof):
    p=np.asarray(pred,float)
    mask=frame.observed_days.eq(3).to_numpy()
    folds=[mase(frame.loc[frame.fold.eq(i)],p[frame.fold.eq(i).to_numpy()])
           for i in range(1,6)]
    err=(frame.total_ticket.to_numpy()-p)/frame.scale.to_numpy()
    champ=(frame.total_ticket.to_numpy()-frame.champion.to_numpy())/frame.scale.to_numpy()
    return {'candidate':name,'ordinary':mase(frame,p),
            'complete':mase(frame.loc[mask],p[mask]),
            'latest_fold':folds[-1],'fold_mean':float(np.mean(folds)),
            'fold_std':float(np.std(folds)),'worst_fold':float(max(folds)),
            'error_corr_champion':float(np.corrcoef(err,champ)[0,1]),
            **{f'fold_{i+1}':v for i,v in enumerate(folds)}}

predictions = {'A27_champion':oof.champion.to_numpy()}
predictions.update({name:oof[name].to_numpy() for name in EXPERTS})
predictions.update({name:oof[name].to_numpy() for name in
                   ['M5_MEAN','M5_MEDIAN','MEAN_DIRECT','MEAN_RECURSIVE']})
predictions['GLOBAL'] = None  # fitted below on identical fold rows

# A genuinely global LightGBM reference has no route or pool prior.
global_parts=[]
global_cols=[c for c in BASE_FEATURES if c not in {'holiday_tipe_code','day_tipe_code'}]
for fold in range(1,6):
    tr,va=fold_rows(fold)
    mod=make_model(MAIN_OBJECTIVE,EARLY_STOP[MAIN_OBJECTIVE])
    mod.fit(tr[global_cols],tr.target_norm)
    global_parts.append(pd.DataFrame({'row_id':va.row_id,'pred':
        np.maximum(mod.predict(va[global_cols]),0)*va.scale.to_numpy()}))
global_frame=pd.concat(global_parts).set_index('row_id')
predictions['GLOBAL']=oof.row_id.map(global_frame.pred).to_numpy()

# An intentionally small simplex grid. The exact 1/6 M5 mean is evaluated
# first; selection uses only folds 1-4 and requires multiple fold wins.
ensemble_rows=[]
six=oof[EXPERTS].to_numpy(float)
candidate_weights={'equal_six':np.ones(6)/6,
                   'direct_half':np.array([0,0,0,1/3,1/3,1/3]),
                   'recursive_half':np.array([1/3,1/3,1/3,0,0,0])}
for rec_weight in [.25,.40,.60,.75]:
    candidate_weights[f'rec_{rec_weight:.2f}']=np.array(
        [rec_weight/3]*3+[(1-rec_weight)/3]*3)
for level in range(1,4):
    w=np.zeros(6);w[level-1]=.5;w[level+2]=.5
    candidate_weights[f'level_{level}']=w
for name,w in candidate_weights.items():
    assert np.all(w>=0) and np.isclose(w.sum(),1)
    pred=six@w
    sel=oof.fold.le(4).to_numpy()
    fold_win=sum(mase(oof.loc[oof.fold.eq(i)],pred[oof.fold.eq(i).to_numpy()]) <
                 mase(oof.loc[oof.fold.eq(i)],oof.loc[oof.fold.eq(i),'M5_MEAN'])
                 for i in range(1,6))
    ensemble_rows.append({'candidate':name,'selection_mase':mase(oof.loc[sel],pred[sel]),
                          'fold_wins_vs_equal':int(fold_win),
                          'full_mase':mase(oof,pred),
                          **{f'w_{expert}':weight for expert,weight in zip(EXPERTS,w)}})
ensemble_search=pd.DataFrame(ensemble_rows)
ensemble_search.to_csv(OUT/'ensemble_search.csv',index=False)
equal_selection=float(ensemble_search.loc[ensemble_search.candidate.eq('equal_six'),'selection_mase'].iloc[0])
better=ensemble_search.loc[(ensemble_search.selection_mase < equal_selection-.003) &
                           (ensemble_search.fold_wins_vs_equal.ge(3))]
best_six=better.sort_values('selection_mase').iloc[0].candidate if len(better) else 'equal_six'
weights=ensemble_search.set_index('candidate').loc[best_six,[f'w_{e}' for e in EXPERTS]].to_numpy(float)
predictions['M5_WEIGHTED']=six@weights

# Conservative champion blends, selected strictly on earlier four folds.
blend_rows=[]
for base_name in ['M5_MEAN','M5_WEIGHTED']:
    base_pred=predictions[base_name]
    for weight in [.05,.10,.20,.30,.40,.50]:
        for preserve in [False,True]:
            p=(1-weight)*oof.champion.to_numpy()+weight*base_pred
            if preserve:p=np.where(oof.champion.le(0),0,p)
            sel=oof.fold.le(4).to_numpy()
            blend_rows.append({'base':base_name,'weight':weight,'preserve_zeros':preserve,
                'selection_mase':mase(oof.loc[sel],p[sel]),
                'complete_mase':mase(oof.loc[oof.observed_days.eq(3)],
                                     p[oof.observed_days.eq(3).to_numpy()]),
                'latest_fold':mase(oof.loc[oof.fold.eq(5)],p[oof.fold.eq(5).to_numpy()])})
blend_search=pd.DataFrame(blend_rows)
blend_search.to_csv(OUT/'champion_blend_search.csv',index=False)
champion_score=score('A27_champion',predictions['A27_champion'])
eligible=blend_search.loc[(blend_search.complete_mase <= champion_score['complete']-.002) &
                          (blend_search.latest_fold <= champion_score['latest_fold']+.002)]
champ_blend=eligible.sort_values('selection_mase').iloc[0] if len(eligible) else None
if champ_blend is not None:
    base_pred=predictions[champ_blend['base']]
    p=(1-champ_blend.weight)*oof.champion.to_numpy()+champ_blend.weight*base_pred
    if champ_blend.preserve_zeros:p=np.where(oof.champion.le(0),0,p)
    predictions['CHAMPION_M5']=p

scores=pd.DataFrame([score(name,pred) for name,pred in predictions.items()])
scores.to_csv(OUT/'expert_scores.csv',index=False)
print('OOF scores:',scores[['candidate','ordinary','complete','latest_fold']].to_string(index=False),flush=True)

signed_error = pd.DataFrame({name:(oof.total_ticket-oof[name])/oof.scale
                             for name in EXPERTS})
corr=signed_error.corr()
corr.to_csv(OUT/'expert_correlations.csv')

direct_recursive=[]
for h in range(1,8):
    mask=oof.horizon.eq(h)
    for family in ['MEAN_DIRECT','MEAN_RECURSIVE','M5_MEAN','A27_champion']:
        p=predictions[family][mask.to_numpy()]
        direct_recursive.append({'horizon':h,'day':h+3,'family':family,
                                 'rows':int(mask.sum()),'mase':mase(oof.loc[mask],p)})
pd.DataFrame(direct_recursive).to_csv(OUT/'direct_vs_recursive.csv',index=False)

pool_analysis=[]
for level in range(1,4):
    for kind,p in [('direct',predictions[f'D{level}']),
                   ('recursive',predictions[f'R{level}']),
                   ('equal_pair',.5*(predictions[f'D{level}']+predictions[f'R{level}']))]:
        pool_analysis.append({'level':level,'family':kind,**score(kind,p)})
pd.DataFrame(pool_analysis).to_csv(OUT/'pooling_analysis.csv',index=False)

def slice_report(column,categories,path):
    out=[]
    for name,pred in predictions.items():
        for category in categories.drop_duplicates():
            mask=categories.eq(category).to_numpy()
            out.append({'candidate':name,column:str(category),'rows':int(mask.sum()),
                        'mase':mase(oof.loc[mask],pred[mask])})
    pd.DataFrame(out).to_csv(OUT/path,index=False)
slice_report('fold',oof.fold, 'validation_by_fold.csv')
slice_report('horizon',oof.horizon,'validation_by_horizon.csv')
slice_report('opening_scale',pd.cut(oof.scale,[0,10,50,200,np.inf],
             labels=['<=10','10-50','50-200','>200']), 'validation_by_scale.csv')
slice_report('history_days',oof.observed_days,'validation_by_history.csv')

# Train final six models using all completed organizer history. Test periods
# begin after the last training date. The recursive test path starts from the
# three observed days, then feeds each prediction into the next day's lags.
test_rows=forecast.sort_values(KEY+['horizon']).reset_index(drop=True).copy()
test_prior=prior_block(historical,test_rows)
test_rows[test_prior.columns]=test_prior.to_numpy()
test_six=test_rows[['id','movie_title','cinema_ids','city_name','date_show','horizon','scale']].copy()
final_models={}
imp_direct=[]; imp_recursive=[]
for level in range(1,4):
    tr,te,_,te_route=apply_routes(historical,test_rows,level)
    d,dm=fit_direct(tr,te,level,MAIN_OBJECTIVE,CALENDAR,EARLY_STOP[MAIN_OBJECTIVE])
    r,rm=fit_recursive(tr,te,level,MAIN_OBJECTIVE,CALENDAR,EARLY_STOP[MAIN_OBJECTIVE])
    test_six[f'D{level}']=d
    test_six[f'R{level}']=r
    final_models[f'P{level}']={'direct':dm,'recursive':rm}
    dcols=features(level,CALENDAR)
    for horizon,mod in dm.items():
        imp_direct.extend({'level':level,'horizon':horizon,'feature':feature,'gain':float(gain)}
            for feature,gain in zip(dcols,mod.booster_.feature_importance(importance_type='gain')))
    rcols=features(level,CALENDAR,recursive=True)
    imp_recursive.extend({'level':level,'feature':feature,'gain':float(gain)}
        for feature,gain in zip(rcols,rm.booster_.feature_importance(importance_type='gain')))
    print(f'Final P{level}: {len(dm)} direct models + 1 recursive model',flush=True)

pd.DataFrame(imp_direct).to_csv(OUT/'feature_importance_direct.csv',index=False)
pd.DataFrame(imp_recursive).to_csv(OUT/'feature_importance_recursive.csv',index=False)
joblib.dump(final_models,OUT/'models.joblib',compress=3)
test_six['M5_MEAN']=test_six[EXPERTS].mean(axis=1)
test_six['M5_MEDIAN']=test_six[EXPERTS].median(axis=1)
test_six['M5_WEIGHTED']=test_six[EXPERTS].to_numpy(float)@weights
test_six=test[['id']].merge(test_six,on='id',validate='one_to_one',sort=False)
assert test_six.id.equals(sample.id)
test_six.to_csv(OUT/'test_six_experts.csv',index=False)

test_champion=pd.read_csv(ROOT/'notebooks/approach_27/artifacts/submission.csv')
assert test_champion.id.equals(sample.id)
test_predictions=test_six[['id']+EXPERTS+['M5_MEAN','M5_WEIGHTED']].copy()
test_predictions['A27_champion']=test_champion.total_ticket.to_numpy(float)
if champ_blend is not None:
    b=test_predictions[champ_blend['base']].to_numpy(float)
    p=(1-champ_blend.weight)*test_predictions.A27_champion.to_numpy(float)+champ_blend.weight*b
    if champ_blend.preserve_zeros:p=np.where(test_predictions.A27_champion.le(0),0,p)
    test_predictions['CHAMPION_M5']=p
test_predictions.to_csv(OUT/'test_predictions.csv',index=False)

def save_submission(letter,values):
    path=OUT/f'submission_{letter}.csv'
    submitted=sample[['id']].copy()
    submitted['total_ticket']=np.rint(np.maximum(values,0)).astype('int64')
    assert submitted.id.equals(sample.id) and submitted.id.is_unique
    assert len(submitted)==72611 and np.isfinite(submitted.total_ticket).all()
    assert submitted.total_ticket.ge(0).all()
    submitted.to_csv(path,index=False)
    check=pd.read_csv(path)
    assert check.id.equals(sample.id) and check.total_ticket.equals(submitted.total_ticket)
    return path.name

created=[save_submission('A',test_predictions.M5_MEAN.to_numpy())]
if best_six!='equal_six':
    created.append(save_submission('B',test_predictions.M5_WEIGHTED.to_numpy()))
if champ_blend is not None and score('CHAMPION_M5',predictions['CHAMPION_M5'])['ordinary'] < champion_score['ordinary']-.003:
    created.append(save_submission('C',test_predictions.CHAMPION_M5.to_numpy()))
assert len(created)<=4

try:
    import psutil
    mem=psutil.Process(os.getpid()).memory_info()
    peak_mb=float(getattr(mem,'peak_wset',mem.rss))/1e6
except (ImportError,AttributeError):
    peak_mb=None
elapsed=time.monotonic()-START_TIME
summary={'source':'Mcompetitions/M5-methods Code of Winning Methods/A1',
 'source_prefix_sha256':hashlib.sha256(source.encode()).hexdigest(),
 'seed':SEED,'episode':'exact title first recorded date; test D4 minus 3',
 'public_reference_only':{'A27':.50565,'A15_B':.50631},
 'selected_basis':BASIS,'genre_groups':6,'route_min_films':[10,5,5],
 'objective':MAIN_OBJECTIVE,'calendar':CALENDAR,'inner_iterations':EARLY_STOP,
 'model_counts_oof':model_counts,'model_counts_final':{'P1':8,'P2':8,'P3':8},
 'selected_six_blend':best_six,'selected_champion_blend':(
    None if champ_blend is None else {'base':str(champ_blend['base']),
    'weight':float(champ_blend.weight),'preserve_zeros':bool(champ_blend.preserve_zeros)}),
 'submissions':created,'elapsed_seconds':elapsed,'peak_memory_mb':peak_mb,
 'champion_oof_mase':champion_score['ordinary'],
 'm5_equal_oof_mase':float(scores.set_index('candidate').loc['M5_MEAN','ordinary'])}
(OUT/'run_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print('Final summary:',json.dumps(summary,indent=2),flush=True)
