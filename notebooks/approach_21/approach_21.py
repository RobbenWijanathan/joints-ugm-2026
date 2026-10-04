# %% [markdown]
# # Approach 21: privileged knowledge distillation
# Teachers see historical D4-D10 operations; students only see D1-D3 and known
# calendar/metadata. Every soft training target comes from earlier completed
# films. See approach_21.md for assumptions, results, and submission decisions.

# %%
from pathlib import Path
import hashlib
import json
import os
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
import pandas as pd
import lightgbm as lgb

STARTED = time.time()
SEED = 2026
np.random.seed(SEED)
ROOT = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
            if (p / 'dataset' / 'train.csv').is_file())
HERE = ROOT / 'notebooks' / 'approach_21'
OUT = HERE / 'artifacts'
OUT.mkdir(parents=True, exist_ok=True)
A15 = ROOT / 'notebooks' / 'approach_15'

# Reuse ONLY the frozen, audited opening-feature preparation. No earlier model
# or experiment is executed, and every output path is redirected to Approach 21.
source = (A15 / 'approach_15.py').read_text(encoding='utf-8')
source_hash = hashlib.sha256(source.encode()).hexdigest()
assert source_hash == 'b4e2d81025c032acd0ac4fb5fb809f2ac03453ec0295becfb1cc3a66513f0ab6'
prefix = source.split('historical_coverage = historical_pairs.observed_days')[0]
old = "OUT = ROOT / 'notebooks' / 'approach_15' / 'artifacts'"
assert prefix.count(old) == 1
context = {'__name__': 'frozen_opening_preparation'}
exec(compile(prefix.replace(old, "OUT = ROOT / 'notebooks' / 'approach_21' / 'artifacts'"),
             str(A15 / 'approach_15.py'), 'exec'), context)
hist, test = context['historical'].copy(), context['forecast'].copy()
train, sample = context['train'], context['sample']
KEY = context['KEY']
group_dates = context['group_dates']
FOLD_STARTS, FOLD_ENDS = context['FOLD_STARTS'], context['FOLD_ENDS']
hist['last_target'] = hist.film_group.map(group_dates.last_target)
hist['first_d1'] = hist.film_group.map(group_dates.first_d1)
hist['y_norm'] = hist.total_ticket / hist.scale

# %% [markdown]
# ## Separate student features from privileged operations
# Explicit allow-list; no target encoding or unvalidated historical priors.
# A categorical vocabulary uses known, unlabeled train/test values, never labels.
# Opening capacity is estimated from D1-D3 only, with missing/zero occupancy
# left unknown. It is also used for a diagnostic algebraic reconstruction.

# %%
STUDENT_FEATURES = [c for c in context['A_FEATURES']
                    if c not in ['target_month', 'target_day_of_month', 'holiday_name_code']]
STUDENT_FEATURES += [f'city_ticket_d{d}' for d in (1, 2, 3)]
for frame in [hist, test]:
    capacities = []
    for d in (1, 2, 3):
        denominator = frame[f'occupancy_d{d}'] * frame[f'shows_d{d}'] / 100
        capacities.append(frame[f'ticket_d{d}'].div(denominator.where(denominator > 0)))
    frame['opening_capacity'] = pd.concat(capacities, axis=1).median(axis=1).fillna(0)
    frame['scale_group'] = pd.cut(frame.scale, [0, 50, 200, np.inf],
                                  labels=['small', 'medium', 'large']).astype(str)
    frame['complete'] = frame.observed_days.eq(3).astype(int)
    frame['occ_group'] = pd.cut(frame.occupancy_d3, [-np.inf, 0, 20, 50, np.inf],
                                labels=['zero', 'low', 'medium', 'high']).astype(str)
    frame['show_group'] = pd.cut(frame.shows_d3, [-np.inf, 0, 3, 10, np.inf],
                                 labels=['zero', 'low', 'medium', 'high']).astype(str)
STUDENT_FEATURES += ['opening_capacity']
CAT = [c for c in context['CAT_CODES'] if c in STUDENT_FEATURES]
assert len(STUDENT_FEATURES) == len(set(STUDENT_FEATURES))
assert np.isfinite(hist[STUDENT_FEATURES].to_numpy(float)).all()
assert np.isfinite(test[STUDENT_FEATURES].to_numpy(float)).all()

aux = train[KEY + ['date_show', 'total_show', 'occupation_rate']].rename(
    columns={'total_show': 'priv_show', 'occupation_rate': 'priv_occ'})
hist = hist.merge(aux, on=KEY + ['date_show'], how='left', validate='one_to_one', sort=False)
hist[['priv_show', 'priv_occ']] = hist[['priv_show', 'priv_occ']].fillna(0)
for col in ['priv_show', 'priv_occ']:
    wide = hist.pivot(index=KEY, columns='horizon', values=col)
    wide.columns = [f'{col}_D{h+3}' for h in wide.columns]
    hist = hist.merge(wide, on=KEY, how='left', validate='many_to_one', sort=False)
assert np.array_equal(hist.row_id, np.arange(len(hist)))
hist['priv_proxy_norm'] = hist.opening_capacity * hist.priv_show * hist.priv_occ / 100 / hist.scale
TEACHER_EXTRA = {'T1': ['priv_show'], 'T2': ['priv_occ'],
                 'T3': ['priv_show', 'priv_occ'],
                 'T4': [f'{c}_D{h+3}' for c in ['priv_show', 'priv_occ'] for h in range(1, 8)]}
# The algebraic proxy is audit-only: keep the four teachers' inputs exactly as
# requested rather than building the outcome identity into teacher features.
assert not any(c.startswith('priv_') for c in STUDENT_FEATURES)
assert not set(STUDENT_FEATURES) & {'total_ticket', 'y_norm', 'row_id', 'last_target', 'first_d1'}
assert not any(c.startswith('priv_') for c in test.columns)
(OUT / 'feature_contract.json').write_text(json.dumps({
    'student': STUDENT_FEATURES, 'teachers_extra': TEACHER_EXTRA,
    'proxy_is_audit_only': True, 'student_inference_requires_teacher': False,
    'seed': SEED}, indent=2), encoding='utf-8')

audit_cols = ['total_ticket', 'y_norm', 'priv_show', 'priv_occ', 'priv_proxy_norm']
for method in ['pearson', 'spearman']:
    hist[audit_cols].corr(method=method).to_csv(OUT / f'privileged_correlation_{method}.csv')
positive = hist.priv_show.gt(0) & hist.priv_occ.gt(0) & hist.total_ticket.gt(0)
implied_capacity = hist.loc[positive, 'total_ticket'] * 100 / (
    hist.loc[positive, 'priv_show'] * hist.loc[positive, 'priv_occ'])
cap_ratio = implied_capacity / hist.loc[positive, 'opening_capacity'].replace(0, np.nan)
proxy_error = abs(hist.y_norm - hist.priv_proxy_norm)
audit = {'rows': len(hist), 'future_zero_show_rows': int(hist.priv_show.eq(0).sum()),
         'proxy_mase': float(proxy_error.mean()),
         'positive_capacity_ratio_median': float(cap_ratio.median()),
         'positive_capacity_ratio_p10': float(cap_ratio.quantile(.1)),
         'positive_capacity_ratio_p90': float(cap_ratio.quantile(.9)),
         'capacity_ratio_within_10_percent': float(cap_ratio.dropna().between(.9, 1.1).mean()),
         'interpretation': 'Diagnostic only: tickets imply capacity = tickets/(shows*occupancy/100). '
         'Stability against opening capacity supports an approximate algebraic proxy, '
         'not proof that cinema capacity is fixed or that future occupancy is predictable.'}
(OUT / 'privileged_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
print('Privileged audit:', audit, flush=True)

# %% [markdown]
# ## Frozen comparators and common evaluation population
# MASE = mean(abs(actual-predicted)/max(mean(D1:D3 tickets),1)).
# Domain weights are the frozen Approach 15 cross-fitted, label-free diagnostic.
# Use folds 1-4 for selection; fold 5 is a current-experiment check, but was
# inspected in earlier approaches and is NOT a pristine competition holdout.

# %%
parts = []
for filename in ['selection_oof.csv', 'shadow_oof.csv']:
    part = pd.read_csv(A15 / 'artifacts' / filename)
    parts.append(part.loc[part.candidate.eq('movie_smoothed')])
reference = pd.concat(parts).sort_values('row_id').reset_index(drop=True)
oof = hist.merge(reference[['row_id', 'fold', 'domain_w5', 'E0', 'prediction']],
                 on='row_id', validate='one_to_one', sort=False).rename(
                     columns={'E0': 'A9', 'prediction': 'movie_expert'})
assert len(oof) == 25571 and oof.row_id.is_unique
oof['A15_B'] = np.where(oof.A9 <= 0, 0, .6 * oof.A9 + .4 * oof.movie_expert)
# Reporting bands fixed before the first outer fold, without future sales.
early_city_volume = hist.loc[hist.last_target.lt(FOLD_STARTS[0])].groupby('city_name').total_ticket.sum()
oof['city_volume_group'] = np.where(oof.city_name.map(early_city_volume).fillna(0)
                                    > early_city_volume.median(), 'high', 'low')
champion_file = pd.read_csv(A15 / 'artifacts' / 'submission_B.csv')
champion_test = sample[['id']].merge(champion_file, on='id', validate='one_to_one').total_ticket.to_numpy(float)
assert test.id.equals(sample.id)
SELECTION = oof.fold.le(4).to_numpy()
PARAMS = dict(objective='regression_l1', n_estimators=120, learning_rate=.05,
              num_leaves=15, min_child_samples=35, colsample_bytree=.9,
              reg_alpha=.1, reg_lambda=3, random_state=SEED, n_jobs=4,
              verbosity=-1, deterministic=True, force_col_wise=True)

def fit_predict(fit, query, features, target, importance_tag=None, save_dir=None):
    """Seven L1 models; returned values are normalized predictions."""
    result = np.full(len(query), np.nan)
    target = np.asarray(target, float)
    assert len(target) == len(fit) and np.isfinite(target).all()
    for h in range(1, 8):
        tr, va = fit.horizon.eq(h).to_numpy(), query.horizon.eq(h).to_numpy()
        if not va.any():
            continue
        assert tr.sum() >= 35, 'Not enough earlier films for this horizon.'
        model = lgb.LGBMRegressor(**PARAMS)
        model.fit(fit.loc[tr, features], target[tr],
                  categorical_feature=[c for c in CAT if c in features])
        result[va] = np.maximum(model.predict(query.loc[va, features]), 0)
        if importance_tag:
            IMPORTANCES.extend({'candidate': importance_tag, 'horizon': h, 'feature': c,
                                'gain': float(g)} for c, g in zip(
                                    features, model.booster_.feature_importance('gain')))
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            model.booster_.save_model(str(save_dir / f'horizon_{h}.txt'))
    assert np.isfinite(result).all()
    return result

def metrics(pred, mask=None):
    use = np.ones(len(oof), dtype=bool) if mask is None else np.asarray(mask, bool)
    r = oof.loc[use]
    e = np.abs(r.total_ticket.to_numpy() - np.asarray(pred)[use]) / r.scale.to_numpy()
    folds = pd.Series(e).groupby(r.fold.to_numpy()).mean()
    return {'ordinary_oof': float(e.mean()),
            'complete_oof': float(e[r.complete.eq(1).to_numpy()].mean()),
            'domain_oof': float(np.average(e, weights=r.domain_w5)),
            'latest_fold': float(folds.iloc[-1]), 'fold_mean': float(folds.mean()),
            'fold_std': float(folds.std(ddof=0)), 'worst_fold': float(folds.max())}

def selection_score(pred):
    m = metrics(pred, SELECTION)
    return .5 * (m['complete_oof'] + m['domain_oof'])

IMPORTANCES, CHRONOLOGY = [], []

# %% [markdown]
# ## Strict chronological teacher targets and reliability
# Weekly teacher blocks begin 15 April. A teacher sees only whole film groups
# whose final historical D10 precedes the block cutoff. Early burn-in rows have
# NO soft targets and are excluded from BOTH matched normal/distilled students.
# Outer teacher evaluation is separate; its predictions never train a student
# in that outer fold. Reliability uses only earlier completed teacher-OOF films.

# %%
soft = pd.DataFrame({'row_id': hist.row_id})
soft['teacher_cutoff'] = pd.NaT
soft['teacher_train_max'] = pd.NaT
for t in TEACHER_EXTRA:
    soft[t] = np.nan
    soft[f'{t}_reliability'] = 0.0
cutoffs = pd.date_range('2025-04-15', '2025-10-01', freq='7D')
SEGMENTS = ['horizon', 'scale_group', 'complete', 'city_volume_group', 'occ_group', 'show_group']
reliability_audit = []
for i, cutoff in enumerate(cutoffs):
    end = cutoffs[i+1] if i+1 < len(cutoffs) else pd.Timestamp('2025-10-01')
    fit = hist.loc[hist.last_target.lt(cutoff)]
    qmask = hist.first_d1.ge(cutoff) & hist.first_d1.lt(end)
    query = hist.loc[qmask].copy()
    if query.empty or len(fit) < 245:
        continue
    assert fit.last_target.max() < cutoff <= query.d1.min()
    assert not set(fit.film_group) & set(query.film_group)
    soft.loc[qmask, 'teacher_cutoff'] = cutoff
    soft.loc[qmask, 'teacher_train_max'] = fit.last_target.max()
    earlier_mask = hist.last_target.lt(cutoff) & soft.T1.notna()
    earlier = hist.loc[earlier_mask].copy()
    # City-volume bands are recomputed from earlier data at every cutoff.
    city_volume = fit.groupby('city_name').total_ticket.sum()
    threshold = float(city_volume.median())
    for frame in [earlier, query]:
        frame['city_volume_group'] = np.where(
            frame.city_name.map(city_volume).fillna(0) > threshold, 'high', 'low')
    for t, extra in TEACHER_EXTRA.items():
        pred = fit_predict(fit, query, STUDENT_FEATURES + extra, fit.y_norm)
        soft.loc[qmask, t] = pred
        trust = np.zeros(len(query))
        if len(earlier) >= 245:
            earlier['teacher_error'] = abs(earlier.y_norm - soft.loc[earlier_mask, t].to_numpy())
            global_error = float(earlier.teacher_error.mean())
            segment_errors = []
            for segment in SEGMENTS:
                stats = earlier.groupby(segment, observed=True).teacher_error.agg(['sum', 'count'])
                stats['smoothed_error'] = (stats['sum'] + 100 * global_error) / (stats['count'] + 100)
                estimate = query[segment].map(stats.smoothed_error).fillna(global_error).to_numpy(float)
                segment_errors.append(estimate)
            trust = 1 / (1 + np.mean(segment_errors, axis=0))
            reliability_audit.append({'cutoff': str(cutoff.date()), 'teacher': t,
                'earlier_rows': len(earlier), 'earlier_max_target': str(earlier.last_target.max().date()),
                'global_error': global_error, 'mean_trust': float(trust.mean())})
        soft.loc[qmask, f'{t}_reliability'] = trust
    CHRONOLOGY.append({'stage': 'teacher_inner', 'cutoff': str(cutoff.date()),
        'train_max_target': str(fit.last_target.max().date()),
        'query_min_d1': str(query.d1.min().date()), 'fit_rows': len(fit),
        'query_rows': len(query), 'overlapping_film_groups': 0})
    print(f'Teacher cross-fit {i+1}/{len(cutoffs)}: {cutoff.date()}, {len(query):,} rows', flush=True)

eligible = soft.T1.notna().to_numpy()
assert soft.loc[eligible, list(TEACHER_EXTRA)].notna().all().all()
assert (soft.loc[eligible, 'teacher_train_max'] < soft.loc[eligible, 'teacher_cutoff']).all()
assert (soft.loc[eligible, 'teacher_cutoff'].to_numpy() <= hist.loc[eligible, 'first_d1'].to_numpy()).all()
soft.to_csv(OUT / 'teacher_training_oof.csv', index=False)
pd.DataFrame(reliability_audit).to_csv(OUT / 'reliability_chronology.csv', index=False)
print(f'Soft targets: {eligible.sum():,}; burn-in excluded: {(~eligible).sum():,}', flush=True)

# %% [markdown]
# ## Matched students: real target and 24 distilled targets
# The GBDT target interpolation is a heuristic. Under absolute loss it is NOT
# equivalent to the neural weighted sum of two MAE losses in the papers.
# All candidates use identical fitting rows, visible features and capacity.

# %%
LAMBDAS = [.9, .8, .7, .6, .5, .3]
CONFIGS = {'normal_student': (None, 1.0, False)}
for teacher in TEACHER_EXTRA:
    for lam in LAMBDAS:
        CONFIGS[f'{teacher}_lambda_{lam:.2f}'] = (teacher, lam, False)
OOF = {'A9': oof.A9.to_numpy(), 'movie_expert': oof.movie_expert.to_numpy(),
       'A15_B': oof.A15_B.to_numpy()}
for name in [*CONFIGS, 'normal_full_data', *TEACHER_EXTRA]:
    OOF[name] = np.full(len(oof), np.nan)
fold_cache = []
for fold, (cutoff, end) in enumerate(zip(FOLD_STARTS, FOLD_ENDS), 1):
    fit_mask = hist.last_target.lt(cutoff).to_numpy()
    fit = hist.loc[fit_mask & eligible].copy()
    full_fit = hist.loc[fit_mask].copy()
    val_mask = oof.fold.eq(fold).to_numpy()
    valid = oof.loc[val_mask].copy()
    assert full_fit.last_target.max() < cutoff <= valid.d1.min()
    assert not set(full_fit.film_group) & set(valid.film_group)
    assert soft.loc[fit.index, 'teacher_train_max'].lt(cutoff).all()
    CHRONOLOGY.append({'stage': 'student_outer', 'cutoff': str(cutoff.date()),
        'train_max_target': str(full_fit.last_target.max().date()),
        'query_min_d1': str(valid.d1.min().date()), 'fit_rows': len(fit),
        'query_rows': len(valid), 'overlapping_film_groups': 0})
    fold_cache.append((fold, fit, valid, val_mask))
    OOF['normal_full_data'][val_mask] = fit_predict(
        full_fit, valid, STUDENT_FEATURES, full_fit.y_norm) * valid.scale.to_numpy()
    for teacher, extra in TEACHER_EXTRA.items():
        OOF[teacher][val_mask] = fit_predict(full_fit, valid, STUDENT_FEATURES + extra,
            full_fit.y_norm, importance_tag=f'{teacher}_fold{fold}') * valid.scale.to_numpy()
    for name, (teacher, lam, reliability) in CONFIGS.items():
        target = fit.y_norm.to_numpy()
        if teacher:
            target = lam * target + (1-lam) * soft.loc[fit.index, teacher].to_numpy()
        OOF[name][val_mask] = fit_predict(fit, valid, STUDENT_FEATURES, target,
            importance_tag=f'normal_fold{fold}' if teacher is None else None) * valid.scale.to_numpy()
    print(f'Outer fold {fold}: all teachers and 25 matched students complete.', flush=True)

uniform = min([c for c in CONFIGS if c != 'normal_student'], key=lambda c: selection_score(OOF[c]))
teacher, lam, _ = CONFIGS[uniform]
reliable_name = f'{uniform}_reliable'
CONFIGS[reliable_name] = (teacher, lam, True)
OOF[reliable_name] = np.full(len(oof), np.nan)
for fold, fit, valid, mask in fold_cache:
    w = (1-lam) * soft.loc[fit.index, f'{teacher}_reliability'].to_numpy()
    target = (1-w) * fit.y_norm.to_numpy() + w * soft.loc[fit.index, teacher].to_numpy()
    OOF[reliable_name][mask] = fit_predict(fit, valid, STUDENT_FEATURES, target) * valid.scale.to_numpy()
best = min([uniform, reliable_name], key=lambda c: selection_score(OOF[c]))
print('Selected using folds 1-4:', best,
      'matched baseline', selection_score(OOF['normal_student']),
      'distilled', selection_score(OOF[best]), flush=True)

# Persist before optional student extensions. No student ever reads teacher
# inputs; final test features are materialized into a separate allow-listed frame.
pd.DataFrame(IMPORTANCES).to_csv(OUT / 'feature_importance.csv', index=False)
pd.DataFrame(CHRONOLOGY).to_csv(OUT / 'chronology_audit.csv', index=False)
oof[['row_id', 'fold', 'total_ticket', 'scale', 'horizon', 'film_group',
     'observed_days', 'domain_w5']].assign(**OOF).to_csv(OUT / 'oof_predictions.csv', index=False)

# %% [markdown]
# ## Optional compact dual-loss MLP
# Run only after a >=1% GBDT selection improvement over the matched baseline.
# A pooled 128 -> 64 MLP uses one-hot categoricals and fit-only scaled/logged
# numeric features, AdamW, dropout .15, early stopping on a purged inner
# chronological split, and lambda*MAE(real)+(1-lambda)*MAE(teacher).
# A NumPy implementation keeps the CPU experiment free of a large DL runtime.

# %%
from threadpoolctl import threadpool_limits

NEURAL_TEST, NEURAL_CONFIGS, NEURAL_LOG = {}, {}, []
GBDT_BEST = best
neural_gate = selection_score(OOF[best]) < .99 * selection_score(OOF['normal_student'])

class SmallMLP:
    def __init__(self, seed=SEED):
        self.rng = np.random.default_rng(seed)

    def features(self, frame, fit=False):
        numeric = [c for c in STUDENT_FEATURES if c not in CAT]
        x = frame[numeric].to_numpy(np.float32)
        x = np.sign(x) * np.log1p(abs(x))
        if fit:
            self.mean, self.std = x.mean(axis=0), x.std(axis=0).clip(.05)
            self.categories = {c: sorted(frame[c].unique().tolist()) for c in CAT}
        x = ((x-self.mean)/self.std).clip(-10, 10)
        onehot = [(frame[c].to_numpy()[:, None] == np.asarray(self.categories[c])[None, :])
                  .astype(np.float32) for c in CAT]
        return np.concatenate([x, *onehot], axis=1).astype(np.float32)

    def initialize(self, width, bias):
        shapes = [(width, 128), (128, 64), (64, 1)]
        self.params = []
        for j, shape in enumerate(shapes):
            self.params.extend([(self.rng.standard_normal(shape) * np.sqrt(2/shape[0])).astype(np.float32),
                                np.full(shape[1], bias if j == 2 else 0, np.float32)])
        self.mom = [np.zeros_like(p) for p in self.params]
        self.vel = [np.zeros_like(p) for p in self.params]
        self.step = 0

    def forward(self, x, training=False):
        activations, masks, before_relu = [x], [], []
        for j in [0, 2]:
            z = activations[-1] @ self.params[j] + self.params[j+1]
            mask = (self.rng.random(z.shape) >= .15).astype(np.float32)/.85 if training else 1
            activations.append(np.maximum(z, 0)*mask)
            masks.append(mask)
            before_relu.append(z)
        out = activations[-1] @ self.params[4] + self.params[5]
        return out[:, 0], (activations, masks, before_relu)

    def epoch(self, x, y, teacher, lam):
        order = self.rng.permutation(len(x))
        for start in range(0, len(x), 512):
            ix = order[start:start+512]
            pred, (a, masks, z) = self.forward(x[ix], True)
            gradient = (lam*np.sign(pred-y[ix]) + (1-lam)*np.sign(pred-teacher[ix]))[:, None]/len(ix)
            grads = [None]*6
            grads[4], grads[5] = a[2].T @ gradient, gradient.sum(axis=0)
            for j in [2, 0]:
                gradient = (gradient @ self.params[j+2].T) * masks[j//2] * (z[j//2] > 0)
                grads[j], grads[j+1] = a[j//2].T @ gradient, gradient.sum(axis=0)
            norm = np.sqrt(sum(float((g*g).sum()) for g in grads))
            self.step += 1
            for j, grad in enumerate(grads):
                grad *= min(1., 5/max(norm, 1e-9))
                self.mom[j] = .9*self.mom[j]+.1*grad
                self.vel[j] = .999*self.vel[j]+.001*grad*grad
                update = (self.mom[j]/(1-.9**self.step)) / (np.sqrt(self.vel[j]/(1-.999**self.step))+1e-8)
                self.params[j] -= .001 * (update + (1e-4*self.params[j] if j % 2 == 0 else 0))

    def predict(self, x):
        return np.maximum(self.forward(x)[0], 0)

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / 'weights.npz', **{f'p{i}': p for i,p in enumerate(self.params)},
                            mean=self.mean, std=self.std)
        (folder / 'transform.json').write_text(json.dumps({'categories': self.categories,
            'features': STUDENT_FEATURES, 'categorical': CAT}, indent=2), encoding='utf-8')

def neural_fit(fit, query, teacher, lam, tag, save=False):
    dates = fit.groupby('film_group').first_d1.min().sort_values()
    cutoff = dates.iloc[max(1, int(.8*len(dates)))]
    inner = fit.loc[fit.last_target.lt(cutoff)]
    check = fit.loc[fit.first_d1.ge(cutoff)]
    assert len(inner) and len(check) and inner.last_target.max() < check.first_d1.min()
    assert not set(inner.film_group) & set(check.film_group)
    model = SmallMLP()
    x, xv = model.features(inner, True), None
    xv = model.features(check)
    model.initialize(x.shape[1], float(inner.y_norm.median()))
    y = inner.y_norm.to_numpy(np.float32)
    target = soft.loc[inner.index, teacher].to_numpy(np.float32)
    best_error, epochs, stale = np.inf, 1, 0
    for epoch in range(1, 61):
        model.epoch(x, y, target, lam)
        error = float(np.abs(model.predict(xv)-check.y_norm.to_numpy()).mean())
        if error < best_error - 1e-4:
            best_error, epochs, stale = error, epoch, 0
        else:
            stale += 1
        if stale >= 8:
            break
    # Refit on all permitted fitting films for the selected epoch count.
    model = SmallMLP()
    x = model.features(fit, True)
    model.initialize(x.shape[1], float(fit.y_norm.median()))
    for _ in range(epochs):
        model.epoch(x, fit.y_norm.to_numpy(np.float32),
                    soft.loc[fit.index, teacher].to_numpy(np.float32), lam)
    pred = model.predict(model.features(query)) * query.scale.to_numpy()
    assert np.isfinite(pred).all()
    NEURAL_LOG.append({'candidate': tag, 'fit_rows': len(fit), 'inner_cutoff': str(cutoff.date()),
                      'inner_train_max_target': str(inner.last_target.max().date()),
                      'epochs': epochs, 'inner_mase': best_error})
    if save:
        model.save(OUT / 'mlp_models' / tag)
    return pred

if neural_gate:
    nt, nl, _ = CONFIGS[uniform]
    NEURAL_CONFIGS = {'mlp_normal': (nt, 1.0, False), 'mlp_distilled': (nt, nl, False)}
    with threadpool_limits(limits=2):
        for name, (teacher, lam, _) in NEURAL_CONFIGS.items():
            OOF[name] = np.full(len(oof), np.nan)
            for fold, fit, valid, mask in fold_cache:
                OOF[name][mask] = neural_fit(fit, valid, teacher, lam, f'{name}_fold{fold}')
                print(f'{name}: fold {fold} complete.', flush=True)
            NEURAL_TEST[name] = neural_fit(hist.loc[eligible], test, teacher, lam, name, save=True)
    pd.DataFrame(NEURAL_LOG).to_csv(OUT / 'neural_training.csv', index=False)
    best = min([best, 'mlp_distilled'], key=lambda c: selection_score(OOF[c]))
    print('Neural comparison complete; selected distilled student:', best, flush=True)

# %% [markdown]
# ## Champion blends and final student fitting
# Primary blends preserve the frozen champion's zeros. Non-preserving versions
# are evaluated separately, never substituted silently. No public score tunes
# a lambda or a blend weight. Final student fits use only causal teacher targets.

# %%
def champion_blend(base, student, weight, preserve):
    pred = (1-weight) * np.asarray(base) + weight * np.asarray(student)
    return np.where(np.asarray(base) <= 0, 0, pred) if preserve else pred

BLENDS = {}
for weight in [.1, .2, .3, .4, .5]:
    for preserve in [True, False]:
        name = f'blend_{weight:.2f}_' + ('zero' if preserve else 'free')
        BLENDS[name] = (weight, preserve)
        OOF[name] = champion_blend(OOF['A15_B'], OOF[best], weight, preserve)
conservative = min([n for n in BLENDS if BLENDS[n][1] and BLENDS[n][0] <= .2],
                   key=lambda n: selection_score(OOF[n]))
stronger = min([n for n in BLENDS if BLENDS[n][1] and BLENDS[n][0] >= .3],
               key=lambda n: selection_score(OOF[n]))
free = min([n for n in BLENDS if not BLENDS[n][1]], key=lambda n: selection_score(OOF[n]))
best_zero = min([n for n in BLENDS if BLENDS[n][1]], key=lambda n: selection_score(OOF[n]))

TEST = {'A15_B': champion_test, **NEURAL_TEST}
final_fit = hist.loc[eligible].copy()
for name, (teacher, lam, reliability) in CONFIGS.items():
    target = final_fit.y_norm.to_numpy()
    if teacher:
        w = (1-lam) * (soft.loc[final_fit.index, f'{teacher}_reliability'].to_numpy() if reliability else 1)
        target = (1-w) * target + w * soft.loc[final_fit.index, teacher].to_numpy()
    model_dir = OUT / 'gbdt_models' if name == GBDT_BEST else None
    TEST[name] = fit_predict(final_fit, test, STUDENT_FEATURES, target,
        importance_tag='selected_student_final' if name == best else None,
        save_dir=model_dir) * test.scale.to_numpy()
TEST['normal_full_data'] = fit_predict(hist, test, STUDENT_FEATURES, hist.y_norm) * test.scale.to_numpy()
for name, (w, preserve) in BLENDS.items():
    TEST[name] = champion_blend(champion_test, TEST[best], w, preserve)
print('All GBDT final students fitted; inference used no privileged fields.', flush=True)

# %% [markdown]
# ## Report, error diversity, and validated submission pack
# Scores use unrounded predictions; test files use nonnegative rounded tickets,
# matching previous submissions. All joins assert IDs and sample ordering.

# %%
rows, correlations, segments = [], [], []
for name, pred in OOF.items():
    assert np.isfinite(pred).all() and np.min(pred) >= 0
    row = {'candidate': name, **metrics(pred),
           'selection_score': selection_score(pred),
           **{f'selection_{k}': v for k, v in metrics(pred, SELECTION).items()},
           'test_zero_rate': float((np.rint(TEST[name]) == 0).mean()) if name in TEST else np.nan}
    err = (oof.total_ticket.to_numpy() - pred) / oof.scale.to_numpy()
    for anchor in ['A9', 'A15_B', 'movie_expert']:
        ref_err = (oof.total_ticket.to_numpy() - OOF[anchor]) / oof.scale.to_numpy()
        corr = float(np.corrcoef(err, ref_err)[0, 1])
        correlations.append({'candidate': name, 'reference': anchor, 'signed_error_correlation': corr})
        if anchor == 'A15_B':
            row['error_correlation_A15_B'] = corr
    rows.append(row)
    for group in ['fold', 'horizon', 'scale_group', 'complete', 'city_volume_group', 'occ_group', 'show_group']:
        for value in oof[group].unique():
            mask = oof[group].eq(value).to_numpy()
            segments.append({'candidate': name, 'segment': group, 'value': value,
                'rows': int(mask.sum()), 'mase': float(np.abs(err[mask]).mean())})
report = pd.DataFrame(rows).sort_values('selection_score')
report.to_csv(OUT / 'ablation.csv', index=False)
pd.DataFrame(correlations).to_csv(OUT / 'error_correlation.csv', index=False)
pd.DataFrame(segments).to_csv(OUT / 'segment_scores.csv', index=False)
pd.DataFrame(IMPORTANCES).to_csv(OUT / 'feature_importance.csv', index=False)
oof[['row_id', 'fold', 'total_ticket', 'scale', 'horizon', 'film_group',
     'observed_days', 'domain_w5']].assign(**OOF).to_csv(OUT / 'oof_predictions.csv', index=False)
pd.DataFrame({'id': sample.id, **TEST}).to_csv(OUT / 'test_predictions.csv', index=False)

SUBMISSIONS = {'A': best, 'B': conservative, 'C': stronger}
# Require a 1% selection diagnostic improvement AND 3/4 ordinary fold wins
# versus best zero-preserving blend before adding the optional free-zero file.
free_wins = sum(metrics(OOF[free], oof.fold.eq(f))['ordinary_oof'] <
                metrics(OOF[best_zero], oof.fold.eq(f))['ordinary_oof'] for f in range(1, 5))
if selection_score(OOF[free]) < .99 * selection_score(OOF[best_zero]) and free_wins >= 3:
    SUBMISSIONS['D'] = free
checks = []
for letter, name in SUBMISSIONS.items():
    submission = pd.DataFrame({'id': sample.id,
        'total_ticket': np.rint(np.maximum(TEST[name], 0)).astype('int64')})
    assert submission.columns.tolist() == ['id', 'total_ticket']
    assert submission.id.equals(sample.id) and submission.id.is_unique
    assert len(submission) == 72611 and submission.notna().all().all()
    assert submission.total_ticket.ge(0).all()
    path = OUT / f'submission_{letter}.csv'
    submission.to_csv(path, index=False)
    check = pd.read_csv(path)
    pd.testing.assert_frame_equal(check, submission)
    checks.append({'file': path.name, 'candidate': name, 'rows': len(submission),
        'zero_rate': float(submission.total_ticket.eq(0).mean()),
        'rows_changed_from_champion': int(np.count_nonzero(submission.total_ticket != champion_test)),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
assert len({x['sha256'] for x in checks}) == len(checks), 'Duplicate submissions.'
pd.DataFrame(checks).to_csv(OUT / 'submission_checks.csv', index=False)

summary = {'seed': SEED, 'public_champion': {'approach': 'A15-B', 'score': .50631},
    'source_A15_sha256': source_hash, 'params': PARAMS,
    'historical_rows': len(hist), 'teacher_oof_rows': int(eligible.sum()),
    'burn_in_rows_excluded': int((~eligible).sum()), 'evaluation_rows': len(oof),
    'selection_rule': 'Minimum average complete-history and frozen domain-weighted MASE on folds 1-4.',
    'selected_uniform': uniform, 'selected_student': best,
    'selected_config': (CONFIGS | NEURAL_CONFIGS)[best],
    'distillation_improves_selection': selection_score(OOF[best]) < selection_score(OOF['normal_student']),
    'reliability_improves_selection': selection_score(OOF[reliable_name]) < selection_score(OOF[uniform]),
    'best_zero_preserving_blend': best_zero, 'conservative_blend': conservative,
    'stronger_blend': stronger, 'best_free_blend': free,
    'submission_pack': checks, 'elapsed_seconds': time.time()-STARTED,
    'latest_fold_warning': 'Selection excluded fold 5 in this experiment, but earlier approaches inspected it.',
    'neural_status': 'Tested normal and dual-loss MLP.' if neural_gate else 'Skipped: GBDT evidence gate not met.',
    'best_gbdt_student': GBDT_BEST}
(OUT / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(report[['candidate', 'ordinary_oof', 'complete_oof', 'domain_oof', 'latest_fold',
              'selection_score']].to_string(index=False), flush=True)
print(json.dumps(summary, indent=2), flush=True)

# %% [markdown]
# ## Final review: reproducibility, uncertainty and submission guidance
# Film-level paired resampling is descriptive uncertainty, not a fresh holdout.
# It cannot remove selection bias or prove a public leaderboard improvement.

# %%
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Verify saved inference artifacts against the selected student's predictions.
if best in CONFIGS:
    reloaded = np.zeros(len(test))
    for h in range(1, 8):
        mask = test.horizon.eq(h).to_numpy()
        model = lgb.Booster(model_file=str(OUT / 'gbdt_models' / f'horizon_{h}.txt'))
        assert model.feature_name() == STUDENT_FEATURES
        reloaded[mask] = np.maximum(model.predict(test.loc[mask, STUDENT_FEATURES]), 0) * test.loc[mask, 'scale']
else:
    folder = OUT / 'mlp_models' / best
    weights = np.load(folder / 'weights.npz')
    metadata = json.loads((folder / 'transform.json').read_text())
    restored = SmallMLP()
    restored.params = [weights[f'p{i}'] for i in range(6)]
    restored.mean, restored.std = weights['mean'], weights['std']
    restored.categories = metadata['categories']
    with threadpool_limits(limits=2):
        reloaded = restored.predict(restored.features(test)) * test.scale.to_numpy()
np.testing.assert_allclose(reloaded, TEST[best], atol=1e-6, rtol=1e-6)

def bootstrap_difference(left, right, complete=False):
    # Positive values mean the candidate (left) is worse than right.
    mask = SELECTION & (oof.complete.eq(1).to_numpy() if complete else True)
    r = oof.loc[mask]
    delta = (np.abs(r.total_ticket.to_numpy()-OOF[left][mask]) -
             np.abs(r.total_ticket.to_numpy()-OOF[right][mask])) / r.scale.to_numpy()
    weight = np.ones(len(r)) if complete else r.domain_w5.to_numpy()
    table = pd.DataFrame({'film': r.film_group.to_numpy(), 'fold': r.fold.to_numpy(),
                          'numerator': delta*weight, 'weight': weight})
    group = table.groupby(['fold', 'film'])[['numerator', 'weight']].sum().reset_index()
    rng = np.random.default_rng(SEED)
    numerators, denominators = np.zeros(2000), np.zeros(2000)
    for _, block in group.groupby('fold'):
        ix = rng.integers(0, len(block), size=(2000, len(block)))
        numerators += block.numerator.to_numpy()[ix].sum(axis=1)
        denominators += block.weight.to_numpy()[ix].sum(axis=1)
    distribution = numerators/denominators
    return {'candidate': left, 'reference': right, 'population': 'complete' if complete else 'domain',
        'delta_mase': float(np.average(delta, weights=weight)),
        'ci95_low': float(np.quantile(distribution, .025)),
        'ci95_high': float(np.quantile(distribution, .975))}

uncertainty = [bootstrap_difference(left, right, complete)
    for left, right in [(GBDT_BEST, 'normal_student'), (best, 'normal_full_data'),
                        (conservative, 'A15_B'), (stronger, 'A15_B')]
    for complete in [False, True]]
pd.DataFrame(uncertainty).to_csv(OUT / 'paired_film_uncertainty.csv', index=False)

# Save exact data/comparator fingerprints, without copying external datasets.
inputs = [*sorted((ROOT / 'dataset').glob('*.csv')), A15 / 'approach_15.py',
          A15 / 'artifacts' / 'selection_oof.csv', A15 / 'artifacts' / 'shadow_oof.csv',
          A15 / 'artifacts' / 'submission_B.csv']
(OUT / 'input_fingerprints.json').write_text(json.dumps({str(p.relative_to(ROOT)):
    hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}, indent=2), encoding='utf-8')

focus = ['A15_B', 'normal_full_data', 'normal_student', 'T1', 'T2', 'T3', 'T4',
         uniform, reliable_name, *NEURAL_CONFIGS, conservative, stronger]
focus = list(dict.fromkeys(focus))
indexed = report.set_index('candidate')
fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout='constrained')
labels = ['A15-B', 'Normal (all data)', 'Normal (matched)', 'Teacher T1', 'Teacher T2',
          'Teacher T3', 'Teacher T4', 'Best distilled', 'Conservative blend']
plot_names = ['A15_B', 'normal_full_data', 'normal_student', 'T1', 'T2', 'T3', 'T4', best, conservative]
for ax, col, title in zip(axes, ['ordinary_oof', 'complete_oof'],
                          ['All historical validation rows', 'Complete D1-D3 history']):
    vals = indexed.loc[plot_names, col].to_numpy()
    bars = ax.barh(labels, vals, color=['#64748b']*3 + ['#d97706']*4 + ['#2563eb', '#059669'])
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
    ax.set_xlim(0, max(vals)*1.15)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel('Local OOF MASE (lower is better)')
fig.suptitle('Approach 21: strong teachers do not guarantee a strong student')
fig.savefig(OUT / 'score_comparison.png', dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
for teacher in TEACHER_EXTRA:
    values = [(1., selection_score(OOF['normal_student']))] + [
        (lam, selection_score(OOF[f'{teacher}_lambda_{lam:.2f}'])) for lam in LAMBDAS]
    values.sort()
    ax.plot(*zip(*values), marker='o', label=teacher)
ax.axhline(selection_score(OOF['A15_B']), color='#64748b', linestyle='--', label='A15-B')
ax.set(xlabel='True-label weight (lambda)', ylabel='Selection diagnostic (lower is better)',
       title='Distillation strength: folds 1-4 only')
ax.legend(ncol=5)
fig.savefig(OUT / 'lambda_comparison.png', dpi=160)
plt.close(fig)

def fmtrow(name):
    r = indexed.loc[name]
    cols = ['ordinary_oof', 'complete_oof', 'domain_oof', 'latest_fold', 'fold_std', 'worst_fold']
    return '| '+name+' | '+' | '.join(f'{r[c]:.6f}' for c in cols)+' |'

normal_score = indexed.loc['normal_student', 'ordinary_oof']
teacher_gain = 1-indexed.loc['T3', 'ordinary_oof']/normal_score
correlation = indexed.loc[best, 'error_correlation_A15_B']
gbdt_gain = 1-selection_score(OOF[GBDT_BEST])/selection_score(OOF['normal_student'])
blend_gain = selection_score(OOF['A15_B'])-selection_score(OOF[conservative])
student_beats_full = selection_score(OOF[best]) < selection_score(OOF['normal_full_data'])
lines = ['# Approach 21 results', '',
    '**Public champion remains A15-B: 0.50631. These are local results; no A21 public score is known.**', '',
    '## Teacher and student comparison', '',
    '| Candidate | Ordinary OOF | Complete OOF | Domain OOF | Latest fold | Fold SD | Worst fold |',
    '|---|---:|---:|---:|---:|---:|---:|', *[fmtrow(n) for n in focus], '',
    f'- T3 improves ordinary teacher OOF over the matched normal student by {teacher_gain:.1%}. '
    'Teacher inputs are unavailable at inference; this is an information benchmark.',
    f'- Best GBDT: **{GBDT_BEST}**; selection diagnostic improves {gbdt_gain:.1%} over matched lambda=1.',
    f'- Selected standalone distilled model: **{best}**. Beats the full-data normal model on the selection diagnostic: **{student_beats_full}**.',
    f'- Reliability weighting improves the uniform selection diagnostic: **{summary["reliability_improves_selection"]}**.',
    f'- Normalized signed-error correlation with A15-B: **{correlation:.6f}**. '
    'High correlation limits the scope for a large ensemble gain.',
    f'- Neural comparison: {summary["neural_status"]} Optional representation distillation and pretraining were not pursued.',
    '- The distilled MLP improves ordinary and complete-history OOF versus its normal MLP, '
    'but its domain-weighted score and latest fold are worse. Transfer is mixed, not uniform.', '',
    '## Submission pack', '',
    '| File | Candidate | Zero rate | Changed rows vs champion |', '|---|---|---:|---:|',
    *[f'| {r["file"]} | {r["candidate"]} | {r["zero_rate"]:.2%} | {r["rows_changed_from_champion"]:,} |' for r in checks], '',
    f'**First trial: submission_B.csv** ({conservative}). Selection diagnostic change versus A15-B: {-blend_gain:+.6f}. '
    'This is an exploratory candidate, not evidence of a large public improvement.', '',
    '**Second:** try submission_C.csv only if B clearly improves the public champion. '
    'If B ties or loses, retain A15-B and do not spend the next slot on the stronger version. '
    'Submission A is an ablation candidate, not the first recommendation.', '',
    f'Best zero-preserving blend by the selection rule: **{best_zero}**. '
    f'Best non-preserving blend: **{free}**. Optional D is created only if its predefined gain and fold-win gates pass.', '',
    '## Interpretation and limits', '',
    'Future occupancy and shows are strongly informative, but much of that information cannot be reconstructed '
    'from three opening days with these students. Distillation helps its matched student; compare against the '
    'full-data normal baseline before attributing practical gains to it. There is no demonstrated large leap over A15-B.', '',
    'Continue distillation only if the conservative public trial confirms useful complementary information. '
    'The current evidence does not justify a large neural/representation-distillation expansion.', '',
    'The selection diagnostic averages complete-history and domain-weighted MASE on folds 1-4. '
    'Fold 5 was excluded from current selection but inspected in previous experiments. '
    'The historical/test coverage mismatch makes ordinary OOF and public MASE non-comparable in level.', '',
    'See `paired_film_uncertainty.csv` for stratified film-bootstrap intervals. These are descriptive and '
    'do not account for candidate selection or future distribution shift.', '',
    '## Verified', '',
    f'- {len(hist):,} historical rows; {int(eligible.sum()):,} strict teacher-OOF rows; {int((~eligible).sum()):,} burn-in exclusions.',
    '- Five purged film folds; no same-film overlap; teacher fitting dates precede teacher target dates.',
    '- Student feature allow-list excludes all future operations and labels.',
    '- Saved selected-model inference matches generated predictions.',
    '- Every submission has 72,611 unique sample-ordered IDs and finite, nonnegative integer tickets.',
    '- Only this experiment folder was written; comparator source/data hashes are recorded.', '',
    '![Local score comparison](score_comparison.png)', '', '![Lambda comparison](lambda_comparison.png)', '']
(OUT / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
summary['elapsed_seconds'] = time.time()-STARTED
summary['saved_inference_verified'] = True
(OUT / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print('Final report, figures, model round-trip and submission checks complete.', flush=True)
