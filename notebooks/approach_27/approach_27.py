"""Approach 27: past-only rolling windows for direct ticket forecasting.

Run from the repository root with the environment used for earlier approaches.
All feature construction, selection, and submission checks are reproducible.
"""
from pathlib import Path
import hashlib
import json
import os

os.environ.setdefault('OMP_NUM_THREADS', '4')

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
            if (p / 'dataset' / 'train.csv').is_file())
OUT = ROOT / 'notebooks' / 'approach_27' / 'artifacts'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 2026
np.random.seed(SEED)

# The frozen A15 preparation defines the same launch episodes and five film-
# grouped chronological folds. Execute only its feature-building prefix; no
# A15 models, labels from test, or later-film priors are fitted or loaded.
source_path = ROOT / 'notebooks' / 'approach_15' / 'approach_15.py'
source = source_path.read_text(encoding='utf-8')
prefix = source.split('historical_coverage = historical_pairs.observed_days')[0]
assert 'FOLDS.append((fold, start, fit, valid))' in prefix
prefix = prefix.replace("OUT = ROOT / 'notebooks' / 'approach_15' / 'artifacts'",
                        "OUT = ROOT / 'notebooks' / 'approach_27' / 'artifacts'")
exec(compile(prefix, str(source_path), 'exec'), globals())

OFFSETS = [0, 1, 2, 3, 5, 7, 10]
FEATURES = [c for c in A_FEATURES if c not in
            {'target_month', 'target_day_of_month', 'holiday_name_code'}] + ['age_offset']
CATEGORICAL = [c for c in CAT_CODES if c in FEATURES]
PARAMS = dict(objective='regression_l1', n_estimators=125, learning_rate=.045,
              num_leaves=15, min_child_samples=65, colsample_bytree=.85,
              reg_lambda=4, reg_alpha=.1, random_state=SEED,
              n_jobs=4, verbosity=-1)

historical['age_offset'] = 0
forecast['age_offset'] = 0
historical['target_norm'] = historical.total_ticket / historical.scale

def make_rolling(offset):
    """D1–D3 features for a shifted window; labels start the following day."""
    shifted = origins + pd.Timedelta(days=offset)
    shifted = shifted[shifted + pd.Timedelta(days=9) <= last_train_date]
    pair = build_pairs(train, shifted)
    pair = pair.merge(pd.DataFrame({'horizon': range(1, 8)}), how='cross')
    pair['date_show'] = pair.d1 + pd.to_timedelta(pair.horizon + 2, unit='D')
    pair = pair.merge(train[KEY + ['date_show', 'total_ticket']],
                      on=KEY + ['date_show'], how='left', validate='one_to_one')
    pair['total_ticket'] = pair.total_ticket.fillna(0)
    pair = add_calendar(pair)
    for col in ['genre', 'age_rating']:
        pair[col] = pair[col].fillna('UNKNOWN').astype(str)
    pair['ticket_change'] = pair.ticket_d3 - pair.ticket_d1
    for col in CAT_RAW:
        if f'{col}_code' not in FEATURES:
            continue
        ref = pd.concat([historical[[col, f'{col}_code']],
                         forecast[[col, f'{col}_code']]]).drop_duplicates()
        assert not ref[col].duplicated().any()
        pair[f'{col}_code'] = pair[col].astype(str).map(
            ref.assign(**{col: ref[col].astype(str)}).set_index(col)[f'{col}_code']).fillna(-1).astype('int32')
    pair['age_offset'] = offset
    pair['target_norm'] = pair.total_ticket / pair.scale
    assert pair[FEATURES].notna().all().all()
    assert (pair.date_show > pair.d1 + pd.Timedelta(days=2)).all()
    return pair

rolling = [historical]
for offset in OFFSETS[1:]:
    part = make_rolling(offset)
    print(f'Offset {offset}: {len(part):,} target rows', flush=True)
    rolling.append(part)
rolling = pd.concat(rolling, ignore_index=True)
assert rolling[FEATURES].notna().all().all()
assert np.isfinite(rolling[FEATURES].to_numpy(float)).all()

def model_fit(fit):
    model = lgb.LGBMRegressor(**PARAMS)
    # Launch episodes retain the largest share of fit weight. Shifted windows
    # expand the sample without overwhelming the submission's age-zero case.
    weight = np.where(fit.age_offset.eq(0), 1., .20)
    model.fit(fit[FEATURES], fit.target_norm, sample_weight=weight,
              categorical_feature=CATEGORICAL)
    return model

def predict(models, rows):
    pred = np.zeros(len(rows), dtype=float)
    for h, model in models.items():
        mask = rows.horizon.eq(h).to_numpy()
        if mask.any():
            pred[mask] = np.maximum(model.predict(rows.loc[mask, FEATURES]), 0) * rows.loc[mask, 'scale'].to_numpy()
    return pred

def fit_predict(fit, valid):
    models = {}
    for h in range(1, 8):
        models[h] = model_fit(fit.loc[fit.horizon.eq(h)])
    return predict(models, valid), models

def mase(rows, pred, weights=None):
    err = np.abs(rows.total_ticket.to_numpy(float) - np.asarray(pred)) / rows.scale.to_numpy(float)
    return float(np.average(err, weights=weights))

frozen = pd.concat([
    pd.read_csv(ROOT / 'notebooks/approach_15/artifacts/selection_oof.csv',
                usecols=['candidate', 'row_id', 'fold', 'E0', 'prediction', 'domain_w5']),
    pd.read_csv(ROOT / 'notebooks/approach_15/artifacts/shadow_oof.csv',
                usecols=['candidate', 'row_id', 'fold', 'E0', 'prediction', 'domain_w5'])
], ignore_index=True)
frozen = frozen.loc[frozen.candidate.eq('movie_smoothed')].copy()
assert frozen.row_id.is_unique
frozen['anchor'] = np.where(frozen.E0.le(0), 0,
                            .6 * frozen.E0 + .4 * frozen.prediction)
assert frozen.anchor.ge(0).all()

parts = []
models_by_fold = {}
for fold, start, _, valid in FOLDS:
    valid = valid.copy()
    valid['age_offset'] = 0
    fit_groups = set(group_dates.index[group_dates.last_target < start])
    fit = rolling.loc[rolling.film_group.isin(fit_groups) &
                      rolling.date_show.lt(start)].copy()
    assert fit.date_show.max() < valid.d1.min()
    assert not set(fit.film_group) & set(valid.film_group)
    pred, models = fit_predict(fit, valid)
    models_by_fold[fold] = models
    block = valid[['row_id', 'film_group', 'd1', 'date_show', 'horizon',
                   'observed_days', 'ticket_d3', 'scale', 'total_ticket']].copy()
    block['fold'] = fold
    block['rolling_pred'] = pred
    parts.append(block)
    print(f'Fold {fold}: {len(fit):,} fitting rows, {len(valid):,} validation rows', flush=True)

oof = pd.concat(parts, ignore_index=True)
oof = oof.merge(frozen[['row_id', 'fold', 'anchor', 'domain_w5']], on=['row_id', 'fold'],
                validate='one_to_one')
assert oof.anchor.notna().all() and len(oof) == sum(len(x[3]) for x in FOLDS)
test_complete = float(forecast.observed_days.eq(3).mean())
hist_complete = float(oof.observed_days.eq(3).mean())
oof['coverage_weight'] = np.where(oof.observed_days.eq(3),
                                  test_complete / hist_complete,
                                  (1 - test_complete) / (1 - hist_complete))
oof['matched'] = oof.observed_days.eq(3) & oof.ticket_d3.gt(0)
print('Test matched share:', float((forecast.observed_days.eq(3) & forecast.ticket_d3.gt(0)).mean()))

# Two simple postprocesses and three small, zero-preserving blends were fixed
# before inspecting outcomes. They cannot turn an anchor zero into a nonzero.
candidate = {'A15_B': oof.anchor.to_numpy(),
             'rolling_raw': oof.rolling_pred.to_numpy(),
             'rolling_anchor_zero': np.where(oof.anchor.eq(0), 0, oof.rolling_pred)}
for w in (.05, .10, .20):
    candidate[f'blend_{int(w*100):02d}'] = np.where(
        oof.anchor.eq(0), 0, (1-w)*oof.anchor + w*oof.rolling_pred)

def summary(name, pred):
    complete = oof.observed_days.eq(3).to_numpy()
    matched = oof.matched.to_numpy()
    fold_scores = {f'fold_{i}': mase(oof.loc[oof.fold.eq(i)], pred[oof.fold.eq(i).to_numpy()])
                   for i in range(1, 6)}
    return {'candidate': name, 'ordinary': mase(oof, pred),
            'complete': mase(oof.loc[complete], pred[complete]),
            'matched': mase(oof.loc[matched], pred[matched]),
            'domain_weighted': mase(oof, pred, oof.domain_w5),
            'coverage_weighted': mase(oof, pred, oof.coverage_weight),
            'latest_fold': fold_scores['fold_5'], **fold_scores}

table = pd.DataFrame([summary(name, pred) for name, pred in candidate.items()])
table.to_csv(OUT / 'candidate_scores.csv', index=False)

# Numerical selection uses folds 1–4. Latest fold is reported as a previously
# inspected diagnostic, not an untouched holdout. The minimum-gain gate also
# requires improvements in each major slice and >=3 of 5 fold wins.
base = table.set_index('candidate').loc['A15_B']
selection = []
for name, pred in candidate.items():
    row = table.set_index('candidate').loc[name]
    chosen = oof.fold.le(4).to_numpy()
    matched = chosen & oof.matched.to_numpy()
    complete = chosen & oof.observed_days.eq(3).to_numpy()
    selection.append({'candidate': name,
                      'selection_matched': mase(oof.loc[matched], pred[matched]),
                      'selection_complete': mase(oof.loc[complete], pred[complete]),
                      'selection_domain': mase(oof.loc[chosen], pred[chosen],
                                               oof.loc[chosen, 'domain_w5']),
                      'fold_wins': int(sum(row[f'fold_{i}'] < base[f'fold_{i}']
                                           for i in range(1, 6)))})
selection = pd.DataFrame(selection)
selection.to_csv(OUT / 'selection.csv', index=False)
base_sel = selection.set_index('candidate').loc['A15_B']
eligible = []
for _, row in selection.loc[selection.candidate.ne('A15_B')].iterrows():
    scored = table.set_index('candidate').loc[row.candidate]
    if (base_sel.selection_matched - row.selection_matched >= .004 and
        base_sel.selection_complete - row.selection_complete >= .003 and
        base_sel.selection_domain - row.selection_domain >= .003 and
        base.ordinary - scored.ordinary >= .003 and
        base.latest_fold - scored.latest_fold >= .001 and
        row.fold_wins >= 3):
        eligible.append(row.candidate)
chosen_name = min(eligible, key=lambda n: selection.set_index('candidate').loc[n, 'selection_matched']) if eligible else None

oof['absolute_anchor_error'] = np.abs(oof.total_ticket-oof.anchor)/oof.scale
oof['absolute_rolling_error'] = np.abs(oof.total_ticket-oof.rolling_pred)/oof.scale
oof.to_csv(OUT / 'oof.csv', index=False)

segments = []
for label, mask in [('D'+str(h+3), oof.horizon.eq(h)) for h in range(1,8)] + [
    ('zero', oof.total_ticket.eq(0)), ('positive', oof.total_ticket.gt(0)),
    ('matched', oof.matched)] + [
    (f'scale_{lo}_{hi}', oof.scale.gt(lo) & oof.scale.le(hi))
    for lo, hi in [(0, 10), (10, 50), (50, 200), (200, float('inf'))]]:
    segments.append({'segment': label, 'rows': int(mask.sum()),
                     'A15_B': mase(oof.loc[mask], oof.loc[mask, 'anchor']),
                     'rolling_raw': mase(oof.loc[mask], oof.loc[mask, 'rolling_pred']),
                     'blend_20': mase(oof.loc[mask], candidate['blend_20'][mask.to_numpy()])})
pd.DataFrame(segments).to_csv(OUT / 'segments.csv', index=False)
error_corr = float(np.corrcoef((oof.total_ticket-oof.anchor)/oof.scale,
                               (oof.total_ticket-oof.rolling_pred)/oof.scale)[0, 1])
complete_folds = []
for fold in range(1, 6):
    mask = oof.fold.eq(fold) & oof.observed_days.eq(3)
    complete_folds.append({'fold': fold, 'rows': int(mask.sum()),
                           'A15_B': mase(oof.loc[mask], oof.loc[mask, 'anchor']),
                           'blend_20': mase(oof.loc[mask], candidate['blend_20'][mask.to_numpy()])})
pd.DataFrame(complete_folds).to_csv(OUT / 'complete_fold_scores.csv', index=False)

def markdown_table(frame):
    columns = list(frame.columns)
    lines = ['| ' + ' | '.join(columns) + ' |',
             '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    for values in frame.itertuples(index=False, name=None):
        cells = [f'{v:.6f}' if isinstance(v, (float, np.floating)) else str(v)
                 for v in values]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)

report = [
    '# Approach 27 measured results', '',
    'Public benchmark: A15-B = 0.50631. Public scores did not enter selection.', '',
    f'Rolling offsets: {OFFSETS}; {len(rolling):,} training target windows; five chronological film-grouped folds.',
    f'Test complete-history share {test_complete:.3f}; historical OOF share {hist_complete:.3f}.', '',
    '## Ticket MASE', '', markdown_table(table), '',
    '## Selection', '', markdown_table(selection), '',
    f'Eligible candidate: {chosen_name or "none"}.', '',
    f'Scaled-error correlation, rolling versus A15-B: {error_corr:.4f}.', '',
    '## Complete-history fold detail', '', markdown_table(pd.DataFrame(complete_folds)), '',
    '## Segments', '', markdown_table(pd.DataFrame(segments)), '',
    'Validation fold 5 was previously inspected in earlier work, so it is diagnostic.',
    'A15-B is the frozen anchor. Zero-preserving blends retain every anchor zero.'
]

if chosen_name:
    final_pred, final_models = fit_predict(rolling, forecast)
    anchor_test = pd.read_csv(ROOT / 'notebooks/approach_15/artifacts/submission_B.csv')
    assert anchor_test.id.equals(sample.id)
    if chosen_name == 'rolling_raw':
        submitted = final_pred
    elif chosen_name == 'rolling_anchor_zero':
        submitted = np.where(anchor_test.total_ticket.eq(0), 0, final_pred)
    else:
        w = int(chosen_name.split('_')[1]) / 100
        submitted = np.where(anchor_test.total_ticket.eq(0), 0,
                             (1-w)*anchor_test.total_ticket.to_numpy() + w*final_pred)
    submission = sample.copy()
    submission['total_ticket'] = np.rint(np.maximum(submitted, 0)).astype(int)
    assert submission.columns.tolist() == ['id', 'total_ticket']
    assert submission.id.equals(sample.id) and submission.total_ticket.ge(0).all()
    assert submission.total_ticket.notna().all() and len(submission) == len(test)
    path = OUT / 'submission.csv'
    submission.to_csv(path, index=False)
    reread = pd.read_csv(path)
    assert reread.equals(submission)
    joblib.dump(final_models, OUT / 'models.joblib', compress=3)
    importance = pd.DataFrame({'feature': FEATURES})
    importance['gain'] = sum(model.booster_.feature_importance(importance_type='gain')
                             for model in final_models.values())
    importance.sort_values('gain', ascending=False).to_csv(OUT / 'feature_importance.csv', index=False)
    report += ['', f'Submission generated: `{path.name}`; {len(submission):,} sample-ordered rows.']
else:
    report += ['', 'No candidate passed the preset validation gate; no submission was created.']

(OUT / 'results.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
(OUT / 'run.json').write_text(json.dumps({
    'seed': SEED, 'offsets': OFFSETS, 'parameters': PARAMS,
    'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
    'chosen': chosen_name, 'rows_rolling': int(len(rolling)),
    'rows_oof': int(len(oof))}, indent=2) + '\n', encoding='utf-8')
print(table.to_string(index=False), flush=True)
print('Decision:', chosen_name or 'keep A15-B', flush=True)
