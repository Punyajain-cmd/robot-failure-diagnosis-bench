"""Validation, shortcut probes and rule/feature baselines for the RFD-Bench v2 pilot.
Baselines/probes only use what is visible in the prompt (parsed back from the text), except the
oracle timing probe, which deliberately uses the hidden earliest-divergence step."""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, re, sys, math, glob, collections, numpy as np, warnings
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from PIL import Image
PUB = [json.loads(l) for l in open('data/public/episodes.jsonl')]
PRIV = [json.loads(l) for l in open('data/private/episodes_private.jsonl')]
META = {m['id']: m for m in (json.loads(l) for l in open('data/private/meta_all.jsonl'))}
ROWS = PUB + PRIV
OUT = {}
# ------------------------------------------------------------------ validation
def validate():
    errs = []; ids = collections.Counter(r['id'] for r in ROWS)
    errs += [f'dup id {i}' for i, c in ids.items() if c > 1]
    fam_split = collections.defaultdict(set)
    for r in ROWS:
        fam_split[r['family']].add(r['split'])
        letters = [l for l, _ in r['options']]
        if r['answer'] not in letters: errs.append(f"{r['id']} answer not in options")
        m = META[r['id']]
        if m['cause'] != r['cause']: errs.append(f"{r['id']} cause mismatch")
        ch = m['checks']
        if r['track'] == 'F':
            if not (ch['nominal_ok'] and ch['repaired_ok'] and ch['finite']): errs.append(f"{r['id']} causal check")
            if m['primary'] == 'no_failure':
                if not ch['faulted_ok']: errs.append(f"{r['id']} control fails")
            else:
                if ch['faulted_ok']: errs.append(f"{r['id']} faulted passes")
                if not ch.get('primary_only_fails'): errs.append(f"{r['id']} primary alone does not fail")
                if m['secondary'] and not ch.get('secondary_only_ok'): errs.append(f"{r['id']} secondary is a co-cause")
        if r['track'] == 'G':
            if r['cause'] == 'no_gap' and ch['gap_score'] >= 1: errs.append(f"{r['id']} no_gap has gap")
            if r['cause'] != 'no_gap' and (ch['gap_score'] < 1 or ch['repaired_gap'] >= 1): errs.append(f"{r['id']} gap check")
        for f in r['frames']:
            if not os.path.exists(f): errs.append(f'missing frame {f}')
            if r['split'] == 'test_private' and '/private/' not in f: errs.append(f'private frame in public dir {f}')
        if r['split'] == 'test_private' and r in PUB: errs.append(f"private row in public file {r['id']}")
    errs += [f'family {f} in splits {s}' for f, s in fam_split.items() if len(s) > 1]
    pub_ids = {r['id'] for r in PUB}
    errs += [f"private id leaked {r['id']}" for r in PRIV if r['id'] in pub_ids]
    pub_text = open('data/public/episodes.jsonl').read()
    for p in glob.glob('data/public/frames/*'):
        if os.path.basename(p).split('_t')[0] not in pub_ids: errs.append(f'orphan public frame {p}')
    # balance diagnostics
    na = collections.defaultdict(list); ln = collections.defaultdict(list); pos = collections.Counter()
    for r in ROWS:
        na[(r['track'], r['cause'])].append(r['prompt'].count('NA')); ln[(r['track'], r['cause'])].append(len(r['prompt']))
        pos[r['answer']] += 1
    return dict(errors=errs, n_errors=len(errs), na_by_cause={f'{k[0]}:{k[1]}': round(float(np.mean(v)), 1) for k, v in sorted(na.items())},
                len_by_cause={f'{k[0]}:{k[1]}': round(float(np.mean(v))) for k, v in sorted(ln.items())}, gold_position=dict(sorted(pos.items())))
# ------------------------------------------------------------------ parse prompt table
def parse(r):
    lines = r['prompt'].split('\n'); hi = [i for i, l in enumerate(lines) if l.startswith('t_s |') or l.startswith('t_idx |')][0]
    hdr = [h.strip() for h in lines[hi].split('|')][1:]; data = []
    for l in lines[hi+1:]:
        if '|' not in l: break
        vals = [v.strip() for v in l.split('|')][1:]
        data.append([float('nan') if v == 'NA' else float(v) for v in vals])
    return hdr, np.array(data, float)
def tfeat(hdr, X, rows=None):
    if rows is not None: X = X[rows]
    f = {}
    for j, h in enumerate(hdr):
        c = X[:, j]; ok = np.isfinite(c); v = c[ok]
        if len(v) == 0: v = np.array([np.nan])
        f.update({f'{h}:mean': np.mean(v), f'{h}:std': np.std(v), f'{h}:min': np.min(v), f'{h}:max': np.max(v), f'{h}:last': v[-1],
                  f'{h}:first': v[0], f'{h}:na': float((~ok).mean())})
        if len(v) > 1: f[f'{h}:maxstep'] = float(np.argmax(np.abs(np.diff(c[ok])))) if ok.sum() > 1 else np.nan
    # paired difference features (G/N)
    for j, h in enumerate(hdr):
        if h.startswith('cand.'):
            k = hdr.index('ref.' + h[5:]); d = X[:, j] - X[:, k]; dd = d[np.isfinite(d)]
            f[f'd.{h[5:]}:maxabs'] = np.max(np.abs(dd)) if len(dd) else np.nan
            f[f'd.{h[5:]}:mean'] = np.mean(dd) if len(dd) else np.nan
            f[f'd.{h[5:]}:nonfinite'] = float(np.isfinite(X[:, k]).sum() - np.isfinite(X[:, j]).sum())
    return f
def head_feats(r):
    p = r['prompt']; f = {}
    f['outcome_success'] = 1.0 if 'Outcome: SUCCESS' in p else 0.0 if 'Outcome: FAILURE' in p else np.nan
    m = re.search(r'reference ([0-9]+\.[0-9]+), candidate ([0-9]+\.[0-9]+)', p)
    f['trk_ref'], f['trk_cand'] = (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
    f['cand_nonfinite'] = 1.0 if 'candidate: NON-FINITE' in p else 0.0
    return f
def vec(dicts):
    keys = sorted({k for d in dicts for k in d}); X = np.array([[d.get(k, np.nan) for k in keys] for d in dicts], float)
    return np.nan_to_num(X, nan=-999.0, posinf=1e9, neginf=-1e9), keys
# ------------------------------------------------------------------ evaluation helpers
def fit_eval(featfn, track_rows, model='gb', train_splits=('train', 'val')):
    tr = [r for r in track_rows if r['split'] in train_splits]; res = {}
    if len({r['cause'] for r in tr}) < 2: return {}
    Xall, keys = vec([featfn(r) for r in track_rows]); idx = {r['id']: i for i, r in enumerate(track_rows)}
    Xtr = Xall[[idx[r['id']] for r in tr]]; ytr = [r['cause'] for r in tr]
    if model == 'gb': clf = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, min_samples_leaf=3, random_state=0)
    else:
        clf = LogisticRegression(max_iter=2000, C=1.0); Xtr = np.nan_to_num(Xtr); Xall = np.nan_to_num(Xall)
    clf.fit(Xtr, ytr)
    for sp in ['test_public', 'test_private']:
        te = [r for r in track_rows if r['split'] == sp]
        if te: res[sp] = round(float(np.mean(clf.predict(Xall[[idx[r['id']] for r in te]]) == np.array([r['cause'] for r in te]))), 3)
    return res
def lofo(featfn, track_rows, model='gb'):
    """leave-one-family-out over public (train/val/test_public) rows."""
    rows = [r for r in track_rows if r['split'] != 'test_private']; fams = sorted({r['family'] for r in rows})
    X, keys = vec([featfn(r) for r in rows]); y = np.array([r['cause'] for r in rows]); hits = []
    if model == 'lr': X = np.nan_to_num(X)
    for f in fams:
        te = np.array([r['family'] == f for r in rows])
        if len(set(y[~te])) < 2: continue
        clf = HistGradientBoostingClassifier(max_iter=80, min_samples_leaf=3, random_state=0) if model == 'gb' else LogisticRegression(max_iter=2000)
        clf.fit(X[~te], y[~te]); hits += list(clf.predict(X[te]) == y[te])
    return round(float(np.mean(hits)), 3)
def majority(track_rows):
    tr = collections.Counter(r['cause'] for r in track_rows if r['split'] in ('train', 'val')).most_common(1)[0][0]
    return {sp: round(float(np.mean([r['cause'] == tr for r in track_rows if r['split'] == sp])), 3) for sp in ['test_public', 'test_private'] if any(r['split'] == sp for r in track_rows)}
# ------------------------------------------------------------------ probe feature sets
def f_full(r): h, X = parse(r); d = tfeat(h, X); d.update(head_feats(r)); return d
def f_final(r): h, X = parse(r); d = tfeat(h, X, rows=[len(X)-1]); d.update(head_feats(r)); return d
def f_length(r): return {'chars': len(r['prompt']), 'na': r['prompt'].count('NA'), 'lines': r['prompt'].count('\n')}
def f_meta(r):
    nums = [float(x) for x in re.findall(r'(\d+\.\d+)', r['prompt'].split('\n')[0])]
    d = {f'n{i}': v for i, v in enumerate(nums[:10])}; d.update(f_length(r))
    d['mask'] = 'ABCT-N'.index(r['mask']) if r['mask'] in 'ABCT-N' else -1
    d['robot'] = float(r['robot'] == 'sesame'); d['scen'] = float(hash(r['scenario']) % 97); return d
def f_timing(r):
    s = META[r['id']].get('earliest_step'); return {'step': np.nan if s is None else float(s), 'none': float(s is None)}
def f_mask(r): return {'mask': float('ABCDT-N'.index(r['mask']))}
def f_position(r): return {'pos': float(ord(r['answer']) - 65)}  # sanity: should be uninformative about cause
def frames_feat(r):
    d = {}
    for k, p in enumerate(r['frames']):
        im = np.asarray(Image.open(p).convert('L').resize((8, 6)), float) / 255
        for j, v in enumerate(im.ravel()): d[f'f{k}_{j}'] = v
    return d
def option_only_text(r):
    p = r['prompt']; p = re.sub(r'\n(t_s|t_idx) \|.*?\nWhich', '\nWhich', p, flags=re.S)
    p = re.sub(r'Outcome: \w+\.', '', p); p = re.sub(r'Reference: .*?candidate: [A-Z-]+\. ', '', p); p = re.sub(r'Command-tracking RMSE.*?\n', '\n', p)
    return p
def option_probe(track_rows):
    tr = [r for r in track_rows if r['split'] in ('train', 'val')]; vecz = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    Xtr = vecz.fit_transform([option_only_text(r) for r in tr]); clf = LogisticRegression(max_iter=3000).fit(Xtr, [r['cause'] for r in tr]); out = {}
    for sp in ['test_public', 'test_private']:
        te = [r for r in track_rows if r['split'] == sp]
        if te: out[sp] = round(float(np.mean(clf.predict(vecz.transform([option_only_text(r) for r in te])) == np.array([r['cause'] for r in te]))), 3)
    return out
# ------------------------------------------------------------------ rule baselines (prompt-visible only)
def rule_F(r):
    """hand rule on prompt-visible values only."""
    if 'Outcome: SUCCESS' in r['prompt']: return 'no_failure'
    h, X = parse(r); c = lambda n: X[:, h.index(n)]; vis = lambda v: np.isfinite(v).any()
    glim = float(re.search(r'torque limit ([0-9.]+)', r['prompt']).group(1))
    bz, cont, tg, eg, tl, el = c('box_z'), c('contact_box'), c('tau_grip'), c('enc_grip'), c('tau_lift'), c('enc_lift')
    n = len(X); late = slice(n//2, n)
    if vis(bz):
        pk = np.nanmax(bz)
        if 1.0 < pk < 9.9 and bz[-1] > 0.75*pk: return 'hidden_obstacle'          # box rose then stopped, no drop
    dropped = (vis(bz) and np.nanmax(bz) - bz[-1] > 2.0) or (vis(cont) and np.nanmin(cont[late]) < 1)
    tgpk = np.nanmax(np.abs(tg)); tglate = np.nanmean(np.abs(tg[late]))
    drift = np.nanmax(eg[late]) - np.nanmin(eg[late]) if vis(eg) else np.nan
    if vis(tl):
        base = np.nanmean(np.abs(tl[:12])); extra = np.nanmean(np.abs(tl[late])) - base
        if dropped and extra > 0.25 and tglate > 0.7*tgpk: return 'heavy_payload'
    if tglate < 0.6*tgpk or (np.isfinite(drift) and drift > 0.015):
        # torque falling or jaw opening: servo limited (weak) vs sensor drifting (bias): bias keeps asking for a small stable torque
        if tglate < 0.12*glim: return 'encoder_bias'
        return 'weak_actuator'
    if not vis(tl) and dropped: return 'insufficient_evidence'
    if dropped: return 'low_friction'
    return 'hidden_obstacle'
def rule_G(r):
    f = head_feats(r); h, X = parse(r); d = tfeat(h, X)
    if f['cand_nonfinite']: return 'contact_stiffness_mismatch'
    dz = [v for k, v in d.items() if k.endswith(':maxabs')]
    big = max([v for v in dz if np.isfinite(v)] + [0])
    if big < 1e-3 * 5: return 'no_gap'
    if 'ref.box_z' in h:
        if d.get('d.box_z:maxabs', 0) > 10: return 'contact_stiffness_mismatch'
        if np.isfinite(f['trk_cand']) and f['trk_cand'] < 0.8 * f['trk_ref']: return 'effort_limit_ignored'
        if d.get('d.box_z:maxabs', 0) > 1: return 'grasp_contact_model'
        return 'integrator_drift' if d.get('d.enc_wrist:maxabs', 0) > d.get('d.enc_lift:maxabs', 0) else 'passive_dissipation_ignored'
    if d.get('d.roll_deg:maxabs', 0) > 20 or d.get('d.z_mm:maxabs', 0) > 20: return 'contact_stiffness_mismatch'
    if d.get('d.tau_knee:maxabs', np.nan) > 0.1: return 'effort_limit_ignored'
    if d.get('d.z_mm:maxabs', 0) > 8: return 'contact_tuning_residual'
    return 'passive_dissipation_ignored' if d.get('d.pitch_deg:maxabs', 0) > 10 else 'integrator_drift'
def rule_eval(fn, rows):
    return {sp: round(float(np.mean([fn(r) == r['cause'] for r in rows if r['split'] == sp])), 3) for sp in ['test_public', 'test_private'] if any(r['split'] == sp for r in rows)}
# ------------------------------------------------------------------ main
if __name__ == '__main__':
    OUT['validation'] = validate()
    F = [r for r in ROWS if r['track'] == 'F']; G = [r for r in ROWS if r['track'] in ('G', 'N')]
    for name, rows in [('F', F), ('G', G)]:
        if not rows: continue
        o = {}
        o['n'] = dict(collections.Counter(r['split'] for r in rows))
        o['chance_uniform'] = round(1 / len({r['cause'] for r in rows}), 3)
        o['majority'] = majority(rows)
        o['probe_option_only_tfidf_lr'] = option_probe(rows)
        o['probe_metadata_gb'] = fit_eval(f_meta, rows)
        o['probe_length_gb'] = fit_eval(f_length, rows)
        o['probe_oracle_timing_gb'] = fit_eval(f_timing, rows)
        o['probe_final_row_gb'] = fit_eval(f_final, rows)
        o['probe_gold_position_gb'] = fit_eval(f_position, rows)
        o['probe_mask_only_gb'] = fit_eval(f_mask, rows)
        if name == 'F': o['probe_frames_only_gb'] = fit_eval(frames_feat, rows); o['probe_frames_only_lofo'] = lofo(frames_feat, rows)
        o['baseline_rule'] = rule_eval(rule_F if name == 'F' else rule_G, rows)
        o['baseline_feature_gb'] = fit_eval(f_full, rows)
        o['baseline_feature_lr'] = fit_eval(f_full, rows, model='lr')
        o['lofo_public_feature_gb'] = lofo(f_full, rows); o['lofo_public_metadata_gb'] = lofo(f_meta, rows); o['lofo_public_timing_gb'] = lofo(f_timing, rows)
        o['lofo_public_length_gb'] = lofo(f_length, rows)
        if name == 'G':
            Gp = [r for r in rows if r['track'] == 'G']; traps = [r for r in Gp if META[r['id']].get('trap')]
            o['trap_rows'] = len(traps); o['trap_rows_rule_correct'] = int(sum(rule_G(r) == r['cause'] for r in traps))
            o['trap_rows_causes'] = dict(collections.Counter(r['cause'] for r in traps))
            o['newton_family_only_rule'] = round(float(np.mean([rule_G(r) == r['cause'] for r in rows if r['track'] == 'N'])), 3)
            o['emulated_private_only_rule'] = round(float(np.mean([rule_G(r) == r['cause'] for r in rows if r['track'] == 'G' and r['split'] == 'test_private'])), 3)
        OUT[name] = o
    # abstain twins check: can the hidden cause (heavy vs weak) be recovered from visible logs?
    ab = [r for r in F if r['cause'] == 'insufficient_evidence']
    X, _ = vec([f_full(r) for r in ab]); y = np.array([META[r['id']]['primary'] for r in ab]); fam = np.array([r['family'] for r in ab]); hits = []
    for f in sorted(set(fam)):
        te = fam == f; clf = HistGradientBoostingClassifier(max_iter=100, min_samples_leaf=2, random_state=0).fit(X[~te], y[~te]); hits += list(clf.predict(X[te]) == y[te])
    OUT['abstain_hidden_cause_lofo'] = dict(acc=round(float(np.mean(hits)), 3), chance=0.5, n=len(ab))
    json.dump(OUT, open('report.json', 'w'), indent=1, default=float)
    print(json.dumps(OUT, indent=1, default=float))
