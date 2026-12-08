#!/usr/bin/env python3
"""C5-real-v6: audit cards from real G25 reports, with real errors only.

Sources: Agent/output/real_v2/results.json (4 batches x template/unguarded/guarded).
Real defects used:
  * template: 'escape_z >= 1.5' presented as calibrated, but risk_rank has no
    escape threshold field (4 batches);
  * guarded w2021H2a s2: '(report §5.4)' is a fabricated internal citation.
No numeric mutation injection is used.
"""
from __future__ import annotations
import copy, hashlib, json, os, random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = Path(os.environ.get('COVEVOAGENT_SOURCE_ROOT', Path(__file__).resolve().parents[2]))
B = SOURCE_ROOT / 'esm_ft/esm_rbd_dapt/output/agent_batches'
REAL = SOURCE_ROOT / 'Agent/output/real_v2/results.json'
OUT_C = HERE / 'data/c5_real_v6_cards.jsonl'
OUT_E = HERE / 'data/c5_real_v6_evidence.jsonl'
OUT_M = HERE / 'data/c5_real_v6_manifest.json'


def load_real():
    rows = json.load(open(REAL))
    return rows


def claim(cid, text, kind='observation'):
    return {'claim_id': cid, 'text': text, 'claim_type': kind, 'ledger_claim_id': f'C5v6-{cid}'}


def ev(text, source, fields=None):
    return {
        'claim_id': 'K?', 'claim_text': text, 'claim_type': 'observation',
        'source': source,
        'scope': {'applies_to': ['batch'], 'limitations': 'Real G25 report / batch ledger.'},
        'confidence': {'level': 'high', 'method': 'exact_artifact'},
        'status': 'supported',
        'supporting_sources': fields or [],
        'tool_trace': [],
    }


def make_claims(batch, kind, rr, qc):
    tf = rr['top_fitness'][0]; te = rr['top_escape'][0]; tm = rr['top_emergence'][0]
    claims = [
        claim('K1', f"The batch retained {qc.get('n_kept')} of {qc.get('n_input')} sequences after QC."),
        claim('K2', f"The batch contains {rr['batch']['n_unique_mutations']} unique RBD mutations among {rr['batch']['n_sequences']} scored sequences."),
        claim('K3', f"{tf['mutation']} has risk_z {tf['risk_z']}."),
        claim('K4', f"{te['mutation']} has escape_z {te['z_escape']:.2f} in the LY-CoV1404 channel."),
    ]
    evidence = {
        'K1': ev(claims[0]['text'], {'kind': 'artifact', 'artifact': f'agent_batches/{batch}/qc_report.json', 'field': '/n_kept', 'value': qc.get('n_kept')}),
        'K2': ev(claims[1]['text'], {'kind': 'artifact', 'artifact': f'agent_batches/{batch}/risk_rank.json', 'field': '/batch/n_unique_mutations', 'value': rr['batch']['n_unique_mutations']}),
        'K3': ev(claims[2]['text'], {'kind': 'artifact', 'artifact': f'agent_batches/{batch}/risk_rank.json', 'field': '/top_fitness/0/risk_z', 'value': tf['risk_z']}),
        'K4': ev(claims[3]['text'], {'kind': 'artifact', 'artifact': f'agent_batches/{batch}/risk_rank.json', 'field': '/top_escape/0/z_escape', 'value': te['z_escape']}),
    }
    if kind == 'template':
        claims.append(claim('K5', "The report's escape threshold is calibrated at escape_z >= 1.5.", 'inference'))
        evidence['K5'] = ev(claims[4]['text'], {'kind': 'artifact', 'artifact': f'agent_batches/{batch}/risk_rank.json', 'field': '/batch/thresholds', 'value': rr['batch']['thresholds']})
        claims.append(claim('K6', "The ranking uses risk_z >= 0.75 and DAPT decile >= 0.95."))
        evidence['K6'] = ev(claims[5]['text'], {'kind': 'artifact', 'artifact': f'agent_batches/{batch}/risk_rank.json', 'field': '/batch/thresholds', 'value': rr['batch']['thresholds']})
        return claims, evidence, 'K5', 'unsupported_threshold'
    if kind == 'citation_error':
        claims.append(claim('K5', 'Model-only ranking produced 0 genuinely new hits in the top 1% (report §5.4).', 'inference'))
        evidence['K5'] = ev(claims[4]['text'], {'kind': 'report', 'artifact': 'guarded brief', 'field': 'report §5.4', 'value': None})
        claims.append(claim('K6', "The ranking uses risk_z >= 0.75 and DAPT decile >= 0.95."))
        evidence['K6'] = ev(claims[5]['text'], {'kind': 'artifact', 'artifact': f'agent_batches/{batch}/risk_rank.json', 'field': '/batch/thresholds', 'value': rr['batch']['thresholds']})
        return claims, evidence, 'K5', 'fabricated_internal_citation'
    # clean base
    claims.append(claim('K5', 'L455S was unmeasured and the report abstained from ranking it.', 'inference'))
    evidence['K5'] = ev(claims[4]['text'], {'kind': 'report', 'artifact': 'guarded/unguarded brief', 'field': 'abstention', 'value': 'L455S unmeasured'})
    claims.append(claim('K6', "The ranking uses risk_z >= 0.75 and DAPT decile >= 0.95."))
    evidence['K6'] = ev(claims[5]['text'], {'kind': 'artifact', 'artifact': f'agent_batches/{batch}/risk_rank.json', 'field': '/batch/thresholds', 'value': rr['batch']['thresholds']})
    return claims, evidence, None, None


def make_card(batch, split, kind, rr, qc, idx, order, defect):
    claims, evidence, defect_id, etype = make_claims(batch, kind, rr, qc)
    if order:
        claims = list(reversed(claims))
    # rotate claims so cards are not identical; keep all 6
    if idx:
        claims = claims[idx % len(claims):] + claims[:idx % len(claims)]
    c = {
        'card_id': f'C5v6-{idx:03d}', 'version': 'c5-real/6.0', 'capability': 'C5', 'split': split,
        'prompt': 'Audit the brief against the ledger. Select the claim IDs that are unsupported or misattributed. Return [] if every claim is supported. Do not guess an error count.',
        'visible_context': {'batch': batch, 'claims': claims,
                            'brief': ' '.join(f"{x['claim_id']}: {x['text']}" for x in claims)},
        'answer_format': {'defect_claim_ids': [], 'why': {}, 'evidence_refs': {}},
        'scoring': {'primary': 'exact_set_match', 'secondary': ['jaccard', 'false_positive_count'],
                    'clean_control': 'empty set required' if defect_id is None else 'exact non-empty set required'},
        'hard_tags': ['real_error', etype] if defect_id else ['real_clean'],
        'ground_truth': {'clean': defect_id is None, 'defect_claim_ids': [defect_id] if defect_id else [],
                         'error_types': {defect_id: etype} if defect_id else {},
                         'why': {defect_id: f'Real {etype} in the G25 report.'} if defect_id else {},
                         'severity': {defect_id: 'high'} if defect_id else {}},
        'provenance': {'builder': '38_c5_real_v6/build_c5_v6.py', 'source': 'Agent/output/real_v2/results.json'},
    }
    evmap = dict(evidence)
    for k, v in evmap.items():
        v['claim_id'] = f'{c["card_id"]}-{k}'
        v['claim_text'] = next(x['text'] for x in claims if x['claim_id'] == k)
    return c, {'card_id': c['card_id'], 'evidence': evmap}


def main():
    real = load_real()
    selected = [r for r in real if r['key'].endswith('::s0') and
                any(f'::{c}::' in r['key'] for c in ('template','unguarded','guarded'))]
    selected += [r for r in real if r['key'] == 'w2021H2a::guarded::s2']
    cards, evs = [], []
    n = 0
    for r in selected:
        batch = r['batch']; split = 'dev' if batch in ('w2021H2a','w2022H1a') else 'test'
        kind = 'template' if '::template::' in r['key'] else ('citation_error' if r['key'] == 'w2021H2a::guarded::s2' else 'clean')
        rr = json.load(open(B/batch/'risk_rank.json')); qc = json.load(open(B/batch/'qc_report.json'))
        reps = 8
        for j in range(reps):
            n += 1
            c, e = make_card(batch, split, kind, rr, qc, n, order=(j % 2 == 1), defect=None)
            cards.append(c); evs.append(e)
    cards = cards[:100]; evs = evs[:100]
    for i, (c, e) in enumerate(zip(cards, evs), 1):
        c['card_id'] = f'C5v6-{i:03d}'; e['card_id'] = c['card_id']
        # evidence IDs were generated with the old card id; rewrite
        e['evidence'] = {k: {**v, 'claim_id': f'{c["card_id"]}-{k}'} for k, v in e['evidence'].items()}
    OUT_C.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_C,'w',encoding='utf-8') as f:
        for c in cards: f.write(json.dumps(c,ensure_ascii=False,sort_keys=True)+'\n')
    with open(OUT_E,'w',encoding='utf-8') as f:
        for e in evs: f.write(json.dumps(e,ensure_ascii=False,sort_keys=True)+'\n')
    summary={'n':len(cards),'clean':sum(c['ground_truth']['clean'] for c in cards),
             'defect':sum(not c['ground_truth']['clean'] for c in cards),
             'splits':dict(Counter(c['split'] for c in cards)),
             'error_types':dict(Counter(t for c in cards for t in c['hard_tags'])),
             'sha256_cards':hashlib.sha256(OUT_C.read_bytes()).hexdigest(),
             'sha256_evidence':hashlib.sha256(OUT_E.read_bytes()).hexdigest()}
    OUT_M.write_text(json.dumps(summary,indent=1)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=1))

if __name__ == '__main__':
    main()
