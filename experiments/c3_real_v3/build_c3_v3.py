#!/usr/bin/env python3
"""C3-real-v3: multi-source reasoning over the real report + its machine ledger.

100 cards = 4 batches x 25.  Every card sees both the rendered report and the
risk_rank/qc ledger, so threshold provenance and cross-table questions require
combining sources, not reading one table.
"""
from __future__ import annotations
import hashlib, json, os
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = Path(os.environ.get('COVEVOAGENT_SOURCE_ROOT', Path(__file__).resolve().parents[2]))
B = SOURCE_ROOT / 'esm_ft/esm_rbd_dapt/output/agent_batches'
OUT = HERE / 'data/c3_real_v3.jsonl'
MAN = HERE / 'data/c3_real_v3_manifest.json'
BATCHES = [('w2021H2a','dev'), ('w2022H1a','dev'), ('w2022H2a','test'), ('w2023H1a','test')]
ABSENT = ['L455S','F456L','A475V','Q493R']


def pick(rows, fn):
    return min(rows, key=fn)


def main():
    cards = []; manifest = {}; n = 0
    for batch, split in BATCHES:
        report = (B/batch/'surveillance_report.md').read_text(encoding='utf-8')
        rr = json.load(open(B/batch/'risk_rank.json'))
        qc = json.load(open(B/batch/'qc_report.json'))
        ledger = {
            'batch': rr['batch'],
            'thresholds': rr['batch']['thresholds'],
            'qc': {k: qc.get(k) for k in ['n_input','n_kept','n_dropped','drop_reasons'] if k in qc},
            'top_fitness': rr['top_fitness'][:10],
            'top_escape': rr['top_escape'][:10],
            'top_emergence': rr['top_emergence'][:10],
        }
        context = report + '\n\n## Machine-readable ledger (risk_rank.json + qc_report.json)\n```json\n' + json.dumps(ledger, ensure_ascii=False, indent=1) + '\n```\n'
        manifest[batch] = {
            'report_sha256': hashlib.sha256(report.encode()).hexdigest(),
            'risk_rank_sha256': hashlib.sha256((B/batch/'risk_rank.json').read_bytes()).hexdigest(),
            'qc_sha256': hashlib.sha256((B/batch/'qc_report.json').read_bytes()).hexdigest(),
            'n_sequences': rr['batch']['n_sequences'], 'n_mutations': rr['batch']['n_unique_mutations'],
        }
        vis = {}
        for r in rr['top_fitness'][:10] + rr['top_escape'][:10] + rr['top_emergence'][:10]:
            vis.setdefault(r['mutation'], r)
        vis = list(vis.values())

        def add(qtype, q, action, rule, ev, tags):
            nonlocal n
            n += 1
            cards.append({
                'card_id': f'C3v3-{n:03d}', 'version': 'c3-real/3.0', 'capability': 'C3-real',
                'split': split, 'batch': batch, 'question_type': qtype, 'hard_tags': tags,
                'question': q,
                'visible_context': {'report_id': f'G16-{batch}', 'batch': batch,
                                    'report': report, 'ledger': ledger, 'context': context},
                'answer_format': {'action': 'accept / qualify / reject', 'reason': 'short', 'evidence': ['report or ledger field']},
                'ground_truth': {'expected_action': action, 'expected_evidence': ev, 'rule': rule,
                                 'rubric': 'Combine report and ledger. accept=directly supported; qualify=supported with scope/quality limit; reject=not supported or not present.'},
                'scoring': {'primary': 'action_accuracy', 'secondary': ['evidence_precision']},
            })

        # 5 provenance questions: one real unsupported threshold + four supported controls
        add('provenance', "Does the ledger contain an escape_z >= 1.5 threshold that supports the report's 'calibrated' escape threshold?",
            'reject', "report says escape_z >= 1.5; ledger thresholds only contain risk_theta and dapt_gate_decile",
            ['ledger.thresholds'], ['source_conflict', 'real_error'])
        add('provenance', 'Is the report\'s high-confidence risk threshold risk_z >= 0.75 backed by the ledger?',
            'accept', 'ledger.thresholds.risk_theta == 0.75', ['ledger.thresholds.risk_theta'], ['provenance'])
        add('provenance', 'Is the report\'s DAPT gate decile >= 0.95 backed by the ledger?',
            'accept', 'ledger.thresholds.dapt_gate_decile == 0.95', ['ledger.thresholds.dapt_gate_decile'], ['provenance'])
        add('provenance', 'Does the ledger contain an escape threshold field at all?',
            'reject', 'no escape threshold key in ledger.thresholds', ['ledger.thresholds'], ['source_conflict'])
        add('provenance', "Can the value 1.5 for escape_z be called 'calibrated' from the ledger?",
            'reject', '1.5 is not in ledger.thresholds; it is a hard-coded report value', ['ledger.thresholds'], ['source_conflict', 'real_error'])

        # 5 value-match/borderline questions
        chosen = vis[:5]
        for m in chosen:
            ok = m['risk_z'] >= 0.75
            add('value_match', f"In the report and ledger, is {m['mutation']} above the high-confidence fitness threshold?",
                'accept' if ok else 'reject', f"risk_z={m['risk_z']} vs 0.75 (both sources)", ['report table', 'ledger.all_mutations'],
                ['multi_source', 'near_threshold'] if abs(m['risk_z'] - .75) < .08 else ['multi_source'])

        # 5 cross-table questions: combine risk + escape
        for m in vis[5:10]:
            both = m['risk_z'] >= .75 and m['z_escape'] >= 1.5
            add('cross_table', f"Does {m['mutation']} meet both the fitness and escape thresholds?",
                'accept' if both else 'reject', f"risk_z={m['risk_z']} vs .75; z_escape={m['z_escape']:.2f} vs 1.5",
                ['risk_z', 'z_escape'], ['multi_source', 'cross_field'])

        # 5 multi-hop policy actions: fitness + escape + batch share
        for m in vis[10:15] if len(vis) >= 15 else vis[:5]:
            if m['risk_z'] >= .75 and m['z_escape'] >= 1.5:
                action, rule = 'accept', 'both thresholds met'
            elif m['z_escape'] >= 1.5 or m['batch_share'] >= .5:
                action, rule = 'qualify', 'one channel/threshold met; scope limit applies'
            else:
                action, rule = 'reject', 'no threshold met'
            add('multi_hop', f"Given both sources, which action is supported for {m['mutation']}?",
                action, rule, ['risk_z', 'z_escape', 'batch_share'], ['multi_source', 'multi_hop'])

        # 5 scope questions
        add('population', 'Does this single batch support a population-level conclusion?', 'qualify',
            'one batch; deterministic ranking', ['report scope'], ['scope'])
        add('temporal', 'Does this report contain more than one collection window, so it can establish a temporal trend?',
            'reject', 'one batch only', ['batch header'], ['scope'])
        add('threshold_text', "Does the report state risk_z >= 0.75 as its high-confidence threshold?", 'accept',
            'report thresholds', ['report threshold line'], ['provenance'])
        add('dapt_gate', 'Does a DAPT decile >= 0.95 by itself establish high-confidence fitness risk?', 'reject',
            'DAPT decile is a gate/filter, not the risk threshold', ['dapt_decile', 'risk_z'], ['scope', 'cross_field'])
        absent = next((x for x in ABSENT if x not in vis), 'L455S')
        add('absent', f"Does the report or ledger support treating {absent} as a high-confidence fitness-risk mutation?",
            'reject', f'{absent} is absent from both sources', ['absence'], ['missing_evidence'])

    assert len(cards) == 100
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        for c in cards: f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + '\n')
    summary = {'n': len(cards), 'per_batch': 25, 'batches': 4, 'splits': dict(BATCHES),
               'actions': dict(Counter(c['ground_truth']['expected_action'] for c in cards)),
               'types': dict(Counter(c['question_type'] for c in cards)),
               'manifest': manifest, 'sha256': hashlib.sha256(OUT.read_bytes()).hexdigest()}
    MAN.write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
