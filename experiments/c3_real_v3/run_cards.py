#!/usr/bin/env python3
"""Run real-report C3 with single and two-role modes."""
from __future__ import annotations
import argparse,json,re,sys,time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from covevoagent.reporting.llm import DeepSeekProvider
try:  # optional: not included in this deposit
    from openai_provider import OpenAIProvider
except ImportError:
    OpenAIProvider = None
try:  # optional: not included in this deposit
    from qwen38_provider import Qwen38Provider
except ImportError:
    Qwen38Provider = None
D = HERE / "data/c3_real_v3.jsonl"
ACTIONS={'accept','qualify','reject'}
POLICY="""Use the report's own thresholds and scope:
- fitness: risk_z >= 0.75 => accept; otherwise reject.
- escape: z_escape >= 1.5 => qualify (single-antibody channel); otherwise reject.
- emergence: batch_share >= 0.5 => qualify (single batch); otherwise reject.
- population-level conclusion: qualify (single batch).
- threshold question: accept if the report states risk_z >= 0.75.
Actions: accept (directly supported), qualify (supported with scope/quality limitation), reject (not supported).
Return ONLY JSON: {"action":"accept|qualify|reject","reason":"short","evidence":["table/line"]}."""
SINGLE="You are a report reviewer. Read the real surveillance report and answer. "+POLICY
ANALYST="You are the analyst. "+POLICY
AUDITOR="You are the auditor. Independently check the analyst against the report. "+POLICY

def extract(t):
 t=(t or '').strip(); t=re.sub(r'^```(?:json)?\s*|\s*```$','',t,flags=re.S)
 try: return json.loads(t)
 except Exception: pass
 i=t.find('{'); v,_=json.JSONDecoder().raw_decode(t[i:]); return v

def chat(p,system,user):
 msgs=[{'role':'system','content':system+' Output valid JSON only.'},{'role':'user','content':user}]
 for attempt in range(5):
  try:
   r=p.chat(msgs,temperature=0.0)
  except Exception as e:
   time.sleep(min(2 ** attempt, 15))
   continue
  raw=(r['choices'][0]['message'].get('content') or '').strip()
  try:
   o=extract(raw)
   if o.get('action') not in ACTIONS: raise ValueError('action')
   return o,{'model':r.get('model'),'usage':r.get('usage'),'raw':raw}
  except Exception:
   msgs += [{'role':'assistant','content':raw},{'role':'user','content':'Invalid. Return one allowed action JSON only.'}]
 return {'action':'reject','reason':'invalid','evidence':[]},{'model':None,'usage':{},'raw':''}

def run_one(p,c,mode):
 payload=json.dumps({'report':c['visible_context'].get('context') or c['visible_context']['report'],'question':c['question']},ensure_ascii=False)
 if mode=='single':
  o,m=chat(p,SINGLE,payload); return {'action':o['action'],'reason':o.get('reason'),'calls':[m]}
 a,ma=chat(p,ANALYST,payload); b,mb=chat(p,AUDITOR,payload+'\nAnalyst: '+json.dumps(a,ensure_ascii=False))
 return {'action':b['action'],'reason':b.get('reason'),'analyst':a,'calls':[ma,mb]}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--provider',choices=['deepseek','openai','qwen'],default='deepseek'); ap.add_argument('--model',default=None); ap.add_argument('--workers',type=int,default=6); ap.add_argument('--repeats',type=int,default=1); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--data',default=None); ap.add_argument('--modes',default='single,two_role'); ap.add_argument('--out',default=None); args=ap.parse_args()
 cards=[json.loads(l) for l in open(Path(args.data) if args.data else D) if l.strip()]
 if args.limit: cards=cards[:args.limit]
 if args.provider=='openai':
  if OpenAIProvider is None: raise SystemExit('openai_provider is not included in this deposit')
  p=OpenAIProvider(model=args.model); label=args.model or 'gpt-6-luna'
 elif args.provider=='qwen':
  if Qwen38Provider is None: raise SystemExit('qwen38_provider is not included in this deposit')
  p=Qwen38Provider(model=args.model or 'Qwen3.8-27B'); args.workers=min(args.workers,4); label=p.model_label
 else: p=DeepSeekProvider(); label='deepseek-chat'
 def work(rep,c):
  rows=[]
  for mode in args.modes.split(','):
   t=time.time(); r=run_one(p,c,mode)
   rows.append({'rep':rep,'mode':mode,'card_id':c['card_id'],'batch':c['batch'],'split':c['split'],'question_type':c['question_type'],
                'action':r['action'],'reason':r.get('reason'),'exact':int(r['action']==c['ground_truth']['expected_action']),
                'latency_s':round(time.time()-t,2),**r})
  return rows
 tasks=[(rep,c) for rep in range(args.repeats) for c in cards]; rec=[]
 if args.workers<=1:
  for rep,c in tasks: rec.extend(work(rep,c)); print('done',rep,c['card_id'],flush=True)
 else:
  with ThreadPoolExecutor(max_workers=args.workers) as ex:
   for f in as_completed([ex.submit(work,rep,c) for rep,c in tasks]): rec.extend(f.result())
 def agg(rows):
  return {'n':len(rows),'action_accuracy':round(sum(r['exact'] for r in rows)/len(rows),4)} if rows else {'n':0,'action_accuracy':None}
 summary={'n_cards':len(cards),'repeats':args.repeats,'provider':args.provider,'model':label,
          'conditions':{m:agg([r for r in rec if r['mode']==m]) for m in args.modes.split(',')},
          'by_seed':{str(rep):{m:agg([r for r in rec if r['mode']==m and r['rep']==rep]) for m in args.modes.split(',')} for rep in range(args.repeats)},
          'by_split':{m:{s:agg([r for r in rec if r['mode']==m and r['split']==s]) for s in ['dev','test']} for m in args.modes.split(',')}}
 out=Path(args.out or (HERE/f'reports/REAL_C3_{args.provider.upper()}.json')); out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps({'summary':summary,'records':rec},indent=1,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(summary,indent=1))

if __name__=='__main__': main()
