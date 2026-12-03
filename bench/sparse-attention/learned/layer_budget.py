#!/usr/bin/env python3
"""Choose layer budgets from calibration data only, using an exact DP."""
import argparse
import json
from pathlib import Path


def allocate(scores, budgets, total):
    # Dynamic program: each layer uses one of the fixed supported budgets.
    # Each state retains its maximum summed teacher-mass proxy.
    layers=sorted(scores)
    states={0:(0.,[])}
    for layer in layers:
        nxt={}
        for used,(value,choices) in states.items():
            for b in budgets:
                n=used+b
                if n>total:continue
                v=value+scores[layer][b]
                if n not in nxt or v>nxt[n][0]:
                    nxt[n]=(v,choices+[b])
        states=nxt
    if total not in states:raise ValueError('total budget is not attainable')
    return dict(zip(layers,states[total][1])),states[total][0]/len(layers)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace-results',type=Path,required=True)
    p.add_argument('--train-name',default='packed-train')
    p.add_argument('--mean-budget',type=int,default=2048)
    a=p.parse_args();data={}
    for line in a.trace_results.read_text().splitlines():
        x=json.loads(line);r=x['results']
        data.setdefault(x['dataset'],{})[x['layer']]={b:r[f'max/max/{b}'][0] for b in (1024,2048,4096)}
    train=data[a.train_name]
    selected,score=allocate(train,(1024,2048,4096),a.mean_budget*len(train))
    print(json.dumps(dict(layers=selected,mean_budget=a.mean_budget,training_mass=score)))
    for dataset,scores in data.items():
        print(json.dumps(dict(dataset=dataset,uniform=sum(s[a.mean_budget] for s in scores.values())/len(scores),
             allocated=sum(scores[k][b] for k,b in selected.items())/len(scores))))
    print(','.join(f'{layer}:{budget}' for layer,budget in selected.items()))

if __name__=='__main__':main()
