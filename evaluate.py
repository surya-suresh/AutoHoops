"""Evaluate a synthetic replay against synthetic.py truth CSV (not physical data)."""
import argparse,csv,json,math,statistics
from synthetic import scene

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--log',default='synthetic_log.jsonl'); p.add_argument('--truth',default='synthetic_truth.csv'); a=p.parse_args()
    with open(a.truth) as f: truth={int(r['frame']):r for r in csv.DictReader(f)}
    with open(a.log) as f: states=[json.loads(l) for l in f]
    if not states or len(states)!=len(truth): raise ValueError('Replay must match the complete synthetic truth video')
    obs={'hoop':0,'ball':0}; expected={'hoop':0,'ball':0}; errs={'hoop':[],'ball':[]}; pred=[]; processing=[]
    for s in states:
        r=truth[s['frame']]; processing.append(s['processing_ms'])
        for k in obs:
            visible=r['hoop_visible']=='True' if k=='hoop' else bool(r['ball_x_px'])
            if not visible: continue
            expected[k]+=1; st=s[k]
            if st and st['observed']:
                obs[k]+=1; m=st['measurement']; errs[k].append((m['x_px']-float(r[k+'_x_px']))**2+(m['y_px']-float(r[k+'_y_px']))**2)
        q=s['prediction']
        if q and q['method']=='sinusoid': pred.append((q['x_px']-scene(q['target_t_s'])[0][0])**2)
    for k in obs:
        print(f'{k}: observed {obs[k]}/{expected[k]} visible frames; centroid RMSE {math.sqrt(statistics.mean(errs[k])):.2f} px' if errs[k] else f'{k}: no detections')
    if pred: print(f'Sinusoidal forecast RMSE: {math.sqrt(statistics.mean(pred)):.2f} px ({len(pred)} predictions)')
    print(f'Processing median {statistics.median(processing):.2f} ms; max {max(processing):.2f} ms (not camera latency)')
    for s in states:
        if s['shot']: print(s['shot'])
if __name__=='__main__':main()
