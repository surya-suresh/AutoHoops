"""Offline analysis of the 102-command AutoHoops recording. No controller replay."""
from pathlib import Path
import argparse
import csv
import json
from poster.evaluate import radius
import numpy as np

DEFAULT = Path('output/vision/station/collections/live-20261217-021807-880380')
GAP = .075


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def number(r,k):
    return float(r[k]) if r[k] else np.nan


def label(t,raw,split):
    # Future tag measurements only. Neither interpolation endpoint may cross a split.
    keep = np.flatnonzero(np.isfinite(raw))
    j = np.searchsorted(t[keep],t+.466)
    left = keep[np.maximum(j-1,0)]
    right = keep[np.minimum(j,len(keep)-1)]
    left = np.where(t[right]==t+.466,right,left)
    ok = ((t[left]<=t+.466)&(t[right]>=t+.466)&(t[right]-t[left]<=GAP)
          &(split[left]==split)&(split[right]==split))
    return np.where(ok,np.interp(t+.466,t[keep],raw[keep]),np.nan)


def stats(err,mask,q):
    x = err[mask & np.isfinite(err)]
    return dict(n=len(x),mae_mm=float(x.mean()),median_mm=float(np.median(x)),
                rmse_mm=float(np.sqrt(np.mean(x*x))),covered=int(sum(x<=q)),
                coverage=float(np.mean(x<=q)),radius_mm=q,width_mm=2*q)


def evaluate(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    f,s,e = [read(folder/(p+'.csv')) for p in ('frames','shots','events')]
    col = lambda k:np.array([number(r,k) for r in f])
    t,rail,pred,deg = map(col,('time_s','rail_mm','forecast_mm','hoop_deg'))
    idx = np.flatnonzero([r['action']=='F' for r in f])
    assert len(idx)==len(s)==102 and len(e)==204 and np.all(np.diff(t)>0)
    assert all(r['mode']=='p' and float(r['horizon_s'])==.466 for r in f)
    for i,j in enumerate(idx):
        r=s[i]
        assert r['shot_id']==f[j]['fire_id']==str(i+1) and r['frame']==f[j]['frame']
        assert r['origin_s']==f[j]['time_s'] and r['forecast_mm']==f[j]['forecast_mm']
        assert r['outcome'] in ('make','miss')
        assert [(v['shot_id'],v['event']) for v in e[2*i:2*i+2]]==[(str(i+1),'fire'),(str(i+1),r['outcome'])]
    # Use quiet midpoints between fire events for the frame-level partition.
    edges=[float((t[idx[n-1]]+t[idx[n]])/2) for n in (20,50,100)]
    split=np.searchsorted(edges,t)
    part=split[idx]
    names=['development','calibration','test','extra']
    future=label(t,rail,split)
    err=abs(pred-future)
    shot=err[idx]
    np.testing.assert_allclose(shot,[number(r,'absolute_error_mm') for r in s],equal_nan=True)
    made=np.array([r['outcome']=='make' for r in s])
    q,k=radius(shot[(part==1)&np.isfinite(shot)])
    fq,fk=radius(err[(split==1)&np.isfinite(err)])
    test=part==2
    valid=test & np.isfinite(shot)
    base=abs(rail-future)
    b=(split==2)&np.isfinite(err)&np.isfinite(base)
    yaw=np.abs(col('yaw_deg')[idx]+np.degrees(np.arctan(pred[idx]/230)))
    # Sensitivity only: a raw tag bearing can survive a controller hold.
    raw=-230*np.tan(np.radians(deg))
    ok=np.isfinite(rail)
    np.testing.assert_allclose(raw[ok],rail[ok],atol=1e-8)
    alt=abs(pred-label(t,raw,split))[idx]
    aq,_=radius(alt[(part==1)&np.isfinite(alt)])
    # Manual review of the camera frames for this recording, retaining all raw labels.
    no_ball = np.isin(np.arange(1,len(s)+1),[80,85,100])
    assert [s[i]['frame'] for i in np.flatnonzero(no_ball)] == ['10939', '11768', '15298']
    assert not made[no_ball].any()
    missed = ~made & ~no_ball
    flight = valid & ~no_ball
    first=(part<3)&~no_ball&np.isfinite(shot)
    groups={}
    for group,mask in [('inside',valid&(shot<=q)),('outside',valid&(shot>q)),
                       ('unknown',test&~valid),('flight_inside',flight&(shot<=q)),('flight_outside',flight&(shot>q)),
                       ('flight_unknown',test&~valid&~no_ball),('0_to_2',flight&(shot<2)),
                       ('2_to_4',flight&(shot>=2)&(shot<4)),('4_plus',flight&(shot>=4))]:
        groups[group]=dict(made=int(sum(made&mask)),missed=int(sum(missed&mask)),
                           empty_cup=int(sum(no_ball&mask)),attempts=int(sum(mask&~no_ball)))
    info=dict(session=folder.name,split_edges_s=edges,frames=len(f),horizon_ms=466,
              empty_cup_ids=[80,85,100],
              accuracy={name:[int(sum(made[part==i])),int(sum((part==i)&~no_ball))] for i,name in enumerate(names)},
              calibration_n=int(sum(np.isfinite(shot)&(part==1))),rank=k,
              test=stats(shot,test,q),baseline_mae_mm=float(base[idx][valid].mean()),
              make=stats(shot,test&made,q),miss=stats(shot,test&missed,q),empty_cup=stats(shot,test&no_ball,q),groups=groups,
              yaw_mae_deg=float(yaw[test].mean()),yaw_make_deg=float(yaw[test&made].mean()),
              yaw_miss_deg=float(yaw[test&missed].mean()),sensitivity=stats(alt,test,aq),
              frame_calibration_n=int(sum((split==1)&np.isfinite(err))),frame_rank=fk,
              frame_test=stats(err,split==2,fq),test_frames=int(sum(split==2)),
              test_forecasts=int(sum((split==2)&np.isfinite(pred))),
              frame_paired_n=int(sum(b)),frame_paired_baseline_mm=float(base[b].mean()),
              frame_paired_model_mm=float(err[b].mean()))
    info.update(flight_test=stats(shot,flight,q),
                flight_test_baseline_mm=float(base[idx][flight].mean()),
                flight_test_miss_errors=shot[flight&~made].tolist(),
                first100_flight_make=stats(shot,first&made,q),
                first100_flight_miss=stats(shot,first&~made,q),
                flight_test_accuracy=[int(sum(made&test)),int(sum(test&~no_ball))],
                first100_flight_accuracy=[int(sum(made[:100])),int(sum(~no_ball[:100]))],
                all_flight_accuracy=[int(sum(made)),int(sum(~no_ball))],
                test_at_frame_radius=stats(shot,test,fq))
    for i,r in enumerate(s):
        scored=bool(valid[i])
        r['operator_label'] = r['outcome']
        if no_ball[i]:
            r['outcome'] = 'empty_cup'
        r.update(split=names[part[i]],reviewed_outcome=r['outcome'],yaw_error_deg=yaw[i],
                 low_mm=pred[idx[i]]-q if test[i] else '',high_mm=pred[idx[i]]+q if test[i] else '',
                 covered=bool(shot[i]<=q) if scored else '',
                 baseline_error_mm=base[idx[i]] if scored else '',
                 sensitivity_error_mm=alt[i] if np.isfinite(alt[i]) else '')
    write(out/'shot-audit.csv',s)
    write(out/'shots-only.csv',[r for r in s[:100] if r['outcome']!='empty_cup'])
    write(out/'test-traces.csv',[dict(time_s=t[i],tag_mm=raw[i],forecast_mm=pred[i])
                                  for i in np.flatnonzero(split==2)])
    write(out/'test-forecasts.csv',[dict(frame=f[i]['frame'],target_s=t[i]+.466,forecast_mm=pred[i],
            low_mm=pred[i]-fq,high_mm=pred[i]+fq,measured_mm=future[i],error_mm=err[i],
            covered=bool(err[i]<=fq),source=f[i]['hoop_source']) for i in np.flatnonzero((split==2)&np.isfinite(err))])
    (out/'metrics.json').write_text(json.dumps(info,indent=2)+'\n')
    return info,s


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=DEFAULT)
    ap.add_argument('--out',type=Path,default=Path('output/flight-study'))
    args=ap.parse_args()
    info,shots=evaluate(args.input,args.out)
    print(json.dumps(info,indent=2))
