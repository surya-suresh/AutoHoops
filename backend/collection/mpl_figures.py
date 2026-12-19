"""Run python mpl_figures.py from the exported bundle, or python -m backend.collection.mpl_figures."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as MPath
from matplotlib import patheffects as pe

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE/'data').exists() else HERE.parents[1]/'output/matplotlib'
DATA = ROOT/'data'
OUT = ROOT/'figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.style.use(['default', str(HERE/'autohoops.mplstyle')])
BLUE, ORANGE, RED = 'tab:blue', 'tab:orange', 'tab:red'


def load(name):
    return json.loads((DATA/(name+'.json')).read_text())


def rows(name):
    with (DATA/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    for fmt in ('png','pdf','svg'):
        fig.savefig(OUT/f'{name}.{fmt}')
    book.savefig(fig)
    if 6 <= int(name[:2]) <= 9:
        results.savefig(fig)
    plt.close(fig)


def picture(asset,title,strip=False):
    im=plt.imread(DATA/(asset+'.png'))
    h=1200*im.shape[0]/im.shape[1]
    height=h+98+strip*133
    fig=plt.figure(figsize=(10,height/120))
    ax=fig.add_axes([.018,1-(h*.964+73)/height,.964,h*.964/height])
    ax.imshow(im,extent=(0,1200,h,0))
    ax.set_axis_off()
    ax.set_title(title)
    if strip:
        w=fig.add_axes([.018,.015,.964,133/height])
        w.set(xlim=(0,1200),ylim=(0,130))
        w.axis('off')
        for x,y,text in [(104,64,'Camera 0'),(376,64,'Laptop\nVision and PID'),(729,64,'Raspberry Pi Pico 2 W'),(1078,99,'Yaw servo'),(1078,29,'Press servo')]:
            w.text(x,y,text,ha='center',va='center',fontsize=10.5,
                   bbox=dict(fc='white',ec='black',pad=5))
        for a,b in [((175,64),(277,64)),((480,64),(580,64)),((879,64),(996,99)),((879,64),(996,29))]:
            w.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1.3))
        for x,y,txt in [(225,80,'Video'),(530,80,'USB'),(928,104,'GP0'),(928,12,'GP1')]:
            w.text(x,y,txt,ha='center',fontsize=9,color=BLUE)
    return fig,ax


def callout(ax,xy,textpos,label):
    a=ax.annotate(label,xy,textpos,ha='center',va='center',fontsize=11,
                  bbox=dict(fc='white',ec='.15',alpha=.96,pad=4),
                  arrowprops=dict(arrowstyle='-|>',lw=1.4,color='black',shrinkB=0))
    a.arrow_patch.set_path_effects([pe.withStroke(linewidth=3,foreground='white')])


def photos():
    fig,ax=picture('sim','Simulation model')
    now,later=np.array(load('rim'))*1200/1920
    callout(ax,now,(195,255),'Current rim')
    callout(ax,later,(735,145),'Rim at +466 ms')
    d=later-now
    ax.annotate('',now+1.5*d+[0,-110],now-1.5*d+[0,-110],
                arrowprops=dict(arrowstyle='-|>',color=ORANGE,lw=3,mutation_scale=18))
    save(fig,'01-simulation')
    fig,ax=picture('camera','Experimental setup and control signals',True)
    callout(ax,(467,184),(197,101),'Moving hoop')
    callout(ax,(604,489),(240,402),'Board tag 6')
    callout(ax,(751,590),(395,555),'Spring-loaded launcher')
    callout(ax,(1011,490),(933,323),'Launcher tag 7')
    save(fig,'02-rig')
    fig,ax=picture('cad','Launcher mechanism and servo control signals',True)
    callout(ax,(665,328),(460,116),'Servo cam arm')
    callout(ax,(603,408),(615,565),'Launcher tab')
    callout(ax,(790,464),(790,340),'Press')
    callout(ax,(907,340),(907,464),'Reset')
    save(fig,'03-mechanism')
    flow()
    g=load('gui')
    fig,ax=picture('preview','Camera 0 preview with a 466 ms prediction horizon')
    callout(ax,g['Detected rim'],(155,118),'Detected rim')
    yaw=next(label for label in g if label.startswith('Yaw'))
    a,b=g['arrow']
    callout(ax,a,(307,451),yaw)
    ax.annotate('',b,a,arrowprops=dict(arrowstyle='-|>',lw=3,color='yellow',mutation_scale=16))
    save(fig,'05-vision')


def flow():
    st = load('press_map') if ROOT == HERE else json.loads((HERE.parent/'press_map.json').read_text())
    fig,ax=plt.subplots(figsize=(11,5.5))
    fig.subplots_adjust(left=.01,right=.99,top=.86,bottom=.02)
    ax.set(xlim=(0,12),ylim=(0,6))
    ax.axis('off')
    ax.set_title('Automatic shot cycle')
    def node(x,y,title,desc):
        ax.add_patch(Rectangle((x-1.49,y-.71),2.98,1.42,facecolor='#f4f8fc',edgecolor=BLUE,lw=1.35))
        ax.text(x,y+.4,title,ha='center',va='center',weight='bold')
        ax.text(x,y-.18,desc,ha='center',va='center',fontsize=10.3,linespacing=1.45)
    def arrow(a,b,txt,at):
        ax.annotate('',b,a,arrowprops=dict(arrowstyle='->',lw=1.4))
        ax.text(*at,txt,ha='center',fontsize=10)
    node(1.7,5,'Off','Tags 2, 6 and 7 visible\nYaw within calibrated limits')
    node(6,5,'Parking → Rest',f"GP1 at {st['rest_us']} µs, GP0 held\nWait for a seated ball")
    node(10.3,5,'Preloading → Settling',f"GP1 to {st['preload_us']} µs, start PID\nSettle for {st['settle_ms']} ms")
    node(10.3,2.35,'Loaded / Aiming','Wait for fresh alignment\nTimeout after 4.2 s')
    node(6,2.35,'Firing → Fired',f"GP1 to {st['fire_us']} µs\nHold for {st['fire_hold_ms']} ms")
    node(1.7,2.35,'Returning',f"GP1 back to {st['rest_us']} µs\nHold GP0")
    for x,txt in [(3.85,'Arm'),(8.15,'Ball')]:
        arrow((x-.66,5),(x+.66,5),txt,(x,5.13))
    for x,txt in [(8.15,'Aligned'),(3.85,'Reset')]:
        arrow((x+.66,2.35),(x-.66,2.35),txt,(x,2.49))
    arrow((10.3,4.29),(10.3,3.06),'Settled',(10.93,3.64))
    ax.plot([1.7,1.7,6],[3.06,3.55,3.55],color='k',lw=1.4)
    arrow((6,3.55),(6,4.29),'Confirm 3 empty frames after reset',(3.85,3.73))
    ax.plot([10.3,10.3,1.7],[1.64,1.1,1.1],color='k',lw=1.4)
    arrow((1.7,1.1),(1.7,1.64),'Cancel or timeout',(6,1.23))
    ax.text(6,.38,'Ball detection requires 5 of 8 frames including the latest.  Both yaw errors must stay within ±5° for 80 ms.  Space stops PWM.',
            ha='center',fontsize=10)
    save(fig,'04-state-machine')


def graph(title):
    fig,ax=plt.subplots(figsize=(10,5.3))
    fig.subplots_adjust(left=.095,right=.975,top=.808,bottom=.16)
    fig.suptitle(title,y=.976,fontsize=14)
    return fig,ax


def legend(ax,n):
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.016),ncol=n,borderaxespad=0)


def segments(ax,x,y,style,label):
    pair=np.c_[x,y]
    pair=pair[np.isfinite(y)]
    for j,z in enumerate(np.split(pair,np.flatnonzero(np.diff(pair[:,0])>.075)+1)):
        ax.plot(*z.T,**style,label=None if j else label)


def forecasts(pilot=False):
    if pilot:
        d=load('pilot')
        m=d['report']['test']
        points=np.array(d['pred'])
        tags=np.array(d['tags'])
        q=d['report']['radius_mm']
        origin=points[0,0]
        lines=[tags,points[:,[0,2]]]
        title='Pilot recording'
        mae,base=m['model_mae_mm'],m['persistence_mae_mm']
    else:
        m=metrics['frame_test']
        v=rows('test-forecasts')
        points=np.array([[float(z[k]) for k in ('target_s','measured_mm','forecast_mm')] for z in v])
        origin=points[0,0]
        points=points[points[:,0]<=origin+6]
        q=m['radius_mm']
        tr=rows('test-traces')
        lines=[np.array([[float(z['time_s'])+delay,float(z[key])] for z in tr])
               for key,delay in [('tag_mm',0),('forecast_mm',.466)]]
        title='Moving hoop'
        mae,base=metrics['frame_paired_model_mm'],metrics['frame_paired_baseline_mm']
    fig,ax=graph(f'{title} forecast at 466 ms')
    fig.subplots_adjust(right=.706,top=.788)
    for pair,style,name in zip(lines,[dict(color='k'),dict(color=BLUE,ls='--')],['Measured','Forecast']):
        segments(ax,pair[:,0]-origin,pair[:,1],style,name)
    for j,part in enumerate(np.split(points,np.flatnonzero(np.diff(points[:,0])>.075)+1)):
        t,y,p=part.T
        t=t-origin
        ax.fill_between(t,p-q,p+q,color=BLUE,alpha=.19,label='90% interval' if not j else None)
        bad=abs(y-p)>q
        ax.scatter(t[bad],y[bad],color=RED,marker='x',s=30,zorder=4,label='Outside' if not j else None)
    for j,(grid,path) in enumerate(d['lines'] if pilot else load('interpolation')):
        ax.plot(np.array(grid)-(origin if pilot else 0),path,':',color='tab:purple',label='Interpolated' if not j else None)
    window=points[(points[:,0]-origin>1.7)&(points[:,0]-origin<2.65)]
    i=np.argmin(window[:,1])
    x,y=window[i,:2]
    ax.annotate('Reversal',(x-origin,y),(x-origin+.32,y-13),arrowprops=dict(arrowstyle='->'),fontsize=10)
    ax.set(xlim=(0,6),ylim=(-38,48),xlabel='Time from first scored target (s)',ylabel='Hoop position (mm)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=5,fontsize=9,columnspacing=.95,handlelength=1.8)
    side=fig.add_axes([.73,.18,.26,.58])
    side.axis('off')
    table=side.table(cellText=[['Baseline MAE',f'{base:.2f} mm'],['Forecast MAE',f'{mae:.2f} mm'],
                               ['Coverage',f"{m['coverage']:.2%}"],['Width',f'{2*q:.2f} mm']],
                     colLabels=['Test metric','Value'],colWidths=[.59,.41],cellLoc='right',bbox=[0,.27,1,.69],edges='horizontal')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (i,j),cell in table.get_celld().items():
        cell.set_linewidth(.55)
        cell.set_edgecolor('.6')
        cell.get_text().set_ha('left' if j==0 else 'right')
        if i==0:cell.get_text().set_weight('bold')
    side.text(.5,.12,'1,961 scored forecasts' if pilot else '4,866 scored forecasts\n4,698 paired for MAE',ha='center',fontsize=10)
    save(fig,'10-pilot-forecast' if pilot else '06-forecast')


def shots():
    test=audit[50:100]
    q=metrics['test']['radius_mm']
    fig,ax=graph('Signed hoop forecast error at firing (held-out commands)')
    x=np.arange(51,101)
    y=np.array([float(z['measured_mm'] or 'nan')-float(z['forecast_mm']) for z in test])
    ax.axhspan(-q,q,color=BLUE,alpha=.15,label=f'90% interval (±{q:.2f} mm)')
    ax.axhline(0,c='k',lw=.8)
    for side in (-q,q):
        ax.axhline(side,c=BLUE,ls='--',lw=1)
    for key,label,c,marker in [('make','Make',BLUE,'o'),('miss','Miss',RED,'X'),('empty_cup','Empty cup',ORANGE,'D')]:
        mask=[z['outcome']==key for z in test]
        ax.scatter(x[mask],y[mask],marker=marker,c=c,s=48 if key=='make' else 90,label=label,zorder=4)
    xx=x[~np.isfinite(y)]
    ax.scatter(xx,np.full(len(xx),-13),marker='|',s=110,c='.3',label='Unscored')
    ax.set(xlim=(50,101),ylim=(-14,12),xlabel='Fire command number',ylabel='Measured − forecast (mm)',xticks=[51,55,60,65,70,75,80,85,90,95,100])
    ax.text(.985,.94,'37/41 inside interval (90.24%)',ha='right',va='top',transform=ax.transAxes,
            bbox=dict(fc='white',ec='.8'),fontsize=10)
    legend(ax,5)
    save(fig,'07-fire-errors')
    fig,ax=graph('Hoop forecast error by shot outcome')
    for key,c,m in [('make',BLUE,'o'),('miss',RED,'X')]:
        pairs=np.array([(int(r['shot_id']),float(r['absolute_error_mm'])) for r in audit[:100]
                        if r['outcome']==key and r['absolute_error_mm']])
        ax.scatter(*pairs.T,c=c,marker=m,s=38 if key=='make' else 90,label=f'{key.title()} (n = {len(pairs)})',zorder=4)
        if key=='miss':
            for (x,y),(dx,dy) in zip(pairs,[(-10,7),(4,8),(6,-3),(-7,8)]):
                ax.annotate(f'#{int(x)}',(x,y),(x+dx,y+dy),color=RED,arrowprops=dict(arrowstyle='->',color=RED),fontsize=10)
    ax.set(xlim=(0,101),ylim=(-1,31),xlabel='Fire command number',ylabel='Absolute forecast error (mm)')
    ax.text(.98,.93,'93 makes / 97 shots (95.88%)\n83 shots with measured errors',
            transform=ax.transAxes,ha='right',va='top',bbox=dict(fc='white',ec='.8'),fontsize=10)
    legend(ax,2)
    save(fig,'08-shot-outcomes')


def front():
    d=load('front')
    q=metrics['test']['radius_mm']
    fig,ax=picture('front',f'Projected 90% interval for lateral hoop position at firing (±{q:.2f} mm)')
    # the front camera is parallel to the rail in image x. Scale each point
    # independently to preserve perspective at the near and far rim edges.
    l,m,r=np.array(d['outlines'])*1200/1920
    delta=(r-l)*q/(2*d['q'])
    l,r=m-delta,m+delta
    x,y=np.array(d['centers'])[1]*1200/1920
    outer=np.where((m[:,0]<x)[:,None],l,r)
    inner=np.vstack([l[l[:,0]>=x],r[r[:,0]<=x]])
    inner=inner[np.argsort(np.arctan2(inner[:,1]-inner[:,1].mean(),inner[:,0]-x))]
    def contour(v):
        return MPath(np.vstack([v,v[0]]),closed=True)
    def orientation(v):
        return np.sign(np.sum(np.diff(v[:,0])*v[:-1,1]))
    if orientation(outer)==orientation(inner):
        inner=inner[::-1]
    ax.add_patch(PathPatch(MPath.make_compound_path(contour(outer),contour(inner)),
                           fc='#56b4e9',ec='black',lw=.8,alpha=.73,label='Projected interval'))
    ax.plot(*m.T,'k--',label='Predicted inner rim',path_effects=[pe.withStroke(linewidth=3.2,foreground='white'),pe.Normal()])
    dx=(d['centers'][2][0]-d['centers'][1][0])*1200/1920*q/d['q']
    ax.errorbar(x,y,xerr=dx,fmt='ko',capsize=6,elinewidth=2,capthick=2,
                path_effects=[pe.withStroke(linewidth=4,foreground='white'),pe.Normal()])
    ax.legend(loc='upper left',framealpha=1)
    save(fig,'09-front-interval')


def pilot_region():
    d=load('regions')['joint_pixels']
    a,b,ok=np.loadtxt(DATA/'pixel-errors.csv',skiprows=1,delimiter=',').T
    t=np.linspace(0,2*np.pi,361)
    x,y=np.array(d['transform'])@np.array([np.cos(t),np.sin(t)])
    fig,ax=graph(f"Pilot camera study of joint rim error ({d['coverage']:.2%} coverage)")
    ax.plot(x,y,'k-',lw=1.2,label='Nominal 90% region')
    for mask,color,title in [(ok==1,BLUE,'Inside'),(ok==0,RED,'Outside')]:
        ax.scatter(a[mask],b[mask],s=10,alpha=.4,edgecolors='none',color=color,label=f'{title} (n = {sum(mask):,})')
    ax.set_aspect('equal',adjustable='datalim')
    ax.invert_yaxis()
    ax.set(xlabel='Horizontal error (px)',ylabel='Vertical error (px, positive down)')
    legend(ax,3)
    save(fig,'11-pilot-camera-region')


if __name__=='__main__':
    if not DATA.is_dir():
        raise SystemExit('Missing figure inputs. See backend/collection/README.md for the data directory.')
    metrics=load('metrics')
    audit=rows('shot-audit')
    with PdfPages(ROOT/'all-figures.pdf') as book, PdfPages(ROOT/'flight-results.pdf') as results:
        photos()
        forecasts()
        shots()
        front()
        forecasts(pilot=True)
        pilot_region()
