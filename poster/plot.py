"""Poster figure for the rail forecast audit."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from backend.hoop_follow import CamCycle

NAVY,TEAL,ICE,RED,GRAY='#132d47','#007c79','#92dfd5','#bd382a','#425b72'


BRIDGE = '#8054b4'


def bridges(t, mm, report):
    """Offline display only. Fit local cam phase using both sides of a short gap."""
    cfg = report['prediction']
    cycle = CamCycle(cfg['period_s'])
    for i in np.flatnonzero(np.diff(t) > report['max_gap_s']):
        left, right = t[i:i+2]
        if right-left > .30:
            continue
        window = (t >= left-.55) & (t <= right+.55)
        if min(sum(window[:i+1]),sum(window[i+1:])) < 5:
            continue
        times = t[window]
        errors = cycle.phase_errors(times,mm[window]/1000)
        if errors.min() > cfg['max_fit_error_m']:
            continue
        grid = np.linspace(left,right,101)
        phases = cycle.phases[errors <= errors.min()+.0002]
        # Use HoopFollow's phase criterion. A small timing difference during
        # the fast return can span many mm even on the same cam branch.
        phase = cycle.phases[errors.argmin()]
        period = cycle.times[-1]
        if np.max(abs((phases-phase+period/2) % period-period/2)) > .04:
            continue
        curve = 1000*cycle.offset(phase+(grid-times[-1]))
        # Match both observed endpoints without replacing the cam's fast return.
        residual = mm[i:i+2]-curve[[0,-1]]
        if np.max(abs(residual)) <= 1000*cfg['max_fit_error_m']:
            yield grid,curve+np.interp(grid,[left,right],residual)


def plot(a, report, out, tag_t, tag_mm):
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':NAVY,
                         'axes.labelcolor':NAVY,'xtick.color':GRAY,'ytick.color':GRAY})
    q=report['radius_mm']
    s=report['test']
    fig=plt.figure(figsize=(14,5.6))
    fig.text(.064,.902,f"Hoop position forecast   /   {report['prediction']['horizon_s']*1000:.0f} ms ahead",fontsize=22,weight='bold')
    ax=fig.add_axes([.065,.19,.585,.55])
    # First six seconds of scorable predictions, with reconstructions separate from scoring.
    end=a[0,1]+6
    x=a[a[:,1]<=end]
    # Retain direct tag observations even when no forecast was scored.
    visible = (tag_t >= x[0,1]-.04) & (tag_t <= end+.04)
    tags = np.column_stack([tag_t[visible],tag_mm[visible]])
    for part in np.split(tags,np.flatnonzero(np.diff(tags[:,0])>report['max_gap_s'])+1):
        ax.plot(*part.T,color=NAVY,lw=2.1)
    for t,mm in [(tags[:,0],tags[:,1]),(x[:,1],x[:,4])]:
        for grid,curve in bridges(t,mm,report):
            ax.plot(grid,curve,color=BRIDGE,lw=2,ls=(0,(1,2)),dash_capstyle='round')
    for part in np.split(x, np.flatnonzero(np.diff(x[:,1])>report['max_gap_s'])+1):
        _,t,_,y,p=part.T
        ax.fill_between(t,p-q,p+q,color=ICE,alpha=.85)
        ax.plot(t,p,color=TEAL,lw=1.8,ls='--')
        bad=np.abs(y-p)>q
        ax.scatter(t[bad],y[bad],marker='x',s=32,color=RED,zorder=4,lw=1.8)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dde7ed')
    ax.tick_params(length=0,pad=6,labelsize=11)
    ax.set_ylabel('Rail position (mm)',fontsize=12)
    ax.set_xlabel('Arrival time in test recording (s)',fontsize=12,labelpad=8)
    ax.set_xlim(x[0,1]-.03,end+.03)
    ax.set_ylim(x[:,3].min()-6,x[:,3].max()+14)
    # Require a visible change of direction on both sides of the turning point.
    candidates=[]
    for part in np.split(x, np.flatnonzero(np.diff(x[:,1])>report['max_gap_s'])+1):
        for t,y in part[:,[1,3]]:
            before,after=np.interp([t-.12,t+.12],part[:,1],part[:,3])
            if (before-y)*(after-y)>0:
                candidates.append((min(abs(before-y),abs(after-y)),t,y))
    if candidates and max(candidates)[0]>1:
        _,target,y=max(candidates)
        ax.annotate('Reversal',xy=(target,y-1),xytext=(target-.65,y-12),
                    fontsize=12,weight='bold',arrowprops=dict(arrowstyle='->',color=NAVY))
    handles=[Line2D([],[],color=NAVY,lw=2,label='Tag'),Line2D([],[],color=TEAL,ls='--',lw=2,label='Forecast'),
             Line2D([],[],color=BRIDGE,lw=2.5,ls=':',label='Cam interpolation'),Patch(color=ICE,label='90% conformal band'),Line2D([],[],color=RED,marker='x',ls='',label='Miss',mew=2)]
    ax.legend(handles=handles,ncol=5,loc='lower left',bbox_to_anchor=(-.015,1.02),fontsize=10.5,frameon=False,columnspacing=.95)
    box=fig.add_axes([.685,.146,.29,.695])
    box.set_facecolor('#eff5f8')
    box.set(xticks=[],yticks=[],xlim=(0,1),ylim=(0,1))
    box.spines[:].set_visible(False)
    box.text(.055,.89,'Held-out recording',fontsize=16,weight='bold')
    box.text(.055,.795,f"{s['n']:,} forecasts   /   {s['misses']} misses",fontsize=12,color=GRAY)
    for j,(name,val) in enumerate([('Baseline MAE',f"{s['persistence_mae_mm']:.2f} mm"),('Forecast MAE',f"{s['model_mae_mm']:.2f} mm"),
                                    ('Coverage',f"{s['coverage']:.2%}"),('Interval width',f"{s['width_mm']:.2f} mm")]):
        y=.62-.152*j
        box.plot([.055,.945],[y+.102]*2,color='#cfdee6')
        box.text(.055,y,name,fontsize=13)
        box.text(.945,y,val,fontsize=14,weight='bold',ha='right',color=TEAL if j==1 else NAVY)
    fig.text(.065,.029,'Dotted segments use the measured cam cycle to bridge gaps. Only scored forecasts contribute to the band and full-run metrics.',fontsize=11,color=GRAY)
    for ext in ('pdf','png'):
        fig.savefig(out/f'06-forecast.{ext}',dpi=240)
    plt.close(fig)
