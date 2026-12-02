"""Plot strict certificate histories, nonlinear fits and guarded frozen repairs."""
import gzip
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .witness_study import OUT


def records(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as f:
        return [json.loads(l) for l in f]


def strict_plot():
    fig,axes=plt.subplots(1,3,figsize=(12.4,4.4),constrained_layout=True)
    for ax,model,title,chi in zip(axes,("s120","fermion","swssb"),("S120, four spins","Coherent pump, four sites","SWSSB, six spins"),(16,16,8)):
        for backend in ("newton","anchor"):
            rows=records(OUT/'strict'/f"{model}_1e-05_{backend}_{chi}.jsonl.gz")
            ok=[r for r in rows if r['accepted']]
            failures=[r for r in rows if not r['accepted']]
            if backend=="newton":
                ax.plot([r['time'] for r in ok],[r['bound'] for r in ok],'.-',ms=3,c='#116a80',label="Augmented bound")
                ax.plot([r['time'] for r in ok],[r['metrics']['cp_error'] for r in ok],'.-',ms=3,c='#20222d',label="Augmented CP error")
            else:
                ax.plot([r['time'] for r in ok],[r['bound'] for r in ok],'.--',ms=3,c='#8d622c',label="Anchor bound")
                if failures:
                    ax.scatter([r['time'] for r in failures],[r['bound'] for r in failures],marker='x',c='#ba3d3c',s=24,label="Rejected anchor trial",zorder=4)
        ax.axhline(1e-5,c='gray',lw=.8,ls=':',label='Requested bound')
        ax.set_yscale('symlog',linthresh=1e-12)
        ax.set_ylim(bottom=0)
        if model!='swssb':
            ax.set_xscale('symlog',linthresh=1e-4)
            ax.set_xlim(left=0)
            ax.set_xticks([0,.001,.01,.1,.5],['0','.001','.01','.1','.5'])
            ax.tick_params(axis='x', labelrotation=25)
        ax.set(xlabel='Physical time',title=title)
        ax.grid(alpha=.18)
    axes[0].set_ylabel('CP error or endpoint bound')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False)
    fig.savefig(OUT/'strict_certificates.png',dpi=165)
    plt.close(fig)


def frozen_plot():
    rows=records(OUT/'adaptive_frozen_witness.jsonl')
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),constrained_layout=True)
    for ax,model,title in zip(axes,('s120','swssb'),('S120 on the failing Galerkin trajectory','SWSSB on the sector-leaking trajectory')):
        points=sorted((r for r in rows if r['model']==model and r['backend']=='exact' and r['chi_x']==r['chi_h']
                       and '_endpoint_' in r['snapshot']),key=lambda r:r['time'])
        t=[r['time'] for r in points]
        ax.plot(t,[r['fit']['fit_history'][-1] for r in points],'o-',ms=5,c='#9e5546',label='Inherited fit')
        ax.plot(t,[r['fit']['witness_distance'] for r in points],'s--',ms=4,c='#007876',label='Fit with restart')
        ax.plot(t,[r['rounded_oracle_distance'] for r in points],'^:',ms=5,c='#5866ac',label='Bond-compressed oracle')
        active=[r for r in points if r['active']['repair_accepted']]
        if active:
            ax.scatter([r['time'] for r in active],[r['fit']['witness_distance'] for r in active],
                       s=100,facecolors='none',edgecolors='black',label='Guard accepts root repair',zorder=5)
        ax.set_yscale('symlog',linthresh=1e-10)
        ax.set_ylim(bottom=0)
        if model=='s120':
            ax.set_xscale('log')
        ax.set(xlabel='Frozen candidate time',title=title)
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Witness distance (Frobenius norm)')
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
    fig.savefig(OUT/'witness_restarts.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    strict_plot()
    frozen_plot()
