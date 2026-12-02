"""Print the main report's matched-observation tables from archived records."""
from .experiments import design,summarize,historical_case
from ..exact_solver_comparison.summary import read


def fmt(v):
    if v is None: return "—"
    if v==0: return "0"
    if abs(v)<1e-12: return "&lt;1e−12"
    return f"{v:.5g}"


def report_table():
    result=[]
    plans={c.name:c for c in design()}
    for model,old,new in [
        ("swssb",("A0","I","II","I-active"),("sw_pcg","swssb_dav","swssb_exact","sw_adaptive_bond")),
        ("s120",("A0","II","EII","II-active"),("s120_pcg","s120_dav","s120_eg")),
        ("fermion",("A0","II","EII"),("fermion_pcg","fermion_dav","fermion_gal"))]:
        lines=["| Arm | Final CP | Peak CP | Density trace norm | Absolute-root error | Negative norm | Witness distance | Forbidden weight | Steps accepted / rejected |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        labels={"sw_pcg":"S-PCG","swssb_dav":"S-Davidson","swssb_exact":"S-exact",
                "sw_adaptive_bond":"S-PCG, bond 4→8","s120_pcg":"S-PCG","s120_dav":"S-Davidson",
                "s120_eg":"S-exact Galerkin","fermion_pcg":"S-PCG","fermion_dav":"S-Davidson",
                "fermion_gal":"S-Galerkin"}
        for arm in (*old,*new):
            if arm in old:
                rows=read(historical_case(model,arm))
                m=rows[-1]["metrics"]
                peak=max(r["metrics"]["cp_error"] for r in rows)
                counts=f"{len(rows)-1} / 0"
                label=arm+" (fixed)"
            else:
                m=summarize(plans[arm])
                assert m["status"]=="complete"
                peak=m["max_observed_cp"]
                counts=f"{m['accepted']} / {m['rejected']}"
                label=labels[arm]
            fields=[m["cp_error"],peak,m["density_trace_error"],m["abs_error"],
                    m["negative_norm"],m["witness_distance"],m.get("even_weight",m.get("dark_weight"))]
            lines.append("| "+" | ".join([label,*map(fmt,fields),counts])+" |")
        result.append("\n".join(lines))
    return result


if __name__=="__main__":
    print("\n\n".join(report_table()))
