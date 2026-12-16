"""Display supplied enrichment results. These views perform no differential test."""
import argparse
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import P, style, save

C = P["palette"]
LIGHT, DARK = "Light dominant", "Dark dominant"


def logq(x):
    q = pd.to_numeric(x).to_numpy(dtype=float)
    if not np.isfinite(q).all() or np.any((q <= 0) | (q > 1)):
        raise ValueError("Expected finite adjusted P values in (0,1].")
    return -np.log10(q)


def scatter(df):
    x, y = logq(df["q_query_"+DARK]), logq(df["q_query_"+LIGHT])
    fig, ax = plt.subplots(figsize=(4.3,4.3))
    lim = max(x.max(),y.max(),1)*1.04
    ax.plot([0,lim], [0,lim], "--", lw=1, color=C["gray_dark"], zorder=0)
    for j,ct in enumerate(df.cell_type.unique()):
        keep = (df.cell_type == ct).to_numpy()
        ax.scatter(x[keep],y[keep], s=19, alpha=.72, color=P["cell_type"]["CT"+str(j%8+1)],
                   marker="os^DvP<X"[j%8], linewidth=.35, edgecolor="white", label=ct)
    ax.set(xlim=(-.025*lim,lim),ylim=(-.025*lim,lim),aspect="equal",
           xlabel=r"Dark dominant  $-\log_{10}(q)$",ylabel=r"Light dominant  $-\log_{10}(q)$")
    ax.legend(bbox_to_anchor=(1.02,1),loc="upper left")
    ax.spines[["right","top"]].set_visible(False)
    return fig


def atlas(df):
    if not set(df["mode"]).issubset({LIGHT,DARK}):
        raise ValueError("Use Light dominant and Dark dominant as mode names.")
    if df.duplicated(["term_name","cell_type","mode"]).any():
        raise ValueError("Include a unique term label per cell type and mode.")
    terms=list(df.term_name.unique())
    cells=list(df.cell_type.unique())
    q=logq(df.q_query)
    if len(terms)>45:
        raise ValueError("Supply at most 45 terms per panel.")
    labels=[textwrap.fill(str(t).strip(),width=41) for t in terms]
    fig,ax=plt.subplots(figsize=(max(len(cells)*1.32,3.3), max(3.2, len(terms)*.43)))
    ax.set_facecolor("#F7F9FB")
    for j in range(len(cells)):
        if j%2==0:
            ax.axvspan(j-.5,j+.5,color="#ECF0F3",zorder=0)
    mx=max(1., float(q.max()))
    for mode,dx,color,shape in [(LIGHT,-.19,C["C2"],"o"),(DARK,.19,C["C5"],"s")]:
        found=df["mode"].eq(mode).to_numpy()
        sub=df[found]
        x=[cells.index(ct)+dx for ct in sub.cell_type]
        y=[terms.index(term) for term in sub.term_name]
        ax.scatter(x,y,s=q[found]/mx*195,c=color,marker=shape,edgecolor="#3C5366",linewidth=.5)
        ax.scatter([],[],s=45,label=mode,color=color,marker=shape,edgecolor="#3C5366",linewidth=.5)
        flat=q[found]==0
        if flat.any():
            ax.scatter(np.array(x)[flat], np.array(y)[flat], s=12, marker="x", color="#646F77", lw=.8)
    if (q==0).any():
        ax.scatter([],[],s=15,marker="x",color="#646F77",lw=.8,label="q = 1")
    ax.set(xticks=np.arange(len(cells)), xticklabels=cells, yticks=np.arange(len(terms)),
           yticklabels=labels,xlim=(-.5,len(cells)-.5),ylim=(len(terms)-.5,-.5))
    ax.tick_params(axis="x",labelrotation=25)
    for t in ax.get_xticklabels(): t.set_ha("right")
    ax.tick_params(axis="both",length=0)
    ax.spines[:].set_visible(False)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(.91, .88), labelspacing=1.1)
    refs=[mx*.25,mx*.5,mx]
    handles=[ax.scatter([],[],s=195*v/mx,facecolor="white",edgecolor="#435563") for v in refs]
    ax.legend(handles,[f"{v:.2g}" for v in refs],title=r"$-\log_{10}(q)$",loc="lower left",
              bbox_to_anchor=(1.01,0),labelspacing=1.2)
    return fig


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind",choices=["atlas","scatter"])
    cli.add_argument("input")
    cli.add_argument("output")
    args=cli.parse_args()
    data=pd.read_csv(args.input)
    if data.empty or data.cell_type.isna().any():
        cli.error("Supply scores and a cell type for each row.")
    with style():
        save(atlas(data) if args.kind=="atlas" else scatter(data), args.output,args.input)
