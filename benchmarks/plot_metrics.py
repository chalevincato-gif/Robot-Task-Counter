"""Render documented historical aggregate results; requires matplotlib."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path(__file__).with_name("comparison.png"))
    args = p.parse_args()
    with Path(__file__).with_name("model_comparison.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    metrics = ["precision","recall","f1"]
    names = ["Precision","Recall","Event F1"]
    labels = ["Vision","State","Gated fusion"]
    colors = ["#4e81b8","#17987c","#c68c45"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig, axs = plt.subplots(1,2,figsize=(11,4.1),gridspec_kw={"width_ratios":[1.75,1]})
    x=np.arange(3); width=.23
    for i,(r,l,c) in enumerate(zip(rows,labels,colors)):
        bars=axs[0].bar(x+(i-1)*width,[float(r[k])*100 for k in metrics],width,label=l,color=c)
        axs[0].bar_label(bars,fmt="%.0f",padding=3,fontsize=10)
    axs[0].set_xticks(x,names)
    axs[0].set_ylim(0,100); axs[0].set_ylabel("Score (%)")
    axs[0].set_title("Event detection",loc="left",fontweight="bold")
    axs[0].legend(loc="upper center",frameon=False,ncol=3,fontsize=9)
    bars=axs[1].bar(labels,[float(r["count_mae"]) for r in rows],color=colors,width=.63)
    axs[1].bar_label(bars,fmt="%.2f",padding=3)
    axs[1].set_ylim(0,4.1); axs[1].set_ylabel("Count MAE (events)")
    axs[1].set_title("Count estimation · lower is better",loc="left",fontweight="bold",fontsize=10.5)
    axs[1].tick_params(axis="x",labelsize=9)
    for ax in axs:
        ax.grid(axis="y",alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Multimodal task-completion benchmark",x=.06,ha="left",fontsize=17,fontweight="bold")
    fig.text(.06,.02,"Internal validation · 5 recordings · 26 reference events · historical results",color="#555",fontsize=10)
    fig.tight_layout(rect=[0,.07,1,.91])
    fig.savefig(args.output,dpi=160,bbox_inches="tight",facecolor="white")

if __name__=="__main__":
    main()
