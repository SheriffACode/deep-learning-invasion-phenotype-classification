"""Check the image labels and compare the original eight training runs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main(out):
    labels = pd.read_csv("data/labeled_image_paths.csv")
    sample = pd.read_csv("data/examples.csv")
    if labels.isna().any().any() or not labels.filename.is_unique:
        raise ValueError("Each image needs a unique path and a class")
    assert set(labels.label)==set(sample.label) and len(sample)==4
    counts = labels.label.value_counts().rename_axis("phenotype").reset_index(name="images")
    counts["percent"] = 100*counts.images/counts.images.sum()
    counts.to_csv(out/"class_counts.csv",index=False)
    scores = pd.read_csv("data/optimizer_runs.csv")
    assert len(scores)==8 and scores.validation_accuracy.between(0,1).all()
    scores.sort_values("validation_accuracy",ascending=False).to_csv(out/"ranking.csv",index=False)
    fig,axs=plt.subplots(2,2,figsize=(10,6.7))
    for ax,row in zip(axs.flat,sample.itertuples()):
        a=plt.imread(Path("data")/row.filename)
        ax.imshow(a)
        ax.set_title(row.label,loc="left",color="#173450",weight="bold")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out/"examples.png",dpi=145)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11.6,4.5))
    for ax,lab,values,title in [
        (axs[0],counts.phenotype,counts.percent,"Share of 15,771 labels"),
        (axs[1],scores.activation+" / "+scores.optimizer,scores.validation_accuracy*100,"Final validation accuracy")
    ]:
        bars=ax.barh(lab,values,color=["#0b746e"]+["#456586"]*(len(lab)-1),height=.64)
        ax.bar_label(bars,fmt="%.2f%%",padding=3,fontsize=9)
        ax.set_xlim(0,118)
        ax.set_xticks([0,25,50,75,100])
        ax.set_title(title,loc="left",weight="bold",color="#173450")
        ax.invert_yaxis()
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.tight_layout(w_pad=2)
    fig.savefig(out/"comparison.png",dpi=115)
    plt.close(fig)
    print(counts.to_string(index=False))
