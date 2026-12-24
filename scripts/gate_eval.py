"""One-shot test of the ancestor gate fixed on netPilot1: a recon/lateral alert is dropped when the process is known
and none of its 8 ancestors made an outbound connection (anc == 0). Writes v9g dumps so eval_net.py can score them."""
import pandas as pd,numpy as np
for r in ("netPilot1","netTest1","netTest2"):
    for x in ("span","erspan"):
        d=pd.read_csv(f"ent/results/chainMoE_v9.{r}_{x}.scores.csv.gz",low_memory=False)
        d["FLOW_START"]=d["FLOW_START"].map("{:.3f}".format)
        a=np.load(f"ent/anc8/{r}_{x}.npy"); assert len(a)==len(d)
        k=d.flag.astype(bool)&d.pred_family.isin(["recon_scan","lateral_movement"])&(a==0)
        d.loc[k,"flag"]=False; d.loc[k,"pred_family"]="benign"
        d.to_csv(f"ent/results/chainMoE_v9g.{r}_{x}.scores.csv.gz",index=False)
