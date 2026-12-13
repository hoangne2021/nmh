"""Create descriptive charts after evaluation. Optional dependency: matplotlib."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_curve, roc_auc_score

out=Path(__file__).resolve().parents[1]/'artifacts'
df=load_breast_cancer(as_frame=True).frame
t=pd.read_csv(out/'holdout.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.right':False,
    'axes.spines.top':False,'axes.edgecolor':'#b7c4c8','text.color':'#183440'})
def make():
    f,ax=plt.subplots(1,2,figsize=(10,3.55),layout='constrained')
    for a in ax:
        a.grid(axis='y',alpha=.23)
        a.set_axisbelow(True)
    return f,ax
colors=['#b73755','#008578']
labels=['Ác tính','Lành tính']
f,(a,b)=make()
for i in [1,0]:
    part=df[df.target==i]
    a.scatter(part['mean radius'],part['mean texture'],color=colors[i],alpha=.57,s=14,label=labels[i])
    b.hist(part['mean radius'],bins=np.arange(6,30,1),color=colors[i],label=labels[i],alpha=.75)
a.set(xlabel='Bán kính trung bình',ylabel='Kết cấu trung bình')
b.set(xlabel='Bán kính trung bình',ylabel='Số mẫu')
for ax in (a,b): ax.legend(frameon=False,fontsize=10,loc='upper right')
f.savefig(out/'features.png',dpi=180)
f,(a,b)=make()
truth=t.actual==0
fp,tp,_=roc_curve(truth,t.p_malignant)
a.plot(fp,tp,color=colors[1],lw=2.8,label='AUC = %.4f'%roc_auc_score(truth,t.p_malignant))
a.plot([0,1],[0,1],color='#aababb',ls='--')
a.set(xlabel='Tỷ lệ dương tính giả',ylabel='Độ nhạy')
a.legend(frameon=False,loc='lower right')
for i in [0,1]:
    b.hist(t.loc[t.actual==i,'p_malignant'],bins=np.linspace(0,1,11),color=colors[i],alpha=.8,label=labels[i])
b.set(xlabel='Xác suất ác tính ước lượng',ylabel='Số mẫu')
b.legend(frameon=False,loc='upper center')
f.savefig(out/'roc.png',dpi=180)
