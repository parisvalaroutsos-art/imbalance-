"""Όρια τιμής XBID για κλείσιμο ανοιχτής θέσης (πρόβλεψη 4 ωρών): πώληση αν είμαι long, αγορά αν είμαι short.

E = P(short)·ISP Up + (1−P(short))·ISP Down (μεσοσταθμική αναμενόμενη τιμή imbalance), q50 = διάμεση πρόβλεψη.
Εντολή ορίου (limit) στο T: εκτελείται αν το max (πώληση) / min (αγορά) του 15λέπτου φτάσει το T (αισιόδοξο)
ή αν το VWAP το περάσει (συντηρητικό). Κέρδος έναντι imbalance: T − imb (πώληση), imb − T (αγορά).
Χρήση: python scripts/xbid_limits.py <κατάλογος με nc_frame.pkl από το ida_xbid_balanced.py>
"""
import sys
import pandas as pd, numpy as np
S=sys.argv[1]
o=pd.read_pickle(f'{S}/nc_frame.pkl')
o=o.sort_values('tau').groupby('t').tail(1)     # πιο πρόσφατη εκτέλεση 4ώρου για κάθε 15λεπτο
o=o[o.xbid_vwap.notna()].copy()
o['E']=o.ev_now+o.dam_t                         # p·Up + (1−p)·Down
print('15λεπτα',len(o))
def sell(T):   # είμαι long 1 MWh: εντολή πώλησης στο T· εκτελείται αν XBID max ≥ T
    f=o.xbid_max>=T; g=np.where(f,T-o.imbalance,0.); return f,pd.Series(g,index=o.index)
def buy(T):    # είμαι short 1 MWh: εντολή αγοράς στο T· εκτελείται αν XBID min ≤ T
    f=o.xbid_min<=T; g=np.where(f,o.imbalance-T,0.); return f,pd.Series(g,index=o.index)
def rep(name,f,g):
    gf=g[f]
    return dict(κανόνας=name,εκτέλεση=f.mean(),**{'κέρδος/εκτελ. €':gf.mean(),'επιτυχία':(gf>0).mean(),'σύνολο €/MWh θέσης':g.mean(),
                'χειρ.5% €':gf.quantile(.05),'χειρ. €':gf.min()})
R=[]
R.append(rep('ΠΩΛΗΣΗ: πάντα στο VWAP',pd.Series(True,index=o.index),o.xbid_vwap-o.imbalance))
for nm,T in [('≥ E',o.E),('≥ E+10',o.E+10),('≥ E+20',o.E+20),('≥ max(E, q50)',np.maximum(o.E,o.imb_q50)),('≥ q50',o.imb_q50),('≥ q90',o.imb_q90),('≥ ISP Up',o.pup_t),('≥ max(E, DAM)',np.maximum(o.E,o.dam_t)),('≥ max(E+10, DAM+10)',np.maximum(o.E,o.dam_t)+10)]:
    f,g=sell(T); R.append(rep('ΠΩΛΗΣΗ: '+nm,f,g))
R.append(rep('ΑΓΟΡΑ: πάντα στο VWAP',pd.Series(True,index=o.index),o.imbalance-o.xbid_vwap))
for nm,T in [('≤ E',o.E),('≤ E−10',o.E-10),('≤ E−20',o.E-20),('≤ min(E, q50)',np.minimum(o.E,o.imb_q50)),('≤ q50',o.imb_q50),('≤ q10',o.imb_q10),('≤ ISP Down',o.pdn_t),('≤ min(E, DAM)',np.minimum(o.E,o.dam_t)),('≤ min(E−10, DAM−10)',np.minimum(o.E,o.dam_t)-10)]:
    f,g=buy(T); R.append(rep('ΑΓΟΡΑ: '+nm,f,g))
pd.set_option('display.width',250)
print(pd.DataFrame(R).set_index('κανόνας').round(2).to_string())
o.to_pickle(f'{S}/lim_frame.pkl')
