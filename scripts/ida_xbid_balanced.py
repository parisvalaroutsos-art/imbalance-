"""Ισοσκελισμένος προμηθευτής: πότε/πού να αγοράσει, με μεσοσταθμική τιμή
EV = P(short)·ISP Price Up + P(long)·ISP Price Down − DAM.

Θέση έως ±10% του φορτίου ανοίγει σε IDA1 (μετά τη DAM), IDA2 (μετά το ISP1), IDA3 (μετά το ISP2, ώρες 12–24)
και κλείνει στο XBID (τέλος: ισοσκελισμένος, χωρίς έκθεση στο imbalance). Επίσης αξιολόγηση της πρόβλεψης 4 ωρών
(EV με P(short) του μοντέλου πραγματικού χρόνου και τις τιμές Up/Down του τελευταίου ISP).

Χρήση (μετά τα backtest_stage.py pre_dam/isp1/isp2 και backtest_nowcast.py στον ίδιο κατάλογο):
  PYTHONPATH=. python scripts/ida_xbid_balanced.py <κατάλογος backtest>
"""
import sys
import pandas as pd, numpy as np
B=sys.argv[1]; TZ='Europe/Berlin'
def rd(f,**k):
    d=pd.read_csv(f,index_col=0,**k); d.index=pd.to_datetime(d.index,utc=True); return d
a=rd('data/admie.csv',usecols=['timestamp','imbalance','pup_isp1','pdn_isp1','pup_isp2','pdn_isp2','pup_isp3','pdn_isp3'])
p=rd('data/prices.csv'); x=rd('data/xbid.csv')
st={s:rd(f'{B}/bt_{s}.csv') for s in ('pre_dam','isp1','isp2')}
d=p.join(a).join(x)
d=d.loc[d.index.intersection(st['isp2'].index)]
d=d[d.imbalance.notna()&d.dam.notna()&(d.index<'2026-11-16')]
lastpup=a.pup_isp2.combine_first(a.pup_isp1); lastpdn=a.pdn_isp2.combine_first(a.pdn_isp1)
# P1 (13:00 D-1): ISP της ίδιας ώρας της προηγούμενης μέρας (γνωστό)
d['pup0']=lastpup.shift(96).reindex(d.index); d['pdn0']=lastpdn.shift(96).reindex(d.index)
pu={s:(1-st[s].p_imb_lt_dam).reindex(d.index) for s in st}
d['ev1']=pu['pre_dam']*d.pup0+(1-pu['pre_dam'])*d.pdn0-d.dam
d['ev2']=pu['isp1']*d.pup_isp1+(1-pu['isp1'])*d.pdn_isp1-d.dam
d['ev3']=pu['isp2']*d.pup_isp2+(1-pu['isp2'])*d.pdn_isp2-d.dam
for s,c in [('pre_dam','ev1'),('isp1','ev2'),('isp2','ev3')]:
    ok=d[c].notna()
    acc_ev=(np.sign(d[c])==np.sign(d.imbalance-d.dam))[ok].mean()
    acc_p=((pu[s]>0.5)==(d.imbalance>d.dam))[ok].mean()
    print(f"{s}: σωστή κατεύθυνση imb−DAM: EV {acc_ev:.3f}, p_up {acc_p:.3f}; P(EV>0)={(d[c]>0)[ok].mean():.2f}; corr(EV, imb−DAM)={d[c].corr(d.imbalance-d.dam):.3f}")
# does EV predict XBID − opening price?
for c,o in [('ev1','ida1'),('ev2','ida2'),('ev3','ida3')]:
    y=d.xbid_vwap-d[o]; ok=d[c].notna()&y.notna()
    q=pd.qcut(d[c][ok],5)
    print(c,'→ XBID−',o,'corr %.3f'%d[c][ok].corr(y[ok]))
    print(pd.DataFrame({'mean XBID−open':y[ok].groupby(q).mean(),'P(>0)':(y[ok]>0).groupby(q).mean(),'mean imb−open':(d.imbalance-d[o])[ok].groupby(q).mean()}).round(2).to_string())
d.to_pickle(f'{B}/ev_frame.pkl')

# ---------------- ισοσκελισμένες στρατηγικές
TZ='Europe/Berlin'; FEE=0.10; K=100*0.25  # € για 100 MW
d=pd.read_pickle(f'{B}/ev_frame.pkl')
h=d.index.tz_convert(TZ).hour
def close_price(delta, mode):
    if mode=='vwap': return d.xbid_vwap
    w={'q25':0.25,'adverse':0.5}[mode]   # μέρος της απόστασης VWAP→max (αγορά) ή VWAP→min (πώληση)
    return pd.Series(np.where(delta>0, d.xbid_vwap+w*(d.xbid_max-d.xbid_vwap), d.xbid_vwap-w*(d.xbid_vwap-d.xbid_min)),index=d.index)
def run(steps, mode):
    """steps: [(στόχος x, τιμή αγοράς)], στο τέλος κλείσιμο στο XBID (x=0)."""
    x=pd.Series(0.0,index=d.index); pl=pd.Series(0.0,index=d.index); vol=pd.Series(0.0,index=d.index)
    for tgt,price in steps:
        ok=tgt.notna()&price.notna(); new=x.where(~ok,tgt); dl=new-x
        pl-= (dl*price).fillna(0)+dl.abs()*FEE; vol+=dl.abs(); x=new
    ok=d.xbid_vwap.notna(); dl=-x.where(ok,0)
    pl-= (dl*close_price(-x,mode)).fillna(0)+dl.abs()*FEE; vol+=dl.abs()
    # όπου δεν υπάρχει XBID η θέση κλείνει στο imbalance (σπάνιο)
    pl-= (-x.where(~ok,0)*d.imbalance).fillna(0)
    return pl,vol
def summ(pl,vol):
    loc=pl.index.tz_convert(TZ); day=pl.groupby(loc.normalize()).sum(); mon=pl.groupby(loc.strftime('%m')).sum()
    return {'€/MWh φορτίου':pl.mean(),'χιλ.€/έτος (100MW)':pl.sum()*K*365/day.size/1e3,'χειρ. μέρα €':day.min()*K,
            'κερδ. μήνες':f"{(mon>0).sum()}/{len(mon)}",'max DD €':((day.cumsum()-day.cumsum().cummax()).min())*K,'όγκος %':vol.mean()*100}
CAP=0.10
def sz(ev,t1,t2,allow_short=True):
    s=np.where(ev>=t2,1,np.where(ev>=t1,.5,0.))
    if allow_short: s=s-np.where(ev<=-t2,1,np.where(ev<=-t1,.5,0.))
    return pd.Series(s*CAP,index=d.index).where(ev.notna())
pu1,pu2,pu3=[(1-pd.read_csv(f'{B}/bt_{s}.csv',index_col=0).p_imb_lt_dam).set_axis(pd.to_datetime(pd.read_csv(f'{B}/bt_{s}.csv',index_col=0,usecols=[0]).index,utc=True)).reindex(d.index) for s in ('pre_dam','isp1','isp2')]
ida3=d.ida3.where(h>=12)
rows=[]
const=pd.Series(CAP,index=d.index)
S={
 'Χωρίς μοντέλο: πάντα +10% στην IDA1, κλείσιμο XBID':[(const,d.ida1)],
 'Χωρίς μοντέλο: πάντα +10% στην IDA2, κλείσιμο XBID':[(const,d.ida2)],
 'EV P1 (IDA1) ±, κατώφλια 10/40':[(sz(d.ev1,10,40),d.ida1)],
 'EV P1 (IDA1) μόνο long 10/40':[(sz(d.ev1,10,40,False),d.ida1)],
 'EV P2 (IDA2) ±, 10/40':[(sz(d.ev2,10,40),d.ida2)],
 'EV P2 (IDA2) μόνο long 10/40':[(sz(d.ev2,10,40,False),d.ida2)],
 'EV P3 (IDA3, 12–24) μόνο long 10/40':[(sz(d.ev3,10,40,False).where(h>=12),ida3)],
 'EV P1→P2→P3 μόνο long 10/40':[(sz(d.ev1,10,40,False),d.ida1),(sz(d.ev2,10,40,False),d.ida2),(sz(d.ev3,10,40,False).where(h>=12),ida3)],
 'EV P1→P2→P3 μόνο long 0/30':[(sz(d.ev1,0,30,False),d.ida1),(sz(d.ev2,0,30,False),d.ida2),(sz(d.ev3,0,30,False).where(h>=12),ida3)],
 'p_up P1→P2→P3 μόνο long (≥60%:5%, ≥70%:10%)':[(pd.Series(np.where(pu>=.7,CAP,np.where(pu>=.6,CAP/2,0)),index=d.index),pr) for pu,pr in ((pu1,d.ida1),(pu2,d.ida2))]+[(pd.Series(np.where(pu3>=.7,CAP,np.where(pu3>=.6,CAP/2,0)),index=d.index).where(h>=12),ida3)],
}
for k,stp in S.items():
    for mode in ('vwap','q25','adverse'):
        pl,vol=run(stp,mode); rows.append({'σενάριο':k,'εκτέλεση XBID':mode,**summ(pl,vol)})
t=pd.DataFrame(rows).set_index(['σενάριο','εκτέλεση XBID']); pd.set_option('display.width',250)
print(t.round(2).to_string())
print()
rows=[]
for t1,t2 in [(20,60),(40,80),(60,120),(100,200)]:
    stp=[(sz(d.ev1,t1,t2,False),d.ida1),(sz(d.ev2,t1,t2,False),d.ida2),(sz(d.ev3,t1,t2,False).where(h>=12),ida3)]
    for mode in ('vwap','q25','adverse'):
        pl,vol=run(stp,mode); rows.append({'κατώφλια':f'{t1}/{t2}','εκτέλεση':mode,**summ(pl,vol)})
print(pd.DataFrame(rows).set_index(['κατώφλια','εκτέλεση']).round(2).to_string())

# ---------------- πρόβλεψη 4 ωρών
o=pd.read_csv(f'{B}/bt_nowcast.csv',parse_dates=['tau','t'])
o=o[o.imbalance.notna()&o.pup_t.notna()]
x=pd.read_csv('data/xbid.csv',index_col=0); x.index=pd.to_datetime(x.index,utc=True)
o=o.join(x,on='t')
d=pd.read_pickle(f'{B}/ev_frame.pkl')
o['ev3']=d.ev3.reindex(o.t).values
o['ev_now']=o.p_short*o.pup_t+(1-o.p_short)*o.pdn_t-o.dam_t
o['hr']=o.k//4+1
o['sp']=o.imbalance-o.dam_t
print('γραμμές',len(o),o.t.min(),o.t.max())
g=o.groupby('hr')
print(pd.DataFrame({'κατεύθ. p_short':g.apply(lambda z:((z.p_short>.5)==(z.sp>0)).mean()),
  'κατεύθ. EV':g.apply(lambda z:(np.sign(z.ev_now)==np.sign(z.sp)).mean()),
  'corr EV,imb−DAM':g.apply(lambda z:z.ev_now.corr(z.sp)),
  'corr EV στάδιο ISP2':g.apply(lambda z:z.ev3.corr(z.sp)),
  'corr EV, imb−XBID':g.apply(lambda z:(z.ev_now+z.dam_t-z.xbid_vwap).corr(z.imbalance-z.xbid_vwap)),
}).round(3).to_string())
# ποσοστημόρια: EV_now − (XBID−DAM) = αναμενόμενο imb − XBID
o['edge']=o.ev_now+o.dam_t-o.xbid_vwap
q=pd.qcut(o.edge,5)
print(pd.DataFrame({'μέσο imb−XBID':(o.imbalance-o.xbid_vwap).groupby(q).mean(),'P(imb>XBID)':(o.imbalance>o.xbid_vwap).groupby(q).mean(),'n':q.value_counts()}).round(2).to_string())
o.to_pickle(f'{B}/nc_frame.pkl')
