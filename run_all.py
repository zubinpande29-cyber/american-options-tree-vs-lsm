import numpy as np, pandas as pd, json, time, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from options_lib import *
warnings.filterwarnings("ignore")
R = {}
S0, K0, T0, r0, s0 = 100., 100., 1.0, 0.04, 0.30

# (1) convergence
Ns = [10, 20, 25, 50, 51, 100, 101, 200, 201, 500, 501, 1000, 2000]
rows = []
for cp in ["call", "put"]:
    ref = bs(S0, K0, T0, r0, s0, 0, cp)
    for N in Ns:
        p = crr(S0, K0, T0, r0, s0, N, 0, cp)["price"]
        rows.append(dict(cp=cp, N=N, tree=p, bs=ref, err=p - ref))
conv = pd.DataFrame(rows); conv.to_csv("convergence_table.csv", index=False)
print(conv.to_string())
# oscillation on off-the-money strike, N 20..80
osc = []
for K in [100, 110]:
    for N in range(20, 81):
        osc.append(dict(K=K, N=N, err=crr(S0, K, T0, r0, s0, N, 0, "call")["price"] - bs(S0, K, T0, r0, s0, 0, "call")))
osc = pd.DataFrame(osc)
# order of convergence: slope of |err| vs N using N=50..2000 odd/even average
big = [100, 200, 400, 800, 1600, 3200]
errs = [abs(crr(S0, K0, T0, r0, s0, N, 0, "put")["price"] - bs(S0, K0, T0, r0, s0, 0, "put")) for N in big]
slope = np.polyfit(np.log(big), np.log(errs), 1)[0]
R["conv_slope_loglog_ATM_put"] = slope
R["conv_err_N50_call"] = float(conv[(conv.cp=="call")&(conv.N==50)].err.iloc[0])
R["conv_err_N51_call"] = float(conv[(conv.cp=="call")&(conv.N==51)].err.iloc[0])
R["conv_err_N2000_call"] = float(conv[(conv.cp=="call")&(conv.N==2000)].err.iloc[0])
R["conv_err_N2000_put"] = float(conv[(conv.cp=="put")&(conv.N==2000)].err.iloc[0])

# (2) premium grid
NT = 1000
rows = []
for K in [80, 90, 100, 110, 120]:
    for r in [0.0, 0.01, 0.03, 0.05]:
        for s in [0.2, 0.3, 0.4]:
            for T in [0.5, 1.0, 2.0]:
                a = crr(S0, K, T, r, s, NT, 0, "put", True)["price"]
                e = crr(S0, K, T, r, s, NT, 0, "put", False)["price"]
                rows.append(dict(K=K, r=r, sigma=s, T=T, american=a, european=e, premium=a - e, rel=(a - e)/e))
prem = pd.DataFrame(rows); prem.to_csv("early_exercise_premium_grid.csv", index=False)
R["prem_r0_all_zero"] = float(prem[prem.r == 0].premium.abs().max())
R["prem_max"] = prem.loc[prem.premium.idxmax()].to_dict()
R["prem_min_r_gt0"] = float(prem[prem.r > 0].premium.min())
R["prem_mean_by_r"] = prem.groupby("r").premium.mean().to_dict()
R["prem_mean_by_K"] = prem.groupby("K").premium.mean().to_dict()
R["prem_mean_by_sigma"] = prem.groupby("sigma").premium.mean().to_dict()
R["prem_mean_by_T"] = prem.groupby("T").premium.mean().to_dict()
ref_a = crr(S0, K0, T0, r0, s0, 2000, 0, "put", True)["price"]
ref_e = crr(S0, K0, T0, r0, s0, 2000, 0, "put", False)["price"]
R["base_put_american_tree2000"] = ref_a; R["base_put_euro_tree2000"] = ref_e; R["base_put_bs"] = bs(S0,K0,T0,r0,s0,0,"put")
print(prem.groupby("r").premium.mean(), R["prem_max"])

# boundary from tree
tb = crr(S0, K0, T0, r0, s0, 1000, 0, "put", True, True)["boundary"]

# (3) LSM
paths = [10000, 20000, 50000, 100000, 200000]
rows = []
for deg in [2, 3]:
    for n in paths:
        ps = []
        for seed in range(5):
            p, se, _ = lsm_put(S0, K0, T0, r0, s0, n, 50, deg, 0, seed)
            ps.append((p, se))
        ps = np.array(ps)
        rows.append(dict(degree=deg, paths=n, lsm_mean=ps[:,0].mean(), se_mean=ps[:,1].mean(),
                         seed_sd=ps[:,0].std(ddof=1), bias_vs_tree=ps[:,0].mean() - ref_a))
lsm = pd.DataFrame(rows); lsm.to_csv("lsm_vs_tree.csv", index=False)
print(lsm.to_string())
# time & boundary
t0 = time.time(); p, se, lb = lsm_put(S0, K0, T0, r0, s0, 200000, 50, 3, 0, 1, True); R["lsm_200k_time_s"] = time.time()-t0
t0 = time.time(); crr(S0, K0, T0, r0, s0, 2000, 0, "put", True); R["tree2000_time_s"] = time.time()-t0
# antithetic variance reduction: compare vs non-antithetic via independent-half
def lsm_plain(n, seed):
    rng = np.random.default_rng(seed); ns = 50; dt = T0/ns
    Z = rng.standard_normal((n, ns))
    X = np.exp(np.log(S0) + np.cumsum((r0-0.5*s0**2)*dt + s0*np.sqrt(dt)*Z, axis=1))
    cash = np.maximum(K0 - X[:,-1], 0)
    for t in range(ns-2, -1, -1):
        cash *= np.exp(-r0*dt); ex = K0 - X[:,t]; itm = ex > 0
        c = np.polyval(np.polyfit(X[itm,t]/K0, cash[itm], 2), X[itm,t]/K0)
        idx = np.where(itm)[0][ex[itm] > c]; cash[idx] = ex[idx]
    pv = cash*np.exp(-r0*dt); return pv.mean(), pv.std(ddof=1)/np.sqrt(n)
pl = np.array([lsm_plain(50000, s) for s in range(5)]); an = [lsm_put(S0,K0,T0,r0,s0,50000,50,2,0,s)[1] for s in range(5)]
R["se_plain_50k"] = pl[:,1].mean(); R["se_antithetic_50k"] = float(np.mean(an))
R["lsm_200k_deg3_price"] = p; R["lsm_200k_deg3_se"] = se
# boundary compare
tt, tv = tb; lt, lv = lb
m = ~np.isnan(tv)
interp = np.interp(lt, tt[m], tv[m]); ok = ~np.isnan(lv) & (lt < 0.9*T0)
R["boundary_mean_abs_diff_t_lt_0.9T"] = float(np.nanmean(np.abs(interp[ok] - lv[ok])))
R["boundary_tree_at_t0.5"] = float(np.interp(0.5, tt[m], tv[m])); R["boundary_lsm_at_t0.5"] = float(np.interp(0.5, lt[ok], lv[ok]))
R["boundary_tree_at_t0.9"] = float(np.interp(0.9, tt[m], tv[m]))

# (4) dividends
q = 0.06
rows = []
for K in [80, 100, 120]:
    for qq in [0.0, 0.03, 0.06]:
        ac = crr(S0, K, 1.0, r0, s0, 1000, qq, "call", True)["price"]
        ec = crr(S0, K, 1.0, r0, s0, 1000, qq, "call", False)["price"]
        ap = crr(S0, K, 1.0, r0, s0, 1000, qq, "put", True)["price"]
        ep = crr(S0, K, 1.0, r0, s0, 1000, qq, "put", False)["price"]
        rows.append(dict(K=K, q=qq, amer_call=ac, euro_call=ec, call_premium=ac - ec, amer_put=ap, euro_put=ep, put_premium=ap - ep))
div = pd.DataFrame(rows); div.to_csv("dividend_case.csv", index=False); print(div.to_string())
R["call_prem_q0_max"] = float(div[div.q == 0].call_premium.abs().max())
R["call_prem_q6_K80"] = float(div[(div.q==0.06)&(div.K==80)].call_premium.iloc[0])
R["call_prem_q6_K100"] = float(div[(div.q==0.06)&(div.K==100)].call_premium.iloc[0])
cb = crr(S0, 100, 1.0, r0, s0, 1000, q, "call", True, True)["boundary"]
# LSM check for put with dividend
pq, seq, _ = lsm_put(S0, K0, T0, r0, s0, 100000, 50, 3, q, 3)
R["put_q06_lsm"] = pq; R["put_q06_lsm_se"] = seq; R["put_q06_tree"] = crr(S0, K0, T0, r0, s0, 2000, q, "put", True)["price"]

# (5) validation
par = []
for K in [80, 100, 120]:
    for q_ in [0.0, 0.03]:
        c = crr(S0, K, T0, r0, s0, 2000, q_, "call")["price"]; p_ = crr(S0, K, T0, r0, s0, 2000, q_, "put")["price"]
        par.append(dict(K=K, q=q_, lhs=c - p_, rhs=S0*np.exp(-q_*T0) - K*np.exp(-r0*T0), diff=c - p_ - (S0*np.exp(-q_*T0) - K*np.exp(-r0*T0)),
                        bs_diff=bs(S0,K,T0,r0,s0,q_,"call")-bs(S0,K,T0,r0,s0,q_,"put")-(S0*np.exp(-q_*T0)-K*np.exp(-r0*T0))))
par = pd.DataFrame(par); par.to_csv("put_call_parity.csv", index=False); print(par)
R["parity_max_abs_tree"] = float(par["diff"].abs().max()); R["parity_max_abs_bs"] = float(par.bs_diff.abs().max())
# greeks (N=2000): bump vs BS (European), bump vs lattice, American
N = 2000
def P(S=S0, K=K0, T=T0, r=r0, s=s0, am=False, cp="put"): return crr(S, K, T, r, s, N, 0, cp, am)["price"]
def bump(am, cp="put"):
    h = 0.5; hv = 0.005; hr = 0.0005; hT = 1/365
    d = (P(S0+h,am=am,cp=cp) - P(S0-h,am=am,cp=cp))/(2*h)
    g = (P(S0+h,am=am,cp=cp) - 2*P(am=am,cp=cp) + P(S0-h,am=am,cp=cp))/h**2
    v = (P(s=s0+hv,am=am,cp=cp) - P(s=s0-hv,am=am,cp=cp))/(2*hv)
    rho = (P(r=r0+hr,am=am,cp=cp) - P(r=r0-hr,am=am,cp=cp))/(2*hr)
    th = (P(T=T0-hT,am=am,cp=cp) - P(am=am,cp=cp))/hT
    return dict(delta=d, gamma=g, vega=v, theta=th, rho=rho)
g_bump_e = bump(False); g_bs = bs_greeks(S0, K0, T0, r0, s0, 0, "put")
lat = crr(S0, K0, T0, r0, s0, N, 0, "put", False); g_bump_a = bump(True); lat_a = crr(S0, K0, T0, r0, s0, N, 0, "put", True)
gt = pd.DataFrame({"BS_analytic_euro": g_bs, "tree_bump_euro": g_bump_e,
                   "tree_lattice_euro": {k: lat[k] for k in ["delta","gamma","theta"]},
                   "tree_bump_american": g_bump_a, "tree_lattice_american": {k: lat_a[k] for k in ["delta","gamma","theta"]}})
gt.to_csv("greeks.csv"); print(gt)
R["greeks"] = gt.to_dict()
R["greek_delta_am_vs_eu"] = (g_bump_a["delta"], g_bump_e["delta"])

# optional SPY
try:
    import yfinance as yf
    h = yf.download("SPY", period="3mo", progress=False, auto_adjust=True)
    spot = float(h["Close"].iloc[-1].iloc[0]) if hasattr(h["Close"].iloc[-1], "iloc") else float(h["Close"].iloc[-1])
    h.to_csv("spy_prices_raw.csv")
    Ks = round(spot*0.95); sig = 0.18; T = 0.25; rr = 0.04; qq = 0.012
    a = crr(spot, Ks, T, rr, sig, 1000, qq, "put", True)["price"]; e = bs(spot, Ks, T, rr, sig, qq, "put")
    R["spy"] = dict(spot=spot, strike=Ks, T=T, vol_assumed=sig, r=rr, q=qq, american_tree=a, european_bs=e, premium=a-e, last_date=str(h.index[-1].date()))
except Exception as ex:
    R["spy"] = f"failed: {ex}"
print(R.get("spy"))

# charts
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
a = ax[0,0]
for K, c in [(100, "#1f77b4"), (110, "#d62728")]:
    o = osc[osc.K == K]; a.plot(o.N, o.err, color=c, marker="o", ms=3, label=f"call K={K}")
a.axhline(0, color="k", lw=.6); a.set_title("CRR error vs Black-Scholes (oscillation)"); a.set_xlabel("steps N"); a.set_ylabel("tree - BS"); a.legend()
a = ax[0,1]
for r_, c in zip([0.0, 0.01, 0.03, 0.05], ["#999", "#2ca02c", "#1f77b4", "#d62728"]):
    d = prem[(prem.r == r_) & (prem.sigma == 0.3) & (prem["T"] == 1.0)]; a.plot(d.K, d.premium, marker="o", color=c, label=f"r={r_:.0%}")
a.set_title("American put early-exercise premium (sigma=0.3, T=1)"); a.set_xlabel("strike K (S=100)"); a.set_ylabel("American - European"); a.legend()
a = ax[1,0]
a.plot(tt[m], tv[m], color="#1f77b4", label="CRR tree (N=1000)"); a.plot(lt[ok], lv[ok], color="#d62728", ls="--", label="LSM (200k paths, deg 3)")
a.set_title("Put exercise boundary (K=100, r=4%, sigma=30%)"); a.set_xlabel("time (yrs)"); a.set_ylabel("critical S*"); a.legend()
a = ax[1,1]
for deg, c in [(2, "#1f77b4"), (3, "#d62728")]:
    d = lsm[lsm.degree == deg]; a.errorbar(d.paths, d.lsm_mean, yerr=d.se_mean, marker="o", color=c, capsize=3, label=f"LSM deg {deg} (mean of 5 seeds +/- SE)")
a.axhline(ref_a, color="k", ls=":", label=f"tree {ref_a:.4f}"); a.set_xscale("log"); a.set_title("LSM vs tree, by path count"); a.set_xlabel("paths"); a.set_ylabel("price"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("chart_tree_vs_lsm.png", dpi=130)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
Sg = np.linspace(60, 140, 81)
ac = [crr(s, 100, 1.0, r0, s0, 500, 0.06, "call", True)["price"] for s in Sg]
ec = [bs(s, 100, 1.0, r0, s0, 0.06, "call") for s in Sg]
ax[0].plot(Sg, np.array(ac)-np.array(ec), color="#d62728"); ax[0].set_title("Call premium, q=6%"); ax[0].set_xlabel("spot"); ax[0].set_ylabel("American - European")
ac0 = [crr(s, 100, 1.0, r0, s0, 500, 0.0, "call", True)["price"] for s in Sg]; ec0 = [bs(s, 100, 1.0, r0, s0, 0.0, "call") for s in Sg]
ax[1].plot(Sg, np.array(ac0)-np.array(ec0), color="#1f77b4"); ax[1].set_title("Call premium, q=0%"); ax[1].set_xlabel("spot"); ax[1].set_ylim(-1e-6, 1e-6)
plt.tight_layout(); plt.savefig("chart_call_dividend.png", dpi=130)

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return float(o)
    return o
json.dump(clean(R), open("results.json", "w"), indent=1)
print(json.dumps(clean(R), indent=1))
