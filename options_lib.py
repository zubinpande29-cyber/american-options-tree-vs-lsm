"""CRR binomial tree, Black-Scholes, Longstaff-Schwartz MC."""
import numpy as np
from scipy.stats import norm

def bs(S, K, T, r, sigma, q=0.0, cp="put"):
    d1 = (np.log(S/K) + (r - q + 0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if cp == "call":
        return S*np.exp(-q*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    return K*np.exp(-r*T)*norm.cdf(-d2) - S*np.exp(-q*T)*norm.cdf(-d1)

def bs_greeks(S, K, T, r, sigma, q=0.0, cp="put"):
    d1 = (np.log(S/K) + (r - q + 0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    pdf = norm.pdf(d1)
    gamma = np.exp(-q*T)*pdf/(S*sigma*np.sqrt(T))
    vega = S*np.exp(-q*T)*pdf*np.sqrt(T)
    if cp == "call":
        delta = np.exp(-q*T)*norm.cdf(d1)
        theta = (-S*np.exp(-q*T)*pdf*sigma/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*norm.cdf(d2)
                 + q*S*np.exp(-q*T)*norm.cdf(d1))
        rho = K*T*np.exp(-r*T)*norm.cdf(d2)
    else:
        delta = -np.exp(-q*T)*norm.cdf(-d1)
        theta = (-S*np.exp(-q*T)*pdf*sigma/(2*np.sqrt(T)) + r*K*np.exp(-r*T)*norm.cdf(-d2)
                 - q*S*np.exp(-q*T)*norm.cdf(-d1))
        rho = -K*T*np.exp(-r*T)*norm.cdf(-d2)
    return dict(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)

def crr(S, K, T, r, sigma, N, q=0.0, cp="put", american=False, want_boundary=False):
    """CRR tree. Returns dict(price, delta, gamma, theta, boundary(times,S*))."""
    dt = T/N
    u = np.exp(sigma*np.sqrt(dt)); d = 1/u
    p = (np.exp((r - q)*dt) - d)/(u - d)
    disc = np.exp(-r*dt)
    sign = 1.0 if cp == "call" else -1.0
    j = np.arange(N + 1)
    ST = S*u**j*d**(N - j)
    V = np.maximum(sign*(ST - K), 0.0)
    keep = {}; bnd = np.full(N + 1, np.nan)
    for n in range(N - 1, -1, -1):
        V = disc*(p*V[1:] + (1 - p)*V[:-1])
        Sn = S*u**np.arange(n + 1)*d**(n - np.arange(n + 1))
        if american:
            ex = np.maximum(sign*(Sn - K), 0.0)
            if want_boundary:
                flag = (ex > V + 1e-12)
                if flag.any():
                    bnd[n] = Sn[flag].max() if cp == "put" else Sn[flag].min()
            V = np.maximum(V, ex)
        if n <= 2: keep[n] = (Sn.copy(), V.copy())
    out = dict(price=V[0])
    if N >= 2:
        S1, V1 = keep[1]; S2, V2 = keep[2]
        out["delta"] = (V1[1] - V1[0])/(S1[1] - S1[0])
        dU = (V2[2] - V2[1])/(S2[2] - S2[1]); dD = (V2[1] - V2[0])/(S2[1] - S2[0])
        out["gamma"] = (dU - dD)/(0.5*(S2[2] - S2[0]))
        out["theta"] = (V2[1] - V[0])/(2*dt)   # per year
    if want_boundary:
        out["boundary"] = (np.arange(N + 1)*dt, bnd)
    return out

def lsm_put(S, K, T, r, sigma, n_paths, n_steps=50, degree=2, q=0.0, seed=0, want_boundary=False):
    """Longstaff-Schwartz American put, antithetic. Returns price, se, boundary."""
    rng = np.random.default_rng(seed)
    half = n_paths//2
    dt = T/n_steps
    Z = rng.standard_normal((half, n_steps))
    Z = np.vstack([Z, -Z])
    logS = np.log(S) + np.cumsum((r - q - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z, axis=1)
    X = np.exp(logS)                      # columns = t1..t_n
    disc = np.exp(-r*dt)
    cash = np.maximum(K - X[:, -1], 0.0)  # cashflow valued at current step
    bnd = np.full(n_steps, np.nan)
    grid = np.linspace(0.3*K, K, 400)
    for t in range(n_steps - 2, -1, -1):
        cash *= disc
        x = X[:, t]; ex = K - x
        itm = ex > 0
        if itm.sum() > degree + 2:
            coef = np.polyfit(x[itm]/K, cash[itm], degree)
            cont = np.polyval(coef, x[itm]/K)
            do = ex[itm] > cont
            idx = np.where(itm)[0][do]
            cash[idx] = ex[idx]
            if want_boundary:
                g = ex_g = K - grid
                ok = ex_g > np.polyval(coef, grid/K)
                if ok.any(): bnd[t] = grid[ok].max()
    pv = cash*disc
    pair = 0.5*(pv[:half] + pv[half:])
    price = max(pair.mean(), K - S)
    se = pair.std(ddof=1)/np.sqrt(half)
    times = (np.arange(n_steps) + 1)*dt
    return price, se, (times, bnd)
