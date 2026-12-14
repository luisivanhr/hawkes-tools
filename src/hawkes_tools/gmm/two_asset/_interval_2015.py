"""Open/close sequencing and unnormalized interval moments for the published bivariate design."""

import numpy as np
import pandas as pd
from scipy.linalg import expm, solve_continuous_lyapunov


def day_parts(opens, closes, *, clock):
    """Aligned returns for two ordered columns, both indexed by local session date.

    Slice both inputs to the training fold before calling. For the Fig. 4 clock,
    A is the later market (US). B's night ending on the next common date is
    matched with A's day. For synchronous markets, match day/day and night/night.
    A date without a quote pair for a closed market is skipped for both markets.
    A one-sided missing open/close is a data problem, not a confirmed holiday.
    """
    if clock not in ("A later", "synchronous"):
        raise ValueError("Specify the market ordering or synchronous sessions")
    if opens.shape[1] != 2 or not opens.columns.equals(closes.columns) or not opens.index.equals(closes.index):
        raise ValueError("Expected two aligned Open and Close panels with matching columns and dates")
    if not opens.index.is_unique or not opens.index.is_monotonic_increasing:
        raise ValueError("Session dates must be unique and increasing")
    if (opens.isna() != closes.isna()).any().any():
        raise ValueError("Incomplete open/close quote on a quoted session")
    valid = closes.notna().all(axis=1)
    o = opens.loc[valid].to_numpy(dtype=float)
    c = closes.loc[valid].to_numpy(dtype=float)
    if len(o) < 2 or not np.isfinite([o,c]).all() or min(o.min(),c.min()) <= 0:
        raise ValueError("At least two common dates of positive finite quotes are required")
    day = np.log(c/o)
    night = np.log(o[1:]/c[:-1])
    if clock == "A later":
        values = np.empty((2*len(night), 2))
        values[::2] = np.column_stack((day[:-1,0], night[:,1]))
        values[1::2] = np.column_stack((night[:,0], day[1:,1]))
        calendar = np.column_stack((closes.index[valid][:-1], closes.index[valid][1:])).ravel()
    else:
        values = np.empty((2*len(o)-1, 2))
        values[::2], values[1::2] = day, night
        calendar = closes.index[valid].repeat(2)[1:]
    index = pd.MultiIndex.from_arrays([calendar, np.where(np.arange(len(values))%2, "night","day")],
                                      names=["A_session_date","A_part"])
    return pd.DataFrame(values,index=index,columns=closes.columns)


def interval_moments(theta, rates, prob_negative, conditions, dt=1/504, *, second_intensity=None):
    """Two marginal means, two variances, covariance, leading m3/m4, four QV covariances per condition.

    A condition (w,k) uses two disjoint intervals w day parts long whose starts
    are k day parts apart. Matrix entries are earlier asset by later asset.
    dt is per basic observation. Return raw moment units, before any GMM weights.
    """
    theta = np.asarray(theta, dtype=float)
    rates = np.asarray(rates, dtype=float)
    p = np.asarray(prob_negative, dtype=float)
    if theta.shape != (11,):
        raise ValueError("Expected eleven parameters")
    alpha, rho = theta[0], theta[8]
    beta = theta[1:5].reshape(2,2)
    baseline = theta[5]
    sigma = theta[6:8]
    if (rates.shape != (2,) or p.shape != (2,) or
            not np.isfinite(np.r_[theta,rates,p,dt]).all() or min(alpha,baseline,*sigma,*rates,dt)<=0
            or np.min(beta)<0 or np.any((p<0)|(p>1)) or abs(rho)>=1):
        raise ValueError("Invalid bivariate model parameters")
    eye = np.eye(2)
    K = beta-alpha*eye
    immigration = np.full(2,baseline*alpha)
    if second_intensity is not None:
        if (np.shape(second_intensity) != (2,) or not np.isfinite(second_intensity).all()
                or min(second_intensity) <= 0):
            raise ValueError("Supply a positive second decay and background")
        alpha2, baseline2 = second_intensity
        K[1,1] = beta[1,1]-alpha2
        immigration[1] = alpha2*baseline2
    if max(np.linalg.eigvals(K).real)>=0:
        raise ValueError("Stationarity requires branching spectral radius below one")
    intensity = np.linalg.solve(-K,immigration)
    D = np.diag(intensity)
    S = solve_continuous_lyapunov(K, -beta@D@beta.T)
    # Covariance density of event counts at strictly positive separation h:
    # exp(K h) (S + beta D), with future asset on rows.
    H = S + beta@D
    # The upper blocks of exp(U*s) integrate exp(K*t) once and twice.
    U = np.zeros((6,6))
    U[:2,:2], U[:2,2:4], U[2:4,4:] = K, eye, eye
    T = expm(U*dt)
    triangle = T[:2,4:]@H
    m1 = (1-2*p)/rates
    m2 = 2/rates**2
    diffusion = np.outer(sigma,sigma)*np.array([[1.,rho],[rho,1.]])
    cov = dt*(diffusion+np.diag(intensity*m2)) + np.outer(m1,m1)*(triangle+triangle.T)
    blocks = [dt*(theta[9:]+intensity*m1), cov.diagonal(), [cov[0,1]],
              dt*intensity*6*(1-2*p)/rates**3, dt*intensity*24/rates**4]
    integrated = {1:T[:2,2:4]}
    for w,k in conditions:
        if not (isinstance(w,(int,np.integer)) and isinstance(k,(int,np.integer)) and 1<=w<=k):
            raise ValueError("Expected integer day-part widths and start separations with 1 <= width <= lag")
        if w not in integrated:
            integrated[w] = expm(U*dt*w)[:2,2:4]
        F = integrated[w]
        counts = expm(K*dt*(k-w)) @ F @ F @ H
        blocks.append((counts.T*np.outer(m2,m2)).ravel())
    return np.concatenate(blocks)


def observation_rows(returns, conditions):
    """Finite-grid proxy for interval variation: sum squared observed day parts inside each window."""
    x = np.asarray(returns,float)
    if x.ndim!=2 or x.shape[1]!=2 or not np.isfinite(x).all() or not conditions:
        raise ValueError("Expected two finite series and at least one lag condition")
    if len(set(conditions)) != len(conditions):
        raise ValueError("Duplicate interval conditions")
    for width, lag in conditions:
        if (not isinstance(width, (int, np.integer)) or not isinstance(lag, (int, np.integer))
                or isinstance(width, bool) or isinstance(lag, bool) or not 1 <= width <= lag):
            raise ValueError("Use integer day parts with 1 <= width <= lag")
    n = len(x)-max(k+w-1 for w,k in conditions)
    if n<2:
        raise ValueError("Insufficient aligned day parts")
    centered=x-x.mean(axis=0)
    cols=[x[:n],centered[:n]**2,np.prod(centered[:n],axis=1)[:,None],centered[:n]**3,centered[:n]**4]
    sums=np.vstack([np.zeros(2),np.cumsum(x**2,axis=0)])
    for w,k in conditions:
        variation=sums[w:]-sums[:-w]
        variation-=variation.mean(axis=0)
        cols.append((variation[:n,:,None]*variation[k:k+n,None,:]).reshape(n,4))
    rows=np.column_stack(cols)
    scores=rows.copy()
    scores[:,5:7]-=3*(centered**2).mean(axis=0)*centered[:n]
    scores[:,7:9]-=4*(centered**3).mean(axis=0)*centered[:n]
    return rows,scores
