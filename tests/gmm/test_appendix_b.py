"""Independent checks for the two-price shared CIR generator and GMM entry points."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm

from hawkes_tools.gmm import two_asset
from hawkes_tools.gmm.two_asset.appendix_b import SharedVariance, close_moments, variation_moments
from hawkes_tools.gmm.two_asset._interval_2015 import interval_moments
from hawkes_tools.gmm.two_asset._stationary_2015 import stationary_moments


T = np.array([12., 4., 1., 2., 3., 1., .21, .34, .38, .05, -.03])
RATES = np.array([27., 31.])
P = np.array([.6, .35])
V = SharedVariance(8., 2.4, -.5, .25)


def test_constant_limit_and_distinct_intensity_clocks():
    flat = SharedVariance(3., 0.)
    lags = (1,3,10)
    expected = stationary_moments(T[:9], RATES, lags, mu=T[9:], prob_negative=P,
                                  include_high_order=True, include_mixed_lags=True)
    for actual, old in zip(close_moments(T,RATES,P,lags,flat),expected,strict=True):
        np.testing.assert_array_equal(actual,old)
    conditions = ((1,1),(3,6))
    np.testing.assert_array_equal(variation_moments(T,RATES,P,conditions,flat)[:17],
                                  interval_moments(T,RATES,P,conditions))
    second = (19., .7)
    means,cov,*_ = close_moments(T,RATES,P,lags,V,dt=.01,second_intensity=second)
    qv = variation_moments(T,RATES,P,conditions,V,dt=.01,second_intensity=second)
    intensity = np.linalg.solve(np.diag([12.,19.])-T[1:5].reshape(2,2),[12.,19.*.7])
    np.testing.assert_allclose(means,.01*(T[9:] + intensity*(1-2*P)/RATES))
    np.testing.assert_allclose(qv[:5],np.r_[means,cov.diagonal(),cov[0,1]])
    with pytest.raises(ValueError, match="positive semidefinite"):
        close_moments(T,RATES,P,lags,SharedVariance(5.,1.,.99,-.99))


def test_independent_piecewise_diffusion_generator():
    # Integrate the generator of (earlier return, later return, U) directly.
    # Activate one price coordinate in each window, neither in the gap.
    exps = [p for p in product(range(5), repeat=3) if sum(p)<=4]
    idx = {p:i for i,p in enumerate(exps)}
    def transition(active, duration):
        G = np.zeros((len(exps),len(exps)))
        for row,p in enumerate(exps):
            a,b,v = p
            if v:
                G[row,idx[a,b,v-1]] += v*(V.kappa + (v-1)*V.xi**2/2)
                G[row,row] -= v*V.kappa
            if active is None:
                continue
            r = p[active]
            sigma = T[6+active]
            for diff,coef in [(1,r*T[9+active]),(2,r*(r-1)*sigma**2/2)]:
                if r >= diff:
                    col = list(p)
                    col[active] -= diff
                    col[2] += int(diff==2)
                    G[row,idx[tuple(col)]] += coef
            if r and v:
                col = list(p)
                col[active] -= 1
                lev = [V.leverage_1,V.leverage_2][active]
                G[row,idx[tuple(col)]] += r*v*sigma*lev*V.xi
        return expm(G*duration)
    dt = .07
    start = np.zeros(len(exps))
    start[idx[0,0,0]]=1.
    for j in range(1,5):
        start[idx[0,0,j]]=start[idx[0,0,j-1]]*(1+(j-1)*V.xi**2/(2*V.kappa))
    moments = transition(1,dt) @ transition(None,2*dt) @ transition(0,dt) @ start
    def cov(a,b):
        return moments[idx[a,b,0]]-moments[idx[a,0,0]]*moments[idx[0,b,0]]
    t = T.copy()
    t[1:5], t[5] = 0., 1e-12
    _,_,squared,_,tails,mixed = close_moments(t,RATES,P,(3,),V,dt)
    np.testing.assert_allclose([squared[0,0,1],mixed[0,0,0,1],mixed[0,1,0,1]],
                               [cov(2,2),cov(1,2),cov(2,1)],atol=1e-14)
    mean = moments[idx[1,0,0]]
    from math import comb
    for power in (3,4):
        central = sum(comb(power,i)*(-mean)**(power-i)*moments[idx[i,0,0]] for i in range(power+1))
        np.testing.assert_allclose(tails[power-3,0],central,atol=1e-14)


def test_interval_variance_and_leverage_without_cross_jumps():
    t=T.copy()
    t[1:5]=0.
    w,k,dt=2,5,.01
    actual=variation_moments(t,RATES,P,[(w,k)],V,dt)
    from scipy.integrate import dblquad
    kernel=dblquad(lambda v,u: np.exp(-V.kappa*(v-u)),0,w*dt,
                   lambda u:k*dt,lambda u:(k+w)*dt)[0]
    expected=kernel*np.outer(t[6:8]**2,t[6:8]**2)*V.xi**2/(2*V.kappa)
    np.testing.assert_allclose(actual[9:13].reshape(2,2),expected)
    np.testing.assert_allclose(actual[13:].reshape(2,2),
        kernel*np.outer(t[6:8]*[V.leverage_1,V.leverage_2],t[6:8]**2)*V.xi)


def test_exchanging_asset_labels_transposes_both_directional_axes():
    swapped = T[[0,4,3,2,1,5,7,6,8,10,9]].copy()
    swapped[0], swapped[5] = 19., .7
    reverse_factor = SharedVariance(V.kappa,V.xi,V.leverage_2,V.leverage_1)
    direct = close_moments(T,RATES,P,[1,5],V,second_intensity=(19.,.7))
    reverse = close_moments(swapped,RATES[::-1],P[::-1],[1,5],reverse_factor,
                            second_intensity=(T[0],T[5]))
    for i in [1,2,3,5]:
        np.testing.assert_allclose(direct[i],reverse[i][...,::-1,::-1],rtol=2e-9,atol=1e-18)
    np.testing.assert_allclose(direct[4], reverse[4][:,::-1])


def test_public_stochastic_fits():
    rng = np.random.default_rng(625)
    x = rng.standard_t(6,size=(1100,2))*.012
    prices = np.exp(4+x.cumsum(axis=0))
    dates = pd.bdate_range("2010-01-01",periods=550)
    o = pd.DataFrame(prices[::2],index=dates,columns=["first","second"])
    c = pd.DataFrame(prices[1::2],index=dates,columns=o.columns)
    opts=dict(asset_1="second",asset_2="first",volatility="stochastic")
    daily=two_asset.fit_close_returns(np.log(c).diff().dropna(),**opts)
    parts=two_asset.fit_open_close(o,c,alignment="asset_2_later",conditions=((1,1),(2,5)),**opts)
    for result,size in ((daily,33),(parts,25)):
        assert result.asset_1=="second" and len(result.estimate.predicted)==size
        params=result.estimate.as_dict()["parameters"]
        assert len(params)==15 and np.isfinite(result.estimate.objective)
        assert params["xi"]**2 <= 2*params["kappa"]*(1+1e-12)
        result.shared_variance.leverage(params["rho"])
