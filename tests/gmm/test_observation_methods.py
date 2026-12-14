import numpy as np
import pandas as pd
import pytest

from hawkes_tools.gmm import two_asset
from hawkes_tools.gmm.two_asset._interval_2015 import day_parts, interval_moments, observation_rows
from hawkes_tools.gmm.two_asset._stationary_2015 import stationary_moments


def test_market_sequencing_and_holiday_endpoints():
    dates = pd.date_range("2020-01-01", periods=4)
    o = pd.DataFrame({"A": [100, 110, 130, 140], "B": [50, np.nan, 60, 62]}, index=dates)
    c = pd.DataFrame({"A": [105, 120, 135, 145], "B": [52, np.nan, 61, 65]}, index=dates)
    ordered = day_parts(o, c, clock="A later")
    np.testing.assert_allclose(np.exp(ordered), [[105/100,60/52], [130/105,61/60],
                                                 [135/130,62/61], [140/135,65/62]])
    sync = day_parts(o, c, clock="synchronous")
    np.testing.assert_allclose(np.exp(sync.sum()), c.iloc[-1]/o.iloc[0])
    with pytest.raises(ValueError, match="Incomplete"):
        day_parts(o, c.fillna(51), clock="synchronous")


def test_interval_covariances_match_independent_marked_count_identity():
    theta = np.array([115, 95.5, 11.2, 23.8, 77.7, .5, .146, .149, .219, .164, .126])
    rates, p = np.array([32., 37.]), np.array([.72,.67])
    dt = 1/504
    moments = interval_moments(theta,rates,p,[(1,1),(2,4)],dt)
    mean, cov, *_ = stationary_moments(theta[:9],rates,(1,),dt,theta[9:],p)
    np.testing.assert_allclose(moments[:5], np.r_[mean,cov.diagonal(),cov[0,1]],rtol=1e-10)
    # At disjoint intervals linear return covariance and QV covariance both
    # factor through the same count covariance, with different mark moments.
    ratio = (2/rates**2) / ((1-2*p)/rates)
    for i,(w,k) in enumerate(((1,1),(2,4))):
        linear = stationary_moments(theta[:9],rates,(k//w,),dt*w,theta[9:],p)[3][0]
        np.testing.assert_allclose(moments[9+4*i:13+4*i].reshape(2,2),
                                   linear*np.outer(ratio,ratio),rtol=1e-9)
    theta[1:5] = 0
    np.testing.assert_allclose(interval_moments(theta,rates,p,[(1,1)],dt)[9:],0,atol=1e-18)


def test_interval_sample_uses_sum_of_squares():
    x = np.array([[1.,2.],[-1.,-2.],[3.,1.],[1.,0.],[2.,3.],[-2.,-2.]])
    rows, _ = observation_rows(x,[(2,2)])
    values = x[:-1]**2 + x[1:]**2
    centered = values-values.mean(axis=0)
    expected = centered[:-2,:,None]*centered[2:,None,:]
    np.testing.assert_allclose(rows[:,9:],expected.reshape(3,4))
    with pytest.raises(ValueError):
        observation_rows(x,[(2,1)])


@pytest.mark.parametrize("dtype", [bool, complex])
def test_pair_inputs_must_be_real_prices_and_returns(dtype):
    frame = pd.DataFrame(np.ones((30, 2), dtype=dtype), columns=["first", "second"],
                         index=pd.bdate_range("2020-01-01", periods=30))
    pair = dict(asset_1="first", asset_2="second")
    with pytest.raises(ValueError, match="real numbers"):
        two_asset.fit_close_returns(frame, **pair)
    with pytest.raises(ValueError, match="real numbers"):
        two_asset.fit_open_close(frame, frame, **pair, alignment="synchronous",
                                 conditions=((1, 1),))


def test_two_public_observation_fits():
    rng = np.random.default_rng(625)
    increments = rng.standard_t(6,size=(1100,2))*.012
    prices = np.exp(np.log(100.)+increments.cumsum(axis=0))
    dates = pd.bdate_range("2010-01-01",periods=len(prices)//2)
    o = pd.DataFrame(prices[::2],index=dates,columns=["earlier","later"])
    c = pd.DataFrame(prices[1::2],index=dates,columns=o.columns)
    daily = two_asset.fit_close_returns(np.log(c).diff().dropna(),asset_1="earlier",asset_2="later")
    pair = two_asset.fit_open_close(o,c,asset_1="earlier",asset_2="later",alignment="asset_2_later",
                                    conditions=((1,1),(2,5)))
    assert daily.method == "close_returns" and len(daily.estimate.predicted) == 21
    assert pair.method == "open_close" and len(pair.estimate.predicted) == 17
    assert (pair.asset_1,pair.asset_2) == ("earlier","later")
    assert pair.observations == 2*(len(dates)-1)
    assert pair.year_fraction == 1/504 and np.isfinite(pair.estimate.objective)
