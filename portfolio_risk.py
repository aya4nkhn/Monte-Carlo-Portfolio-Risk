"""Portfolio Monte Carlo risk lab. Run in Spyder with NumPy, pandas and Matplotlib.

Default: synthetic data for demonstration. For real data, set PRICE_CSV to a
CSV with Date and one adjusted-close column per asset, in WEIGHTS order.
The portfolio is rebalanced to target weights daily, with no trading costs.
"""
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRICE_CSV = None  # Example: r'/Users/yourname/Documents/prices.csv'
WEIGHTS = np.array([0.45, 0.30, 0.25])
INITIAL_VALUE = 100_000.0
HORIZON = 63
N_PATHS = 30_000
BATCH = 3_000
BLOCK = 10
SEED = 42
CONFIDENCE = 0.975
DF = 6
EWMA_DECAY = 0.97
CORR_SHRINKAGE = 0.10
# Scenario assumptions. These are deliberately not fitted to the sample.
P_ENTER_STRESS = 0.015
P_EXIT_STRESS = 0.12
STRESS_VOL_MULT = 1.8
STRESS_CORR_BLEND = 0.45
JUMP_PROB_NORMAL = 0.004
JUMP_PROB_STRESS = 0.025


def load_returns():
    if PRICE_CSV is None:
        rng = np.random.default_rng(SEED)
        z = rng.normal(size=(1_250, 4))
        log_r = 0.00025 + 0.007 * z[:, :1] + z[:, 1:] * [0.008, 0.012, 0.005]
        index = pd.bdate_range('2020-01-02', periods=len(log_r))
        return pd.DataFrame(log_r, index=index, columns=['Asset A', 'Asset B', 'Asset C'])
    prices = pd.read_csv(Path(PRICE_CSV).expanduser(), parse_dates=['Date'])
    prices = prices.set_index('Date').sort_index().apply(pd.to_numeric, errors='raise')
    if prices.index.has_duplicates or not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError('Use unique dates and complete, finite, positive adjusted closes.')
    return np.log(prices).diff().dropna()


def validate(data):
    if len(data) < 400 or data.shape[1] != len(WEIGHTS):
        raise ValueError('Use at least 400 daily returns and one weight per asset.')
    if not np.isfinite(WEIGHTS).all() or (WEIGHTS < 0).any() or not np.isclose(WEIGHTS.sum(), 1):
        raise ValueError('Use finite, nonnegative weights that sum to 1.')
    if (data.std() < 1e-10).any():
        raise ValueError('Each asset must have nonzero return variation.')


def calibrate(x):
    w = EWMA_DECAY ** np.arange(len(x) - 1, -1, -1)
    w /= w.sum()
    centered = x - w @ x
    cov = (centered * w[:, None]).T @ centered
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(vol, vol)
    np.fill_diagonal(corr, 1.0)
    corr = (1 - CORR_SHRINKAGE) * corr + CORR_SHRINKAGE * np.eye(x.shape[1])
    stress_corr = (1 - STRESS_CORR_BLEND) * corr + STRESS_CORR_BLEND * np.ones_like(corr)
    return vol, np.linalg.cholesky(corr), np.linalg.cholesky(stress_corr)


def simulate(x, method, seed):
    rng = np.random.default_rng(seed)
    vol, chol, stress_chol = calibrate(x)
    # Zero normal-regime expected log return: a short-horizon risk assumption.
    drift = np.zeros(x.shape[1])
    wealth = np.empty((N_PATHS, HORIZON + 1))
    wealth[:, 0] = INITIAL_VALUE
    for start in range(0, N_PATHS, BATCH):
        stop = min(start + BATCH, N_PATHS)
        n = stop - start
        if method == 'Block bootstrap':
            for day in range(HORIZON):
                if day % BLOCK == 0:
                    idx = rng.integers(0, len(x), n)
                r = x[(idx + day % BLOCK) % len(x)]
                wealth[start:stop, day + 1] = wealth[start:stop, day] * (np.exp(r) @ WEIGHTS)
            continue
        stress = np.zeros(n, dtype=bool)
        for day in range(HORIZON):
            z = rng.standard_normal((n, x.shape[1]))
            if method == 'Gaussian':
                r = drift + (z @ chol.T) * vol
            else:
                u = rng.random(n)
                stress = np.where(stress, u >= P_EXIT_STRESS, u < P_ENTER_STRESS)
                shock = np.where(stress[:, None], z @ stress_chol.T, z @ chol.T)
                # Common chi-square scaling gives correlated, fat-tailed shocks.
                t_scale = np.sqrt((DF - 2) / rng.chisquare(DF, size=n))
                daily_vol = np.where(stress[:, None], STRESS_VOL_MULT * vol, vol)
                r = drift + daily_vol * shock * t_scale[:, None] - 0.001 * stress[:, None]
                jump = rng.random(n) < np.where(stress, JUMP_PROB_STRESS, JUMP_PROB_NORMAL)
                common_drop = np.abs(rng.normal(0.035, 0.012, n)) * jump
                r -= common_drop[:, None]
            wealth[start:stop, day + 1] = wealth[start:stop, day] * (np.exp(r) @ WEIGHTS)
    return wealth


def tail_risk(losses):
    cutoff = np.quantile(losses, CONFIDENCE)
    return cutoff, losses[losses >= cutoff].mean()


def describe(paths):
    losses = INITIAL_VALUE - paths[:, -1]
    var, es = tail_risk(losses)
    peak = np.maximum.accumulate(paths, axis=1)
    drawdown = (1 - paths / peak).max(axis=1)
    # Variation across independent batches estimates numerical error only.
    groups = np.array_split(losses, 10)
    es_se = np.std([tail_risk(g)[1] for g in groups], ddof=1) / np.sqrt(len(groups))
    return {'VaR ($)': var, 'ES ($)': es, 'ES MC SE ($)': es_se,
            'P(loss) %': 100 * np.mean(losses > 0),
            '95th pct max drawdown %': 100 * np.quantile(drawdown, 0.95)}


def backtest(data):
    """One-day rolling baselines. Forecasts only use returns through yesterday."""
    portfolio = pd.Series(np.expm1(data.to_numpy()) @ WEIGHTS, index=data.index)
    window = portfolio.shift(1).rolling(252)
    z = NormalDist().inv_cdf(1 - CONFIDENCE)
    forecasts = pd.DataFrame({'Realised': portfolio,
                              'Historical threshold': window.quantile(1 - CONFIDENCE),
                              'Gaussian threshold': window.mean() + z * window.std()}).dropna()
    forecasts = forecasts.iloc[-250:]
    print(f'\nOne-day baseline backtest: {len(forecasts)} observations')
    print(f'Expected breach rate: {1 - CONFIDENCE:.1%}')
    for name in ['Historical threshold', 'Gaussian threshold']:
        breach = forecasts['Realised'] < forecasts[name]
        print(f'{name}: {breach.sum()} breaches ({breach.mean():.1%})')
    return forecasts


def main():
    data = load_returns()
    validate(data)
    print('Data:', 'synthetic demonstration' if PRICE_CSV is None else 'adjusted-close CSV')
    print('Portfolio weights:', dict(zip(data.columns, WEIGHTS)))
    x = data.to_numpy()
    methods = ['Gaussian', 'Block bootstrap', 'Regime-switching t + jumps']
    results = {}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, method in enumerate(methods):
        paths = simulate(x, method, SEED + 100 + i)
        results[method] = describe(paths)
        lo, mid, hi = np.percentile(paths, [5, 50, 95], axis=0)
        axes[0, 0].plot(np.arange(HORIZON + 1), mid, label=method)
        if i == 2:
            axes[0, 0].fill_between(np.arange(HORIZON + 1), lo, hi, alpha=0.22,
                                    label='Regime model: middle 90% each day')
        losses = np.sort(100 * (1 - paths[:, -1] / INITIAL_VALUE))
        p = (np.arange(1, len(losses) + 1) - 0.5) / len(losses)
        tail = p >= 0.90
        axes[0, 1].plot(100 * p[tail], losses[tail], label=method)
    summary = pd.DataFrame(results).T
    print(f'\n{HORIZON}-day risk, {N_PATHS:,} paths per model, {CONFIDENCE:.1%} confidence')
    print(summary.round(2).to_string())
    print('\nStress scenario: an immediate 10% decline in every asset costs '
          f'${INITIAL_VALUE * 0.10:,.0f} before rebalancing.')
    test = backtest(data)
    axes[0, 0].set(title='Simulated wealth', xlabel='Trading day', ylabel='Portfolio value ($)')
    axes[0, 1].set(title='Upper tail of terminal loss', xlabel='Loss percentile', ylabel='Loss (% of initial value)')
    summary[['VaR ($)', 'ES ($)']].plot.bar(ax=axes[1, 0], rot=10, title='Terminal downside risk')
    axes[1, 0].set_ylabel('Loss ($)')
    axes[1, 1].plot(test.index, test['Realised'] * 100, alpha=0.55, label='Realised')
    axes[1, 1].plot(test.index, test['Historical threshold'] * 100, label='Historical VaR threshold')
    axes[1, 1].plot(test.index, test['Gaussian threshold'] * 100, label='Gaussian VaR threshold')
    axes[1, 1].set(title='Rolling one-day baseline backtest', ylabel='Daily return (%)')
    for ax in axes.flat:
        ax.legend(fontsize=7)
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
