import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_data(csv_path="data/sp500_daily.csv"):
    df = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date")
    df = df.sort_index()
    return df


def analyze_compounding(df, monthly_contribution=500.0):
    monthly_prices = df["Close"].groupby(df.index.to_period("M")).last()
    dates = monthly_prices.index.to_timestamp()
    prices = monthly_prices.values
    n_months = len(prices)
    t_years = np.arange(1, n_months + 1) / 12.0

    total_years = (df.index[-1] - df.index[0]).days / 365.25
    mu = np.log(prices[-1] / prices[0]) / total_years
    r_m = np.exp(mu / 12.0) - 1.0

    # 1. Discrete Geometric Series
    n_seq = np.arange(1, n_months + 1)
    w_discrete = monthly_contribution * ((1.0 + r_m) ** n_seq - 1.0) / r_m

    # 2. Continuous First-Order Linear ODE: W'(t) - mu*W(t) = c
    c_annual = 12.0 * monthly_contribution
    w_ode = (c_annual / mu) * (np.exp(mu * t_years) - 1.0)

    # 3. Empirical Historical S&P 500 Monthly DCA
    shares_bought = monthly_contribution / prices
    cumulative_shares = np.cumsum(shares_bought)
    w_empirical = cumulative_shares * prices

    total_invested = monthly_contribution * n_months
    compounding_gap = w_ode - w_discrete

    print("=== ANALYSIS 1: COMPOUNDING (GEOMETRIC SERIES VS. LINEAR ODE) ===")
    print(f"Total Months: {n_months} ({total_years:.2f} years)")
    print(f"Total Principal Invested: ${total_invested:,.2f}")
    print(f"Implied Continuous Annual Return (mu): {mu * 100:.2f}%")
    print(f"Implied Effective Monthly Return (r_m): {r_m * 100:.3f}%")
    print(f"Final Wealth - Discrete Geometric Series: ${w_discrete[-1]:,.2f}")
    print(f"Final Wealth - Continuous Linear ODE:     ${w_ode[-1]:,.2f}")
    print(f"Final Continuous-Discrete Gap:            ${compounding_gap[-1]:,.2f}")
    print(f"Final Wealth - Historical S&P 500 DCA:    ${w_empirical[-1]:,.2f}\n")

    os.makedirs("figures", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7.5), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True
    )

    ax1.plot(dates, w_empirical / 1000, label="Historical S&P 500 DCA ($500/mo)", color="#1f77b4", linewidth=2)
    ax1.plot(dates, w_ode / 1000, label=f"Continuous ODE: $W' - \\mu W = c$ ($\\mu={mu*100:.2f}\\%$)", color="#d62728", linestyle="--", linewidth=1.8)
    ax1.plot(dates, w_discrete / 1000, label="Discrete Geometric Series: $\\sum C(1+r_m)^k$", color="#2ca02c", linestyle=":", linewidth=2)
    ax1.plot(dates, (monthly_contribution * n_seq) / 1000, label="Cumulative Principal Invested", color="#7f7f7f", linestyle="-.", linewidth=1.2)

    ax1.set_ylabel("Portfolio Value ($ Thousands)", fontsize=11)
    ax1.set_title("S&P 500 Wealth Accumulation: Discrete Geometric Series vs. Continuous Linear ODE (2000–2026)", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, alpha=0.3)

    ax2.fill_between(dates, compounding_gap / 1000, color="#9467bd", alpha=0.35)
    ax2.plot(dates, compounding_gap / 1000, color="#9467bd", linewidth=1.5, label="$W_{\\mathrm{ODE}}(t) - W_{\\mathrm{discrete}}(n)$")
    ax2.set_ylabel("ODE − Series Gap ($k)", fontsize=10)
    ax2.set_xlabel("Year", fontsize=11)
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig1_path = os.path.join("figures", "fig1_compounding_ode_vs_series.pdf")
    plt.savefig(fig1_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved {fig1_path}")


def analyze_taylor_returns(df):
    r = df["Close"].pct_change().dropna().values
    dates = df.index[1:]

    exact_log = np.log(1.0 + r)
    t1 = r
    t2 = r - 0.5 * (r ** 2)

    err_t2 = np.abs(exact_log - t2)
    m_val = np.where(r >= 0, 2.0, 2.0 / ((1.0 + r) ** 3))
    lagrange_bound_t2 = (m_val * (np.abs(r) ** 3)) / 6.0

    cum_simple = np.sum(r)
    cum_log = np.sum(exact_log)
    cum_t2 = np.sum(t2)

    worst_idx = np.argmin(r)
    best_idx = np.argmax(r)

    print("=== ANALYSIS 2: TAYLOR POLYNOMIALS & LAGRANGE ERROR BOUNDS ===")
    print(f"Worst Single-Day Drop ({dates[worst_idx].strftime('%Y-%m-%d')}): {r[worst_idx]*100:.2f}%")
    print(f"  Exact ln(1+r): {exact_log[worst_idx]*100:.4f}% | T1: {t1[worst_idx]*100:.4f}% | T2: {t2[worst_idx]*100:.4f}%")
    print(f"  |R2| Empirical Error: {err_t2[worst_idx]:.6e} vs. Lagrange Bound: {lagrange_bound_t2[worst_idx]:.6e}")
    print(f"Best Single-Day Gain ({dates[best_idx].strftime('%Y-%m-%d')}): +{r[best_idx]*100:.2f}%")
    print(f"  Exact ln(1+r): {exact_log[best_idx]*100:.4f}% | T1: {t1[best_idx]*100:.4f}% | T2: {t2[best_idx]*100:.4f}%")
    print(f"  |R2| Empirical Error: {err_t2[best_idx]:.6e} vs. Lagrange Bound: {lagrange_bound_t2[best_idx]:.6e}")
    print(f"Sum of Simple Returns (T1): {cum_simple:.4f}")
    print(f"Sum of Exact Log Returns:   {cum_log:.4f} (Total Volatility Drag: {cum_simple - cum_log:.4f})")
    print(f"Sum of 2nd-Order Taylor T2: {cum_t2:.4f} (Captures {(cum_simple - cum_t2)/(cum_simple - cum_log)*100:.2f}% of drag)")
    print(f"Lagrange Bound Satisfied on 100% of Days: {np.all(err_t2 <= lagrange_bound_t2 + 1e-15)}\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))

    r_grid = np.linspace(r.min() * 1.05, r.max() * 1.05, 400)
    ax1.plot(r_grid * 100, np.log(1 + r_grid) * 100, label="Exact $\\ln(1+r)$", color="#1f77b4", linewidth=2.2)
    ax1.plot(r_grid * 100, r_grid * 100, label="1st-Order $T_1(r) = r$", color="#ff7f0e", linestyle="--", linewidth=1.6)
    ax1.plot(r_grid * 100, (r_grid - 0.5 * r_grid**2) * 100, label="2nd-Order $T_2(r) = r - r^2/2$", color="#2ca02c", linestyle=":", linewidth=2)
    ax1.axvline(r[worst_idx] * 100, color="#d62728", alpha=0.5, linestyle="-.", label=f"2020 Crash ({r[worst_idx]*100:.1f}%)")
    ax1.set_title("Taylor Approximations of Log-Returns", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Daily Simple Return $r$ (%)", fontsize=10.5)
    ax1.set_ylabel("Log-Return Approximation (%)", fontsize=10.5)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    neg_mask = r < 0
    pos_mask = r >= 0
    ax2.scatter(np.abs(r[neg_mask]) * 100, err_t2[neg_mask], s=8, alpha=0.5, color="#d62728", label="Empirical $|R_2(r)|$ ($r < 0$)")
    ax2.scatter(np.abs(r[pos_mask]) * 100, err_t2[pos_mask], s=8, alpha=0.5, color="#1f77b4", label="Empirical $|R_2(r)|$ ($r \\geq 0$)")

    r_abs_grid = np.linspace(1e-4, np.max(np.abs(r)) * 1.05, 300)
    bound_neg_curve = (2.0 / ((1.0 - r_abs_grid) ** 3)) * (r_abs_grid ** 3) / 6.0
    bound_pos_curve = (2.0 * (r_abs_grid ** 3)) / 6.0

    ax2.plot(r_abs_grid * 100, bound_neg_curve, color="#8c1d1d", linestyle="--", linewidth=1.6, label="Lagrange Bound ($r < 0$)")
    ax2.plot(r_abs_grid * 100, bound_pos_curve, color="#0b4f8a", linestyle=":", linewidth=1.6, label="Lagrange Bound ($r \\geq 0$)")

    ax2.set_yscale("log")
    ax2.set_title("2nd-Order Remainder $|R_2(r)|$ vs. Lagrange Bound", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Magnitude of Daily Return $|r|$ (%)", fontsize=10.5)
    ax2.set_ylabel("Absolute Approximation Error (log scale)", fontsize=10.5)
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    fig2_path = os.path.join("figures", "fig2_taylor_log_returns.pdf")
    plt.savefig(fig2_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved {fig2_path}")


if __name__ == "__main__":
    sp500_df = load_data()
    analyze_compounding(sp500_df)
    analyze_taylor_returns(sp500_df)
