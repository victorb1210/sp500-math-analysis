# S&P 500 Compounding & Taylor Approximations of Volatility

**Course:** Advanced Mathematics for Business and Technology (VUB)  
**Author:** Victor Bolocan  
**Live Website:** https://github.com/victorb1210/sp500-math-analysis/
## Research Question
How accurately do continuous first-order ODE compounding models and low-order Taylor series approximations capture long-term wealth accumulation and extreme daily volatility in the S&P 500 (2000–2026)?

## Methodology Overview
1. **Compounding Dynamics (Chapters 1 & 3):** Compares discrete geometric series accumulation against the analytical solution of a nonhomogeneous first-order linear ODE ($W' - \mu W = c$) and empirical S&P 500 monthly Dollar-Cost Averaging.
2. **Log-Return Approximations (Chapter 2):** Evaluates 1st- and 2nd-order Taylor polynomials of $\ln(1+r)$ across market regimes and tests empirical approximation errors against theoretical Lagrange remainder bounds.

## Repository Structure
- `data/sp500_daily.csv`: Historical daily S&P 500 (`^GSPC`) price data (2000–2026).
- `src/get_data.py`: Script used to fetch and clean the dataset.
- `src/analysis.py`: Mathematical modeling and PDF figure generation *(Commit #2)*.
- `figures/`: Vector PDF plots generated for the final report *(Commit #2)*.
- `index.html`: GitHub Pages project presentation *(Commit #3)*.
