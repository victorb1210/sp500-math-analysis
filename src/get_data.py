mkdir -p ~/Desktop/sp500-math-analysis/src
cd ~/Desktop/sp500-math-analysis
python3 -m venv venv
source venv/bin/activate
pip install yfinance pandas

cat << 'EOF' > src/get_data.py
import os
import pandas as pd
import yfinance as yf


def fetch_sp500_data(start_date="2000-01-01", end_date="2026-11-26"):
    os.makedirs("data", exist_ok=True)
    df = yf.download("^GSPC", start=start_date, end=end_date, progress=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index.name = "Date"
    output_path = os.path.join("data", "sp500_daily.csv")
    df.to_csv(output_path)
    print(f"Saved {len(df)} trading days to {output_path}")


if __name__ == "__main__":
    fetch_sp500_data()
EOF

python src/get_data.py
