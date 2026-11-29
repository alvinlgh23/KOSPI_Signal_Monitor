# KOSPI Signal Monitor

<img width="1440" height="777" alt="Screenshot 2026-05-12 at 3 07 07 PM" src="https://github.com/user-attachments/assets/7b4d8c06-c6a9-4058-8dca-7f490c554843" />

<img width="1440" height="722" alt="Screenshot 2026-05-12 at 3 07 39 PM" src="https://github.com/user-attachments/assets/ef447652-c9a3-42e0-bb08-3c217e3573fe" />



An exploratory econometric dashboard for checking candidate relationships between the KOSPI Composite (`^KS11`) and a small set of market proxies: semiconductors, USD/KRW, consumer stocks, listed K-pop agency stocks, and optional foreign-flow data.

The app uses Granger causality tests, OLS correlation/regression summaries, GARCH(1,1) volatility estimates, and wavelet signal/noise diagnostics. Outputs should be read as descriptive research signals, not proof of causality and not trading advice.

The dashboard also includes an export-earnings snapshot comparing semiconductors, ICT exports excluding semiconductors, and K-content categories such as games, music/K-pop, and broadcast/video/K-drama.

## Quick start

```bash
pip install -r requirements_v2.txt
python KOSPI_Backend_v2.py
```

Then open `http://localhost:8000`.

## What the sweep tests

`POST /sweep` takes a list of factors and a timeframe (`3m`, `6m`, `1y` or `2y`) and tests each factor against the KOSPI:

| Factor | Proxy |
|---|---|
| `tech` | SK Hynix + Samsung Electronics (semiconductor and AI chip demand) |
| `macro` | USD/KRW exchange rate (FX stress) |
| `consumption` | Amorepacific, LG H&H, LG Electronics, Hyundai, Kia, BGF Retail |
| `cultural` | Listed K-pop agencies: HYBE, SM, JYP, YG, Cube, FNC, RBW, Fantagio |
| `foreign_flow` | Net foreign KOSPI buying and selling (pykrx, when available) |

The response ranks the factors and adds a GARCH(1,1) volatility read, a regime label and a plain-language interpretation.

## API

| Endpoint | What it returns |
|---|---|
| `GET /` | the dashboard (`Frontend/dashboard_v4.html`) |
| `GET /health` | service and data-source status |
| `POST /sweep` | the factor sweep described above |
| `GET /exports` | the export-earnings snapshot (semiconductors, ICT, K-content) |
| `GET /exports/composition` | the export composition tracker data |
| `GET /exports-tracker` | the export composition tracker page |

## Export composition tracker

Open `http://localhost:8000/exports-tracker` for Korea's goods-export structure by MOTIR's 20 major items:
each industry's share of total exports, change vs the same month a year earlier, contribution to headline
YoY growth, industry-group weights, concentration (HHI), and a share-over-time trend.

- Data: `data/motir_exports.json`, copied from MOTIR's monthly "수출입 동향" press releases (published on the 1st of each month).
- To add a month, append a `"YYYY-MM"` entry with `total` and `items` (`{"v": 억 달러, "yoy": %}`) and the `source_url`; then run `pytest`. The dataset-consistency test checks item names, coverage, and that contributions reconcile with headline growth.
- API: `GET /exports/composition?month=YYYY-MM` (latest month when omitted).
- Prior-year shares are implied from published YoY rates; services (K-content) are excluded because they are not goods exports.

## Use in CHAINSTOX

[CHAINSTOX](https://github.com/alvinlgh23/Market-Valuation-Engine) includes this repository as a nested engine. Its South Korea macro page shows the factor sweep and the export snapshot.

## Tests

```bash
python -m pytest
```

## Data sources

- Benchmark: Yahoo Finance `^KS11` KOSPI Composite.
- Stock proxies: yfinance Korean tickers.
- Cultural proxy: HYBE, SM Entertainment, JYP Entertainment, YG Entertainment, Cube Entertainment, FNC Entertainment, RBW, and Fantagio.
- Export earnings snapshot: MOTIR/MSIT 2025 annual exports / ICT exports, KOCCA 2025 content-industry trend totals, and latest available detailed content-category splits.
- FX macro proxy: FRED `DEXKOUS`, with yfinance `KRW=X` fallback.
- Foreign-flow proxy: `pykrx`, only when KRX credentials/environment work locally.

## Accuracy notes

- Granger p-values are Bonferroni-adjusted across the tested lag window.
- Multiple sectors are screened, so results still need external validation and out-of-sample testing.
- Wavelet denoising is full-sample and descriptive; it is not safe to interpret as a real-time trading filter.
- The frontend chart plots observed indexed proxy history returned by the backend. It does not generate synthetic history.
- Scores combine adjusted p-value, correlation, and OLS R-squared into a heuristic 0-10 scale. They are useful for ranking candidates, not for estimating expected returns.
