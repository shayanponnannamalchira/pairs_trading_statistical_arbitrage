"""All tunable settings live here. Logic modules read from Config, never hardcode.

CMA, CTRA and QRVO belong in these universes, but Yahoo no longer serves their history, so they
cannot be tested. That is survivorship bias; see the README.
BNY is Bank of New York Mellon, formerly listed as BK.
"""
from dataclasses import dataclass, field

BANKS = ["JPM", "BAC", "WFC", "C", "GS", "MS", "USB", "PNC", "TFC", "SCHW", "COF",
         "BNY", "STT", "FITB", "RF", "KEY", "HBAN", "CFG", "MTB", "NTRS", "ZION"]
ENERGY = ["XOM", "CVX", "COP", "EOG", "SLB", "OXY", "PSX", "MPC", "VLO", "WMB",
          "KMI", "OKE", "HAL", "DVN", "FANG", "BKR", "APA", "EQT"]
UTILITIES = ["NEE", "DUK", "SO", "D", "AEP", "EXC", "SRE", "XEL", "ED", "PEG",
             "WEC", "ES", "EIX", "DTE", "PPL", "FE", "AEE", "CMS", "CNP", "ATO"]
STAPLES = ["PG", "KO", "PEP", "COST", "WMT", "MDLZ", "CL", "KMB", "GIS", "SYY",
           "KR", "HSY", "MKC", "CHD", "CLX", "CAG", "CPB", "TSN", "HRL", "SJM"]
SEMIS = ["NVDA", "AVGO", "AMD", "QCOM", "TXN", "INTC", "MU", "ADI", "AMAT", "LRCX",
         "KLAC", "MCHP", "NXPI", "MPWR", "SWKS", "TER", "ON"]
UNIVERSES = {"banks": BANKS, "energy": ENERGY, "utilities": UTILITIES, "staples": STAPLES, "semis": SEMIS}

# Sectors kept back for the holdout test (statarb/holdout.py). Not used in any earlier run.
HOLDOUT_UNIVERSES = {
    "healthcare": ["JNJ", "PFE", "MRK", "ABT", "BMY", "LLY", "AMGN", "GILD", "MDT", "SYK",
                   "BDX", "BSX", "UNH", "CI", "HUM", "CVS", "TMO", "DHR", "A", "BAX"],
    "industrials": ["HON", "GE", "MMM", "CAT", "DE", "EMR", "ETN", "ITW", "PH", "ROK",
                    "DOV", "CMI", "PCAR", "GD", "LMT", "NOC", "RTX", "UNP", "NSC", "CSX"],
    "insurers": ["AIG", "ALL", "TRV", "PGR", "CB", "MET", "PRU", "AFL", "HIG", "L",
                 "CINF", "WRB", "AJG", "AON", "UNM", "LNC", "GL", "RGA", "PFG", "AIZ"],
    "reits": ["SPG", "O", "PLD", "PSA", "EQR", "AVB", "ESS", "MAA", "UDR", "VTR",
              "WELL", "KIM", "REG", "FRT", "BXP", "HST", "ARE", "CPT", "EXR", "VNO"],
    "retail": ["HD", "LOW", "TGT", "TJX", "ROST", "DG", "DLTR", "AZO", "ORLY", "AAP",
               "BBY", "BBWI", "GAP", "M", "KSS", "ANF", "AEO", "URBN", "TSCO", "ULTA"],
}


@dataclass
class Config:
    # data
    universe: list = field(default_factory=lambda: list(BANKS))
    start: str = "2019-01-01"
    train_end: str = "2022-12-31"   # pair selection + hedge ratios use ONLY data <= this date
    test_start: str = "2023-01-01"  # all reported results use ONLY data >= this date
    end: str | None = None          # None = today
    data_dir: str = "data"
    output_dir: str = "outputs"
    # pair selection
    pvalue_max: float = 0.05
    require_johansen: bool = True   # also require the Johansen trace test at 95%
    min_half_life: float = 2.0
    max_half_life: float = 60.0
    top_n: int = 5
    # strategy
    z_window: int = 60
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    max_hold_days: int = 40
    exec_lag: int = 1               # signal at close t -> filled at close t+exec_lag
    # costs
    cost_bps: float = 5.0           # per side, per leg, on traded notional
    borrow_bps: float = 50.0        # yearly fee on the value of the short leg, charged daily while held
    # hedge ratio (the walk-forward study compares both; main.py uses "static")
    hedge: str = "static"           # "static" = OLS fit frozen at train_end, "kalman" = updated daily
    kalman_memory_days: float = 250.0
    # walk-forward study
    formation_days: int = 756       # 3 years to choose pairs
    trading_days: int = 126         # then 6 months of trading before choosing again
    # ML filter
    ml_horizon: int = 20
    ml_threshold: float | None = None  # None = training-set base rate
    # live (optional)
    live_capital_usd: float = 10_000.0
