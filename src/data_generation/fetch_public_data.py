"""Fetch real public macroeconomic time series from FRED (St. Louis Fed).

All fetched files are stored in data/raw/ with complete provenance metadata
in data/raw/PROVENANCE.json. No API key is required for FRED public CSV graphs.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.request
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import yaml


def fetch_fred_series(
    series_id: str,
    base_url: str,
    start_date: str,
    end_date: str,
    out_dir: Path,
    timeout: int = 20,
) -> Dict[str, Any]:
    url = f"{base_url}{series_id}&cosd={start_date}&coed={end_date}"
    out_path = out_dir / f"{series_id}.csv"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "CNS-MAFSI-Research/1.0 (academic reproducibility)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
    out_path.write_bytes(raw_bytes)

    df = pd.read_csv(out_path)
    date_col = df.columns[0]
    val_col = df.columns[1]
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    valid = df.dropna(subset=[val_col])
    return {
        "series_id": series_id,
        "url": url,
        "file": str(out_path.relative_to(out_dir.parent.parent)),
        "rows_total": int(len(df)),
        "rows_valid": int(len(valid)),
        "start": str(valid[date_col].iloc[0]) if len(valid) else None,
        "end": str(valid[date_col].iloc[-1]) if len(valid) else None,
        "mean": float(valid[val_col].mean()) if len(valid) else None,
        "std": float(valid[val_col].std()) if len(valid) else None,
        "min": float(valid[val_col].min()) if len(valid) else None,
        "max": float(valid[val_col].max()) if len(valid) else None,
        "status": "downloaded",
    }


def build_monthly_macro_panel(raw_dir: Path, out_path: Path) -> pd.DataFrame:
    """Merge downloaded FRED series into a clean monthly macroeconomic panel."""
    series_map = {
        "CPIAUCSL": ("cpi", "last"),
        "FEDFUNDS": ("fed_funds", "mean"),
        "UNRATE": ("unemployment", "mean"),
        "GDPC1": ("real_gdp", "last"),
        "VIXCLS": ("vix", "mean"),
        "BAMLH0A0HYM2": ("hy_spread", "mean"),
        "TB3MS": ("tbill_3m", "mean"),
    }
    frames = []
    for sid, (col_name, agg) in series_map.items():
        path = raw_dir / f"{sid}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        date_col, val_col = df.columns[0], df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[date_col, val_col]).set_index(date_col)
        monthly = df[[val_col]].resample("ME").agg(agg).rename(columns={val_col: col_name})
        frames.append(monthly)

    if not frames:
        raise RuntimeError("No public FRED series could be downloaded.")

    panel = pd.concat(frames, axis=1).sort_index()
    # Interpolate quarterly real GDP smoothly to monthly
    if "real_gdp" in panel.columns:
        panel["real_gdp"] = panel["real_gdp"].interpolate(method="linear")
        panel["gdp_growth_yoy"] = panel["real_gdp"].pct_change(12) * 100.0
    if "cpi" in panel.columns:
        panel["inflation_yoy"] = panel["cpi"].pct_change(12) * 100.0
    if "fed_funds" in panel.columns:
        panel["rate_change_1m"] = panel["fed_funds"].diff(1)
    if "unemployment" in panel.columns:
        panel["unemp_change_3m"] = panel["unemployment"].diff(3)

    panel = panel.dropna(subset=[c for c in ["inflation_yoy", "fed_funds", "unemployment"] if c in panel.columns])
    panel = panel.ffill().bfill()
    panel.index.name = "date"
    panel.to_csv(out_path)
    return panel


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / "configs" / "dataset_config.yaml").read_text())
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    macro_cfg = cfg["macro_sources"]
    provenance: Dict[str, Any] = {
        "provider": macro_cfg["provider"],
        "license": "Public domain / FRED Terms of Use (academic attribution; ICE BofA series requires attribution to ICE Data Indices, LLC)",
        "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "series": {},
    }

    for sid, desc in macro_cfg["series"].items():
        try:
            info = fetch_fred_series(
                sid,
                macro_cfg["base_url"],
                macro_cfg["start_date"],
                macro_cfg["end_date"],
                raw_dir,
            )
            info["description"] = desc
            provenance["series"][sid] = info
            print(f"[OK] {sid}: {info['rows_valid']} valid rows ({info['start']} to {info['end']})")
        except Exception as exc:
            provenance["series"][sid] = {
                "series_id": sid,
                "description": desc,
                "status": "failed",
                "error": str(exc),
            }
            print(f"[WARN] {sid}: download failed ({exc})")

    (raw_dir / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2))
    out_panel = root / "data" / "processed" / "fred_macro_monthly.csv"
    out_panel.parent.mkdir(parents=True, exist_ok=True)
    panel = build_monthly_macro_panel(raw_dir, out_panel)
    print(f"[DONE] Saved monthly macro panel: {out_panel} shape={panel.shape}")
    print(panel.describe().round(3).to_string())


if __name__ == "__main__":
    main()
