"""Inspect control input columns and their value distributions across the Stanford DDL dataset."""

import numpy as np
import pandas as pd

from load import DEFAULT_ROOT, _read_stanford_csv

CONTROL_COLS = [
    # Primary controls
    "roadWheelAngle_rad",
    "throttleCmd_percent",
    "brakeCmd_fl_bar",
    "brakeCmd_fr_bar",
    "brakeCmd_rl_bar",
    "brakeCmd_rr_bar",
    # Measured braking
    "brake_fl_bar",
    "brake_fr_bar",
    "brake_rl_bar",
    "brake_rr_bar",
    "brake_fl_N",
    "brake_fr_N",
    "brake_rl_N",
    "brake_rr_N",
    # Autonomy & drivetrain/assist flags
    "auto_steer_bool",
    "auto_throttle_bool",
    "engineTorque_Nm",
    "GearRatio",
    "clutchEngage_int",
    "LSDengage_percent",
    "ABSactive_bool",
]


def main():
    csvs = sorted((DEFAULT_ROOT / "data").rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSVs found under {DEFAULT_ROOT / 'data'}")

    frames = []
    for path in csvs:
        df = _read_stanford_csv(path)
        present = [c for c in CONTROL_COLS if c in df.columns]
        frames.append(df[present])

    all_df = pd.concat(frames, ignore_index=True)

    print(f"Aggregated {len(csvs)} files ({len(all_df):,} total rows)\n")
    print(
        f"{'Column':<22} {'Dtype':<9} {'Min':>10} {'Max':>10} "
        f"{'Mean':>10} {'Std':>10} {'NonZero%':>9}"
    )
    print("-" * 86)

    for col in CONTROL_COLS:
        if col not in all_df.columns:
            print(f"{col:<22} MISSING")
            continue

        s = all_df[col]
        vals = s.to_numpy(dtype=np.float64)
        nz_pct = 100.0 * np.mean(np.abs(vals) > 1e-6)
        print(
            f"{col:<22} {str(s.dtype):<9} {np.nanmin(vals):10.4f} {np.nanmax(vals):10.4f} "
            f"{np.nanmean(vals):10.4f} {np.nanstd(vals):10.4f} {nz_pct:8.2f}%"
        )

    # Also summarize the combined mean brake command used in load.py
    brake_cmd_cols = [c for c in CONTROL_COLS if c.startswith("brakeCmd_")]
    if len(brake_cmd_cols) == 4:
        mean_brake = all_df[brake_cmd_cols].mean(axis=1).to_numpy(dtype=np.float64)
        nz_pct = 100.0 * np.mean(np.abs(mean_brake) > 1e-6)
        print("-" * 86)
        print(
            f"{'mean_brakeCmd_bar':<22} {'float64':<9} {np.nanmin(mean_brake):10.4f} "
            f"{np.nanmax(mean_brake):10.4f} {np.nanmean(mean_brake):10.4f} "
            f"{np.nanstd(mean_brake):10.4f} {nz_pct:8.2f}%"
        )


if __name__ == "__main__":
    main()