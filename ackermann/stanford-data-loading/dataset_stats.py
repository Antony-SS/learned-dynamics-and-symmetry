"""Print datapoint counts, durations, and spatial split stats for the Stanford DDL dataset."""

import numpy as np

from load import DEFAULT_ROOT, load_stanford_drive

MIN_VX = 1.0        # Filter out stationary/pit-lane noise (m/s)
Y_SPLIT = -200.0    # North/South split line (posN_m)
BUFFER = 10.0       # +/- buffer around split line (m)


def main():
    csvs = sorted((DEFAULT_ROOT / "data").rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSVs found under {DEFAULT_ROOT / 'data'}")

    print(
        f"{'File':<18} {'Points':>9} {'Active':>9} {'Dur(s)':>8} "
        f"{'Hz':>6} {'North':>9} {'South':>9}"
    )
    print("-" * 75)

    total_pts = 0
    total_active = 0
    total_dur = 0.0
    total_north = 0
    total_south = 0
    dts = []

    for path in csvs:
        try:
            d = load_stanford_drive(path)
        except Exception as e:
            print(f"{path.name:<18} SKIPPED ({e})")
            continue

        n_pts = len(d.position)
        active = d.velocity_body[:, 0] > MIN_VX
        n_active = int(active.sum())
        dur = float(d.dt.sum())
        hz = 1.0 / float(np.median(d.dt))

        y = d.position[:, 1]
        n_north = int((active & (y > Y_SPLIT + BUFFER)).sum())
        n_south = int((active & (y < Y_SPLIT - BUFFER)).sum())

        total_pts += n_pts
        total_active += n_active
        total_dur += dur
        total_north += n_north
        total_south += n_south
        dts.append(d.dt)

        print(
            f"{path.name:<18} {n_pts:9,d} {n_active:9,d} {dur:8.1f} "
            f"{hz:6.1f} {n_north:9,d} {n_south:9,d}"
        )

    all_dt = np.concatenate(dts)
    print("-" * 75)
    print(
        f"{'TOTAL (' + str(len(dts)) + ' files)':<18} {total_pts:9,d} {total_active:9,d} "
        f"{total_dur:8.1f} {1.0 / np.median(all_dt):6.1f} {total_north:9,d} {total_south:9,d}"
    )
    print(f"\nTotal duration:   {total_dur / 60.0:.2f} minutes")
    print(f"Active (vx>{MIN_VX}m/s): {100.0 * total_active / total_pts:.1f}% of raw datapoints")
    print(f"Median dt:        {np.median(all_dt) * 1000:.2f} ms (max: {np.max(all_dt) * 1000:.2f} ms)")
    print(f"North / South:    {total_north:,d} ({100.0 * total_north / total_active:.1f}%) / "
          f"{total_south:,d} ({100.0 * total_south / total_active:.1f}%)")


if __name__ == "__main__":
    main()