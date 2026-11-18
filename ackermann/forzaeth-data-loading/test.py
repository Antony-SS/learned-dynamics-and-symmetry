from load import DEFAULT_ROOT, load_forzaeth_drive, make_horizon_windows

bag_path = DEFAULT_ROOT / "data" / "train" / "ex-easy-r1_2023-06-12-20-54-23.bag"

drive = load_forzaeth_drive(bag_path)
init_pos, init_rot, init_vel, ctrl_seq, dt_seq, target_pos = make_horizon_windows(drive, horizon=20)

print(f"Windows:    {len(init_pos)}")
print(f"ctrl_seq:   {ctrl_seq.shape}")
print(f"target_pos: {target_pos.shape}")
print(f"Sample ctrl (servo, motor): {ctrl_seq[0, 0]}")