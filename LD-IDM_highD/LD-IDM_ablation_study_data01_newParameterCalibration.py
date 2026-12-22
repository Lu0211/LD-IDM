import pandas as pd
import numpy as np
import math
import os
import sys

# ===================== 【Configuration】 =====================
INPUT_PATH = "data/sensitivity_analysis_data01.xlsx"
# OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_lateral_deviation.xlsx"
# OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_psychology.xlsx"
# OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_occlusion.xlsx"
# OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_lane_position.xlsx"
# OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_no_psychology.xlsx"
# OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_no_occlusion.xlsx"
OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_no_lane_position.xlsx"
# OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM.xlsx"

# ===================== Ensure output directory exists =====================
# output_dir = os.path.dirname(OUTPUT_PATH)
# if output_dir and not os.path.exists(output_dir):
#     os.makedirs(output_dir)
#     print(f"📁 Created output directory: {output_dir}")

# Basic IDM parameters
s0 = 2.641       # minimum safe distance
T = 1.265        # safe time headway
a_max = 0.776    # maximum acceleration
b = 4.452        # comfortable deceleration
v0 = 29.675      # desired speed
delta = 4.0      # acceleration exponent

# LD-IDM
# alpha = 0.6675
# beta = 0.5847
# gamma = 1.1630
# delta_offset = 0.2774
# k1=1.2886   # kr
# k2=0.3561   # kv
# psi = 1.2587  # lateral_deviation
# k1=1.5
# k2=0.8
# psi=0
# alpha = 0

# psychology
# alpha = 0.6466
# beta = 0.6755
# k1=0.8392
# k2=0.8
# psi = 1.5

# visual occlusion
# alpha = 0.3
# gamma = 0.8
# k1=1.2123
# k2=0.8
# psi=0

# lane position
# alpha = 0.4089
# delta_offset = 0.1046
# k1=0.7317
# k2=0.8
# psi=0

# no psychology
# alpha = 0.3
# gamma = 0.8
# delta_offset = 0.1
# k1=1.0015
# k2=0.8
# psi=0

# no visual occlusion
# alpha = 0.3
# beta = 1.126
# delta_offset = 0.1
# k1=0.7884
# k2=0.8
# psi = 1.5

# no lane position
alpha = 0.3
beta = 0.5
gamma = 0.8
k1 = 0.5
k2 = 0.8
psi = 1.5

width = 1.8
dt = 0.04  # simulation time step, reused globally

# ===================== 1. Load real trajectory data =====================
print("Loading real car-following pair data...")
df = pd.read_excel(INPUT_PATH)
df = df.sort_values(by=["leader_id", "follower_id", "frame"]).reset_index(drop=True)

# Get all unique car-following pairs
pairs = df[["leader_id", "follower_id"]].drop_duplicates()
print(f"Loaded {len(pairs)} car-following pairs, starting IDM simulation...")

simulation_results = []

# ===================== 2. Run IDM simulation for each pair =====================
for idx, (leader_id, follower_id) in enumerate(pairs.values, 1):
    pair_data = df[(df["leader_id"] == leader_id) & (df["follower_id"] == follower_id)].copy()
    leader = pair_data[pair_data["role"] == "LV"].sort_values("frame").reset_index(drop=True)
    follower = pair_data[pair_data["role"] == "FV"].sort_values("frame").reset_index(drop=True)

    if len(leader) != len(follower):
        print(f"⏭️ Skip {leader_id} ← {follower_id} | Missing data or length mismatch")
        continue

    n_frames = len(leader)
    if n_frames < 2:
        print(f"⏭️ Skip {leader_id} ← {follower_id} | Insufficient frames")
        continue

    # Extract leader arrays in advance to avoid repeated indexing inside loop
    leader_x_arr = leader["x"].values
    leader_v_arr = leader["xVelocity"].values
    leader_accel_arr = leader["xAcceleration"].values  # leader acceleration sequence for trend analysis
    leader_width_arr = leader["width"].values
    leader_height_arr = leader["height"].values
    leader_y_arr = leader["y"].values

    # Extract fixed follower parameters
    length_follower = follower["width"].iloc[0]
    width_follower = follower["height"].iloc[0]
    wf = width_follower / 2
    lane_id = follower["laneId"].iloc[0]
    y_real = follower["y"].values  # keep follower y as ground truth

    # Initialize simulation states: only first frame uses real observations
    x_sim = [follower["x"].iloc[0]]
    v_sim = [follower["xVelocity"].iloc[0]]
    a_sim = [follower["xAcceleration"].iloc[0]]
    s_sim = [follower["dhw"].iloc[0]]  # initial gap from real dhw

    # ===================== Core: IDM iteration with leader acceleration trend adjustment =====================
    for i in range(0, n_frames - 1):
        # ---------------------- 1. Current leader state ----------------------
        x_lead = leader_x_arr[i]
        v_lead = leader_v_arr[i]
        length_lead = leader_width_arr[i]
        width_lead = leader_height_arr[i]
        wl = width_lead / 2
        leader_y = leader_y_arr[i]
        follower_y = y_real[i]

        # Lane parameter assignment
        if lane_id == 5:
            lane_width = 3.96
            y0 = 22.98
            y = follower_y + wf
            leader_y = leader_y + wl
        elif lane_id == 6:
            lane_width = 3.84
            y0 = 26.88
            y = follower_y + wf
            leader_y = leader_y + wl

        # ---------------------- 2. Current simulated follower state ----------------------
        v_curr = v_sim[-1]
        x_curr = x_sim[-1]
        s_curr = s_sim[-1]  # simulated gap from previous step
        last_accel = a_sim[-1]  # previous follower acceleration for adjustment

        # ---------------------- 3. Compute model terms (preserve original logic) ----------------------
        # dv = v_lead - v_curr  # speed difference: leader - follower
        dv = v_curr - v_lead
        delta_y = abs(leader_y - y)  # lateral offset

        # Deviation angle with division-by-zero protection
        if s_curr <= 1e-3:
            deviation_angle = math.pi / 2
        else:
            deviation_angle = math.atan2(delta_y, s_curr)

        # w2: lateral occlusion factor
        if s_curr < 150 and s_curr > 1e-3:
            w2 = (math.atan2(delta_y + wl, s_curr) - math.atan2(delta_y - wl, s_curr)) / (
                2 * math.atan2(wl, s_curr)
            )
        else:
            w2 = 0

        # w3: lane position factor
        if delta_y <= 0.1 or (y - y0 <= 0.1 and y - y0 >= 0) or (y - y0 >= -0.1 and y - y0 <= 0):
            w3 = 0
        elif lane_id == 6 and y - y0 > 0.1:
            w3 = 1.2
        elif lane_id == 5 and y - y0 < -0.1:
            w3 = 1.5
        else:
            w3 = 1

        # w1: lateral deviation factor with division-by-zero protection
        denominator_w1 = max(1e-3, lane_width - width_lead)
        w1 = math.pow(delta_y / denominator_w1, psi)

        # Total offset factor
        # LD-IDM
        # OffsetFactor = beta * w1 + gamma * w2 + w3 * delta_offset
        # lateral_deviation
        # OffsetFactor = 0
        # psychology
        # OffsetFactor = beta * w1
        # visual occlusion
        # OffsetFactor = gamma * w2
        # lane position
        # OffsetFactor = w3 * delta_offset
        # no psychology
        # OffsetFactor = gamma * w2 + w3 * delta_offset
        # no visual occlusion
        # OffsetFactor = beta * w1 + w3 * delta_offset
        # no lane position
        OffsetFactor = beta * w1 + gamma * w2

        # Desired gap s_star
        # LD-IDM
        # s_star = s0 + max(0, v_curr * T + (v_curr * dv) / (2 * np.sqrt(a_max * b))) * (0 + alpha * OffsetFactor)
        # other ablation cases
        s_star = s0 + max(0, v_curr * T + (v_curr * dv) / (2 * np.sqrt(a_max * b))) * (1 + alpha * OffsetFactor)

        # Perceived gap and resistance coefficient
        Vp = 1 / (1 + k2 * math.tan(deviation_angle))
        s_perceived = (s_curr / math.cos(deviation_angle)) * Vp
        R_thea = 1 + k1 * (math.sin(deviation_angle) ** 2)

        # Base IDM acceleration before trend adjustment
        base_acc = (a_max * (1 - (v_curr / v0) ** delta - (s_star / s_perceived) ** 2)) / R_thea
        # final_acc = base_acc

        # ---------------------- 4. Adjust acceleration according to leader motion trend ----------------------
        # i=0 has no previous leader acceleration, use the last acceleration directly
        if i == 0:
            final_acc = last_accel
        else:
            current_leader_accel = leader_accel_arr[i]
            prev_leader_accel = leader_accel_arr[i - 1]

            # Trend classification
            if current_leader_accel > 0 and current_leader_accel > prev_leader_accel:
                trend = "accelerating_increasing"
            elif current_leader_accel > 0 and current_leader_accel < prev_leader_accel:
                trend = "accelerating_decreasing"
            elif current_leader_accel < 0 and current_leader_accel < prev_leader_accel:
                trend = "decelerating_increasing"
            elif current_leader_accel < 0 and current_leader_accel > prev_leader_accel:
                trend = "decelerating_decreasing"
            elif current_leader_accel == prev_leader_accel:
                trend = "constant_acceleration"
            else:
                trend = "no_clear_trend"

            # Acceleration adjustment rules
            if trend == "constant_acceleration":
                # Leader accelerates constantly: keep follower acceleration as previous
                # other ablation
                # final_acc = max(0.06, last_accel)
                # LD-IDM
                final_acc = max(0.3, last_accel)
            elif trend in ["accelerating_increasing", "decelerating_decreasing",
                           "accelerating_decreasing", "decelerating_increasing"]:
                # Non-constant leader motion: start from base_acc then clamp
                leader_accel = current_leader_accel
                if leader_accel >= 0:
                    # Leader is accelerating: lower bound 0.5, not smaller than previous acceleration
                    final_acc = max(0.5, max(last_accel, base_acc))
                else:
                    # Leader is decelerating
                    # other ablation
                    final_acc = min(0.1, min(last_accel, base_acc))
                    # LD-IDM
                    # final_acc = min(0.1, max(last_accel, base_acc))
            else:
                # No clear trend, use base acceleration directly
                final_acc = base_acc

        # ---------------------- 5. Numerical integration with boundary constraints ----------------------
        # Speed update: no reverse driving, capped at non-negative
        v_new = v_curr + final_acc * dt
        v_new = max(0.0, v_new)
        # v_new = min(v_new, v0)

        # Position update
        # other ablation
        # x_new = x_curr + v_curr * dt + 0.5 * final_acc * dt ** 2
        x_new = x_curr + v_new * dt + 0.5 * final_acc * dt ** 2

        # Update gap, bounded below by minimum safe distance
        s_new = max(s0, leader_x_arr[i + 1] - x_new - length_follower)

        # ---------------------- 6. Append current frame results ----------------------
        a_sim.append(final_acc)
        v_sim.append(v_new)
        x_sim.append(x_new)
        s_sim.append(s_new)

    # Replace follower fields with simulated values
    follower_sim = follower.copy()
    follower_sim["x"] = x_sim
    follower_sim["xVelocity"] = v_sim
    follower_sim["xAcceleration"] = a_sim
    follower_sim["dhw"] = s_sim
    follower_sim["y"] = y_real  # retain real lateral position

    # Combine leader and simulated follower
    result_pair = pd.concat([leader, follower_sim], ignore_index=True)
    simulation_results.append(result_pair)

    print(f"✅ Completed {idx}/{len(pairs)} | {leader_id} ← {follower_id} | Total frames: {n_frames}")

# ===================== 3. Export simulation dataset =====================
if simulation_results:
    final_df = pd.concat(simulation_results, ignore_index=True)
    final_df = final_df.sort_values(by=["leader_id", "follower_id", "frame"])
    final_df.to_excel(OUTPUT_PATH, index=False)

    print("\n" + "=" * 60)
    print("🎉 IDM simulation dataset finished!")
    print(f"📊 Total car-following pairs: {len(pairs)}")
    print(f"📊 Total data rows: {len(final_df)}")
    print(f"📁 Output saved to: {OUTPUT_PATH}")
    print("=" * 60)
else:
    print("\n❌ No simulation data generated")
