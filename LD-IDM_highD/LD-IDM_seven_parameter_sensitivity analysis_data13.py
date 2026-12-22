import pandas as pd
import numpy as np
import math
import os
import sys

# ===================== [Configuration] =====================
# data13
INPUT_PATH = "data/sensitivity_analysis_data13.xlsx"
OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/LD-IDM_parameter.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/LD-IDM_parameter+10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/LD-IDM_parameter-10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/LD-IDM_parameter-20%1.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/LD-IDM_parameter+20%.xlsx"

# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/alpha+10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/alpha-10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/alpha-20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/alpha+20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/beta+10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/beta-10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/beta-20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/beta+20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/gamma+10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/gamma-10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/gamma-20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/gamma+20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/delta_offset+10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/delta_offset-10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/delta_offset-20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/delta_offset+20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/k1+10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/k1-10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/k1-20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/k1+20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/k2+10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/k2-10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/k2-20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/k2+20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/psi+10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/psi-10%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/psi-20%.xlsx"
# OUTPUT_PATH = "seven_parameter_sensitivity analysis_data13/psi+20%.xlsx"

# Base IDM parameters
s0 = 2.641  # minimum safe distance
T = 1.265  # safe time headway
a_max = 0.776  # maximum acceleration
b = 4.452  # comfortable deceleration
v0 = 29.675  # desired speed
delta = 4.0  # acceleration exponent

# #first parameter
alpha = 0.6675
beta = 0.5847
gamma = 1.1630
delta_offset = 0.2774
k1=1.2886
k2=0.3561
psi = 1.2587

# alpha = 0.6675
# beta = 0.5847
# gamma = 1.1630
# delta_offset = 0.2774
# k1=1.2886
# k2=0.3561
# psi = 1.4587#+20%

# second parameter（+10%）
# alpha = 0.7675
# beta = 0.6847
# gamma = 1.2630
# delta_offset = 0.3774
# k1=1.3886
# k2=0.4561
# psi = 1.3587

# three parameter（-10%）
# alpha = 0.5675
# beta = 0.4847
# gamma = 1.0630
# delta_offset = 0.1774
# k1=1.1886
# k2=0.2561
# psi = 1.1587

# four parameter（-20%）
# alpha = 0.4675
# beta = 0.3847
# gamma = 0.9630
# delta_offset = 0.0774
# k1=1.0886
# k2=0.1561
# psi = 1.0587

#five parameter（+20%）
# alpha = 0.8675
# beta = 0.7847
# gamma = 1.3630
# delta_offset = 0.4774
# k1=1.4886
# k2=0.5561
# psi = 1.4587


# alpha = 0.5969
# beta = 0.8958
# gamma = 1.2441
# delta_offset = 0.1235
# k1 = 1.0749
# k2 = 0.7559
# psi = 1.0943

width = 1.8
dt = 0.04  # simulation time step (defined globally for reuse)

# ===================== 1. Load real data =====================
print("Loading real car-following pair data...")
df = pd.read_excel(INPUT_PATH)
df = df.sort_values(by=["leader_id", "follower_id", "frame"]).reset_index(drop=True)

# Get all car-following pairs
pairs = df[["leader_id", "follower_id"]].drop_duplicates()
print(f"Loaded {len(pairs)} car-following pairs, starting IDM simulation...")

simulation_results = []

# ===================== 2. Run IDM simulation for each pair =====================
for idx, (leader_id, follower_id) in enumerate(pairs.values, 1):
    pair_data = df[(df["leader_id"] == leader_id) & (df["follower_id"] == follower_id)].copy()
    leader = pair_data[pair_data["role"] == "LV"].sort_values("frame").reset_index(drop=True)
    follower = pair_data[pair_data["role"] == "FV"].sort_values("frame").reset_index(drop=True)

    if len(leader) != len(follower):
        print(f"Skip {leader_id} <- {follower_id} | data missing/length mismatch")
        continue

    n_frames = len(leader)
    if n_frames < 2:
        print(f"Skip {leader_id} <- {follower_id} | insufficient frames")
        continue

    # Extract leader core data arrays (pre-processed to avoid repeated access in loop)
    leader_x_arr = leader["x"].values
    leader_v_arr = leader["xVelocity"].values
    leader_accel_arr = leader["xAcceleration"].values  # leader acceleration sequence for trend detection
    leader_width_arr = leader["width"].values
    leader_height_arr = leader["height"].values
    leader_y_arr = leader["y"].values

    # Extract follower fixed parameters
    length_follower = follower["width"].iloc[0]
    width_follower = follower["height"].iloc[0]
    wf = width_follower / 2
    lane_id = follower["laneId"].iloc[0]
    y_real = follower["y"].values  # y remains real throughout

    # Initialize simulation state (only initial frame uses real data, subsequent frames rely on model recursion)
    x_sim = [follower["x"].iloc[0]]
    v_sim = [follower["xVelocity"].iloc[0]]
    a_sim = [follower["xAcceleration"].iloc[0]]
    s_sim = [follower["dhw"].iloc[0]]  # initial gap uses real dhw

    # ===================== Core: IDM model iterative calculation (with leader trend acceleration fine-tuning) =====================
    for i in range(0, n_frames - 1):
        # ---------------------- 1. Get current frame leader real data ----------------------
        x_lead = leader_x_arr[i]
        v_lead = leader_v_arr[i]
        length_lead = leader_width_arr[i]
        width_lead = leader_height_arr[i]
        wl = width_lead / 2
        leader_y = leader_y_arr[i]
        follower_y = y_real[i]

        if lane_id == 6:
            lane_width = 3.9
            y0 = 32.48
            y = follower_y + wf
            leader_y = leader_y + wl
        elif lane_id == 7:
            lane_width = 3.67
            # y0 = 36.265
            y0 = 36.27
            y = follower_y + wf
            leader_y = leader_y + wl
        elif lane_id == 8:
            lane_width = 4.01
            # y0 = 40.105
            y0 = 40.11
            y = follower_y + wf
            leader_y = leader_y + wl

        # ---------------------- 2. Get current follower simulation state ----------------------
        v_curr = v_sim[-1]
        x_curr = x_sim[-1]
        s_curr = s_sim[-1]  # current simulated gap (result from previous iteration)
        last_accel = a_sim[-1]  # previous frame follower acceleration, used for fine-tuning

        # ---------------------- 3. Calculate base model parameters (preserving original custom logic) ----------------------
        # dv = v_lead - v_curr  # speed difference (leader - follower)
        dv = v_curr - v_lead
        delta_y = abs(leader_y - y)  # lateral deviation

        # Deviation angle calculation (with division-by-zero protection)
        if s_curr <= 1e-3:
            deviation_angle = math.pi / 2
        else:
            deviation_angle = math.atan2(delta_y, s_curr)

        # w2 lateral influence coefficient (preserving original logic)
        if s_curr < 150 and s_curr > 1e-3:
            w2 = (math.atan2(delta_y + wl, s_curr) - math.atan2(delta_y - wl, s_curr)) / (
                2 * math.atan2(wl, s_curr)
            )
        else:
            w2 = 0

        # w3 lane offset influence coefficient (preserving original activation logic)
        if delta_y <= 0.1 or (y - y0 <= 0.1 and y - y0 >= 0) or (y - y0 >= -0.1 and y - y0 <= 0):
            w3 = 0
        elif lane_id == 8 and y - y0 > 0.1:
            w3 = 1.2
        elif lane_id == 6 and y - y0 < -0.1:
            w3 = 1.5
        else:
            w3 = 1

        # w1 lateral deviation coefficient (with division-by-zero protection)
        denominator_w1 = max(1e-3, lane_width - width_lead)
        w1 = math.pow(delta_y / denominator_w1, psi)

        # Total offset factor
        OffsetFactor = beta * w1 + gamma * w2 + w3 * delta_offset

        # Desired gap s_star (exactly preserving original写法)
        s_star = s0 + max(0, v_curr * T + (v_curr * dv) / (2 * np.sqrt(a_max * b))) * (1 + alpha * OffsetFactor)

        # Perceived gap & resistance coefficient (preserving original logic)
        Vp = 1 / (1 + k2 * math.tan(deviation_angle))
        s_perceived = (s_curr / math.cos(deviation_angle)) * Vp
        R_thea = 1 + k1 * (math.sin(deviation_angle) ** 2)

        # Base IDM model acceleration (unadjusted)
        base_acc = (a_max * (1 - (v_curr / v0) ** delta - (s_star / s_perceived) ** 2)) / R_thea

        # ---------------------- 4. Core: Fine-tune acceleration based on leader motion trend (core logic) ----------------------
        # Leader motion trend detection: i=0 has no previous frame data, use base acceleration directly
        if i == 0:
            final_acc = last_accel
        else:
            current_leader_accel = leader_accel_arr[i]
            prev_leader_accel = leader_accel_arr[i - 1]

            # Trend detection (strictly following reference logic)
            if current_leader_accel > 0 and current_leader_accel > prev_leader_accel:
                trend = "acceleration increasing"
            elif current_leader_accel > 0 and current_leader_accel < prev_leader_accel:
                trend = "acceleration decreasing"
            elif current_leader_accel < 0 and current_leader_accel < prev_leader_accel:
                trend = "deceleration increasing"
            elif current_leader_accel < 0 and current_leader_accel > prev_leader_accel:
                trend = "deceleration decreasing"
            elif current_leader_accel == prev_leader_accel:
                trend = "uniform acceleration"
            else:
                trend = "no change"

            # Fine-tune acceleration based on trend
            if trend == "uniform acceleration":
                # Leader uniformly accelerating: follower acceleration capped at 0.06, not exceeding previous frame
                final_acc = max(0.06, last_accel)
            elif trend in ["acceleration increasing", "deceleration decreasing", "acceleration decreasing", "deceleration increasing"]:
                # Leader non-uniform: first use base model acceleration, then clamp based on leader accel direction
                leader_accel = current_leader_accel
                if leader_accel >= 0:
                    # Leader accelerating/uniform: follower accel lower bound 0.3, upper bound not exceeding previous frame
                    final_acc = max(0.3, min(last_accel, base_acc))
                else:
                    # Leader decelerating: follower accel upper bound 0.1, not exceeding previous frame
                    final_acc = min(0.1, min(last_accel, base_acc))
            else:
                # No clear trend, use base acceleration directly
                final_acc = base_acc

        # ---------------------- 5. Numerical integration to update state (fixing original integration error) ----------------------
        # Velocity update: with boundary protection, prevent reversing, cap at desired speed
        v_new = v_curr + final_acc * dt
        v_new = max(0.0, v_new)
        v_new = min(v_new, v0)

        # Position update: fix original max(s0,...) error, correct second-order Euler integration
        x_new = x_curr + v_curr * dt + 0.5 * final_acc * dt ** 2

        # Gap update: preserve original s0 lower bound clamping (can be removed if needed)
        s_new = max(s0, leader_x_arr[i + 1] - x_new - length_follower)

        # ---------------------- 6. Save current frame results ----------------------
        a_sim.append(final_acc)
        v_sim.append(v_new)
        x_sim.append(x_new)
        s_sim.append(s_new)

    # Replace follower real data with simulated data
    follower_sim = follower.copy()
    follower_sim["x"] = x_sim
    follower_sim["xVelocity"] = v_sim
    follower_sim["xAcceleration"] = a_sim
    follower_sim["dhw"] = s_sim
    follower_sim["y"] = y_real  # keep y coordinate real

    # Merge leader + simulated follower data
    result_pair = pd.concat([leader, follower_sim], ignore_index=True)
    simulation_results.append(result_pair)

    print(f"Completed pair {idx}/{len(pairs)}: {leader_id} <- {follower_id} | {n_frames} frames")

# ===================== 3. Save final simulation dataset =====================
if simulation_results:
    final_df = pd.concat(simulation_results, ignore_index=True)
    final_df = final_df.sort_values(by=["leader_id", "follower_id", "frame"])
    final_df.to_excel(OUTPUT_PATH, index=False)

    print("\n" + "=" * 60)
    print("IDM simulation dataset generated successfully!")
    print(f"Total car-following pairs: {len(pairs)}")
    print(f"Total data rows: {len(final_df)}")
    print(f"Simulation file saved to: {OUTPUT_PATH}")
    print("=" * 60)
else:
    print("\nNo simulation data generated")
