import pandas as pd
import numpy as np

# ===================== File Path Configuration =====================
#data01
# REAL_PATH = "data/sensitivity_analysis_data01.xlsx"
# SIM_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_lateral_deviation.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/error_LD-IDM_lateral_deviation.xlsx"
# SIM_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_psychology.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/error_LD-IDM_psychology.xlsx"
# SIM_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_occlusion.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/error_LD-IDM_occlusion.xlsx"
# SIM_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_lane_position.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/error_LD-IDM_lane_position.xlsx"
# SIM_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_no_psychology.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/error_LD-IDM_no_psychology.xlsx"
# SIM_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_no_occlusion.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/error_LD-IDM_no_occlusion.xlsx"
# SIM_PATH = "ablation_study_data01_newParameterCalibration/LD-IDM_no_lane_position.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data01_newParameterCalibration/error_LD-IDM_no_lane_position.xlsx"

#data13
REAL_PATH = "data/sensitivity_analysis_data13.xlsx"
# SIM_PATH = "ablation_study_data13_newParameterCalibration/LD-IDM_lateral_deviation.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data13_newParameterCalibration/error_LD-IDM_lateral_deviation.xlsx"
# SIM_PATH = "ablation_study_data13_newParameterCalibration/LD-IDM_psychology.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data13_newParameterCalibration/error_LD-IDM_psychology.xlsx"
# SIM_PATH = "ablation_study_data13_newParameterCalibration/LD-IDM_occlusion.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data13_newParameterCalibration/error_LD-IDM_occlusion.xlsx"
# SIM_PATH = "ablation_study_data13_newParameterCalibration/LD-IDM_lane_position.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data13_newParameterCalibration/error_LD-IDM_lane_position.xlsx"
# SIM_PATH = "ablation_study_data13_newParameterCalibration/LD-IDM_no_psychology.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data13_newParameterCalibration/error_LD-IDM_no_psychology.xlsx"
# SIM_PATH = "ablation_study_data13_newParameterCalibration/LD-IDM_no_occlusion.xlsx"
# ERROR_OUTPUT_PATH = "ablation_study_data13_newParameterCalibration/error_LD-IDM_no_occlusion.xlsx"
SIM_PATH = "ablation_study_data13_newParameterCalibration/LD-IDM_no_lane_position.xlsx"
ERROR_OUTPUT_PATH = "ablation_study_data13_newParameterCalibration/error_LD-IDM_no_lane_position.xlsx"

# ===================== Load Data =====================
print("Loading data...")
df_real = pd.read_excel(REAL_PATH)
df_sim = pd.read_excel(SIM_PATH)

df_real = df_real.sort_values(["leader_id", "follower_id", "frame"]).reset_index(drop=True)
df_sim = df_sim.sort_values(["leader_id", "follower_id", "frame"]).reset_index(drop=True)

pairs = df_real[["leader_id", "follower_id"]].drop_duplicates().values.tolist()
print(f"Total {len(pairs)} car-following pairs")

error_results = []

# ===================== Calculate Pair by Pair =====================
for idx, (lid, fid) in enumerate(pairs, 1):

    # Extract real & simulated data
    real_pair = df_real[(df_real["leader_id"] == lid) & (df_real["follower_id"] == fid)]
    sim_pair = df_sim[(df_sim["leader_id"] == lid) & (df_sim["follower_id"] == fid)]

    real_follower = real_pair[real_pair["role"] == "FV"].sort_values("frame").reset_index(drop=True)
    sim_follower = sim_pair[sim_pair["role"] == "FV"].sort_values("frame").reset_index(drop=True)
    real_leader = real_pair[real_pair["role"] == "LV"].sort_values("frame").reset_index(drop=True)

    N = min(len(real_follower), len(sim_follower))

    # Truncate and align
    real_follower = real_follower.iloc[:N]
    sim_follower = sim_follower.iloc[:N]
    real_leader = real_leader.iloc[:N]

    # ===================== [Key] Check for inf/NaN -> discard the entire pair if found =====================
    def is_valid(arr):
        return np.isfinite(arr).all()

    try:
        # Real values
        a_real = real_follower["xAcceleration"].values.astype(np.float64)
        v_real = real_follower["xVelocity"].values.astype(np.float64)
        x_real = real_follower["x"].values.astype(np.float64)
        x_lead_real = real_leader["x"].values.astype(np.float64)
        w_lead_real = real_leader["width"].values.astype(np.float64)
        # gap_real = real_follower["dhw"].values.astype(np.float64)
        gap_real = abs(x_lead_real - x_real - w_lead_real)

        # Simulated values
        a_sim = sim_follower["xAcceleration"].values.astype(np.float64)
        v_sim = sim_follower["xVelocity"].values.astype(np.float64)
        x_sim = sim_follower["x"].values.astype(np.float64)
        x_lead_sim = real_leader["x"].values.astype(np.float64)
        w_lead_sim = real_leader["width"].values.astype(np.float64)
        length_follower = real_follower["width"].values.astype(np.float64)
        gap_sim = abs(x_lead_sim - x_sim - w_lead_sim)
        # gap_sim = max(0, max(2.641, abs(x_lead_sim - x_sim)) - w_lead_sim)
        # gap_sim = x_lead_sim - x_sim - length_follower
        # gap_sim = sim_follower["dhw"].values.astype(np.float64)

        # ===================== [Strict validation: any inf/nan -> discard this pair] =====================
        if not (is_valid(a_real) and is_valid(a_sim) and
                is_valid(v_real) and is_valid(v_sim) and
                is_valid(gap_real) and is_valid(gap_sim)):
            print(f"[Discarded] {lid} <- {fid} | contains inf/illegal values")
            continue

        # Calculate gaps (absolute values preserve original logic)
        gap_real = abs(gap_real)
        gap_sim = abs(gap_sim)

        # ===================== Standard metric calculations =====================
        acc_mse = np.mean((a_sim - a_real) ** 2)
        vel_mae = np.mean(np.abs(v_sim - v_real))
        # gap_mse = np.mean((gap_sim - gap_real) ** 2)
        gap_mae = np.mean(np.abs(gap_sim - gap_real))
        vel_rmse = np.sqrt(np.mean((v_sim - v_real) ** 2))
        # Velocity MAPE (avoid division by zero)
        vel_mape = np.mean(np.abs((v_sim - v_real) / (v_real + 1e-6))) * 100

        # Save results
        # error_results.append({
        #     "leader_id": lid,
        #     "follower_id": fid,
        #     "acceleration_MSE": float(acc_mse),
        #     "velocity_MAE": float(vel_mae),
        #     "gap_MSE": float(gap_mse),
        #     "frames": N
        # })
        # Save results
        error_results.append({
            "leader_id": lid,
            "follower_id": fid,
            "acceleration_MSE": float(acc_mse),
            "velocity_MAE": float(vel_mae),
            "velocity_RMSE": float(vel_rmse),
            "velocity_MAPE(%)": float(vel_mape),
            "gap_MAE": float(gap_mae),
            "frames": N
        })

        print(f"[OK] {idx}/{len(pairs)} | {lid} <- {fid} | frames: {N}")

    except:
        # Any error -> discard this pair
        print(f"[Discarded] {lid} <- {fid} | data anomaly")
        continue

# ===================== Save Results =====================
error_df = pd.DataFrame(error_results)
error_df.to_excel(ERROR_OUTPUT_PATH, index=False)

# ===================== Overall Average =====================
M = len(error_df)
avg_acc = error_df["acceleration_MSE"].mean()
avg_vel = error_df["velocity_MAE"].mean()
# avg_gap = error_df["gap_MSE"].mean()
avg_vel_rmse = error_df["velocity_RMSE"].mean()
avg_vel_mape = error_df["velocity_MAPE(%)"].mean()
avg_gap_mae = error_df["gap_MAE"].mean()

print("\n" + "="*70)
print(f"Total car-following pairs M = {M}")
print("Error calculation completed!")
print(f"Per-pair error results saved to: {ERROR_OUTPUT_PATH}")
print("\nAverage error across all car-following pairs:")
print(f"Average acceleration MSE = {avg_acc:.6f}")
print(f"Average velocity MAE     = {avg_vel:.6f}")
print(f"Average velocity RMSE    = {avg_vel_rmse:.6f}")
print(f"Average velocity MAPE(%) = {avg_vel_mape:.6f}")
print(f"Average gap MAE         = {avg_gap_mae:.6f}")
# print(f"Average gap MSE = {avg_gap:.6f}")
print("="*70)