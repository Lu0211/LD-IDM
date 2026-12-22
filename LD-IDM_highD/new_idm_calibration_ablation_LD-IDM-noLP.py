"""Ablation variant of LD-IDM (no lane-position term).

Calibrated parameters: alpha, beta, fan, gamma, kr, kv  (6 dimensions).
Fixed parameters:      delta = 0.
Disabled term:         lane_position_factor = 0, so the lane-position component
                       is identically zero.

The lateral-offset risk factor therefore keeps two components:

    offset_factor = beta  * (|d| / (lane_width - vehicle_width)) ** fan   # normalized offset
                  + gamma * occlusion_factor(d, L)                      # visual occlusion
                  + delta * 0                                          # disabled

    s_star = (s0 + max(0, v*T + v*dv/(2*sqrt(a*b)))) * (1 + alpha * offset_factor)

and the acceleration keeps the kr / kv corrections:

    vp = 1/(1 + kv*tan(theta)),  R = 1 + kr*sin(theta)^2

NOTE on identifiability: alpha multiplies the whole offset_factor, so the data
identifies alpha*beta and alpha*gamma rather than beta / gamma separately; fan
enters as the exponent of a base smaller than 1 and is only weakly identified.
Expect some of these values to sit on a bound.
"""

import math
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution


class IDMModel:
    def __init__(self, s0=2.0, T=1.6, a=1.5, b=1.67):
        # Basic IDM parameters
        self.s0 = s0  # minimum standstill gap
        self.T = T    # desired time headway
        self.a = a    # maximum acceleration
        self.b = b    # comfortable deceleration

        # Calibrated lateral parameters
        self.alpha = 0.6   # weight of the offset risk factor on the desired gap
        self.beta = 1.2    # weight of the normalized lateral offset
        self.fan = 1.2     # exponent of the normalized lateral offset
        self.gamma = 1.0   # visual occlusion weight
        self.kr = 0.8      # lateral correction weight on the interaction term
        self.kv = 0.5      # velocity projection weight

        # Fixed (not calibrated): lane-position term is disabled
        self.delta = 0.0

        # Vehicle and lane geometry
        self.vehicle_width = 1.8  # m
        self.lane_width = 3.7     # m

    def calculate_offset_factor(self, d, occlusion_factor, lane_position_factor):
        """Lateral-offset risk factor: normalized-offset term + occlusion term."""
        normalized_offset = math.pow(
            math.fabs(d) / (self.lane_width - self.vehicle_width), self.fan
        )
        offset_component = self.beta * normalized_offset
        occlusion_component = self.gamma * occlusion_factor
        lane_position_component = self.delta * lane_position_factor  # delta = 0
        return offset_component + occlusion_component + lane_position_component

    def calculate_occlusion_factor(self, d, L):
        """Visual occlusion factor."""
        L = max(L, 1e-3)
        return (math.atan2(abs(d) + self.vehicle_width / 2, L)
                - math.atan2(abs(d) - self.vehicle_width / 2, L)) / (
            2 * math.atan2(self.vehicle_width, 2 * L))

    def calculate_lane_position_factor(self, lane_position):
        """Lane-position factor (kept for interface compatibility)."""
        if lane_position == "center":
            return 0.5
        elif lane_position == "right_overtake":
            return 1.2
        elif lane_position == "left_overtake":
            return 1.5
        else:
            return 1.0

    def calculate_desired_gap(self, v, delta_v, d, lane_position):
        """Desired gap with the normalized-offset and occlusion terms only."""
        occlusion_factor = self.calculate_occlusion_factor(d, max(1.0, v * self.T))
        lane_position_factor = 0  # disabled (delta = 0 as well)
        offset_factor = self.calculate_offset_factor(d, occlusion_factor, lane_position_factor)

        s_star = self.s0 + max(0.0, v * self.T + (v * delta_v) / (2 * np.sqrt(self.a * self.b)))
        s_star = s_star * (1 + self.alpha * offset_factor)
        return s_star

    def calculate_acceleration(self, v, delta_v, gap, d, lane_position):
        """IDM acceleration with the lateral gap terms plus kr / kv correction."""
        s_star = self.calculate_desired_gap(v, delta_v, d, lane_position)

        # Free-flow term
        speed_term = (v / 33.3) ** 4

        deviation_angle = math.atan2(d, gap)
        vp = 1.0 / (1.0 + self.kv * math.tan(deviation_angle))

        # Interaction (gap) term
        gap_term = (s_star / max((gap / math.cos(deviation_angle)) * vp, 0.1)) ** 2

        # Lateral correction factor on acceleration
        R = 1.0 + self.kr * (math.sin(deviation_angle) ** 2)

        return (self.a * (1.0 - speed_term - gap_term)) / R


class HighDDataLoader:
    def __init__(self, data_path):
        self.data_path = data_path
        self.tracks = None
        self.tracks_meta = None
        self.recording_meta = None
        self.lane_info = {
            "E0_0": {"width": 3.90, "center_y": 32.48},
            "E0_1": {"width": 3.67, "center_y": 36.265},
            "E0_2": {"width": 4.01, "center_y": 40.105},
        }
        self.frame_rate = 25.0
        self._valid_ids_cache = None

    def load_data(self, recording_id):
        """Load one recording of the HighD dataset."""
        track_file = os.path.join(self.data_path, f"{recording_id}_tracks.csv")
        track_meta_file = os.path.join(self.data_path, f"{recording_id}_tracksMeta.csv")
        recording_meta_file = os.path.join(self.data_path, f"{recording_id}_recordingMeta.csv")

        try:
            self.tracks = pd.read_csv(track_file)
            self.tracks_meta = pd.read_csv(track_meta_file)
            try:
                self.recording_meta = pd.read_csv(recording_meta_file)
                if "frameRate" in self.recording_meta.columns:
                    self.frame_rate = float(self.recording_meta["frameRate"].values[0])
                    print(f"Frame rate from recording metadata: {self.frame_rate} Hz")
                else:
                    print(f"frameRate column not found, using default: {self.frame_rate} Hz")
            except Exception as exc:
                print(f"Could not read recording metadata: {exc}, using default: {self.frame_rate} Hz")

            self._valid_ids_cache = None
            print(f"Recording {recording_id} loaded successfully")
            return True
        except FileNotFoundError:
            print(f"Data files for recording {recording_id} not found")
            return False

    def get_vehicle_trajectory(self, vehicle_id):
        """Extract the trajectory of a single vehicle."""
        if self.tracks is None:
            return None

        vehicle_traj = self.tracks[self.tracks["id"] == vehicle_id]
        if vehicle_traj.empty:
            return None

        frames = vehicle_traj["frame"].values
        if "timestamp_ms" in vehicle_traj.columns:
            times = vehicle_traj["timestamp_ms"].values / 1000.0
        else:
            times = frames / self.frame_rate

        x_positions = vehicle_traj["x"].values
        y_positions = vehicle_traj["y"].values
        velocities = vehicle_traj["xVelocity"].values
        accelerations = vehicle_traj["xAcceleration"].values

        lane_positions = []
        for y in y_positions:
            lane_id = self._find_lane_by_position(y)

            if lane_id:
                lane_data = self.lane_info.get(lane_id, {})
                lane_width = lane_data.get("width", 3.7)
                lane_center = lane_data.get("center_y", 0)
                lateral_offset = y - lane_center

                is_overtaking_lane = lane_id.endswith("_2")
                is_overtaking_right_lane = lane_id.endswith("_0")

                if abs(lateral_offset) == 0:
                    position_type = "center"
                else:
                    position_type = "normal"

                if is_overtaking_lane and lateral_offset > 0:
                    position_type = "left_overtake"
                if is_overtaking_right_lane and lateral_offset < 0:
                    position_type = "right_overtake"
            else:
                lane_width = 3.7
                lane_center = 0
                lateral_offset = 0
                position_type = "center"
                is_overtaking_lane = False

            lane_positions.append({
                "lane_id": lane_id,
                "lane_width": lane_width,
                "lateral_offset": lateral_offset,
                "position_type": position_type,
                "is_overtaking_lane": is_overtaking_lane,
            })

        return {
            "frames": frames,
            "times": times,
            "x_positions": x_positions,
            "y_positions": y_positions,
            "velocities": velocities,
            "accelerations": accelerations,
            "lane_positions": lane_positions,
        }

    def _find_lane_by_position(self, y_position):
        """Map a y coordinate to the lane whose center is closest."""
        min_distance = float("inf")
        best_lane = None

        for lane_id, lane_data in self.lane_info.items():
            center_y = lane_data["center_y"]
            distance = abs(y_position - center_y)
            if distance < min_distance and distance < lane_data["width"] / 2:
                min_distance = distance
                best_lane = lane_id

        return best_lane

    def get_leading_vehicle(self, ego_id, frame):
        """Return the closest leading vehicle in the same lane at a given frame."""
        if self.tracks is None:
            return None

        ego_data = self.tracks[(self.tracks["id"] == ego_id) & (self.tracks["frame"] == frame)]
        if ego_data.empty:
            return None

        ego_y = ego_data["y"].values[0]
        ego_lane_id = self._find_lane_by_position(ego_y)
        ego_x = ego_data["x"].values[0]

        if not ego_lane_id:
            return None

        same_lane_vehicles = self.tracks[
            (self.tracks["frame"] == frame)
            & (self.tracks["id"] != ego_id)
            & (self.tracks["x"] > ego_x)
        ]

        if same_lane_vehicles.empty:
            return None

        leading_vehicle = None
        min_distance = float("inf")

        for _, vehicle in same_lane_vehicles.iterrows():
            vehicle_lane_id = self._find_lane_by_position(vehicle["y"])
            if vehicle_lane_id == ego_lane_id:
                distance = vehicle["x"] - ego_x
                if distance < min_distance:
                    min_distance = distance
                    leading_vehicle = vehicle

        if leading_vehicle is not None:
            return {
                "id": leading_vehicle["id"],
                "x": leading_vehicle["x"],
                "y": leading_vehicle["y"],
                "velocity": leading_vehicle["xVelocity"],
            }

        return None

    def get_valid_vehicle_ids(self, min_frames=300, use_cache=True):
        """Vehicles that never change lane and have at least min_frames frames."""
        if self.tracks is None:
            return []

        if use_cache and self._valid_ids_cache is not None:
            return self._valid_ids_cache

        valid_ids = []
        for vehicle_id in self.tracks["id"].unique():
            vehicle_data = self.get_vehicle_trajectory(vehicle_id)
            if vehicle_data is None:
                continue

            if len(vehicle_data["frames"]) < min_frames:
                continue

            lane_ids = [lp["lane_id"] for lp in vehicle_data["lane_positions"] if lp["lane_id"] is not None]
            if len(lane_ids) == 0:
                continue

            if len(set(lane_ids)) == 1:
                valid_ids.append(vehicle_id)

        self._valid_ids_cache = valid_ids
        print(f"Found {len(valid_ids)} valid vehicles (no lane change, frames >= {min_frames})")
        return valid_ids


class IDMParameterCalibrator:
    def __init__(self, data_loader):
        self.data_loader = data_loader
        self.idm_model = IDMModel()

        # Only these six are calibrated; delta stays fixed at 0.
        self.param_names = ["alpha", "beta", "fan", "gamma", "kr", "kv"]
        self.bounds = [
            (0.3, 1.0),  # alpha
            (0.5, 1.5),  # beta
            (1.0, 1.5),  # fan
            (0.8, 1.5),  # gamma
            (0.5, 1.5),  # kr
            (0.3, 0.8),  # kv
        ]
        self.maxiter = 10
        self.popsize = 8

        # Objective weights (keep consistent across all ablation runs)
        self.w_vel = 0.7
        self.w_pos = 0.3

        self.calib_vehicle_ids = []
        self.test_vehicle_ids = []

    def _apply_params(self, params):
        """Assign the six calibrated parameters and force delta to 0."""
        self.idm_model.alpha, self.idm_model.beta, self.idm_model.fan, \
            self.idm_model.gamma, self.idm_model.kr, self.idm_model.kv = params

        # Not calibrated
        self.idm_model.delta = 0.0

    def simulate_vehicle(self, vehicle_data, params):
        """Simulate one vehicle with the calibrated model."""
        self._apply_params(params)

        times = vehicle_data["times"]
        dt = times[1] - times[0] if len(times) > 1 else 0.1

        sim_velocities = np.zeros_like(times)
        sim_velocities[0] = vehicle_data["velocities"][0]
        sim_positions = np.zeros_like(times)
        sim_positions[0] = vehicle_data["x_positions"][0]

        for i in range(len(times) - 1):
            current_velocity = sim_velocities[i]
            current_position = sim_positions[i]

            leading_vehicle = self.data_loader.get_leading_vehicle(
                ego_id=vehicle_data["id"],
                frame=vehicle_data["frames"][i],
            )

            if leading_vehicle is not None:
                delta_v = current_velocity - leading_vehicle["velocity"]
                gap = leading_vehicle["x"] - current_position

                lane_info = vehicle_data["lane_positions"][i]
                lane_position = lane_info["position_type"]
                lateral_offset = lane_info["lateral_offset"]

                acceleration = self.idm_model.calculate_acceleration(
                    current_velocity, delta_v, gap, lateral_offset, lane_position
                )
            else:
                acceleration = self.idm_model.a * (1 - (current_velocity / 33.3) ** 4)

            sim_velocities[i + 1] = sim_velocities[i] + acceleration * dt
            sim_positions[i + 1] = sim_positions[i] + sim_velocities[i] * dt + 0.5 * acceleration * dt ** 2

        return {
            "times": times,
            "velocities": sim_velocities,
            "positions": sim_positions,
            "accelerations": [0.0] + [(sim_velocities[i + 1] - sim_velocities[i]) / dt
                                      for i in range(len(sim_velocities) - 1)],
        }

    def objective_function(self, params):
        """w_vel * speed MSE + w_pos * position MSE over a fixed calibration subset."""
        total_error = 0.0
        valid_vehicles = 0

        if not self.calib_vehicle_ids:
            print("No calibration vehicles available")
            return float("inf")

        print("Current params: " + ", ".join(
            f"{name}={value:.3f}" for name, value in zip(self.param_names, params)
        ))

        for vehicle_id in self.calib_vehicle_ids:
            vehicle_data = self.data_loader.get_vehicle_trajectory(vehicle_id)
            if vehicle_data is None:
                continue

            vehicle_data["id"] = vehicle_id
            sim_result = self.simulate_vehicle(vehicle_data, params)

            vel_error = np.mean((np.array(sim_result["velocities"]) - np.array(vehicle_data["velocities"])) ** 2)
            pos_error = np.mean((np.array(sim_result["positions"]) - np.array(vehicle_data["x_positions"])) ** 2)

            error = self.w_vel * vel_error + self.w_pos * pos_error
            total_error += error
            valid_vehicles += 1

        if valid_vehicles == 0:
            return float("inf")

        return total_error / valid_vehicles

    def calibrate_parameters(self):
        """Calibrate alpha, beta, fan, gamma, kr and kv with differential evolution."""
        print("Starting calibration of " + ", ".join(self.param_names) + " ...")

        valid_vehicle_ids = self.data_loader.get_valid_vehicle_ids(min_frames=300)
        if not valid_vehicle_ids:
            print("No valid vehicles available for calibration")
            return None

        # Fix the calibration subset once so the objective is deterministic
        rng = np.random.default_rng(42)
        sample_size = min(3, len(valid_vehicle_ids))
        self.calib_vehicle_ids = list(rng.choice(valid_vehicle_ids, sample_size, replace=False))
        print(f"Calibration vehicles: {self.calib_vehicle_ids}")

        result = differential_evolution(
            self.objective_function,
            self.bounds,
            strategy="best1bin",
            popsize=self.popsize,
            tol=1e-4,
            mutation=(0.5, 1.0),
            recombination=0.7,
            maxiter=self.maxiter,
            workers=1,
            seed=1,
        )

        self._apply_params(result.x)

        print("Calibration finished")
        print("Optimal params: " + ", ".join(
            f"{name}={value:.4f}" for name, value in zip(self.param_names, result.x)
        ))
        print(f"Final objective: {result.fun:.4f}")

        # Flag parameters that ended on a bound: usually means "not identified"
        for name, value, (lo, hi) in zip(self.param_names, result.x, self.bounds):
            if abs(value - lo) < 1e-6 or abs(value - hi) < 1e-6:
                print(f"  WARNING: {name}={value:.4f} sits on a bound {lo}-{hi} (likely not identified)")

        return result.x

    def evaluate_model(self, best_params=None):
        """Evaluate the calibrated model on a disjoint test subset."""
        if best_params is not None:
            self._apply_params(best_params)

        valid_vehicle_ids = self.data_loader.get_valid_vehicle_ids(min_frames=300)
        if not valid_vehicle_ids:
            print("No valid vehicles available for evaluation")
            return

        remaining = [vid for vid in valid_vehicle_ids if vid not in self.calib_vehicle_ids]
        if not remaining:
            remaining = list(valid_vehicle_ids)

        rng = np.random.default_rng(7)
        sample_size = min(5, len(remaining))
        self.test_vehicle_ids = list(rng.choice(remaining, sample_size, replace=False))

        for vehicle_id in self.test_vehicle_ids:
            vehicle_data = self.data_loader.get_vehicle_trajectory(vehicle_id)
            if vehicle_data is None:
                continue

            vehicle_data["id"] = vehicle_id
            sim_result = self.simulate_vehicle(vehicle_data, best_params)
            self.plot_comparison(vehicle_data, sim_result, vehicle_id)

    def plot_comparison(self, real_data, sim_data, vehicle_id):
        """Plot measured vs simulated speed and position."""
        plt.figure(figsize=(15, 10))

        plt.subplot(2, 1, 1)
        plt.plot(real_data["times"], real_data["velocities"], "b-", label="Measured speed")
        plt.plot(sim_data["times"], sim_data["velocities"], "r--", label="Simulated speed")
        plt.xlabel("Time (s)")
        plt.ylabel("Speed (m/s)")
        plt.title(f"Vehicle {vehicle_id} - speed comparison")
        plt.legend()
        plt.grid(True)

        plt.subplot(2, 1, 2)
        plt.plot(real_data["times"], real_data["x_positions"], "b-", label="Measured position")
        plt.plot(sim_data["times"], sim_data["positions"], "r--", label="Simulated position")
        plt.xlabel("Time (s)")
        plt.ylabel("Position (m)")
        plt.title(f"Vehicle {vehicle_id} - position comparison")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        # plt.savefig(f"vehicle_{vehicle_id}_comparison.png")
        plt.close()


if __name__ == "__main__":
    data_loader = HighDDataLoader(data_path="data")

    if data_loader.load_data(recording_id=13):
        calibrator = IDMParameterCalibrator(data_loader)

        best_params = calibrator.calibrate_parameters()

        if best_params is not None:
            calibrator.evaluate_model(best_params)

            alpha_val, beta_val, fan_val, gamma_val, kr_val, kv_val = best_params
            line = (f"alpha={alpha_val:.4f}, beta={beta_val:.4f}, fan={fan_val:.4f}, "
                    f"gamma={gamma_val:.4f}, kr={kr_val:.4f}, kv={kv_val:.4f}")

            os.makedirs("calibration_parameters", exist_ok=True)
            # File name uses 0.7/0.3 to match the actual objective weights
            with open("calibration_parameters/ablation_LD-IDM-noLP_idm_calibrated_params_0.7.txt", "w") as f:
                f.write(line + "\n")

            print("Calibrated parameters saved: " + line)
