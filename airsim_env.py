"""
AirSim Drone Racing Environment for Reinforcement Learning
Compatible with Gymnasium and Stable-Baselines3
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import airsim
import cv2
from typing import Tuple, Dict, Any, Optional
import time
from track_generator import TrackGenerator


class AirSimDroneRacingEnv(gym.Env):
    """
    Custom Environment for AirSim Drone Racing that follows gymnasium interface
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self,
                 track_type: str = "circular",
                 num_gates: int = 10,
                 image_shape: Tuple[int, int] = (84, 84),
                 max_steps: int = 1000,
                 ip_address: str = "127.0.0.1",
                 step_length: float = 0.25,
                 seed: Optional[int] = None):
        """
        Initialize the AirSim drone racing environment

        Args:
            track_type: Type of track ("circular", "figure8", "spiral", "random")
            num_gates: Number of gates in the track
            image_shape: Shape of observation images (height, width)
            max_steps: Maximum steps per episode
            ip_address: IP address of AirSim instance
            step_length: Duration of each action step in seconds
            seed: Random seed
        """
        super().__init__()

        self.track_type = track_type
        self.num_gates = num_gates
        self.image_shape = image_shape
        self.max_steps = max_steps
        self.step_length = step_length
        self.seed_value = seed

        # Connect to AirSim
        self.client = airsim.MultirotorClient(ip=ip_address)
        self.client.confirmConnection()
        print("Connected to AirSim")

        # Generate track
        self.track_generator = TrackGenerator(
            num_gates=num_gates,
            track_radius=60.0,
            gate_size=5.0,
            min_height=-10.0,
            max_height=-50.0,
            seed=seed
        )
        self.gates = self.track_generator.generate_track(track_type)
        print(f"Generated {track_type} track with {len(self.gates)} gates")

        # State variables
        self.current_step = 0
        self.current_gate = 0
        self.gates_passed = 0
        self.prev_distance = None
        self.collision_count = 0

        # Define action space: [throttle, roll, pitch, yaw_rate]
        # Throttle: -1 to 1 (vertical velocity)
        # Roll: -1 to 1 (tilt left/right)
        # Pitch: -1 to 1 (tilt forward/backward)
        # Yaw rate: -1 to 1 (rotation rate)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(4,),
            dtype=np.float32
        )

        # Define observation space: RGB image + depth + state vector
        # State vector: [relative_x, relative_y, relative_z, velocity_x, velocity_y, velocity_z, gates_passed]
        self.observation_space = spaces.Dict({
            "image": spaces.Box(
                low=0,
                high=255,
                shape=(*image_shape, 3),
                dtype=np.uint8
            ),
            "state": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(7,),
                dtype=np.float32
            )
        })

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[Dict, Dict]:
        """Reset the environment"""
        super().reset(seed=seed)

        # Reset AirSim
        self.client.reset()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)

        # Generate new track if random seed changes
        if seed is not None and seed != self.seed_value:
            self.seed_value = seed
            self.track_generator = TrackGenerator(
                num_gates=self.num_gates,
                seed=seed
            )
            self.gates = self.track_generator.generate_track(self.track_type)

        # Set starting position
        start_pos, start_orient = self.track_generator.get_start_pose()
        self.client.simSetVehiclePose(
            airsim.Pose(start_pos, start_orient),
            True
        )

        # Hover
        time.sleep(0.5)
        self.client.moveToZAsync(start_pos.z_val, 1).join()
        self.client.hoverAsync().join()

        # Reset state
        self.current_step = 0
        self.current_gate = 0
        self.gates_passed = 0
        self.collision_count = 0
        self.prev_distance = self._get_distance_to_gate(self.current_gate)

        obs = self._get_obs()
        info = self._get_info()

        return obs, info

    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, bool, Dict]:
        """Execute one step in the environment"""
        self.current_step += 1

        # Parse action: [throttle, roll, pitch, yaw_rate]
        throttle = float(action[0]) * 10.0  # Scale to m/s
        roll = float(action[1])
        pitch = float(action[2])
        yaw_rate = float(action[3]) * 2.0  # Scale to rad/s

        # Execute action using velocity control
        quad_vel = self.client.getMultirotorState().kinematics_estimated.linear_velocity

        # Apply action
        vx = pitch * 10.0  # Forward/backward
        vy = roll * 10.0   # Left/right
        vz = throttle      # Up/down

        self.client.moveByVelocityZAsync(
            vx, vy, quad_vel.z_val + vz,
            self.step_length,
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            airsim.YawMode(True, yaw_rate)
        ).join()

        # Get observation and reward
        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._check_termination()
        truncated = self.current_step >= self.max_steps
        info = self._get_info()

        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> Dict:
        """Get current observation"""
        # Get image from front camera
        responses = self.client.simGetImages([
            airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)
        ])

        if responses and responses[0].width > 0:
            img1d = np.frombuffer(responses[0].image_data_uint8, dtype=np.uint8)
            img_rgb = img1d.reshape(responses[0].height, responses[0].width, 3)
            img_rgb = cv2.resize(img_rgb, self.image_shape)
        else:
            img_rgb = np.zeros((*self.image_shape, 3), dtype=np.uint8)

        # Get state vector
        state = self.client.getMultirotorState()
        drone_pos = state.kinematics_estimated.position
        drone_vel = state.kinematics_estimated.linear_velocity

        # Relative position to next gate
        gate = self.gates[self.current_gate]
        gate_pos = gate["position"]

        rel_x = gate_pos[0] - drone_pos.x_val
        rel_y = gate_pos[1] - drone_pos.y_val
        rel_z = gate_pos[2] - drone_pos.z_val

        state_vector = np.array([
            rel_x, rel_y, rel_z,
            drone_vel.x_val, drone_vel.y_val, drone_vel.z_val,
            float(self.gates_passed) / self.num_gates
        ], dtype=np.float32)

        return {
            "image": img_rgb,
            "state": state_vector
        }

    def _compute_reward(self) -> float:
        """Compute reward for current state"""
        reward = 0.0

        # Get current position
        state = self.client.getMultirotorState()
        drone_pos = state.kinematics_estimated.position
        drone_pos_np = np.array([drone_pos.x_val, drone_pos.y_val, drone_pos.z_val])

        # Check collision
        collision_info = self.client.simGetCollisionInfo()
        if collision_info.has_collided:
            self.collision_count += 1
            reward -= 100.0
            return reward

        # Distance to current gate
        current_distance = self._get_distance_to_gate(self.current_gate)

        # Reward for getting closer to gate
        if self.prev_distance is not None:
            distance_reward = (self.prev_distance - current_distance) * 0.5
            reward += distance_reward

        self.prev_distance = current_distance

        # Check if passed through gate
        if self._check_gate_passed(self.current_gate):
            reward += 200.0  # Large reward for passing gate
            self.current_gate = (self.current_gate + 1) % self.num_gates
            self.gates_passed += 1
            print(f"Gate {self.gates_passed}/{self.num_gates} passed!")

            # Update distance to next gate
            self.prev_distance = self._get_distance_to_gate(self.current_gate)

        # Small time penalty to encourage speed
        reward -= 0.1

        # Bonus for completing the track
        if self.gates_passed >= self.num_gates:
            reward += 1000.0

        return reward

    def _get_distance_to_gate(self, gate_idx: int) -> float:
        """Calculate Euclidean distance to specified gate"""
        state = self.client.getMultirotorState()
        drone_pos = state.kinematics_estimated.position

        gate = self.gates[gate_idx]
        gate_pos = gate["position"]

        distance = np.sqrt(
            (gate_pos[0] - drone_pos.x_val) ** 2 +
            (gate_pos[1] - drone_pos.y_val) ** 2 +
            (gate_pos[2] - drone_pos.z_val) ** 2
        )

        return distance

    def _check_gate_passed(self, gate_idx: int) -> bool:
        """Check if drone has passed through the gate"""
        state = self.client.getMultirotorState()
        drone_pos = state.kinematics_estimated.position

        gate = self.gates[gate_idx]
        gate_pos = gate["position"]
        gate_size = gate["size"]

        # Simple check: if within gate bounds
        dx = abs(gate_pos[0] - drone_pos.x_val)
        dy = abs(gate_pos[1] - drone_pos.y_val)
        dz = abs(gate_pos[2] - drone_pos.z_val)

        # Check if within gate volume (slightly larger for easier passing)
        threshold = gate_size * 0.8
        if dx < threshold and dy < threshold and dz < threshold:
            return True

        return False

    def _check_termination(self) -> bool:
        """Check if episode should terminate"""
        # Terminate on collision
        collision_info = self.client.simGetCollisionInfo()
        if collision_info.has_collided:
            print("Episode terminated: Collision detected")
            return True

        # Terminate if completed track
        if self.gates_passed >= self.num_gates:
            print("Episode terminated: Track completed!")
            return True

        # Terminate if too many collisions
        if self.collision_count > 3:
            print("Episode terminated: Too many collisions")
            return True

        # Terminate if too far from track
        min_distance = min([self._get_distance_to_gate(i) for i in range(self.num_gates)])
        if min_distance > 200.0:
            print("Episode terminated: Too far from track")
            return True

        return False

    def _get_info(self) -> Dict:
        """Get additional information"""
        state = self.client.getMultirotorState()

        return {
            "gates_passed": self.gates_passed,
            "current_gate": self.current_gate,
            "collision_count": self.collision_count,
            "current_step": self.current_step,
            "distance_to_next_gate": self._get_distance_to_gate(self.current_gate),
            "drone_position": [
                state.kinematics_estimated.position.x_val,
                state.kinematics_estimated.position.y_val,
                state.kinematics_estimated.position.z_val
            ]
        }

    def render(self):
        """Render the environment (optional)"""
        return self._get_obs()["image"]

    def close(self):
        """Clean up resources"""
        self.client.armDisarm(False)
        self.client.enableApiControl(False)
        print("Environment closed")


if __name__ == "__main__":
    # Test the environment
    print("Testing AirSim Environment...")
    env = AirSimDroneRacingEnv(track_type="circular", num_gates=5)

    obs, info = env.reset()
    print(f"Observation shape: image={obs['image'].shape}, state={obs['state'].shape}")
    print(f"Action space: {env.action_space}")

    # Run a few random steps
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {i}: reward={reward:.2f}, gates_passed={info['gates_passed']}")

        if terminated or truncated:
            print("Episode ended")
            break

    env.close()
