"""
Random Racing Track Generator for AirSim
Generates random 3D racing tracks with gates/checkpoints
"""
import numpy as np
import airsim
from typing import List, Tuple
import json


class TrackGenerator:
    """Generates random 3D racing tracks for drone racing"""

    def __init__(self,
                 num_gates: int = 10,
                 track_radius: float = 50.0,
                 gate_size: float = 5.0,
                 min_height: float = -10.0,
                 max_height: float = -50.0,
                 seed: int = None):
        """
        Initialize track generator

        Args:
            num_gates: Number of gates in the track
            track_radius: Approximate radius of the track
            gate_size: Size of each gate
            min_height: Minimum height (negative is up in AirSim)
            max_height: Maximum height (negative is up in AirSim)
            seed: Random seed for reproducibility
        """
        self.num_gates = num_gates
        self.track_radius = track_radius
        self.gate_size = gate_size
        self.min_height = min_height
        self.max_height = max_height

        if seed is not None:
            np.random.seed(seed)

        self.gates = []

    def generate_track(self, track_type: str = "circular") -> List[dict]:
        """
        Generate a random racing track

        Args:
            track_type: Type of track - "circular", "figure8", "random", "spiral"

        Returns:
            List of gate positions and orientations
        """
        if track_type == "circular":
            self.gates = self._generate_circular_track()
        elif track_type == "figure8":
            self.gates = self._generate_figure8_track()
        elif track_type == "spiral":
            self.gates = self._generate_spiral_track()
        else:  # random
            self.gates = self._generate_random_track()

        return self.gates

    def _generate_circular_track(self) -> List[dict]:
        """Generate a circular track with varying heights"""
        gates = []

        for i in range(self.num_gates):
            angle = 2 * np.pi * i / self.num_gates

            # Add some randomness to radius
            radius = self.track_radius + np.random.uniform(-10, 10)

            # Position
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            z = np.random.uniform(self.min_height, self.max_height)

            # Orientation (face inward)
            yaw = angle + np.pi/2 + np.random.uniform(-0.2, 0.2)
            pitch = np.random.uniform(-0.1, 0.1)
            roll = np.random.uniform(-0.1, 0.1)

            gates.append({
                "position": [float(x), float(y), float(z)],
                "orientation": [float(roll), float(pitch), float(yaw)],
                "size": self.gate_size,
                "id": i
            })

        return gates

    def _generate_figure8_track(self) -> List[dict]:
        """Generate a figure-8 shaped track"""
        gates = []

        for i in range(self.num_gates):
            t = 2 * np.pi * i / self.num_gates

            # Lemniscate of Gerono (figure-8)
            scale = self.track_radius / 2
            x = scale * np.sin(t)
            y = scale * np.sin(t) * np.cos(t)
            z = np.random.uniform(self.min_height, self.max_height)

            # Calculate tangent for orientation
            dx = np.cos(t)
            dy = np.cos(2*t)
            yaw = np.arctan2(dy, dx)

            gates.append({
                "position": [float(x), float(y), float(z)],
                "orientation": [0.0, 0.0, float(yaw)],
                "size": self.gate_size,
                "id": i
            })

        return gates

    def _generate_spiral_track(self) -> List[dict]:
        """Generate a spiral track"""
        gates = []

        for i in range(self.num_gates):
            angle = 4 * np.pi * i / self.num_gates  # 2 full rotations

            # Spiral outward/upward
            radius = self.track_radius * (0.5 + 0.5 * i / self.num_gates)
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            z = self.min_height + (self.max_height - self.min_height) * i / self.num_gates

            # Face tangent to spiral
            yaw = angle + np.pi/2

            gates.append({
                "position": [float(x), float(y), float(z)],
                "orientation": [0.0, 0.0, float(yaw)],
                "size": self.gate_size,
                "id": i
            })

        return gates

    def _generate_random_track(self) -> List[dict]:
        """Generate a completely random track with smooth transitions"""
        gates = []

        # Generate random waypoints
        waypoints = []
        for i in range(self.num_gates):
            angle = 2 * np.pi * i / self.num_gates + np.random.uniform(-0.5, 0.5)
            radius = self.track_radius + np.random.uniform(-20, 20)

            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            z = np.random.uniform(self.min_height, self.max_height)

            waypoints.append([x, y, z])

        # Create gates from waypoints
        for i in range(self.num_gates):
            curr = np.array(waypoints[i])
            next_point = np.array(waypoints[(i + 1) % self.num_gates])

            # Calculate direction to next gate
            direction = next_point - curr
            yaw = np.arctan2(direction[1], direction[0])

            gates.append({
                "position": [float(curr[0]), float(curr[1]), float(curr[2])],
                "orientation": [0.0, 0.0, float(yaw)],
                "size": self.gate_size,
                "id": i
            })

        return gates

    def get_start_pose(self) -> Tuple[airsim.Vector3r, airsim.Quaternionr]:
        """Get starting position and orientation for the drone"""
        if not self.gates:
            raise ValueError("No track generated yet. Call generate_track() first.")

        # Start slightly before the first gate
        first_gate = self.gates[0]
        pos = first_gate["position"]
        orientation = first_gate["orientation"]

        # Offset backwards from first gate
        offset_distance = 10.0
        yaw = orientation[2]

        start_x = pos[0] - offset_distance * np.cos(yaw)
        start_y = pos[1] - offset_distance * np.sin(yaw)
        start_z = pos[2]

        start_pos = airsim.Vector3r(start_x, start_y, start_z)

        # Convert euler to quaternion
        roll, pitch, yaw = orientation
        start_orient = airsim.to_quaternion(pitch, roll, yaw)

        return start_pos, start_orient

    def save_track(self, filename: str):
        """Save track configuration to JSON file"""
        with open(filename, 'w') as f:
            json.dump({
                "num_gates": self.num_gates,
                "gates": self.gates
            }, f, indent=2)
        print(f"Track saved to {filename}")

    def load_track(self, filename: str):
        """Load track configuration from JSON file"""
        with open(filename, 'r') as f:
            data = json.load(f)
        self.num_gates = data["num_gates"]
        self.gates = data["gates"]
        print(f"Track loaded from {filename}")

    def visualize_gates(self, client: airsim.MultirotorClient):
        """
        Visualize gates in AirSim using plot API
        Note: This requires AirSim to be running
        """
        for gate in self.gates:
            pos = gate["position"]
            size = gate["size"]
            gate_id = gate["id"]

            # Draw gate corners
            corners = [
                [pos[0] - size/2, pos[1], pos[2] - size/2],
                [pos[0] + size/2, pos[1], pos[2] - size/2],
                [pos[0] + size/2, pos[1], pos[2] + size/2],
                [pos[0] - size/2, pos[1], pos[2] + size/2],
            ]

            # Draw gate frame
            for i in range(4):
                start = corners[i]
                end = corners[(i + 1) % 4]
                client.simPlotLineStrip(
                    [airsim.Vector3r(start[0], start[1], start[2]),
                     airsim.Vector3r(end[0], end[1], end[2])],
                    color_rgba=[1.0, 0.0, 0.0, 1.0],
                    thickness=5.0,
                    duration=-1.0,
                    is_persistent=True
                )


if __name__ == "__main__":
    # Test track generation
    generator = TrackGenerator(num_gates=12, track_radius=60.0, seed=42)

    print("Generating circular track...")
    gates = generator.generate_track("circular")
    generator.save_track("track_circular.json")

    print("\nGenerating figure-8 track...")
    gates = generator.generate_track("figure8")
    generator.save_track("track_figure8.json")

    print("\nGenerating spiral track...")
    gates = generator.generate_track("spiral")
    generator.save_track("track_spiral.json")

    print("\nGenerating random track...")
    gates = generator.generate_track("random")
    generator.save_track("track_random.json")

    print(f"\nGenerated {len(gates)} gates")
    print(f"First gate: {gates[0]}")
