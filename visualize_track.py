"""
Visualize generated racing tracks in AirSim
"""
import argparse
import airsim
import time
from track_generator import TrackGenerator


def visualize_track(track_type: str = "circular", num_gates: int = 10, seed: int = 42):
    """
    Generate and visualize a racing track in AirSim
    """
    print("Connecting to AirSim...")
    client = airsim.MultirotorClient()
    client.confirmConnection()
    print("Connected!")

    # Generate track
    print(f"\nGenerating {track_type} track with {num_gates} gates...")
    generator = TrackGenerator(
        num_gates=num_gates,
        track_radius=60.0,
        gate_size=5.0,
        min_height=-10.0,
        max_height=-50.0,
        seed=seed
    )
    gates = generator.generate_track(track_type)

    # Save track
    filename = f"track_{track_type}_{num_gates}gates.json"
    generator.save_track(filename)

    print(f"\nTrack generated with {len(gates)} gates")
    print("Gate positions:")
    for i, gate in enumerate(gates):
        pos = gate["position"]
        print(f"  Gate {i}: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")

    # Visualize gates
    print("\nVisualizing gates in AirSim...")
    client.simFlushPersistentMarkers()

    for gate in gates:
        pos = gate["position"]
        size = gate["size"]
        gate_id = gate["id"]

        # Draw gate as a square
        half_size = size / 2

        # Define gate corners
        corners = [
            airsim.Vector3r(pos[0] - half_size, pos[1] - half_size, pos[2] - half_size),
            airsim.Vector3r(pos[0] + half_size, pos[1] - half_size, pos[2] - half_size),
            airsim.Vector3r(pos[0] + half_size, pos[1] + half_size, pos[2] - half_size),
            airsim.Vector3r(pos[0] - half_size, pos[1] + half_size, pos[2] - half_size),
            airsim.Vector3r(pos[0] - half_size, pos[1] - half_size, pos[2] + half_size),
            airsim.Vector3r(pos[0] + half_size, pos[1] - half_size, pos[2] + half_size),
            airsim.Vector3r(pos[0] + half_size, pos[1] + half_size, pos[2] + half_size),
            airsim.Vector3r(pos[0] - half_size, pos[1] + half_size, pos[2] + half_size),
        ]

        # Draw bottom face
        for i in range(4):
            client.simPlotLineStrip(
                [corners[i], corners[(i + 1) % 4]],
                color_rgba=[1.0, 0.0, 0.0, 1.0],
                thickness=10.0,
                duration=-1.0,
                is_persistent=True
            )

        # Draw top face
        for i in range(4):
            client.simPlotLineStrip(
                [corners[i + 4], corners[((i + 1) % 4) + 4]],
                color_rgba=[1.0, 0.0, 0.0, 1.0],
                thickness=10.0,
                duration=-1.0,
                is_persistent=True
            )

        # Draw vertical edges
        for i in range(4):
            client.simPlotLineStrip(
                [corners[i], corners[i + 4]],
                color_rgba=[1.0, 0.0, 0.0, 1.0],
                thickness=10.0,
                duration=-1.0,
                is_persistent=True
            )

        # Draw gate number
        text_pos = airsim.Vector3r(pos[0], pos[1], pos[2] - size)
        client.simPlotStrings(
            [f"Gate {gate_id}"],
            [text_pos],
            scale=2.0,
            color_rgba=[1.0, 1.0, 0.0, 1.0],
            duration=-1.0
        )

    # Position drone at start
    print("\nPositioning drone at start...")
    client.reset()
    client.enableApiControl(True)
    client.armDisarm(True)

    start_pos, start_orient = generator.get_start_pose()
    client.simSetVehiclePose(
        airsim.Pose(start_pos, start_orient),
        True
    )

    time.sleep(0.5)
    client.moveToZAsync(start_pos.z_val, 1).join()
    client.hoverAsync().join()

    print("\nTrack visualization complete!")
    print(f"Track saved to: {filename}")
    print("\nThe racing gates are now visible in AirSim (red boxes).")
    print("You can now:")
    print("  1. Manually fly the drone using keyboard/gamepad")
    print("  2. Start training with: python train_ppo.py")
    print("\nPress Ctrl+C to exit...")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nCleaning up...")
        client.armDisarm(False)
        client.enableApiControl(False)
        print("Done!")


def main():
    parser = argparse.ArgumentParser(description="Visualize racing track in AirSim")
    parser.add_argument("--track-type", type=str, default="circular",
                        choices=["circular", "figure8", "spiral", "random"],
                        help="Type of racing track")
    parser.add_argument("--num-gates", type=int, default=10,
                        help="Number of gates in the track")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for track generation")

    args = parser.parse_args()

    print("=" * 50)
    print("AirSim Racing Track Visualization")
    print("=" * 50)

    visualize_track(args.track_type, args.num_gates, args.seed)


if __name__ == "__main__":
    main()
