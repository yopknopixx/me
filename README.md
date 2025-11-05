# AirSim Drone Racing with PPO

Train an autonomous drone to race through randomly generated tracks in Microsoft AirSim using Proximal Policy Optimization (PPO) reinforcement learning.

## Features

- **Random Track Generation**: Create diverse racing tracks with different shapes (circular, figure-8, spiral, random)
- **PPO Training**: State-of-the-art reinforcement learning using Stable-Baselines3
- **Custom Environment**: Gymnasium-compatible environment for AirSim drone racing
- **Multi-modal Observations**: Combines RGB camera images with state vectors for better performance
- **Track Visualization**: Visualize generated tracks in AirSim before training

## Project Structure

```
.
├── track_generator.py      # Random racing track generation
├── airsim_env.py           # Gymnasium environment for AirSim drone racing
├── train_ppo.py            # PPO training and testing script
├── visualize_track.py      # Track visualization utility
├── settings.json           # AirSim configuration file
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Prerequisites

### 1. AirSim Installation

Download and install Microsoft AirSim:

**Windows:**
1. Download a precompiled environment from [AirSim Releases](https://github.com/microsoft/AirSim/releases)
2. Popular environments:
   - Blocks (simple testing)
   - Neighborhood (urban environment)
   - LandscapeMountains (outdoor racing)

**Linux:**
1. Build AirSim from source: [Build AirSim on Linux](https://microsoft.github.io/AirSim/build_linux/)
2. Or use Unreal Engine binary with AirSim plugin

### 2. Python Environment

Python 3.8+ is required.

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. AirSim Configuration

Copy `settings.json` to your AirSim settings directory:

**Windows:** `%USERPROFILE%\Documents\AirSim\settings.json`
**Linux:** `~/Documents/AirSim/settings.json`

Or use the provided settings:
```bash
mkdir -p ~/Documents/AirSim
cp settings.json ~/Documents/AirSim/
```

## Quick Start

### 1. Launch AirSim

Start your AirSim environment (e.g., Blocks, Neighborhood).

### 2. Visualize a Track

Before training, visualize what the racing track looks like:

```bash
# Circular track with 10 gates
python visualize_track.py --track-type circular --num-gates 10

# Figure-8 track
python visualize_track.py --track-type figure8 --num-gates 12

# Random track
python visualize_track.py --track-type random --num-gates 15 --seed 42
```

This will:
- Generate a random track
- Display red gate markers in AirSim
- Position the drone at the start
- Save the track configuration to a JSON file

### 3. Train the PPO Agent

```bash
# Basic training
python train_ppo.py --mode train --track-type circular --num-gates 10

# Advanced training with custom parameters
python train_ppo.py \
  --mode train \
  --track-type random \
  --num-gates 15 \
  --total-timesteps 1000000 \
  --learning-rate 3e-4 \
  --seed 42
```

Training parameters:
- `--track-type`: Type of track (circular, figure8, spiral, random)
- `--num-gates`: Number of gates (default: 10)
- `--total-timesteps`: Total training steps (default: 500,000)
- `--learning-rate`: PPO learning rate (default: 3e-4)
- `--device`: cpu, cuda, or auto (default: auto)

The model will be saved to the `models/` directory with regular checkpoints.

### 4. Monitor Training

Use TensorBoard to monitor training progress:

```bash
tensorboard --logdir logs/
```

Then open http://localhost:6006 in your browser.

### 5. Test the Trained Agent

```bash
# Test with 5 episodes
python train_ppo.py \
  --mode test \
  --model-path models/ppo_drone_racing_final \
  --track-type circular \
  --num-gates 10 \
  --test-episodes 5
```

## Track Types

### 1. Circular
Classic circular racing track with varying heights.
```bash
python visualize_track.py --track-type circular
```

### 2. Figure-8
A lemniscate (figure-8) shaped track for more challenging maneuvers.
```bash
python visualize_track.py --track-type figure8
```

### 3. Spiral
Ascending/descending spiral track.
```bash
python visualize_track.py --track-type spiral
```

### 4. Random
Completely randomized track with smooth transitions.
```bash
python visualize_track.py --track-type random --seed 42
```

## Environment Details

### Observation Space
Multi-modal observations:
- **Image**: 84x84 RGB camera feed from drone
- **State Vector**: [relative_x, relative_y, relative_z, velocity_x, velocity_y, velocity_z, progress]

### Action Space
Continuous control with 4 dimensions:
- **Throttle** [-1, 1]: Vertical velocity control
- **Roll** [-1, 1]: Left/right tilt
- **Pitch** [-1, 1]: Forward/backward tilt
- **Yaw Rate** [-1, 1]: Rotation rate

### Reward Function
- **+200**: Pass through a gate
- **+1000**: Complete the entire track
- **-100**: Collision
- **Distance reward**: Positive reward for getting closer to the next gate
- **-0.1**: Small time penalty per step (encourages speed)

### Termination Conditions
Episode ends when:
- Drone collides with an object
- All gates are completed
- Too many collisions (>3)
- Too far from track (>200m)
- Maximum steps reached (1000)

## Training Tips

1. **Start Simple**: Begin with circular tracks and fewer gates (5-8)
2. **Increase Complexity**: Gradually increase gates and try different track types
3. **Tune Hyperparameters**: Adjust learning rate, batch size based on performance
4. **Use GPU**: Enable CUDA for faster training if available
5. **Monitor Progress**: Use TensorBoard to track rewards and gates passed
6. **Checkpoints**: Training saves checkpoints every 10,000 steps
7. **Resume Training**: Load a checkpoint and continue training if needed

## Advanced Usage

### Custom Track Generation

```python
from track_generator import TrackGenerator

# Create custom track
generator = TrackGenerator(
    num_gates=20,
    track_radius=80.0,
    gate_size=6.0,
    min_height=-15.0,
    max_height=-60.0,
    seed=123
)

gates = generator.generate_track("random")
generator.save_track("my_custom_track.json")
```

### Resume Training

```python
from stable_baselines3 import PPO

# Load existing model
model = PPO.load("models/ppo_drone_racing_10000_steps")

# Continue training
model.learn(total_timesteps=100000)
model.save("models/ppo_drone_racing_continued")
```

### Custom Network Architecture

Edit the `policy_kwargs` in `train_ppo.py`:

```python
policy_kwargs = dict(
    features_extractor_class=CustomCNN,
    features_extractor_kwargs=dict(features_dim=512),  # Increase capacity
    net_arch=[dict(pi=[512, 512], vf=[512, 512])],     # Larger networks
    activation_fn=nn.ReLU,
)
```

## Troubleshooting

### AirSim Connection Issues
- Ensure AirSim is running before starting training
- Check that settings.json is in the correct location
- Verify no firewall is blocking localhost connections

### Performance Issues
- Reduce image resolution in `airsim_env.py`
- Decrease `n_steps` and `batch_size` in training
- Use CPU if GPU memory is insufficient

### Drone Not Moving
- Check that API control is enabled
- Verify drone is armed (should happen automatically)
- Ensure track gates are generated correctly

### Training Not Converging
- Try simpler tracks first (circular with fewer gates)
- Increase total timesteps
- Adjust learning rate (try 1e-4 or 1e-3)
- Check reward function is providing proper signals

## Hardware Requirements

### Minimum
- CPU: 4 cores
- RAM: 8 GB
- GPU: Not required but recommended
- Disk: 5 GB free space

### Recommended
- CPU: 8+ cores
- RAM: 16 GB
- GPU: NVIDIA GPU with 4+ GB VRAM (for faster training)
- Disk: 10 GB free space

## References

- [Microsoft AirSim](https://github.com/microsoft/AirSim)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347)
- [Gymnasium](https://gymnasium.farama.org/)

## License

This project is open source and available for educational and research purposes.

## Contributing

Contributions are welcome! Areas for improvement:
- Additional track types and generation algorithms
- Better reward shaping
- Curriculum learning strategies
- Multi-drone racing
- Real-time racing visualization
- Integration with different AirSim environments

## Acknowledgments

Built using:
- Microsoft AirSim for simulation
- Stable-Baselines3 for PPO implementation
- PyTorch for deep learning
- Gymnasium for RL environment interface

---

Happy Racing! 🚁🏁
