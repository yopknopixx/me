"""
PPO Training Script for AirSim Drone Racing
Uses Stable-Baselines3 for training
"""
import argparse
import os
from datetime import datetime
import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList
)
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch.nn as nn
import gymnasium as gym

from airsim_env import AirSimDroneRacingEnv


class CustomCNN(BaseFeaturesExtractor):
    """
    Custom CNN feature extractor for processing image + state observations
    """

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)

        # CNN for image processing
        n_input_channels = observation_space["image"].shape[2]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(
                torch.as_tensor(observation_space["image"].sample()[None]).float().permute(0, 3, 1, 2)
            ).shape[1]

        # MLP for state vector
        state_dim = observation_space["state"].shape[0]
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        # Combine CNN and state features
        self.linear = nn.Sequential(
            nn.Linear(n_flatten + 64, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict) -> torch.Tensor:
        # Process image through CNN
        # Need to permute from (B, H, W, C) to (B, C, H, W)
        image_features = self.cnn(observations["image"].float().permute(0, 3, 1, 2) / 255.0)

        # Process state through MLP
        state_features = self.state_mlp(observations["state"].float())

        # Concatenate and process
        combined = torch.cat([image_features, state_features], dim=1)
        return self.linear(combined)


def make_env(track_type: str = "circular", num_gates: int = 10, seed: int = 0):
    """
    Create and wrap the environment
    """
    def _init():
        env = AirSimDroneRacingEnv(
            track_type=track_type,
            num_gates=num_gates,
            image_shape=(84, 84),
            max_steps=1000,
            seed=seed
        )
        return env
    return _init


def train(args):
    """
    Train PPO agent on drone racing task
    """
    # Create directories
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)

    # Create environment
    print(f"Creating environment with {args.track_type} track...")
    env = DummyVecEnv([make_env(args.track_type, args.num_gates, args.seed)])
    env = VecMonitor(env, args.log_dir)

    print("Environment created successfully")

    # Policy kwargs
    policy_kwargs = dict(
        features_extractor_class=CustomCNN,
        features_extractor_kwargs=dict(features_dim=256),
        net_arch=[dict(pi=[256, 256], vf=[256, 256])],
        activation_fn=nn.ReLU,
    )

    # Create PPO model
    print("Creating PPO model...")
    model = PPO(
        "MultiInputPolicy",
        env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=args.log_dir,
        device=args.device
    )

    print(f"Model created. Using device: {model.device}")

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=args.model_dir,
        name_prefix="ppo_drone_racing"
    )

    callbacks = CallbackList([checkpoint_callback])

    # Train
    print(f"\nStarting training for {args.total_timesteps} timesteps...")
    print(f"Track type: {args.track_type}, Gates: {args.num_gates}")
    print("-" * 50)

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callbacks,
            progress_bar=True
        )

        # Save final model
        final_model_path = os.path.join(args.model_dir, "ppo_drone_racing_final")
        model.save(final_model_path)
        print(f"\nTraining completed! Final model saved to {final_model_path}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        interrupted_model_path = os.path.join(args.model_dir, "ppo_drone_racing_interrupted")
        model.save(interrupted_model_path)
        print(f"Model saved to {interrupted_model_path}")

    finally:
        env.close()


def test(args):
    """
    Test trained PPO agent
    """
    print(f"Loading model from {args.model_path}...")
    model = PPO.load(args.model_path)

    # Create environment
    print(f"Creating test environment with {args.track_type} track...")
    env = AirSimDroneRacingEnv(
        track_type=args.track_type,
        num_gates=args.num_gates,
        image_shape=(84, 84),
        max_steps=2000,
        seed=args.seed
    )

    print("Running test episodes...")
    num_episodes = args.test_episodes
    episode_rewards = []
    episode_gates_passed = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False
        step = 0

        print(f"\nEpisode {episode + 1}/{num_episodes}")

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step += 1

            if step % 10 == 0:
                print(f"  Step {step}: Gates {info['gates_passed']}/{args.num_gates}, "
                      f"Reward: {episode_reward:.2f}, "
                      f"Distance: {info['distance_to_next_gate']:.2f}")

            done = terminated or truncated

        episode_rewards.append(episode_reward)
        episode_gates_passed.append(info['gates_passed'])

        print(f"Episode {episode + 1} finished:")
        print(f"  Total Reward: {episode_reward:.2f}")
        print(f"  Gates Passed: {info['gates_passed']}/{args.num_gates}")
        print(f"  Steps: {step}")

    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Gates Passed: {np.mean(episode_gates_passed):.2f} ± {np.std(episode_gates_passed):.2f}")
    print(f"Best Episode Reward: {np.max(episode_rewards):.2f}")
    print(f"Max Gates Passed: {np.max(episode_gates_passed)}/{args.num_gates}")

    env.close()


def main():
    parser = argparse.ArgumentParser(description="Train or test PPO agent for AirSim drone racing")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"],
                        help="Train or test mode")
    parser.add_argument("--track-type", type=str, default="circular",
                        choices=["circular", "figure8", "spiral", "random"],
                        help="Type of racing track")
    parser.add_argument("--num-gates", type=int, default=10,
                        help="Number of gates in the track")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    # Training parameters
    parser.add_argument("--total-timesteps", type=int, default=500000,
                        help="Total training timesteps")
    parser.add_argument("--learning-rate", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--n-steps", type=int, default=2048,
                        help="Number of steps per update")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--n-epochs", type=int, default=10,
                        help="Number of epochs")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
                        help="GAE lambda")
    parser.add_argument("--clip-range", type=float, default=0.2,
                        help="PPO clip range")
    parser.add_argument("--ent-coef", type=float, default=0.01,
                        help="Entropy coefficient")
    parser.add_argument("--vf-coef", type=float, default=0.5,
                        help="Value function coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
                        help="Max gradient norm")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device to use (cpu, cuda, auto)")

    # Paths
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser.add_argument("--log-dir", type=str, default=f"logs/ppo_{timestamp}",
                        help="Directory for logs")
    parser.add_argument("--model-dir", type=str, default="models",
                        help="Directory for saving models")
    parser.add_argument("--save-freq", type=int, default=10000,
                        help="Save model every N steps")

    # Testing parameters
    parser.add_argument("--model-path", type=str, default="models/ppo_drone_racing_final",
                        help="Path to trained model for testing")
    parser.add_argument("--test-episodes", type=int, default=5,
                        help="Number of test episodes")

    args = parser.parse_args()

    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 50)
    print("AirSim Drone Racing - PPO Training")
    print("=" * 50)
    print(f"Mode: {args.mode}")
    print(f"Track: {args.track_type} with {args.num_gates} gates")
    print(f"Seed: {args.seed}")
    print("=" * 50)

    if args.mode == "train":
        train(args)
    else:
        test(args)


if __name__ == "__main__":
    main()
