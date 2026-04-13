import argparse
import time
import numpy as np
import torch

from model import DuelingQNetwork
from d3qnagent import ObservationStacker
from obelix import OBELIX

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]

def evaluate():
    parser = argparse.ArgumentParser(description="Evaluate Trained OBELIX Agent")
    parser.add_argument("--weights", type=str, default="best_obelix_d3qn_weights.pth", help="Path to saved weights.pth")
    parser.add_argument("--runs", type=int, default=10, help="Number of evaluation runs")
    parser.add_argument("--render", action="store_true", help="Render the environment visually")
    parser.add_argument("--fps", type=int, default=60, help="Rendering speed (frames per second)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    
    # These must match your training parameters
    parser.add_argument("--n_stack", type=int, default=6)
    parser.add_argument("--arena_size", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--box_speed", type=int, default=2)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nLoading weights from: {args.weights} onto {device}")

    # 1. Initialize Model Architecture (Must match model.py)
    stacked_dim = args.n_stack * 18
    policy_net = DuelingQNetwork(
        input_dim=stacked_dim,
        output_dim=len(ACTIONS),
        hidden_dims=(256, 128),
        obs_dim=18,
        lstm_hidden=128,
        attn_heads=4
    ).to(device)

    # 2. Load the Weights
    try:
        checkpoint = torch.load(args.weights, map_location=device)
        # Check if it's our specific dictionary format from train.py
        if "model_state_dict" in checkpoint:
            policy_net.load_state_dict(checkpoint["model_state_dict"])
        else:
            # Fallback for standard state_dict saves
            policy_net.load_state_dict(checkpoint)
        print("✅ Weights loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading weights: {e}")
        return

    policy_net.eval()

    # 3. Hard-coded evaluation settings (Codabench style)
    difficulties = [0, 2, 3]
    wall_obstacles = True

    returns = []
    successes = 0
    steps_taken = []

    print(f"\nStarting Evaluation ({args.runs} runs)...")
    print(f"Settings: Walls={wall_obstacles}, Difficulties={difficulties}")
    print("-" * 60)

    for run_idx in range(args.runs):
        difficulty = difficulties[run_idx % len(difficulties)]
        seed = args.seed + run_idx

        # Initialize Environment
        env = OBELIX(
            scaling_factor=5,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles=wall_obstacles,
            difficulty=difficulty,
            box_speed=args.box_speed,
            seed=seed,
        )

        raw_obs = env.reset(seed=seed)
        stacker = ObservationStacker(n_stack=args.n_stack, obs_dim=18)
        obs = stacker.reset(raw_obs)
        
        done = False
        total_reward = 0.0
        steps = 0
        success = False

        while not done:
            # Select action greedily (Epsilon = 0.0)
            state_tensor = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(device)
            with torch.no_grad():
                action_idx = int(policy_net(state_tensor).argmax(dim=1).item())
            
            action = ACTIONS[action_idx]
            
            # Step the environment
            raw_obs, reward, done = env.step(action, render=args.render)
            obs = stacker.push(raw_obs)
            
            total_reward += float(reward)
            steps += 1

            # Control visual rendering speed
            if args.render:
                time.sleep(1.0 / args.fps)

            # Check if the robot successfully pushed the box to the boundary
            if done and env.enable_push and env._box_touches_boundary(env.box_center_x, env.box_center_y):
                success = True

        # Log this specific run
        returns.append(total_reward)
        steps_taken.append(steps)
        if success:
            successes += 1

        status = "WIN" if success else "LOSS"
        print(f"Run {run_idx+1:2d} | Diff: {difficulty} | Reward: {total_reward:7.1f} | Steps: {steps:4d} | Status: {status}")

    # 4. Print Final Summary
    print("-" * 60)
    print("Evaluation Summary:")
    print(f"  Total Runs:   {args.runs}")
    print(f"  Success Rate: {(successes / args.runs) * 100:.1f}%")
    print(f"  Mean Reward:  {np.mean(returns):.1f} ± {np.std(returns):.1f}")
    print(f"  Min Reward:   {np.min(returns):.1f}")
    print(f"  Max Reward:   {np.max(returns):.1f}")
    print(f"  Avg Steps:    {np.mean(steps_taken):.0f}")
    print("=" * 60)

if __name__ == "__main__":
    evaluate()