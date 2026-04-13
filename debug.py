"""
CRITICAL DEBUG: Understanding stuck behavior
"""
from obelix import OBELIX
import numpy as np

def test_stuck_escape():
    """Test if we can escape when stuck."""
    
    env = OBELIX(
        scaling_factor=5,
        arena_size=500,
        max_steps=2000,
        wall_obstacles=False,
        difficulty=1,
        box_speed=2,
        seed=44  
    )
    
    raw_obs = env.reset(seed=44)
    raw_obs = np.asarray(raw_obs, dtype=np.float32)
    
    print("=" * 60)
    print("Testing Seed 44 (problematic episode)")
    print("=" * 60)
    print(f"Initial stuck: {raw_obs[17]}")
    
    if raw_obs[17] > 0:
        print("*** ROBOT SPAWNED STUCK! ***")
    
    total_stuck = 0
    total_reward = 0
    
    for step in range(100):
        stuck = raw_obs[17] > 0
        
        if stuck:
            total_stuck += 1
            # Try turning
            action = "L45"
        else:
            action = "FW"
        
        raw_next, reward, done = env.step(action, render=False)
        raw_next = np.asarray(raw_next, dtype=np.float32)
        total_reward += reward
        
        # Print first 30 steps
        if step < 30:
            print(f"Step {step:2d}: stuck_before={int(stuck)}, "
                  f"action={action:3s}, reward={reward:7.0f}, "
                  f"stuck_after={int(raw_next[17])}")
        
        if done:
            print(f"Episode ended at step {step}")
            break
            
        raw_obs = raw_next
    
    print(f"\nTotal stuck steps (first 100): {total_stuck}")
    print(f"Total reward (first 100): {total_reward:.0f}")


def test_good_seed():
    """Test a seed that worked well."""
    
    # Use seed 43 = seed 42 + episode 1 (which had Stuck: 0)
    env = OBELIX(
        scaling_factor=5,
        arena_size=500,
        max_steps=2000,
        wall_obstacles=False,
        difficulty=1,
        box_speed=2,
        seed=43
    )
    
    raw_obs = env.reset(seed=43)
    raw_obs = np.asarray(raw_obs, dtype=np.float32)
    
    print("\n" + "=" * 60)
    print("Testing Seed 43 (good episode)")
    print("=" * 60)
    print(f"Initial stuck: {raw_obs[17]}")
    
    total_stuck = 0
    total_reward = 0
    
    for step in range(100):
        stuck = raw_obs[17] > 0
        
        if stuck:
            total_stuck += 1
            action = "L45"
        else:
            action = "FW"
        
        raw_next, reward, done = env.step(action, render=False)
        raw_next = np.asarray(raw_next, dtype=np.float32)
        total_reward += reward
        
        if step < 30:
            print(f"Step {step:2d}: stuck_before={int(stuck)}, "
                  f"action={action:3s}, reward={reward:7.0f}, "
                  f"stuck_after={int(raw_next[17])}")
        
        if done:
            print(f"Episode ended at step {step}")
            break
            
        raw_obs = raw_next
    
    print(f"\nTotal stuck steps (first 100): {total_stuck}")
    print(f"Total reward (first 100): {total_reward:.0f}")


def test_all_turns():
    """What if we ONLY turn? Never go forward."""
    
    env = OBELIX(
        scaling_factor=5,
        arena_size=500,
        max_steps=100,
        wall_obstacles=False,
        difficulty=1,
        box_speed=2,
        seed=44
    )
    
    raw_obs = env.reset(seed=44)
    raw_obs = np.asarray(raw_obs, dtype=np.float32)
    
    print("\n" + "=" * 60)
    print("Testing: ONLY turn left (no forward)")
    print("=" * 60)
    print(f"Initial stuck: {raw_obs[17]}")
    
    total_reward = 0
    for step in range(50):
        raw_next, reward, done = env.step("L45", render=False)
        raw_next = np.asarray(raw_next, dtype=np.float32)
        total_reward += reward
        
        print(f"Step {step:2d}: reward={reward:7.0f}, stuck={int(raw_next[17])}")
        
        if done:
            break
    
    print(f"\nTotal reward (50 turns): {total_reward:.0f}")


if __name__ == "__main__":
    test_stuck_escape()
    test_good_seed()
    test_all_turns()