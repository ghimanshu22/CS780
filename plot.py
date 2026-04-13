import pandas as pd
import matplotlib.pyplot as plt

def generate_training_graphs(csv_path="training_metrics.csv", save_path="training_dashboard.png", window_size=50):
    print(f"Loading data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_path}. Make sure the file is in the same directory.")
        return

    # Create a 3x2 grid of subplots (we will use 5 of them)
    fig, axs = plt.subplots(3, 2, figsize=(16, 14))
    fig.tight_layout(pad=6.0) # Adds padding so labels don't overlap

    # Graph 1: Environment Reward
    axs[0, 0].plot(df['Episode'], df['EnvReward'], alpha=0.3, color='blue', label='Raw Reward')
    axs[0, 0].plot(df['Episode'], df['EnvReward'].rolling(window_size, min_periods=1).mean(), 
                   color='darkblue', linewidth=2, label=f'Moving Avg ({window_size})')
    axs[0, 0].set_title('1. True Environment Reward', fontsize=14, fontweight='bold')
    axs[0, 0].set_xlabel('Episode')
    axs[0, 0].set_ylabel('Reward')
    axs[0, 0].legend()
    axs[0, 0].grid(True, linestyle='--', alpha=0.7)

    # Graph 2: Shaped Reward
    axs[0, 1].plot(df['Episode'], df['ShapedReward'], alpha=0.3, color='green', label='Raw Shaped')
    axs[0, 1].plot(df['Episode'], df['ShapedReward'].rolling(window_size, min_periods=1).mean(), 
                   color='darkgreen', linewidth=2, label=f'Moving Avg ({window_size})')
    axs[0, 1].set_title('2. Shaped Reward (Breadcrumbs & PBRS)', fontsize=14, fontweight='bold')
    axs[0, 1].set_xlabel('Episode')
    axs[0, 1].set_ylabel('Shaped Reward')
    axs[0, 1].legend()
    axs[0, 1].grid(True, linestyle='--', alpha=0.7)

    # Graph 3: Steps Taken
    axs[1, 0].plot(df['Episode'], df['Steps'], alpha=0.3, color='orange', label='Raw Steps')
    axs[1, 0].plot(df['Episode'], df['Steps'].rolling(window_size, min_periods=1).mean(), 
                   color='darkorange', linewidth=2, label=f'Moving Avg ({window_size})')
    axs[1, 0].set_title('3. Steps Taken to Finish', fontsize=14, fontweight='bold')
    axs[1, 0].set_xlabel('Episode')
    axs[1, 0].set_ylabel('Steps (Max 2000)')
    axs[1, 0].legend()
    axs[1, 0].grid(True, linestyle='--', alpha=0.7)

    # Graph 4: Loss
    axs[1, 1].plot(df['Episode'], df['Loss'], alpha=0.3, color='red', label='Raw Loss')
    axs[1, 1].plot(df['Episode'], df['Loss'].rolling(window_size, min_periods=1).mean(), 
                   color='darkred', linewidth=2, label=f'Moving Avg ({window_size})')
    axs[1, 1].set_title('4. Neural Network Loss', fontsize=14, fontweight='bold')
    axs[1, 1].set_xlabel('Episode')
    axs[1, 1].set_ylabel('Loss Value')
    axs[1, 1].set_yscale('log') # Log scale is usually better for NN loss
    axs[1, 1].legend()
    axs[1, 1].grid(True, linestyle='--', alpha=0.7)

    # Graph 5: Epsilon Decay
    axs[2, 0].plot(df['Episode'], df['Epsilon'], color='purple', linewidth=2)
    axs[2, 0].set_title('5. Epsilon (Exploration Rate)', fontsize=14, fontweight='bold')
    axs[2, 0].set_xlabel('Episode')
    axs[2, 0].set_ylabel('Epsilon Value')
    axs[2, 0].grid(True, linestyle='--', alpha=0.7)

    # Hide the empty 6th subplot
    axs[2, 1].axis('off')

    # Save the figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Dashboard successfully saved as '{save_path}'!")
    plt.close()

if __name__ == "__main__":
    # You can change window_size based on how smooth you want the lines.
    # 50 or 100 is usually good for a long training run.
    generate_training_graphs(csv_path="training_metrics.csv", save_path="training_dashboard.png", window_size=50)