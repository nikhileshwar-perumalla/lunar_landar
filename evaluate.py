import warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings("ignore")

import gymnasium as gym
import imageio
import numpy as np
from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import matplotlib.pyplot as plt

def create_title_frame(width, height, title_text, episode_num, model_name):
    """Create a title frame for episode separation"""
    # Create a simple colored background frame
    frame = np.full((height, width, 3), [20, 30, 60], dtype=np.uint8)
    
    # For simplicity, we'll create a solid colored frame with basic pattern
    # Add some visual elements without text for now
    center_y = height // 2
    center_x = width // 2
    
    # Add a simple border
    frame[10:height-10, 10:width-10] = [30, 40, 80]
    frame[20:height-20, 20:width-20] = [20, 30, 60]
    
    # Add some colored indicators based on the content
    if 'SUCCESSFUL' in title_text:
        # Green tint for success
        frame[center_y-50:center_y+50, center_x-100:center_x+100] = [30, 80, 30]
    elif 'CRASHED' in title_text:
        # Red tint for crash
        frame[center_y-50:center_y+50, center_x-100:center_x+100] = [80, 30, 30]
    elif 'Episode' in title_text:
        # Blue tint for episode start
        frame[center_y-30:center_y+30, center_x-80:center_x+80] = [40, 60, 100]
    
    return frame

print("🚀 LUNAR LANDER EVALUATION SUITE")
print("=" * 40)

# Create environment for evaluation
env = DummyVecEnv([lambda: gym.make('LunarLander-v3', render_mode='rgb_array')])

# Load normalization stats
try:
    env = VecNormalize.load("lunar_vecnormalize.pkl", env)
    env.training = False
    env.norm_reward = False
    print("✅ Environment normalization loaded")
except:
    print("⚠️ No normalization file found, using raw environment")

# Try to load trained models
models = {}
algorithms = ['ppo', 'a2c']

for algo in algorithms:
    try:
        if algo == 'ppo':
            model = PPO.load(f'lunar_{algo}_final', env=env)
        elif algo == 'a2c':
            model = A2C.load(f'lunar_{algo}_final', env=env)
        
        models[algo.upper()] = model
        print(f"✅ {algo.upper()} model loaded successfully!")
    except Exception as e:
        print(f"❌ Could not load {algo.upper()} model: {e}")

if not models:
    print("❌ No trained models found! Please run train.py first.")
    exit()

print(f"\n🎬 Recording demonstrations from {len(models)} trained models...")

# Evaluate each model
results = {}
all_demonstrations = {}

for model_name, model in models.items():
    print(f"\n🤖 Evaluating {model_name}...")
    
    episode_rewards = []
    episode_lengths = []
    landings_successful = 0
    all_frames = []
    
    # Record multiple episodes
    for episode in range(3):  # Reduced to 3 episodes for better quality focus
        frames = []
        obs = env.reset()
        episode_reward = 0
        episode_length = 0
        crashed = False
        landed_successfully = False
        
        print(f"  Recording episode {episode + 1}...")
        
        # Get the first frame to establish consistent dimensions
        rendered = env.render()
        if isinstance(rendered, tuple):
            first_frame = rendered[0]
        else:
            first_frame = rendered
            
        # Fix frame dimensions if needed
        if len(first_frame.shape) == 2 and first_frame.shape[1] == 3:
            # Reshape flattened frame to proper dimensions
            try:
                first_frame = first_frame.reshape(400, 600, 3)
            except ValueError:
                first_frame = np.zeros((400, 600, 3), dtype=np.uint8)
        
        if len(first_frame.shape) == 3:
            frame_height, frame_width, frame_channels = first_frame.shape
        else:
            # Fallback dimensions
            frame_height, frame_width, frame_channels = 400, 600, 3
        
        # Add episode separator (only between episodes, not before first)
        if episode > 0:
            black_frame = np.zeros((frame_height, frame_width, frame_channels), dtype=np.uint8)
            for _ in range(30):  # 30 black frames between episodes
                frames.append(black_frame)
        
        for step in range(1000):  # Max 1000 steps
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            
            # Capture frame and ensure proper dimensions
            rendered = env.render()
            if isinstance(rendered, tuple):
                frame = rendered[0]
            else:
                frame = rendered
                
            # Check if frame needs reshaping (fix the thin line issue)
            if len(frame.shape) == 2 and frame.shape[1] == 3:
                # Frame is flattened - try to reshape to proper video dimensions
                # Common LunarLander render size is 600x400
                try:
                    frame = frame.reshape(400, 600, 3)
                except ValueError:
                    # If reshape fails, try different dimensions
                    total_pixels = frame.shape[0]
                    if total_pixels == 600 * 400:
                        frame = frame.reshape(400, 600, 3)
                    else:
                        # Fallback: create a proper sized frame
                        frame = np.zeros((400, 600, 3), dtype=np.uint8)
            
            frames.append(frame)
            
            episode_reward += reward[0]
            episode_length += 1
            
            if done:
                # Check if successful landing
                if episode_reward >= 200:
                    landed_successfully = True
                    landings_successful += 1
                    print(f"    🎯 SUCCESSFUL LANDING! Reward: {episode_reward:.1f}")
                elif episode_reward < -100:
                    crashed = True
                    print(f"    💥 Crashed! Reward: {episode_reward:.1f}")
                else:
                    print(f"    ⏱️ Episode ended. Reward: {episode_reward:.1f}")
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        # Add result indication frames using same dimensions as environment frames
        if episode_reward >= 200:
            # Green frames for success
            result_frame = np.full((frame_height, frame_width, frame_channels), [0, 150, 0], dtype=np.uint8)
        elif episode_reward < -100:
            # Red frames for crash
            result_frame = np.full((frame_height, frame_width, frame_channels), [150, 0, 0], dtype=np.uint8)
        else:
            # Blue frames for timeout
            result_frame = np.full((frame_height, frame_width, frame_channels), [0, 0, 150], dtype=np.uint8)
        
        # Show result for 30 frames (~3.75 seconds at 8fps)
        for _ in range(30):
            frames.append(result_frame)
        
        all_frames.extend(frames)
        obs = env.reset()
    
    # Save individual model GIF with better quality
    print(f"  💾 Saving {model_name} demonstration...")
    os.makedirs("assets", exist_ok=True)
    
    # Save high-quality GIF with slower playback
    imageio.mimsave(f"assets/lunar_{model_name.lower()}_demo.gif", 
                   all_frames, 
                   fps=8,  # Slower playback for better visibility
                   duration=0.125)  # 125ms per frame for smoother viewing

    # Store results
    results[model_name] = {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'avg_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'success_rate': landings_successful / 3 * 100,  # Updated for 3 episodes
        'avg_length': np.mean(episode_lengths)
    }
    
    all_demonstrations[model_name] = all_frames
    
    print(f"  📊 {model_name} Performance:")
    print(f"     Average Reward: {np.mean(episode_rewards):.1f} ± {np.std(episode_rewards):.1f}")
    print(f"     Success Rate: {landings_successful}/3 ({landings_successful/3*100:.0f}%)")
    print(f"     Average Length: {np.mean(episode_lengths):.1f} steps")

# Create a combined comparison GIF if we have multiple models
if len(models) > 1:
    print(f"\n🎬 Creating side-by-side comparison...")
    model_names_list = list(all_demonstrations.keys())
    
    # Find the minimum length to ensure both GIFs sync
    min_length = min(len(all_demonstrations[model]) for model in model_names_list)
    
    combined_frames = []
    for i in range(min_length):
        # Get frames from each model
        frames_to_combine = []
        for model_name in model_names_list:
            frames_to_combine.append(all_demonstrations[model_name][i])
        
        # Combine frames horizontally
        if len(frames_to_combine) == 2:
            combined_frame = np.hstack(frames_to_combine)
            combined_frames.append(combined_frame)
    
    # Save combined GIF
    imageio.mimsave("assets/lunar_comparison_demo.gif", 
                   combined_frames, 
                   fps=8, 
                   duration=0.125)

# Create comprehensive comparison visualization
print(f"\n📊 Creating analysis charts...")

fig = plt.figure(figsize=(20, 12))

# Model comparison overview
ax1 = plt.subplot(3, 4, 1)
model_names = list(results.keys())
avg_rewards = [results[model]['avg_reward'] for model in model_names]
colors = ['skyblue', 'lightgreen', 'salmon', 'gold'][:len(model_names)]

bars = ax1.bar(model_names, avg_rewards, color=colors)
ax1.axhline(y=200, color='red', linestyle='--', label='Success threshold (200)')
ax1.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
ax1.set_ylabel('Average Reward')
ax1.set_title('Model Performance Comparison')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Success rates
ax2 = plt.subplot(3, 4, 2)
success_rates = [results[model]['success_rate'] for model in model_names]
bars = ax2.bar(model_names, success_rates, color=colors)
ax2.set_ylabel('Success Rate (%)')
ax2.set_title('Landing Success Rate')
ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.3)

# Episode lengths
ax3 = plt.subplot(3, 4, 3)
avg_lengths = [results[model]['avg_length'] for model in model_names]
bars = ax3.bar(model_names, avg_lengths, color=colors)
ax3.set_ylabel('Average Episode Length')
ax3.set_title('Episode Duration')
ax3.grid(True, alpha=0.3)

# Consistency (std deviation)
ax4 = plt.subplot(3, 4, 4)
std_rewards = [results[model]['std_reward'] for model in model_names]
bars = ax4.bar(model_names, std_rewards, color=colors)
ax4.set_ylabel('Reward Std Deviation')
ax4.set_title('Performance Consistency')
ax4.grid(True, alpha=0.3)

# Individual model reward distributions
for i, model_name in enumerate(model_names):
    ax = plt.subplot(3, 4, 5 + i)
    rewards = results[model_name]['rewards']
    ax.hist(rewards, bins=8, alpha=0.7, color=colors[i], edgecolor='black')
    ax.axvline(x=200, color='red', linestyle='--', label='Success')
    ax.axvline(x=np.mean(rewards), color='darkgreen', linestyle='-', 
               label=f'Mean: {np.mean(rewards):.0f}')
    ax.set_xlabel('Episode Reward')
    ax.set_ylabel('Frequency')
    ax.set_title(f'{model_name} Reward Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

# Episode-by-episode comparison
ax_comp = plt.subplot(3, 4, 9)
for i, model_name in enumerate(model_names):
    rewards = results[model_name]['rewards']
    ax_comp.plot(range(1, 4), rewards, 'o-', label=f'{model_name}', 
                color=colors[i], linewidth=2, markersize=8)

ax_comp.axhline(y=200, color='red', linestyle='--', label='Success threshold')
ax_comp.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
ax_comp.set_xlabel('Episode')
ax_comp.set_ylabel('Reward')
ax_comp.set_title('Episode-by-Episode Performance')
ax_comp.legend()
ax_comp.grid(True, alpha=0.3)
ax_comp.set_xticks(range(1, 4))

# Summary statistics table
ax_table = plt.subplot(3, 4, 10)
ax_table.axis('tight')
ax_table.axis('off')

table_data = []
for model in model_names:
    r = results[model]
    table_data.append([
        model,
        f"{r['avg_reward']:.0f}",
        f"{r['success_rate']:.0f}%",
        f"{r['avg_length']:.0f}",
        f"{r['std_reward']:.0f}"
    ])

table = ax_table.table(cellText=table_data,
                      colLabels=['Model', 'Avg Reward', 'Success %', 'Avg Length', 'Consistency'],
                      cellLoc='center',
                      loc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.2, 2)
ax_table.set_title('Performance Summary')

# Challenge description
ax_info = plt.subplot(3, 4, 11)
ax_info.axis('off')
info_text = """
🌙 LUNAR LANDER CHALLENGE

🎯 MISSION:
Successfully land the lunar module 
between the landing flags while 
minimizing fuel consumption.

🏆 SUCCESS CRITERIA:
• Reward ≥ 200 points
• Land upright between flags
• Minimize fuel usage
• Avoid crashing

⚠️ DIFFICULTY:
• Complex physics simulation
• Continuous control problem  
• Sparse reward signals
• Requires strategic thinking

📈 LEARNING INSIGHTS:
Models must learn:
• Physics understanding
• Fuel efficiency
• Precise control
• Risk management
"""
ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes, fontsize=8,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

# Best model highlight
best_model = max(results.keys(), key=lambda x: results[x]['avg_reward'])
ax_best = plt.subplot(3, 4, 12)
ax_best.axis('off')

best_results = results[best_model]
best_text = f"""
🏆 CHAMPION MODEL
{best_model}

🎯 PERFORMANCE:
Avg Reward: {best_results['avg_reward']:.0f}
Success Rate: {best_results['success_rate']:.0f}%
Consistency: {best_results['std_reward']:.0f}

🚀 ACHIEVEMENT:
{'🌟 MISSION CAPABLE!' if best_results['avg_reward'] >= 200 
 else '📈 NEEDS MORE TRAINING' if best_results['avg_reward'] >= 0 
 else '⚠️ POOR PERFORMANCE'}

📁 Watch the landing:
lunar_{best_model.lower()}_demo.gif
"""

ax_best.text(0.05, 0.95, best_text, transform=ax_best.transAxes, fontsize=9,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', 
                     facecolor='lightgreen' if best_results['avg_reward'] >= 200 else 'lightyellow', 
                     alpha=0.8))

plt.tight_layout()
plt.savefig("assets/lunar_evaluation_analysis.png", dpi=300, bbox_inches='tight')

# Print final summary
print(f"\n🎉 EVALUATION COMPLETE!")
print("=" * 40)
print(f"🏆 Best Performing Model: {best_model}")
print(f"🎯 Best Average Score: {results[best_model]['avg_reward']:.1f}")

print(f"\n🎬 High-quality GIFs created:")
for model in model_names:
    score = results[model]['avg_reward']
    status = "🌟" if score >= 200 else "📈" if score >= 0 else "⚠️"
    print(f"   {status} lunar_{model.lower()}_demo.gif (Score: {score:.0f})")

if len(models) > 1:
    print(f"   🔄 lunar_comparison_demo.gif (Side-by-side comparison)")

print(f"\n📁 Analysis chart: assets/lunar_evaluation_analysis.png")

if any(results[model]['avg_reward'] >= 200 for model in model_names):
    print(f"\n🚀 MISSION SUCCESS! At least one model can land the lunar module!")
else:
    print(f"\n📈 Keep training! Models are learning but need more practice.")
