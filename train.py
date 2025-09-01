import warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings("ignore")

import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.noise import NormalActionNoise
import matplotlib.pyplot as plt
import numpy as np
import time

print("🚀 ADVANCED LUNAR LANDER TRAINING PROJECT")
print("=" * 50)
print("Environment: LunarLander-v3 (Complex Physics)")
print("Algorithms: PPO, SAC, A2C (Comparison)")
print("Target: Land safely with fuel efficiency")
print("=" * 50)

# Create training environment with monitoring
def make_env(seed=None):
    env = gym.make('LunarLander-v3')
    env = Monitor(env)
    return env

# Create vectorized environments
print("\n📊 Setting up environments...")
train_env = DummyVecEnv([lambda: make_env()])
eval_env = DummyVecEnv([lambda: make_env()])

# Normalize observations and rewards for better learning
train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.)
eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False, clip_obs=10.)

print("✅ Complex physics environment ready!")
print("   - 8D continuous observation space")
print("   - 4 discrete actions (main engine, left/right thrusters, no-op)")
print("   - Reward shaping for landing, crashing, fuel usage")
print("   - Success = landing between flags with minimal fuel")

# Define multiple algorithms to compare
algorithms = {
    'PPO': {
        'class': PPO,
        'params': {
            'policy': 'MlpPolicy',
            'learning_rate': 3e-4,
            'n_steps': 1024,
            'batch_size': 64,
            'n_epochs': 4,
            'gamma': 0.999,
            'gae_lambda': 0.98,
            'clip_range': 0.2,
            'ent_coef': 0.01,
            'verbose': 1,
            'tensorboard_log': "./lunar_tensorboard/ppo/"
        }
    },
    'A2C': {
        'class': A2C,
        'params': {
            'policy': 'MlpPolicy',
            'learning_rate': 7e-4,
            'n_steps': 5,
            'gamma': 0.99,
            'gae_lambda': 1.0,
            'ent_coef': 0.01,
            'vf_coef': 0.25,
            'verbose': 1,
            'tensorboard_log': "./lunar_tensorboard/a2c/"
        }
    }
}

# Train multiple algorithms
results = {}
best_model = None
best_score = -float('inf')

for algo_name, algo_config in algorithms.items():
    print(f"\n🤖 Training {algo_name} Algorithm...")
    print("-" * 30)
    
    # Create model
    model = algo_config['class'](env=train_env, **algo_config['params'])
    
    # Create callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path=f'./checkpoints/{algo_name.lower()}/',
        name_prefix=f'{algo_name.lower()}_lunar'
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f'./best_models/{algo_name.lower()}/',
        log_path=f'./logs/{algo_name.lower()}/',
        eval_freq=10000,
        deterministic=True,
        render=False,
        n_eval_episodes=20
    )
    
    # Train the model
    start_time = time.time()
    print(f"🎯 Target: Score > 200 (successful landing)")
    
    model.learn(
        total_timesteps=500000,  # Much longer training
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True
    )
    
    training_time = time.time() - start_time
    print(f"⏱️ Training completed in {training_time/60:.1f} minutes")
    
    # Save the final model
    model.save(f"lunar_{algo_name.lower()}_final")
    
    # Evaluate the trained model
    print(f"🧪 Evaluating {algo_name}...")
    eval_rewards = []
    eval_successes = 0
    
    for episode in range(50):
        obs = eval_env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = eval_env.step(action)
            episode_reward += reward[0]
        
        eval_rewards.append(episode_reward)
        if episode_reward >= 200:  # Successful landing threshold
            eval_successes += 1
        
        if episode % 10 == 0:
            print(f"  Episode {episode}: {episode_reward:.1f}")
    
    avg_reward = np.mean(eval_rewards)
    success_rate = eval_successes / 50 * 100
    
    results[algo_name] = {
        'avg_reward': avg_reward,
        'std_reward': np.std(eval_rewards),
        'success_rate': success_rate,
        'training_time': training_time,
        'rewards': eval_rewards
    }
    
    print(f"📊 {algo_name} Results:")
    print(f"   Average Reward: {avg_reward:.2f} ± {np.std(eval_rewards):.2f}")
    print(f"   Success Rate: {success_rate:.1f}%")
    print(f"   Training Time: {training_time/60:.1f} minutes")
    
    if avg_reward > best_score:
        best_score = avg_reward
        best_model = algo_name

print(f"\n🏆 TRAINING COMPLETE!")
print("=" * 50)

# Create comprehensive analysis plots
fig = plt.figure(figsize=(20, 15))

# Algorithm comparison
ax1 = plt.subplot(3, 3, 1)
algo_names = list(results.keys())
avg_rewards = [results[algo]['avg_reward'] for algo in algo_names]
success_rates = [results[algo]['success_rate'] for algo in algo_names]

bars = ax1.bar(algo_names, avg_rewards, color=['skyblue', 'lightgreen'])
ax1.axhline(y=200, color='red', linestyle='--', label='Success threshold (200)')
ax1.set_ylabel('Average Reward')
ax1.set_title('Algorithm Performance Comparison')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Success rates
ax2 = plt.subplot(3, 3, 2)
bars = ax2.bar(algo_names, success_rates, color=['orange', 'purple'])
ax2.set_ylabel('Success Rate (%)')
ax2.set_title('Landing Success Rate')
ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.3)

# Training times
ax3 = plt.subplot(3, 3, 3)
training_times = [results[algo]['training_time']/60 for algo in algo_names]
bars = ax3.bar(algo_names, training_times, color=['coral', 'gold'])
ax3.set_ylabel('Training Time (minutes)')
ax3.set_title('Training Efficiency')
ax3.grid(True, alpha=0.3)

# Detailed reward distributions
for i, algo in enumerate(algo_names):
    ax = plt.subplot(3, 3, 4 + i)
    rewards = results[algo]['rewards']
    ax.hist(rewards, bins=15, alpha=0.7, edgecolor='black')
    ax.axvline(x=200, color='red', linestyle='--', label='Success threshold')
    ax.axvline(x=np.mean(rewards), color='green', linestyle='-', label=f'Mean: {np.mean(rewards):.1f}')
    ax.set_xlabel('Episode Reward')
    ax.set_ylabel('Frequency')
    ax.set_title(f'{algo} Reward Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

# Performance over episodes
ax6 = plt.subplot(3, 3, 6)
for algo in algo_names:
    rewards = results[algo]['rewards']
    ax6.plot(rewards, label=f'{algo} (avg: {np.mean(rewards):.1f})', alpha=0.8)
ax6.axhline(y=200, color='red', linestyle='--', label='Success threshold')
ax6.set_xlabel('Episode')
ax6.set_ylabel('Reward')
ax6.set_title('Learning Progress Comparison')
ax6.legend()
ax6.grid(True, alpha=0.3)

# Summary statistics table
ax7 = plt.subplot(3, 3, 7)
ax7.axis('tight')
ax7.axis('off')

table_data = []
for algo in algo_names:
    r = results[algo]
    table_data.append([
        algo,
        f"{r['avg_reward']:.1f}",
        f"{r['success_rate']:.1f}%",
        f"{r['training_time']/60:.1f}m"
    ])

table = ax7.table(cellText=table_data,
                 colLabels=['Algorithm', 'Avg Reward', 'Success Rate', 'Train Time'],
                 cellLoc='center',
                 loc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 2)
ax7.set_title('Summary Statistics')

# Environment info
ax8 = plt.subplot(3, 3, 8)
ax8.axis('off')
info_text = """
LUNARLANDER-V3 CHALLENGE:

🎯 OBJECTIVE:
Land the lunar module safely between
the landing flags while minimizing
fuel consumption.

🎮 ACTIONS:
0: Do nothing
1: Fire left orientation engine  
2: Fire main engine
3: Fire right orientation engine

📊 OBSERVATIONS (8D):
- Position (x, y)
- Velocity (dx, dy) 
- Angle, angular velocity
- Left/right leg contact

🏆 REWARDS:
+100-140: Successful landing
-100: Crash
Fuel penalty: -0.3 per engine fire
Moving towards pad: small +
"""
ax8.text(0.05, 0.95, info_text, transform=ax8.transAxes, fontsize=9,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

# Best model highlight
ax9 = plt.subplot(3, 3, 9)
ax9.axis('off')
best_results = results[best_model]
best_text = f"""
🏆 BEST MODEL: {best_model}

📈 Performance:
Average Reward: {best_results['avg_reward']:.1f}
Success Rate: {best_results['success_rate']:.1f}%
Consistency: {best_results['std_reward']:.1f}

🚀 This model achieved the best
average performance and is ready
for deployment!

Model saved as:
lunar_{best_model.lower()}_final
"""
ax9.text(0.05, 0.95, best_text, transform=ax9.transAxes, fontsize=10,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

plt.tight_layout()
os.makedirs("assets", exist_ok=True)
plt.savefig("assets/lunar_training_analysis.png", dpi=300, bbox_inches='tight')
print(f"📊 Comprehensive analysis saved to assets/lunar_training_analysis.png")

print(f"\n🎉 PROJECT RESULTS:")
print(f"🥇 Best Algorithm: {best_model}")
print(f"🎯 Best Score: {best_score:.1f}")
print(f"📁 Models saved: lunar_{{algorithm}}_final")
print(f"📈 Run 'python evaluate.py' to see the trained agents in action!")

# Save environment normalization stats for evaluation
train_env.save("lunar_vecnormalize.pkl")
