import os
import sys
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

# --- 1. SETUP PATHS ---
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
env_path = os.path.join(script_dir, "launch_game.x86_64")

# --- 2. DEBUG PRINT ---
print(f"------------------------------------------------")
print(f" CURRENT DIR: {os.getcwd()}")
print(f" LOOKING FOR: {env_path}")
if os.path.exists(env_path):
    print(" STATUS:      FOUND! ✅")
else:
    print(" STATUS:      NOT FOUND ❌")
    sys.exit(1) # Stop immediately if game is missing
print(f"------------------------------------------------")

# --- 3. CREATE ENV (HIGH PERFORMANCE) ---
env = StableBaselinesGodotEnv(
    env_path=env_path, 
    show_window=False, 
    n_parallel=16,    # 16 Parallel games
    speedup=8,
    port=21000 
)

# --- 4. SAFETY NET: CHECKPOINTS ---
# Save the model every 200,000 steps.
# At 16 envs, this is roughly every 30-45 minutes.
checkpoint_callback = CheckpointCallback(
    save_freq=200_000,
    save_path="./logs/checkpoints/",
    name_prefix="hoffman_run"
)

# --- 5. TRAIN ---
model = PPO(
    "MultiInputPolicy", 
    env, 
    verbose=1,
    tensorboard_log="./logs/cluster_run",
    learning_rate=0.00025,  
    n_steps=1024,           # Reduced slightly to update more often (16 * 1024 = 16k buffer)
    batch_size=512,         # Increased batch size for CPU efficiency
    ent_coef=0.01,          # Lower entropy slightly for longer training
)

print("Starting training...")
# 5 Million steps should take roughly 6-9 hours
model.learn(total_timesteps=5_000_000, callback=checkpoint_callback) 

model.save("hoffman_cluster_model_FINAL")
print("Training finished.")
