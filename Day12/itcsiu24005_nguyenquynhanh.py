import gymnasium as gym
import os
import pickle
import matplotlib.pyplot as plt

# Try GPU with CuPy, else fall back to NumPy
try:
    import cupy as xp
    gpu_available = True
    print("Using GPU with CuPy.")
except ImportError:
    import numpy as xp
    gpu_available = False
    print("CuPy not found, using CPU with NumPy.")

def run(episodes, is_training=True, render=False, num_envs=16):
    # Parallel environments for speed
    if render:
        env = gym.make("FrozenLake-v1", map_name="8x8", is_slippery=False)
        num_envs = 1  # render mode only works with single env
    else:
        env = gym.vector.make("FrozenLake-v1", num_envs=num_envs, map_name="8x8", is_slippery=False, asynchronous=False)

    q_table_path = "frozen_lake8x8.pkl"

    # Load or initialize Q-table
    if os.path.exists(q_table_path):
        with open(q_table_path, "rb") as f:
            q_cpu = pickle.load(f)
        q = xp.asarray(q_cpu)  # move to GPU if available
        if is_training:
            print("Loaded previous Q-table, continuing training...")
        else:
            print("Loaded Q-table for testing...")
    else:
        q = xp.zeros((env.single_observation_space.n, env.single_action_space.n))
        print("No previous Q-table found, starting fresh.")

    # Hyperparameters (tuned for faster learning)
    alpha = 0.9            # learning rate
    gamma = 0.95           # discount factor
    epsilon = 1.0          # initial exploration rate
    epsilon_decay = 0.001  # faster decay
    min_epsilon = 0.05

    rewards_per_episode = xp.zeros(episodes)

    # Reset envs (works for vector env)
    states, _ = env.reset()

    for ep in range(episodes):
        done_flags = xp.zeros(num_envs, dtype=bool)
        terminated = False

        while not xp.all(done_flags):
            # Choose actions
            if is_training and xp.random.rand(num_envs).mean() < epsilon:
                actions = xp.array([env.single_action_space.sample() for _ in range(num_envs)])
            else:
                actions = xp.argmax(q[states, :], axis=1)

            # Step environments
            next_states, rewards, terms, truncs, _ = env.step(actions.tolist())
            dones = terms | truncs

            if is_training:
                # Reward shaping: small penalty for steps, bigger for falling
                shaped_rewards = xp.array(rewards)
                shaped_rewards -= 0.01  # penalty per step
                shaped_rewards = xp.where(terms & (shaped_rewards <= 0), -0.1, shaped_rewards)

                # Q-learning update
                best_next = xp.max(q[next_states, :], axis=1)
                q[states, actions] += alpha * (shaped_rewards + gamma * best_next - q[states, actions])

            # Track rewards
            rewards_per_episode[ep] += xp.sum(rewards)

            states = next_states
            done_flags = dones

        # Epsilon decay
        epsilon = max(min_epsilon, epsilon - epsilon_decay)

        # Print progress
        print(f"Episode {ep+1}/{episodes}, Reward: {float(rewards_per_episode[ep])}, Epsilon: {epsilon:.4f}")

    env.close()
    print("Training complete.")

    # Plot moving average
    sum_rewards = xp.zeros(episodes)
    for t in range(episodes):
        sum_rewards[t] = xp.sum(rewards_per_episode[max(0, t-100):(t+1)])
    plt.plot(sum_rewards.get() if gpu_available else sum_rewards)
    plt.title("Moving Average Rewards (last 100 eps)")
    plt.savefig("frozen_lake8x8.png")

    # Save Q-table if training
    if is_training:
        with open(q_table_path, "wb") as f:
            pickle.dump(q.get() if gpu_available else q, f)
        print("Q-table saved.")

if __name__ == "__main__":
    # Fast parallel training
    run(5000, is_training=True, render=False, num_envs=32)

    # Test (no training, with rendering)
    # run(20, is_training=False, render=True)
