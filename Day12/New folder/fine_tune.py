import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

def train_frozenlake(env_name="FrozenLake-v1", map_name="8x8", episodes=5000, alpha=0.1, gamma=0.99, epsilon=1.0, min_epsilon=0.01, decay=0.999):
    env = gym.make(env_name, map_name=map_name, is_slippery=False)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    Q = np.zeros((n_states, n_actions))

    rewards = []
    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(Q[state])

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])

            state = next_state
            total_reward += reward

        rewards.append(total_reward)
        epsilon = max(min_epsilon, epsilon * decay)

    env.close()
    return Q, rewards

def transfer_Q(Q4, env_8):
    """Embed 4x4 Q-table knowledge into 8x8 Q-table"""
    n_states = env_8.observation_space.n
    n_actions = env_8.action_space.n
    Q8 = np.zeros((n_states, n_actions))

    # Copy Q-values for corresponding states (top-left 4x4 of 8x8)
    # In FrozenLake, state numbers = row * width + col
    for row in range(4):
        for col in range(4):
            old_state = row * 4 + col
            new_state = row * 8 + col
            Q8[new_state] = Q4[old_state]

    return Q8

def fine_tune(Q_init, episodes=5000, alpha=0.1, gamma=0.99, epsilon=0.5, min_epsilon=0.01, decay=0.999, patience=200):
    env = gym.make("FrozenLake-v1", map_name="8x8", is_slippery=False)
    n_states = env.observation_space.n
    n_actions = env.action_space.n

    Q = np.copy(Q_init)
    rewards = []
    best_avg_reward = 0
    no_improve_count = 0

    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(Q[state])

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])

            state = next_state
            total_reward += reward

        rewards.append(total_reward)
        epsilon = max(min_epsilon, epsilon * decay)

        # Early stopping
        if len(rewards) >= 100:
            avg_reward = np.mean(rewards[-100:])
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                no_improve_count = 0
            else:
                no_improve_count += 1

            if no_improve_count >= patience:
                print(f"Early stopping at episode {ep}, best avg reward = {best_avg_reward:.2f}")
                break

    env.close()
    return Q, rewards

# ---- MAIN ----
print("Training on 8x8 FrozenLake...")
Q4, rewards4 = train_frozenlake(map_name="8x8", episodes=20000)

# print("Transferring knowledge to 8x8...")
# env8 = gym.make("FrozenLake-v1", map_name="8x8", is_slippery=False)
# Q8_init = transfer_Q(Q4, env8)

# print("Fine-tuning on 8x8 FrozenLake...")
# Q8, rewards8 = fine_tune(Q8_init, episodes=10000)

# ---- PLOT ----
plt.plot(np.convolve(rewards4, np.ones(100)/100, mode='valid'), label="8x8 Training")
# plt.plot(np.convolve(rewards8, np.ones(100)/100, mode='valid'), label="8x8 Fine-tuning")
plt.xlabel("Episodes")
plt.ylabel("Average Reward (100-ep)")
plt.legend()
plt.show()
