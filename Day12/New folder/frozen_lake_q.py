import os
import pickle
import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np

# ---- GPU via CuPy; fallback to NumPy ----
try:
    import cupy as xp
    gpu = True
    print("Using GPU with CuPy.")
except Exception:
    import numpy as xp
    gpu = False
    print("CuPy not found; using CPU with NumPy.")

Q_PATH = "frozen_lake8x8.pkl"
IMG_PATH = "frozen_lake8x8.png"

# ---------- Env helpers (version compatible) ----------
def make_vec_env(env_id: str, num_envs: int, map_name="8x8", is_slippery=False):
    """Create a vectorized env. Try modern API first, then fallback."""
    try:
        return gym.vector.make(env_id, num_envs=num_envs, map_name=map_name,
                               is_slippery=is_slippery, asynchronous=False)
    except AttributeError:
        # Older Gymnasium: use SyncVectorEnv with callable factories
        def make_one():
            return gym.make(env_id, map_name=map_name, is_slippery=is_slippery)
        return gym.vector.SyncVectorEnv([make_one for _ in range(num_envs)])

def reset_done_envs(env, dones, states):
    """
    Reset only the done envs and write their new states back into `states`.
    Works with new vector API (reset_done), or falls back to env.envs list.
    """
    try:
        # Newer Gymnasium: reset all done envs at once
        new_obs, _ = env.reset_done()
        # env.reset_done() returns obs for all envs; only done ones are updated
        states[:] = new_obs
        return states
    except Exception:
        pass

    # Fallback: access underlying envs list (SyncVectorEnv)
    if hasattr(env, "envs"):
        for i, d in enumerate(dones):
            if bool(d):
                obs, _ = env.envs[i].reset()
                states[i] = obs
        return states

    # Last resort: full reset (not ideal, but keeps things running)
    new_obs, _ = env.reset()
    states[:] = new_obs
    return states

# ---------- Q-table I/O ----------
def load_or_init_q(n_states: int, n_actions: int):
    if os.path.exists(Q_PATH):
        with open(Q_PATH, "rb") as f:
            q_cpu = pickle.load(f)
        print("Loaded previous Q-table.")
        return xp.asarray(q_cpu, dtype=xp.float32)
    print("No previous Q-table found; starting fresh.")
    return xp.zeros((n_states, n_actions), dtype=xp.float32)

def save_q(q):
    with open(Q_PATH, "wb") as f:
        pickle.dump(q.get() if gpu else q, f)

# ---------- Training ----------
def run(
    episodes: int = 10000,
    is_training: bool = True,
    render: bool = False,
    num_envs: int = 32,
    map_name: str = "8x8",
    is_slippery: bool = False,
    autosave_every: int = 100,
    max_steps_per_episode: int = 200,  # per episode horizon
):
    """
    Parallel Q-learning with per-env auto-reset + slow epsilon decay.
    """
    if render:
        env = gym.make("FrozenLake-v1", map_name=map_name, is_slippery=is_slippery, render_mode="human")
        num_envs = 1
        n_states, n_actions = env.observation_space.n, env.action_space.n
    else:
        env = make_vec_env("FrozenLake-v1", num_envs=num_envs, map_name=map_name, is_slippery=is_slippery)
        n_states = env.single_observation_space.n
        n_actions = env.single_action_space.n

    q = load_or_init_q(n_states, n_actions)

    # --- Hyperparameters (tuned for actually finding reward) ---
    alpha = 0.9              # learning rate
    gamma = 0.95             # discount factor
    epsilon = 1.0            # start fully exploring
    epsilon_decay = 0.00005  # VERY slow decay so it finds goal first
    min_epsilon = 0.05

    rewards_ep = xp.zeros(episodes, dtype=xp.float32)
    successes_ep = xp.zeros(episodes, dtype=xp.int32)

    # Initial reset
    if render:
        states, _ = env.reset()
    else:
        states, _ = env.reset()  # shape: (num_envs,)

    for ep in range(episodes):
        ep_reward = 0.0
        ep_successes = 0

        steps = 0
        while steps < max_steps_per_episode:
            steps += 1

            # Vector epsilon-greedy
            if render:
                # single env
                if is_training and (float(xp.random.rand()) < epsilon):
                    action = env.action_space.sample()
                else:
                    action = int((xp.argmax(q[states, :]).get() if gpu else xp.argmax(q[states, :])))
                next_states, rewards, terms, truncs, _ = env.step(action)
                dones = terms or truncs
                actions = action  # for indexing below
            else:
                # many envs
                s_x = xp.asarray(states)
                greedy = xp.argmax(q[s_x, :], axis=1)  # (num_envs,)
                rnd_mask = (xp.random.rand(num_envs) < epsilon) if is_training else xp.zeros(num_envs, dtype=bool)
                # sample random actions on CPU, then to xp
                rnd_cpu = [env.single_action_space.sample() for _ in range(num_envs)]
                rnd = xp.asarray(rnd_cpu, dtype=greedy.dtype)
                actions = xp.where(rnd_mask, rnd, greedy)  # (num_envs,)

                next_states, rewards, terms, truncs, _ = env.step((actions.get() if gpu else actions).tolist())
                dones = xp.asarray(terms) | xp.asarray(truncs)

            # Standard Q-learning update (no reward shaping)
            if is_training:
                if render:
                    best_next = float((xp.max(q[next_states, :]).get() if gpu else xp.max(q[next_states, :])))
                    q[states, actions] = q[states, actions] + alpha * (
                        rewards + gamma * best_next - q[states, actions]
                    )
                else:
                    ns_x = xp.asarray(next_states)
                    best_next = xp.max(q[ns_x, :], axis=1)  # (num_envs,)
                    q[s_x, actions] += alpha * (xp.asarray(rewards) + gamma * best_next - q[s_x, actions])

            # Stats
            if render:
                ep_reward += float(rewards)
                if bool(terms) and float(rewards) == 1.0:
                    ep_successes += 1
            else:
                ep_reward += float(xp.sum(rewards))
                # count successes among parallel envs
                if xp.any(xp.asarray(terms) & (xp.asarray(rewards) == 1.0)):
                    ep_successes += int(xp.sum(xp.asarray(terms) & (xp.asarray(rewards) == 1.0)))

            # Auto-reset done envs so they keep exploring
            if render:
                if dones:
                    states, _ = env.reset()
                else:
                    states = next_states
            else:
                states = reset_done_envs(env, dones, next_states)

        rewards_ep[ep] = ep_reward
        successes_ep[ep] = ep_successes

        # Epsilon decay (slow)
        epsilon = max(min_epsilon, epsilon - epsilon_decay)

        print(f"Ep {ep+1}/{episodes} | Reward sum: {ep_reward:.2f} | Successes: {int(ep_successes)} | Eps: {epsilon:.4f}")

        if is_training and autosave_every and (ep + 1) % autosave_every == 0:
            save_q(q)
            print(f"Auto-saved Q at episode {ep+1}.")

    env.close()
    print("Training/testing complete.")

    # Plot moving average (last 100 episodes)
    ma = xp.zeros(episodes, dtype=xp.float32)
    for t in range(episodes):
        ma[t] = xp.sum(rewards_ep[max(0, t-100):t+1])
    # plt.figure()
    # plt.title("Moving Average Reward (window=100)")
    # plt.plot(ma.get() if gpu else ma)
    # plt.xlabel("Episode")
    # plt.ylabel("Sum of rewards (last 100)")
    # plt.tight_layout()
    plt.plot(np.convolve(rewards, np.ones(100)/100, mode='valid'), label="8x8 Training")
    # plt.plot(np.convolve(rewards8, np.ones(100)/100, mode='valid'), label="8x8 Fine-tuning")
    plt.xlabel("Episodes")
    plt.ylabel("Average Reward (100-ep)")
    plt.legend()
    plt.show()
    plt.savefig(IMG_PATH)
    print(f"Saved plot to {IMG_PATH}")

    if is_training:
        save_q(q)
        print(f"Saved Q-table to {Q_PATH}")

if __name__ == "__main__":
    # 🚀 Train fast (no render). Re-run to continue training.
    # run(episodes=100, is_training=True, render=False, num_envs=128)

    # # ✅ Test visually after training
    run(episodes=1, is_training=False, render=True)
