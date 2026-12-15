import os
import pickle
import matplotlib.pyplot as plt
import gymnasium as gym

# ---------- Backend: CuPy (GPU) or NumPy (CPU) ----------
try:
    import cupy as xp
    GPU = True
    print("Using GPU with CuPy.")
except Exception:
    import numpy as xp
    GPU = False
    print("CuPy not found; using CPU with NumPy.")

Q_PATH  = "frozen_lake8x8.pkl"
PLOT_FN = "frozen_lake8x8.png"

# ---------- Env creation (new/old Gymnasium compatible) ----------
def make_vec_env(env_id: str, num_envs: int, map_name="8x8", is_slippery=False):
    try:
        return gym.vector.make(
            env_id,
            num_envs=num_envs,
            map_name=map_name,
            is_slippery=is_slippery,
            asynchronous=False,
        )
    except AttributeError:
        # Older Gymnasium: SyncVectorEnv needs callables (factories)
        def make_one():
            return gym.make(env_id, map_name=map_name, is_slippery=is_slippery)
        return gym.vector.SyncVectorEnv([make_one for _ in range(num_envs)])

def reset_done_envs(env, dones, states):
    """Reset only finished envs. Prefer reset_done(); else manual per-env reset."""
    # Newer API
    try:
        new_obs, _ = env.reset_done()
        states[:] = new_obs
        return states
    except Exception:
        pass
    # Fallback: manual resets via env.envs
    if hasattr(env, "envs"):
        for i, d in enumerate(dones):
            if bool(d):
                obs, _ = env.envs[i].reset()
                states[i] = obs
        return states
    # Last resort: full reset
    new_obs, _ = env.reset()
    states[:] = new_obs
    return states

# ---------- Q-table I/O ----------
def load_or_init_q(n_states: int, n_actions: int, optimistic_init: float = 0.0):
    if os.path.exists(Q_PATH):
        with open(Q_PATH, "rb") as f:
            q_cpu = pickle.load(f)
        print("Loaded previous Q-table.")
        return xp.asarray(q_cpu, dtype=xp.float32)
    print("No previous Q-table found; starting fresh.")
    q = xp.zeros((n_states, n_actions), dtype=xp.float32)
    if optimistic_init != 0.0:
        q[:] = optimistic_init
    return q

def save_q(q):
    with open(Q_PATH, "wb") as f:
        pickle.dump(q.get() if GPU else q, f)

# ---------- Trainer ----------
def run(
    episodes: int = 100000,           # large budget; early stopping will cut it short
    is_training: bool = True,
    render: bool = False,
    num_envs: int = 64,               # bump this up until CPU cores saturate
    map_name: str = "8x8",
    is_slippery: bool = False,        # deterministic to make learning feasible
    autosave_every: int = 2000,
    max_steps_per_episode: int = 200,
    # Q-learning hyperparams
    alpha: float = 0.9,
    gamma: float = 0.95,
    epsilon_start: float = 1.0,
    epsilon_decay: float = 0.00005,   # VERY slow decay to ensure discovery
    epsilon_min: float = 0.05,
    optimistic_init: float = 0.0,     # try 1.0 for optimistic exploration
    # Early stopping (rolling success over last N episodes)
    es_window: int = 1000,
    es_target_success: float = 0.80,  # stop when avg success >= 80%
):
    if render:
        env = gym.make("FrozenLake-v1", map_name=map_name, is_slippery=is_slippery, render_mode="human")
        num_envs = 1
        n_states, n_actions = env.observation_space.n, env.action_space.n
    else:
        env = make_vec_env("FrozenLake-v1", num_envs=num_envs, map_name=map_name, is_slippery=is_slippery)
        n_states = env.single_observation_space.n
        n_actions = env.single_action_space.n

    q = load_or_init_q(n_states, n_actions, optimistic_init=optimistic_init)

    epsilon = epsilon_start
    rewards_ep  = xp.zeros(episodes, dtype=xp.float32)   # sum of raw rewards per episode (across envs)
    success_ep  = xp.zeros(episodes, dtype=xp.float32)   # success rate per episode (successes/num_envs)

    # Reset
    states, _ = env.reset()

    for ep in range(episodes):
        ep_reward_sum = 0.0
        successes = 0
        steps = 0

        while steps < max_steps_per_episode:
            steps += 1

            # Convert to xp for indexing
            s_x = xp.asarray(states, dtype=xp.int64)

            # Greedy actions from Q
            greedy_actions = xp.argmax(q[s_x, :], axis=1)

            # Epsilon-greedy mixing
            if is_training:
                rand_mask = (xp.random.rand(num_envs) < epsilon)
            else:
                rand_mask = xp.zeros(num_envs, dtype=bool)

            # Random actions sampled on CPU, then move/merge
            rand_cpu = [env.single_action_space.sample() for _ in range(num_envs)]
            rand_x = xp.asarray(rand_cpu, dtype=greedy_actions.dtype)

            actions = xp.where(rand_mask, rand_x, greedy_actions)

            # Step envs (CPU list/np is fine)
            next_states, rewards, terms, truncs, _ = env.step((actions.get() if GPU else actions).tolist())
            dones = xp.asarray(terms) | xp.asarray(truncs)

            # Count successes (reach goal = terminated with reward==1)
            term_x = xp.asarray(terms)
            rew_x  = xp.asarray(rewards)
            successes += int(xp.sum((term_x == True) & (rew_x == 1.0)))

            # Q-learning target = r + gamma * (1 - done) * max_a' Q(s', a')
            if is_training:
                ns_x     = xp.asarray(next_states, dtype=xp.int64)
                best_next = xp.max(q[ns_x, :], axis=1)
                done_f    = dones.astype(xp.float32)
                target    = rew_x + gamma * (1.0 - done_f) * best_next
                # in-place gather-update
                q[s_x, actions] += alpha * (target - q[s_x, actions])

            ep_reward_sum += float(xp.sum(rewards))

            # Per-env auto-reset to keep all envs active
            states = reset_done_envs(env, dones, next_states)

        # Episode bookkeeping
        rewards_ep[ep] = ep_reward_sum
        success_rate = successes / float(num_envs)
        success_ep[ep] = success_rate

        # Epsilon decay
        epsilon = max(epsilon_min, epsilon - epsilon_decay)

        if (ep + 1) % 100 == 0:
            print(f"Ep {ep+1}/{episodes} | reward_sum={ep_reward_sum:.2f} | success_rate={success_rate:.2%} | eps={epsilon:.3f}")

        # Autosave
        if is_training and autosave_every and ((ep + 1) % autosave_every == 0):
            save_q(q)
            print(f"[Auto-saved] Episode {ep+1}")

        # -------- Early stopping on rolling success --------
        if es_window > 0 and (ep + 1) >= es_window:
            window_slice = slice(ep + 1 - es_window, ep + 1)
            avg_success = float(xp.mean(success_ep[window_slice]))
            if (ep + 1) % 100 == 0:
                print(f"Rolling success over last {es_window}: {avg_success:.2%}")
            if avg_success >= es_target_success:
                print(f"Early stopping at episode {ep+1}: rolling success={avg_success:.2%} >= target={es_target_success:.2%}")
                break

    env.close()

    # Plot rolling success (window=100)
    win = min(100, ep + 1)
    roll = xp.zeros(ep + 1, dtype=xp.float32)
    for t in range(ep + 1):
        start = max(0, t - win + 1)
        roll[t] = xp.mean(success_ep[start:t + 1])
    plt.figure()
    plt.title(f"Rolling Success (window={win})")
    plt.plot(roll.get() if GPU else roll)
    plt.xlabel("Episode")
    plt.ylabel("Success rate")
    plt.tight_layout()
    plt.savefig(PLOT_FN)
    print(f"Saved plot to {PLOT_FN}")

    # Final save
    if is_training:
        save_q(q)
        print(f"Saved Q-table to {Q_PATH}")

if __name__ == "__main__":
    # Train fast (no render). Rerun to continue from previous Q-table.
    run(
        episodes=100000,
        is_training=True,
        render=False,
        num_envs=64,
        map_name="8x8",
        is_slippery=False,
        autosave_every=2000,
        alpha=0.9,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_decay=0.00005,
        epsilon_min=0.05,
        optimistic_init=0.0,      # try 1.0 to push exploration
        es_window=2000,           # rolling window for early stopping
        es_target_success=0.80,   # stop when >= 80% success
    )

    # After it stops, you can visually test:
    # run(episodes=50, is_training=False, render=True, num_envs=1, map_name="8x8", is_slippery=False)
