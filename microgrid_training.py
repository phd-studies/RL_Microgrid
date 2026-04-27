import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.callbacks import BaseCallback

# =====================================================================
# 1. THE ENVIRONMENT
# =====================================================================
class MicrogridEnv(gym.Env):
    """
    Custom Gymnasium Environment for Microgrid Economic Dispatch.
    Includes internal synthetic trace generation for Load, Wind, PV, and Price.
    """
    def __init__(self):
        super(MicrogridEnv, self).__init__()
        
        # --- Physical System Constants ---
        self.dg_params = np.array([
            [0.0, 30.0, 0.002, 0.25, 0.50],
            [0.0, 40.0, 0.002, 0.28, 0.50],
            [10.0, 40.0, 0.003, 0.30, 0.00], 
            [10.0, 50.0, 0.003, 0.32, 0.00]
        ], dtype=np.float32)
        
        self.ess_capacity = 200.0
        self.ess_max_power = 40.0
        self.soc_min = 0.15
        self.soc_max = 0.98
        self.eta_ch = 0.98
        self.eta_dis = 0.95
        
        self.grid_limit = 120.0
        self.selling_discount = 0.9
        
        self.delta_t = 1.0
        self.max_steps = 24
        
        # --- Action and Observation Spaces ---
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        
        self.current_step = 0
        self.soc = 0.0
        self.current_trace = None

    def _generate_synthetic_trace(self):
        trace = np.zeros((24, 4), dtype=np.float32)
        t = np.arange(24)
        peak_hour = np.random.uniform(14.0, 21.0)
        
        base_load = 30.0 + 10.0 * np.exp(-0.1 * (t - 8)**2) + 35.0 * np.exp(-0.05 * (t - 19)**2)
        trace[:, 0] = base_load * np.random.normal(1.0, 0.05, 24)
        
        base_wind = 4.0 + 4.0 * np.sin(np.pi * t / 12)
        trace[:, 1] = np.clip(base_wind + np.random.normal(0, 1.5, 24), 0.0, 10.0)
        
        pv = np.zeros(24)
        daylight = (t >= 7) & (t <= 17)
        pv[daylight] = 20.0 * np.sin(np.pi * (t[daylight] - 7) / 10) 
        noisy_pv = pv * np.random.normal(0.85, 0.15, 24)
        trace[:, 2] = np.clip(noisy_pv, 0.0, 20.0)
        
        base_price = 0.1 + 0.1 * np.sin(np.pi * (t - 6) / 12)
        price_spike = 0.7 * np.exp(-0.5 * (t - peak_hour)**2) 
        noisy_price = base_price + price_spike + np.random.normal(0, 0.05, 24)
        trace[:, 3] = np.clip(noisy_price, 0.01, None)
        
        return trace

    def _get_obs(self):
        load, wind, pv, price = self.current_trace[self.current_step]
        
        norm_load = load / 70.0
        norm_wind = wind / 10.0
        norm_pv = pv / 20.0
        norm_price = price / 1.0
        norm_soc = self.soc
        norm_t = (self.current_step + 1) / 24.0 
        
        return np.array([norm_load, norm_wind, norm_pv, norm_price, norm_soc, norm_t], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.soc = 0.3
        self.current_trace = self._generate_synthetic_trace()
        return self._get_obs(), {}

    def _scale_actions(self, action):
        scaled_action = np.zeros_like(action)
        scaled_action[0] = ((action[0] + 1.0) / 2.0) * 30.0
        scaled_action[1] = ((action[1] + 1.0) / 2.0) * 40.0
        
        if action[2] < -0.9:
            scaled_action[2] = 0.0
        else:
            scaled_action[2] = ((action[2] + 0.9) / 1.9) * 30.0 + 10.0
            
        if action[3] < -0.9:
            scaled_action[3] = 0.0
        else:
            scaled_action[3] = ((action[3] + 0.9) / 1.9) * 40.0 + 10.0
            
        scaled_action[4] = action[4] * self.ess_max_power
        return scaled_action

    def step(self, action):
        physical_action = self._scale_actions(action)
        p_dg = physical_action[0:4]
        intended_p_ess = physical_action[4]
        
        max_charge = ((self.soc_max - self.soc) * self.ess_capacity) / (self.eta_ch * self.delta_t)
        max_discharge = ((self.soc - self.soc_min) * self.eta_dis * self.ess_capacity) / self.delta_t
        actual_p_ess = np.clip(intended_p_ess, -max_discharge, max_charge)

        load, wind, pv, price = self.current_trace[self.current_step]
        p_grid = load + actual_p_ess - np.sum(p_dg) - pv - wind

        if intended_p_ess > 0: 
            intended_soc_next = self.soc + (self.eta_ch * intended_p_ess * self.delta_t) / self.ess_capacity
        else:          
            intended_soc_next = self.soc - (abs(intended_p_ess) * self.delta_t) / (self.eta_dis * self.ess_capacity)

        if actual_p_ess > 0:
            self.soc += (self.eta_ch * actual_p_ess * self.delta_t) / self.ess_capacity
        else:
            self.soc -= (abs(actual_p_ess) * self.delta_t) / (self.eta_dis * self.ess_capacity)
            
        self.soc = np.clip(self.soc, self.soc_min, self.soc_max)

        a, b, c = self.dg_params[:, 2], self.dg_params[:, 3], self.dg_params[:, 4]
        c_dg_total = np.sum((a * (p_dg ** 2) + b * p_dg + c) * self.delta_t)

        if p_grid >= 0: 
            c_grid = price * p_grid * self.delta_t
        else:            
            c_grid = self.selling_discount * price * p_grid * self.delta_t

        v_pen_ess = max(0, self.soc_min - intended_soc_next) + max(0, intended_soc_next - self.soc_max)
        v_pen_g = max(0, abs(p_grid) - self.grid_limit)
        
        c_pen = 10.0 * (v_pen_ess + v_pen_g)
        scaled_c_grid = c_grid / 100.0
        scaled_c_dg = c_dg_total / 100.0 
        
        reward = -(scaled_c_grid + scaled_c_dg + c_pen)

        self.current_step += 1
        terminated = bool(self.current_step >= self.max_steps)
        truncated = False
        
        obs = self._get_obs() if not terminated else np.zeros(6, dtype=np.float32)
        
        info = {
            "p_dg": p_dg,
            "p_ess": actual_p_ess, 
            "p_grid": p_grid,
            "soc": self.soc,       
            "c_dg_total": c_dg_total,
            "c_grid": c_grid,
            "c_pen": c_pen
        }

        return obs, float(reward), terminated, truncated, info


# =====================================================================
# 2. CUSTOM DDPG AGENT
# =====================================================================
class ReplayBuffer:
    def __init__(self, max_size, state_dim, action_dim):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0

        self.state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.action = np.zeros((max_size, action_dim), dtype=np.float32)
        self.reward = np.zeros((max_size, 1), dtype=np.float32)
        self.next_state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.not_done = np.zeros((max_size, 1), dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.reward[self.ptr] = reward
        self.next_state[self.ptr] = next_state
        self.not_done[self.ptr] = 1. - done

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.state[ind]),
            torch.FloatTensor(self.action[ind]),
            torch.FloatTensor(self.reward[ind]),
            torch.FloatTensor(self.next_state[ind]),
            torch.FloatTensor(self.not_done[ind])
        )

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action=1.0):
        super(Actor, self).__init__()
        self.l1 = nn.Linear(state_dim, 64)
        self.l2 = nn.Linear(64, 64)
        self.l3 = nn.Linear(64, action_dim)
        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        return self.max_action * torch.tanh(self.l3(a))

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.l1 = nn.Linear(state_dim + action_dim, 64)
        self.l2 = nn.Linear(64, 64)
        self.l3 = nn.Linear(64, 1)

    def forward(self, state, action):
        q = F.relu(self.l1(torch.cat([state, action], 1)))
        q = F.relu(self.l2(q))
        return self.l3(q)

class DDPG:
    def __init__(self, state_dim, action_dim):
        self.actor = Actor(state_dim, action_dim)
        self.actor_target = Actor(state_dim, action_dim)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-5)

        self.critic = Critic(state_dim, action_dim)
        self.critic_target = Critic(state_dim, action_dim)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-4)

        self.gamma = 0.95   
        self.tau = 0.01     

    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1))
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, replay_buffer, batch_size=48):
        state, action, reward, next_state, not_done = replay_buffer.sample(batch_size)

        with torch.no_grad():
            next_action = self.actor_target(next_state)
            target_Q = self.critic_target(next_state, next_action)
            target_Q = reward + (not_done * self.gamma * target_Q)

        current_Q = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        for param in self.critic.parameters():
            param.requires_grad = False

        actor_loss = -self.critic(state, self.actor(state)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        for param in self.critic.parameters():
            param.requires_grad = True

        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)


# =====================================================================
# 3. STABLE-BASELINES3 CALLBACK
# =====================================================================
class MicrogridCostCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(MicrogridCostCallback, self).__init__(verbose)
        self.episode_dg_costs = []
        self.episode_grid_costs = []
        self.episode_pen_costs = []
        self.episode_total_costs = []
        
        self.current_ep_dg = 0
        self.current_ep_grid = 0
        self.current_ep_pen = 0

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        self.current_ep_dg += info.get('c_dg_total', 0)
        self.current_ep_grid += info.get('c_grid', 0)
        self.current_ep_pen += info.get('c_pen', 0)
        
        done = self.locals["dones"][0]
        if done:
            self.episode_dg_costs.append(self.current_ep_dg)
            self.episode_grid_costs.append(self.current_ep_grid)
            self.episode_pen_costs.append(self.current_ep_pen)
            self.episode_total_costs.append(self.current_ep_dg + self.current_ep_grid + self.current_ep_pen)
            
            self.current_ep_dg = 0
            self.current_ep_grid = 0
            self.current_ep_pen = 0
            
        return True


# =====================================================================
# 4. MAIN EXECUTION & TRAINING LOOP
# =====================================================================
if __name__ == "__main__":
    
    # --- A. Train Custom DDPG ---
    print("\n" + "="*50)
    print("STARTING CUSTOM DDPG TRAINING")
    print("="*50)
    
    env = MicrogridEnv()
    state_dim = env.observation_space.shape[0]  
    action_dim = env.action_space.shape[0]      
    agent = DDPG(state_dim, action_dim)
    replay_buffer = ReplayBuffer(max_size=25000, state_dim=state_dim, action_dim=action_dim)

    max_episodes = 3000
    batch_size = 48
    expl_noise = 0.1 
    warmup_steps = 2000 
    total_steps = 0

    episode_rewards = []
    episode_total_costs = []
    episode_dg_costs = []
    episode_grid_costs = []
    episode_pen_costs = []

    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        ep_dg_cost = 0
        ep_grid_cost = 0
        ep_pen_cost = 0
        
        done = False
        
        while not done:
            total_steps += 1
            
            if total_steps < warmup_steps:
                action = env.action_space.sample()
            else:
                action = agent.select_action(state)
                action = (action + np.random.normal(0, expl_noise, size=action_dim)).clip(-1.0, 1.0)
            
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            scaled_reward = reward / 1000.0
            replay_buffer.add(state, action, scaled_reward, next_state, done)
            
            if total_steps > warmup_steps:
                agent.train(replay_buffer, batch_size)
                
            state = next_state
            episode_reward += reward
            
            ep_dg_cost += info['c_dg_total']
            ep_grid_cost += info['c_grid']
            ep_pen_cost += info['c_pen']
            
        episode_rewards.append(episode_reward)
        episode_dg_costs.append(ep_dg_cost)
        episode_grid_costs.append(ep_grid_cost)
        episode_pen_costs.append(ep_pen_cost)
        episode_total_costs.append(ep_dg_cost + ep_grid_cost + ep_pen_cost)
        
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_cost = np.mean(episode_total_costs[-100:])
            print(f"DDPG Episode: {episode + 1} | Avg Reward: {avg_reward:.2f} | Avg Total Cost: {avg_cost:.2f}")

    # SAVE THE DDPG ACTOR WEIGHTS
    print("Saving Custom DDPG Actor Weights...")
    torch.save(agent.actor.state_dict(), "ddpg_actor_weights.pth")


    # --- B. Train Stable-Baselines3 SAC ---
    print("\n" + "="*50)
    print("STARTING STABLE-BASELINES3 SAC TRAINING")
    print("="*50)
    
    env_sb3 = MicrogridEnv() 
    policy_kwargs_sac = dict(net_arch=dict(pi=[64, 64], qf=[64, 64]))
    sac_tracker = MicrogridCostCallback()

    model_sac = SAC("MlpPolicy", env_sb3, 
                    learning_rate=1e-3, 
                    buffer_size=25000, 
                    batch_size=48, 
                    tau=0.01, 
                    gamma=0.95, 
                    ent_coef="auto", 
                    policy_kwargs=policy_kwargs_sac, 
                    verbose=0, # Changed to 0 to avoid cluttering terminal, set to 1 if needed
                    seed=42)

    model_sac.learn(total_timesteps=72000, callback=sac_tracker)
    
    # SAVE THE SAC MODEL
    print("Saving SAC Model...")
    model_sac.save("sac_microgrid_controller")


    # --- C. Train Stable-Baselines3 PPO ---
    print("\n" + "="*50)
    print("STARTING STABLE-BASELINES3 PPO TRAINING")
    print("="*50)
    
    policy_kwargs_ppo = dict(net_arch=dict(pi=[64, 64], vf=[64, 64]))

    model_ppo = PPO("MlpPolicy", env_sb3, 
                    learning_rate=3e-4, 
                    n_steps=2048, 
                    batch_size=64, 
                    gamma=0.95, 
                    gae_lambda=0.95, 
                    clip_range=0.2, 
                    policy_kwargs=policy_kwargs_ppo, 
                    verbose=0, 
                    seed=42)

    # Reusing the tracker to monitor PPO's costs as well
    ppo_tracker = MicrogridCostCallback()
    model_ppo.learn(total_timesteps=72000, callback=ppo_tracker)
    
    # SAVE THE PPO MODEL
    print("Saving PPO Model...")
    model_ppo.save("ppo_microgrid_controller")
    
    print("\nAll models trained and saved successfully. Ready for inference!")