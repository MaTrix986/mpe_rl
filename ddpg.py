# `Deep Deterministic Policy Gradient <https://arxiv.org/abs/1509.02971>`_ (DDPG)
# is a simple continuous control algorithm. It consists in learning a
# parametric value function for an action-observation pair, and
# then learning a policy that outputs actions that maximize this value
# function given a certain observation.

import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt
from pettingzoo.mpe import simple_spread_v3

class DDPGActor(nn.Module):
    
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, act_dim),
            nn.Sigmoid() 
        )
        
    def forward(self, obs):
        return self.net(obs)

class DDPGCritic(nn.Module):

    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
    def forward(self, obs, act):
        
        return self.net(torch.cat([obs, act], dim=-1))
    
class ReplayBuffer:
    def __init__(self, capacity, obs_dim, act_dim):
        self.capacity = capacity
        self.ptr, self.size = 0, 0
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.obs[idxs]),
            torch.FloatTensor(self.actions[idxs]),
            torch.FloatTensor(self.rewards[idxs]),
            torch.FloatTensor(self.next_obs[idxs]),
            torch.FloatTensor(self.dones[idxs])
        )

def train_ddpg(env, total_episodes=800):
    agents = env.possible_agents
    obs_dim = env.observation_space(agents[0]).shape[0]
    act_dim = env.action_space(agents[0]).shape[0]
    
    actor = DDPGActor(obs_dim, act_dim)
    critic = DDPGCritic(obs_dim, act_dim)
    target_actor = DDPGActor(obs_dim, act_dim)
    target_critic = DDPGCritic(obs_dim, act_dim)
    
    target_actor.load_state_dict(actor.state_dict())
    target_critic.load_state_dict(critic.state_dict())
    
    actor_opt = optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = optim.Adam(critic.parameters(), lr=1e-3)
    
    buffer = ReplayBuffer(capacity=100000, obs_dim=obs_dim, act_dim=act_dim)
    
    gamma = 0.95      
    tau = 0.01        
    batch_size = 256  
    explore_noise = 0.1 

    reward_history = []
    distance_history = []

    for ep in range(1, total_episodes + 1):
        obs_dict, _ = env.reset()
        episode_reward = 0
        episode_distances = []
        
        while env.agents:
            actions_dict = {}
            current_agents = list(env.agents)
            num_landmarks = len(current_agents)
            
            step_distances = []
            for i in range(num_landmarks):
                min_dist_for_landmark = float('inf')
                for agent in current_agents:
                    obs = obs_dict[agent]
                    
                    rel_pos = obs[4 + 2*i : 4 + 2*i + 2]
                    dist = np.linalg.norm(rel_pos)
                    if dist < min_dist_for_landmark:
                        min_dist_for_landmark = dist
                step_distances.append(min_dist_for_landmark)
            episode_distances.append(np.mean(step_distances))


            for agent in current_agents:
                obs_t = torch.FloatTensor(obs_dict[agent]).unsqueeze(0)
                with torch.no_grad():
                    action = actor(obs_t).numpy()[0]
                
                action += np.random.normal(0, explore_noise, size=act_dim)
                
                actions_dict[agent] = np.clip(action, 0.0, 1.0)
                
            next_obs_dict, rewards_dict, terms_dict, truncs_dict, _ = env.step(actions_dict)
            
            for agent in current_agents:
                done = terms_dict[agent] or truncs_dict[agent]
                buffer.add(
                    obs_dict[agent], 
                    actions_dict[agent], 
                    rewards_dict[agent], 
                    next_obs_dict[agent] if agent in next_obs_dict else obs_dict[agent], 
                    float(done)
                )
                episode_reward += rewards_dict[agent]
                
            obs_dict = next_obs_dict
            
            if buffer.size > batch_size:
                b_obs, b_act, b_rew, b_next_obs, b_done = buffer.sample(batch_size)
                
                with torch.no_grad():
                    next_act = target_actor(b_next_obs)
                    target_q = b_rew + gamma * (1 - b_done) * target_critic(b_next_obs, next_act)
                    
                current_q = critic(b_obs, b_act)
                critic_loss = nn.MSELoss()(current_q, target_q)
                
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()
                
                actor_loss = -critic(b_obs, actor(b_obs)).mean()
                
                actor_opt.zero_grad()
                actor_loss.backward()
                actor_opt.step()
                
                for param, target_param in zip(actor.parameters(), target_actor.parameters()):
                    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
                for param, target_param in zip(critic.parameters(), target_critic.parameters()):
                    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
                    
        if explore_noise > 0.01:
            explore_noise *= 0.995

        reward_history.append(episode_reward)
        distance_history.append(np.mean(episode_distances))

        if ep % 20 == 0 or ep == 1:
            print(f"{ep}/{total_episodes}, reward: {episode_reward:.2f}")
            
    return actor, reward_history, distance_history

def eval_render(model):
    eval_env = simple_spread_v3.parallel_env(
        max_cycles=40, 
        continuous_actions=True, 
        render_mode="human"
    )

    for ep in range(1, 4):
        obs_dict, _ = eval_env.reset()
        ep_reward = 0
        while eval_env.agents:
            actions_dict = {}
            for agent in eval_env.agents:
                obs_t = torch.FloatTensor(obs_dict[agent]).unsqueeze(0)
                with torch.no_grad():
                    
                    act = model(obs_t).numpy()[0]
                actions_dict[agent] = np.clip(act, 0.0, 1.0)
                
            next_obs_dict, rewards_dict, _, _, _ = eval_env.step(actions_dict)
            ep_reward += sum(rewards_dict.values())
            obs_dict = next_obs_dict
            time.sleep(0.05) 
        print(f"{ep} - Reward: {ep_reward:.2f}")
    eval_env.close()

if __name__ == "__main__":
    
    train_env = simple_spread_v3.parallel_env(
        max_cycles = 25,
        continuous_actions = True,
        render_mode = None
    )

    model, reward_history, distance_history = train_ddpg(train_env, 10000)
    train_env.close()

    plt.figure()

    plt.subplot(1, 2, 1)
    plt.plot(reward_history, label='Episode Reward')
    # plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(distance_history, label='Avg Distance to Target')
    plt.legend()

    plt.show()

    eval_render(model)