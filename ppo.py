# Proximal Policy Optimization (PPO) is a policy-gradient algorithm where a
# batch of data is being collected and directly consumed to train the policy to maximise
# the expected return given some proximality constraints. You can think of it
# as a sophisticated version of `REINFORCE <https://link.springer.com/content/pdf/10.1007/BF00992696.pdf>`_,
# the foundational policy-optimization algorithm. For more information, see the
# `Proximal Policy Optimization Algorithms <https://arxiv.org/abs/1707.06347>`_ paper.


import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from torch.distributions import Normal
import matplotlib.pyplot as plt
from pettingzoo.mpe import simple_spread_v3

class PPOAgent(nn.Module):
    # IPPO
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        self.log_std = nn.Parameter(torch.zeros(1, act_dim))

    def get_action_and_value(self, obs, action=None):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs)

    def get_value(self, obs):
        return self.critic(obs)
    
def train_ppo(env, total_episodes = 1500):

    agents = env.possible_agents
    obs_dim = env.observation_space(agents[0]).shape[0]
    act_dim = env.action_space(agents[0]).n
    
    model = PPOAgent(obs_dim, act_dim)
    optimizer = optim.Adam(model.parameters(), lr=3e-4)
    
    gamma, gae_lambda = 0.99, 0.95
    ppo_epochs, batch_size = 4, 64
    clip_coef, ent_coef, vf_coef = 0.2, 0.01, 0.5

    interval = 10

    traj_obs = {agent: [] for agent in agents}
    traj_actions = {agent: [] for agent in agents}
    traj_logprobs = {agent: [] for agent in agents}
    traj_rewards = {agent: [] for agent in agents}
    traj_dones = {agent: [] for agent in agents}
    traj_values = {agent: [] for agent in agents}

    reward_history = []
    distance_history = []

    for ep in range(1, total_episodes + 1):


        obs_dict, _ = env.reset()        

        episode_reward = 0

        episode_distances = []
        
        while env.agents:
            actions_dict, obs_list, agent_order = {}, [], []
            for agent in env.agents:
                agent_order.append(agent)
                obs_list.append(obs_dict[agent])
            
            if not obs_list: break

            step_min_dists = []
            for agent in env.agents:
                obs = obs_dict[agent]
                dists = [np.linalg.norm(obs[4 + 2*i : 4 + 2*i + 2]) for i in range(len(agents))]
                step_min_dists.append(min(dists))

            episode_distances.append(np.mean(step_min_dists))
                
            obs_tensor = torch.FloatTensor(np.array(obs_list))
            with torch.no_grad():
                actions_tensor, logprobs_tensor, _, values_tensor = model.get_action_and_value(obs_tensor)
            
            actions_np = actions_tensor.numpy()
            logprobs_np = logprobs_tensor.numpy()
            values_np = values_tensor.numpy().flatten()
            
            for i, agent in enumerate(agent_order):
                actions_dict[agent] = int(actions_np[i])
            
            # step
            next_obs_dict, rewards_dict, terminations_dict, truncations_dict, _ = env.step(actions_dict)
            
            for i, agent in enumerate(agent_order):
                traj_obs[agent].append(obs_list[i])
                traj_actions[agent].append(actions_np[i])
                traj_logprobs[agent].append(logprobs_np[i])
                traj_rewards[agent].append(rewards_dict[agent])

                # done = terminations_dict[agent] or truncations_dict[agent]
                done = terminations_dict[agent]
                traj_dones[agent].append(float(done))
                traj_values[agent].append(values_np[i])
                episode_reward += rewards_dict[agent]
            
            obs_dict = next_obs_dict

        reward_history.append(episode_reward)
        distance_history.append(np.mean(episode_distances) if episode_distances else 0)
            
        if ep % interval == 0:
        
            all_obs, all_actions, all_logprobs = [], [], []
            all_advantages, all_returns = [], []
            
            for agent in agents:
                rewards = traj_rewards[agent]
                values = traj_values[agent]
                dones = traj_dones[agent]
                length = len(rewards)
                
                if length == 0: continue
                
                advantages = np.zeros(length)
                lastgaelam = 0
                for t in reversed(range(length)):
                    if t == length - 1:
                        next_value = 0
                    else:
                        next_value = values[t+1]
                    delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
                    advantages[t] = lastgaelam = delta + gamma * gae_lambda * (1 - dones[t]) * lastgaelam
                
                returns = advantages + np.array(values)
                
                all_obs.extend(traj_obs[agent])
                all_actions.extend(traj_actions[agent])
                all_logprobs.extend(traj_logprobs[agent])
                all_advantages.extend(advantages)
                all_returns.extend(returns)


            num_transitions = len(all_obs)
            if num_transitions == 0: continue

            b_obs = torch.FloatTensor(np.array(all_obs))
            b_actions = torch.LongTensor(np.array(all_actions))
            b_logprobs = torch.FloatTensor(np.array(all_logprobs))
            b_advantages = torch.FloatTensor(np.array(all_advantages))
            b_returns = torch.FloatTensor(np.array(all_returns))
            
            # 批量策略优化更新
            b_index = np.arange(num_transitions)
            for epoch in range(ppo_epochs):
                np.random.shuffle(b_index)
                for start in range(0, num_transitions, batch_size):
                    end = start + batch_size
                    mb_idx = b_index[start:end]
                    if len(mb_idx) == 0: continue
                    
                    _, newlogprob, entropy, newvalue = model.get_action_and_value(b_obs[mb_idx], b_actions[mb_idx])
                    ratio = (newlogprob - b_logprobs[mb_idx]).exp()
                    
                    mb_adv = b_advantages[mb_idx]
                    if len(mb_adv) > 1 and mb_adv.std() > 1e-8:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    
                    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)).mean()
                    v_loss = 0.5 * ((newvalue.flatten() - b_returns[mb_idx]) ** 2).mean()
                    loss = pg_loss - ent_coef * entropy.mean() + v_loss * vf_coef
                    
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

            traj_obs = {agent: [] for agent in agents}
            traj_actions = {agent: [] for agent in agents}
            traj_logprobs = {agent: [] for agent in agents}
            traj_rewards = {agent: [] for agent in agents}
            traj_dones = {agent: [] for agent in agents}
            traj_values = {agent: [] for agent in agents}
                
        if ep % 50 == 0 or ep == 1:
            print(f"{ep}/{total_episodes}, reward: {episode_reward:.2f}")

    plt.figure()

    plt.subplot(1, 2, 1)
    plt.plot(reward_history, label='Episode Reward')
    # plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(distance_history, label='Avg Distance to Target')
    plt.legend()

    plt.show()
    
    return model

def eval_render(model):
    eval_env = simple_spread_v3.parallel_env(
        max_cycles=25, 
        continuous_actions=False, # 离散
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
                    logits = model.actor(obs_t)
                    act = torch.argmax(logits, dim=-1).item()
                actions_dict[agent] = act
                
            next_obs_dict, rewards_dict, _, _, _ = eval_env.step(actions_dict)
            ep_reward += sum(rewards_dict.values())
            obs_dict = next_obs_dict
            time.sleep(0.04)
        print(f"{ep} - reward: {ep_reward:.2f}")
    eval_env.close()

if __name__ == "__main__":
    
    train_env = simple_spread_v3.parallel_env(
        max_cycles = 25,
        continuous_actions = False,
        render_mode = None
    )

    model = train_ppo(train_env, 10000)

    train_env.close()

    eval_render(model)