import torch
from tensordict.nn import set_composite_lp_aggregate, TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import multiprocessing

from torchrl.collectors import Collector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import RewardSum, TransformedEnv
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.modules import MultiAgentMLP, ProbabilisticActor, TanhNormal
from torchrl.objectives import ClipPPOLoss, ValueEstimators

import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

torch.manual_seed(0)
set_composite_lp_aggregate(False).set()

is_fork = multiprocessing.get_start_method() == "fork"
device = torch.device(0) if torch.cuda.is_available() and not is_fork else torch.device("cpu")

frames_per_batch = 6_000
n_iters = 25
total_frames = frames_per_batch * n_iters
num_epochs = 30
minibatch_size = 400
lr = 3e-4
max_grad_norm = 1.0
clip_epsilon = 0.2
gamma = 0.99
lmbda = 0.9
entropy_eps = 1e-4

max_steps = 100
num_vmas_envs = frames_per_batch // max_steps
scenario_name = "balance"
n_agents = 4

env = VmasEnv(
    scenario=scenario_name,
    num_envs=num_vmas_envs,
    continuous_actions=True,
    max_steps=max_steps,
    device=device,
    n_agents=n_agents,
)

env = TransformedEnv(
    env,
    RewardSum(in_keys=[env.reward_key], out_keys=[("agents", "episode_reward")]),
)

policy_net = torch.nn.Sequential(
    MultiAgentMLP(
        n_agent_inputs=env.observation_spec["agents", "observation"].shape[-1],
        n_agent_outputs=2 * env.full_action_spec[env.action_key].shape[-1],
        n_agents=env.n_agents,
        centralised=False,
        share_params=True,
        device=device,
        depth=2,
        num_cells=256,
        activation_class=torch.nn.Tanh,
    ),
    NormalParamExtractor(),
)

policy_module = TensorDictModule(
    policy_net,
    in_keys=[("agents", "observation")],
    out_keys=[("agents", "loc"), ("agents", "scale")],
)

policy = ProbabilisticActor(
    module=policy_module,
    spec=env.action_spec_unbatched,
    in_keys=[("agents", "loc"), ("agents", "scale")],
    out_keys=[env.action_key],
    distribution_class=TanhNormal,
    distribution_kwargs={
        "low": env.full_action_spec_unbatched[env.action_key].space.low,
        "high": env.full_action_spec_unbatched[env.action_key].space.high,
    },
    return_log_prob=True,
)

critic_net = MultiAgentMLP(
    n_agent_inputs=env.observation_spec["agents", "observation"].shape[-1],
    n_agent_outputs=1,
    n_agents=env.n_agents,
    centralised=True,  # MAPPO
    share_params=True,
    device=device,
    depth=2,
    num_cells=256,
    activation_class=torch.nn.Tanh,
)

critic = TensorDictModule(
    module=critic_net,
    in_keys=[("agents", "observation")],
    out_keys=[("agents", "state_value")],
)

collector = Collector(
    env, policy, device=device, storing_device=device,
    frames_per_batch=frames_per_batch, total_frames=total_frames,
)

replay_buffer = ReplayBuffer(
    storage=LazyTensorStorage(frames_per_batch, device=device),
    sampler=SamplerWithoutReplacement(),
    batch_size=minibatch_size,
)

loss_module = ClipPPOLoss(
    actor_network=policy,
    critic_network=critic,
    clip_epsilon=clip_epsilon,
    entropy_coeff=entropy_eps,
    normalize_advantage=False,
)
loss_module.set_keys(
    reward=env.reward_key, action=env.action_key, value=("agents", "state_value"),
    done=("agents", "done"), terminated=("agents", "terminated"),
)
loss_module.make_value_estimator(ValueEstimators.GAE, gamma=gamma, lmbda=lmbda)
GAE = loss_module.value_estimator
optim = torch.optim.Adam(loss_module.parameters(), lr)

if __name__ == "__main__":
    pbar = tqdm(total=n_iters, desc="episode_reward_mean = 0")
    episode_reward_mean_list = []

    for tensordict_data in collector:
        tensordict_data.set(
            ("next", "agents", "done"),
            tensordict_data.get(("next", "done")).unsqueeze(-1).expand(
                tensordict_data.get_item_shape(("next", env.reward_key))
            ),
        )
        tensordict_data.set(
            ("next", "agents", "terminated"),
            tensordict_data.get(("next", "terminated")).unsqueeze(-1).expand(
                tensordict_data.get_item_shape(("next", env.reward_key))
            ),
        )

        with torch.no_grad():
            GAE(
                tensordict_data,
                params=loss_module.critic_network_params,
                target_params=loss_module.target_critic_network_params,
            )

        replay_buffer.extend(tensordict_data.reshape(-1))

        for _ in range(num_epochs):
            for _ in range(frames_per_batch // minibatch_size):
                subdata = replay_buffer.sample()
                loss_vals = loss_module(subdata)
                loss_value = loss_vals["loss_objective"] + loss_vals["loss_critic"] + loss_vals["loss_entropy"]

                loss_value.backward()
                torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
                optim.step()
                optim.zero_grad()

        collector.update_policy_weights_()

        done = tensordict_data.get(("next", "agents", "done"))
        episode_reward_mean = tensordict_data.get(("next", "agents", "episode_reward"))[done].mean().item()
        episode_reward_mean_list.append(episode_reward_mean)
        
        pbar.set_description(f"reward = {episode_reward_mean:.2f}", refresh=False)
        pbar.update()

    
    with torch.no_grad():
        test_td = env.rollout(max_steps=max_steps, policy=policy, auto_cast_to_device=True)
        single_env_td = test_td[0] 
        obs = single_env_td.get(("next", "agents", "observation")).cpu().numpy()

    plt.figure()
    # plt.scatter([0], [0], color='black', marker='X', s=200, label="Package/Board Center")

    for i in range(n_agents):
        x_coords = obs[:, i, 0]
        y_coords = obs[:, i, 1]
        
        plt.plot(x_coords, y_coords, label=f"Agent {i} Path", linewidth=2)
        plt.scatter(x_coords[0], y_coords[0], marker="o", s=80, edgecolors='g')   
        plt.scatter(x_coords[-1], y_coords[-1], marker="^", s=80, edgecolors='r') 

    plt.title(f"{max_steps} steps")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    
    trajectory_path = f"{scenario_name}.png"
    plt.savefig(trajectory_path, dpi=150)



    plt.figure()
    plt.plot(episode_reward_mean_list)
    plt.xlabel("Training Iterations")
    plt.ylabel("Reward")
    plt.title(f"MAPPO on VMAS '{scenario_name}' task")
    plt.show()