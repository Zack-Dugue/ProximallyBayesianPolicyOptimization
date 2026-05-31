# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_atari_envpoolpy
import os
import random
import time
from collections import deque
from dataclasses import dataclass

import envpool
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter
from optimizers import ProximallyBayesianOptimizer , SingleDeviceMuonWithAuxAdam

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    """STD Update Epochs"""
    std_update_epochs = 2

    # Algorithm specific arguments
    env_id: str = "Breakout-v5"
    """the id of the environment"""
    total_timesteps: int = 10000000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 8
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.1
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""

    actor_lr : float = .001
    critic_lr: float = .0005


    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


class RecordEpisodeStatistics(gym.Wrapper):
    def __init__(self, env, deque_size=100):
        super().__init__(env)
        self.num_envs = getattr(env, "num_envs", 1)
        self.single_action_space = env.action_space
        self.single_observation_space = env.observation_space
        self.episode_returns = None
        self.episode_lengths = None

    def reset(self, **kwargs):
        observations, infos = super().reset(**kwargs)
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
        self.lives = np.zeros(self.num_envs, dtype=np.int32)
        self.returned_episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self.returned_episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
        return observations, infos

    def step(self, action):
        observations, rewards, terminations, truncations, infos = super().step(action)
        self.episode_returns += rewards
        self.episode_lengths += 1
        self.returned_episode_returns[:] = self.episode_returns
        self.returned_episode_lengths[:] = self.episode_lengths
        self.episode_returns *= 1 - terminations
        self.episode_lengths *= 1 - terminations
        infos["r"] = self.returned_episode_returns
        infos["l"] = self.returned_episode_lengths
        return (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        )


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical


def split_muon_aux_params(module: nn.Module):
    """
    Split params for Muon + Aux Adam.

    Muon:
      - hidden matrix-like weights only
      - excludes input layer
      - excludes output head
      - excludes biases / norm / 1D params

    Aux Adam:
      - input layer
      - output head
      - biases
      - norm params
      - vectors / scalars
    """
    muon_params = []
    aux_adam_params = []

    muon_names = []
    aux_names = []

    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue

        # In these models:
        #   network.0 = first input conv
        #   actor     = final actor head
        #   critic    = final critic head
        is_input_layer = name.startswith("network.0.")
        is_output_head = name.startswith("actor.") or name.startswith("critic.")
        is_bias = name.endswith(".bias")
        is_vector_or_scalar = p.ndim < 2

        use_muon = (
            p.ndim >= 2
            and not is_input_layer
            and not is_output_head
            and not is_bias
            and not is_vector_or_scalar
        )

        if use_muon:
            muon_params.append(p)
            muon_names.append(name)
        else:
            aux_adam_params.append(p)
            aux_names.append(name)

    return muon_params, aux_adam_params, muon_names, aux_names


class Critic(nn.Module):
    def __init__(self, envs):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(4, 32, 8, stride=4)),      # Aux Adam: input conv
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),     # Muon
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),     # Muon
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512)),         # Muon
            nn.ReLU(),
        )
        self.critic = layer_init(nn.Linear(512, 1), std=1)  # Aux Adam: output head

    def get_value(self, x):
        hidden = self.network(x / 255.0)
        value = self.critic(hidden)
        return value

    def split_parameters(self):
        return split_muon_aux_params(self)

    def muon_parameters(self):
        muon_params, _, _, _ = self.split_parameters()
        return muon_params

    def aux_adam_parameters(self):
        _, aux_adam_params, _, _ = self.split_parameters()
        return aux_adam_params


class Actor(nn.Module):
    def __init__(self, envs):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(4, 32, 8, stride=4)),                 # Aux Adam: input conv
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),                # Muon
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),                # Muon
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512)),                    # Muon
            nn.ReLU(),
        )
        self.actor = layer_init(
            nn.Linear(512, envs.single_action_space.n),
            std=0.01,
        )                                                             # Aux Adam: output head

    def get_action(self, x, action=None):
        hidden = self.network(x / 255.0)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), torch.log_softmax(logits,-1)

    def split_parameters(self):
        return split_muon_aux_params(self)

    def muon_parameters(self):
        muon_params, _, _, _ = self.split_parameters()
        return muon_params

    def aux_adam_parameters(self):
        _, aux_adam_params, _, _ = self.split_parameters()
        return aux_adam_params

if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = envpool.make(
        args.env_id,
        env_type="gymnasium",
        num_envs=args.num_envs,
        episodic_life=True,
        reward_clip=True,
        seed=args.seed,
    )
    # envs.num_envs = args.num_envs
    # envs.single_action_space = envs.action_space
    # envs.single_observation_space = envs.observation_space
    envs = RecordEpisodeStatistics(envs)
    assert isinstance(envs.action_space, gym.spaces.Discrete), "only discrete action space is supported"

    actor = Actor(envs).to(device)
    actor_optimizer = ProximallyBayesianOptimizer(
        [
            {
                "params": actor.muon_parameters(),
                "use_muon": True,
                "lr": args.actor_lr,
                "momentum": .95,
                "weight_decay": 0.0,
            },
            {
                "params": actor.aux_adam_parameters(),
                "use_muon": False,
                "lr": args.actor_lr,
                "weight_decay": 0.0,
            },
        ],mc_iters=2, std_init=.04
    )
    critic =Critic(envs).to(device)

    value_optimizer = SingleDeviceMuonWithAuxAdam(
        [
            {
                "params": critic.muon_parameters(),
                "use_muon": True,
                "lr": args.critic_lr,
                "momentum": .95,
                "weight_decay": 0.0,
            },
            {
                "params": critic.aux_adam_parameters(),
                "use_muon": False,
                "lr": args.critic_lr,
                "weight_decay": 0.0,
            },
        ]
    )

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    action_logprobs = torch.zeros((args.num_steps, args.num_envs, envs.single_action_space.n)).to(device)

    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    avg_returns = deque(maxlen=20)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset()
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        # TODO finish this stuff for annealing learning rate
        # if args.anneal_lr:
        #     frac = 1.0 - (iteration - 1.0) / args.num_iterations
        #     lrnow = frac * args.actor_learning_rate
        #     for group in actor_optimizer.param_groups:
        #         group["lr"] = lrnow

        print("gathering trajectory")
        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, act_dist = actor.get_action(next_obs)
                value = critic.get_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            action_logprobs[step] = act_dist
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, next_terminated, next_truncated, info = envs.step(action.cpu().numpy())
            next_done = np.logical_or(next_terminated, next_truncated)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            for idx, d in enumerate(next_done):
                if d and info["lives"][idx] == 0:
                    print(f"global_step={global_step}, episodic_return={info['r'][idx]}")
                    avg_returns.append(info["r"][idx])
                    writer.add_scalar("charts/avg_episodic_return", np.average(avg_returns), global_step)
                    writer.add_scalar("charts/episodic_return", info["r"][idx], global_step)
                    writer.add_scalar("charts/episodic_length", info["l"][idx], global_step)

        print("training ")
        # bootstrap value if not done
        with torch.no_grad():
            next_value = critic.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_action_logprobs = action_logprobs.view((-1,envs.single_action_space.n))
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        #step 1: optimize policy standard deviations:
        total_std_loss = 0
        for epoch in range(args.std_update_epochs):
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]
                mb_action_logprobs = b_action_logprobs[mb_inds]
                for iter in range(actor_optimizer.mc_iters):
                    actor_optimizer.randomize_weights()
                    _, newlogprob, entropy, std_action_logprobs = actor.get_action(b_obs[mb_inds], action=b_actions.long()[mb_inds])
                    loss = nn.functional.kl_div(std_action_logprobs, mb_action_logprobs,log_target=True, reduction="batchmean")
                    loss.backward()
                    actor_optimizer.aggregate_grads()
                    actor_optimizer.zero_grad()
                    total_std_loss += loss.item()
                actor_optimizer.std_step()
        total_std_loss = total_std_loss/(args.std_update_epochs*len(range(0, args.batch_size, args.minibatch_size))*actor_optimizer.mc_iters)
        print(f"total_std_loss {total_std_loss}")
        average_std = actor_optimizer.compute_average_std()
        print(f"average_std {average_std}")

        std_log_data = {
            "std/avg_kl_mean_to_sample": total_std_loss,
            "std/avg_kl_between_mean_and_sampled_parameters": total_std_loss,
            "std/average_std": average_std.item() if torch.is_tensor(average_std) else float(average_std),
        }
        if hasattr(actor_optimizer, "get_last_std_stats"):
            std_log_data.update(actor_optimizer.get_last_std_stats())

        for key, value in std_log_data.items():
            writer.add_scalar(key, value, global_step)

        if args.track:
            wandb.log(std_log_data, step=global_step)
        for epoch in range(args.update_epochs):

            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, _ = actor.get_action(b_obs[mb_inds], b_actions.long()[mb_inds])
                newvalue = critic.get_value(b_obs[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                # pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = pg_loss1.mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                actor_optimizer.zero_grad()
                value_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
                actor_optimizer.step()
                value_optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", actor_optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    envs.close()
    writer.close()
