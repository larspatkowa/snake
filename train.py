from __future__ import annotations

import argparse
import math
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from agent import DQNAgent, Experience
from policy import choose_bfs_action
from snake_env import SnakeEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DQN Snake agent")
    parser.add_argument("--grid", type=int, default=17, help="Square grid size")
    parser.add_argument("--episodes", type=int, default=1500, help="Training episodes")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument("--weights", type=str, default="weights.pth", help="Save path")
    parser.add_argument("--hidden", type=int, default=1024, help="Hidden layer size")
    parser.add_argument("--lr", type=float, default=0.0005, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor")
    parser.add_argument("--batch", type=int, default=1024, help="Batch size")
    parser.add_argument("--memory", type=int, default=200000, help="Replay buffer size")
    parser.add_argument("--epsilon-start", type=float, default=1.0, help="Initial epsilon")
    parser.add_argument("--epsilon-end", type=float, default=0.02, help="Minimum epsilon")
    parser.add_argument(
        "--expert-start",
        type=float,
        default=0.5,
        help="Initial probability of using the BFS expert",
    )
    parser.add_argument(
        "--expert-end",
        type=float,
        default=0.0,
        help="Final probability of using the BFS expert",
    )
    parser.add_argument(
        "--imitation",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Pretrain with BFS imitation",
    )
    parser.add_argument(
        "--imitation-steps",
        type=int,
        default=200000,
        help="Number of BFS steps for imitation data",
    )
    parser.add_argument(
        "--imitation-epochs",
        type=int,
        default=4,
        help="Number of imitation training epochs",
    )
    parser.add_argument(
        "--dagger-iters",
        type=int,
        default=6,
        help="DAgger iterations for expert relabeling",
    )
    parser.add_argument(
        "--dagger-steps",
        type=int,
        default=50000,
        help="Steps per DAgger iteration",
    )
    parser.add_argument(
        "--dataset-max",
        type=int,
        default=1200000,
        help="Maximum imitation dataset size",
    )
    parser.add_argument("--tau", type=float, default=0.01, help="Target network tau")
    parser.add_argument(
        "--double",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Use Double DQN",
    )
    parser.add_argument("--device", type=str, default=None, help="Device override")
    parser.add_argument("--threads", type=int, default=10, help="Torch CPU threads")
    return parser.parse_args()


def train() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(min(4, args.threads))

    env = SnakeEnv(grid_size=args.grid, seed=args.seed)
    state_shape = env.get_state().shape
    use_conv = len(state_shape) == 3
    input_size = int(state_shape[0]) if not use_conv else 0
    agent = DQNAgent(
        input_size=input_size,
        hidden_size=args.hidden,
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch,
        max_memory=args.memory,
        tau=args.tau,
        use_double=args.double,
        use_conv=use_conv,
        input_shape=state_shape if use_conv else None,
        device=args.device,
        seed=args.seed,
    )

    if args.imitation:
        imitation_states = []
        imitation_actions = []

        def add_imitation_steps(step_count: int, use_model: bool) -> None:
            env.reset()
            for _ in range(step_count):
                state = env.get_state()
                expert_action = choose_bfs_action(env)
                imitation_states.append(state)
                imitation_actions.append(expert_action)

                if use_model:
                    action = agent.get_action(state, epsilon=0.0)
                else:
                    action = expert_action

                result = env.step(action)
                if result.done:
                    env.reset()

            if len(imitation_states) > args.dataset_max:
                overflow = len(imitation_states) - args.dataset_max
                if overflow > 0:
                    del imitation_states[:overflow]
                    del imitation_actions[:overflow]

        add_imitation_steps(args.imitation_steps, use_model=False)

        criterion = nn.CrossEntropyLoss()
        for iteration in range(1, args.dagger_iters + 1):
            states_array = np.array(imitation_states)
            actions_array = np.array(imitation_actions)
            for epoch in range(1, args.imitation_epochs + 1):
                indices = np.random.permutation(len(states_array))
                for start in range(0, len(indices), args.batch):
                    batch_idx = indices[start : start + args.batch]
                    batch_states = torch.tensor(
                        states_array[batch_idx], dtype=torch.float32, device=agent.device
                    )
                    batch_actions = torch.tensor(
                        actions_array[batch_idx], dtype=torch.long, device=agent.device
                    )

                    logits = agent.model(batch_states)
                    loss = criterion(logits, batch_actions)

                    agent.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.model.parameters(), max_norm=5.0)
                    agent.optimizer.step()

                agent.target_model.load_state_dict(agent.model.state_dict())
                print(
                    f"DAgger {iteration}/{args.dagger_iters} | "
                    f"Epoch {epoch}/{args.imitation_epochs} | Loss {loss.item():.4f}"
                )

            add_imitation_steps(args.dagger_steps, use_model=True)

        os.makedirs(os.path.dirname(args.weights) or ".", exist_ok=True)
        torch.save(agent.model.state_dict(), args.weights)

    best_score = 0
    rolling_scores = deque(maxlen=50)
    avg_score = 0.0
    epsilon = args.epsilon_start
    epsilon_decay = (args.epsilon_start - args.epsilon_end) / max(args.episodes * 0.7, 1)
    expert_prob = args.expert_start
    expert_decay = (args.expert_start - args.expert_end) / max(args.episodes * 0.7, 1)

    for episode in range(1, args.episodes + 1):
        env.reset()
        done = False
        while not done:
            state = env.get_state()
            if np.random.rand() < expert_prob:
                action = choose_bfs_action(env)
            else:
                action = agent.get_action(state, epsilon)
            result = env.step(action)
            next_state = env.get_state()

            agent.train_short_memory(state, action, result.reward, next_state, result.done)
            agent.remember(
                Experience(state, action, result.reward, next_state, result.done)
            )
            done = result.done

        agent.train_long_memory()

        epsilon = max(args.epsilon_end, epsilon - epsilon_decay)
        expert_prob = max(args.expert_end, expert_prob - expert_decay)
        rolling_scores.append(env.score)
        avg_score = sum(rolling_scores) / len(rolling_scores)
        best_score = max(best_score, env.score)

        if env.score == best_score:
            os.makedirs(os.path.dirname(args.weights) or ".", exist_ok=True)
            torch.save(agent.model.state_dict(), args.weights)

        if episode % 25 == 0 or episode == 1:
            print(
                f"Episode {episode:4d} | Score {env.score:3d} | "
                f"Best {best_score:3d} | Avg50 {avg_score:5.2f} | "
                f"Epsilon {epsilon:4.2f}"
            )

    print(
        f"Training complete. Best score: {best_score}. "
        f"Rolling avg (last 50): {avg_score:.2f}. Weights: {args.weights}"
    )


if __name__ == "__main__":
    train()