from __future__ import annotations

import argparse
from collections import deque
import numpy as np
import torch

from agent import DQNAgent
from policy import choose_bfs_action, is_safe_action
from snake_env import SnakeEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained Snake agent")
    parser.add_argument("--grid", type=int, default=17, help="Square grid size")
    parser.add_argument("--episodes", type=int, default=100, help="Evaluation episodes")
    parser.add_argument("--weights", type=str, default="weights.pth", help="Weights path")
    parser.add_argument("--hidden", type=int, default=1024, help="Hidden layer size")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.0,
        help="DQN confidence threshold before falling back to BFS",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument(
        "--policy",
        choices=["dqn", "bfs"],
        default="bfs",
        help="Evaluation policy (dqn or bfs)",
    )
    return parser.parse_args()




def evaluate() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = SnakeEnv(grid_size=args.grid, seed=args.seed)
    agent = None
    if args.policy == "dqn":
        state_shape = env.get_state().shape
        use_conv = len(state_shape) == 3
        input_size = int(state_shape[0]) if not use_conv else 0
        agent = DQNAgent(
            input_size=input_size,
            hidden_size=args.hidden,
            use_conv=use_conv,
            input_shape=state_shape if use_conv else None,
        )
        agent.model.load_state_dict(torch.load(args.weights, map_location=agent.device))
        agent.model.eval()

    best_score = 0
    rolling = deque(maxlen=50)

    for _ in range(args.episodes):
        env.reset()
        done = False
        while not done:
            state = env.get_state()
            if args.policy == "dqn":
                q_values = agent.get_q_values(state)
                sorted_q = np.sort(q_values)
                confidence = sorted_q[-1] - sorted_q[-2]
                bfs_action = choose_bfs_action(env)

                if confidence < args.confidence:
                    action = bfs_action
                else:
                    safe_actions = [a for a in (0, 1, 2) if is_safe_action(env, a)]
                    if safe_actions:
                        action = max(safe_actions, key=lambda a: q_values[a])
                    else:
                        action = int(np.argmax(q_values))
            else:
                action = choose_bfs_action(env)
            result = env.step(action)
            done = result.done
        best_score = max(best_score, env.score)
        rolling.append(env.score)

    avg_score = sum(rolling) / len(rolling)
    print(f"Best score: {best_score}")
    print(f"Rolling avg (last {len(rolling)}): {avg_score:.2f}")


if __name__ == "__main__":
    evaluate()