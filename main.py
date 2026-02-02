from __future__ import annotations

import argparse
import time

import numpy as np
import pygame
import torch

from agent import DQNAgent
from policy import choose_bfs_action, is_safe_action
from snake_env import SnakeEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play Snake with a trained model")
    parser.add_argument("--grid", type=int, default=17, help="Square grid size")
    parser.add_argument("--cell", type=int, default=30, help="Cell size in pixels")
    parser.add_argument("--weights", type=str, default="weights.pth", help="Weights path")
    parser.add_argument("--fps", type=int, default=12, help="Initial playback speed")
    parser.add_argument("--hidden", type=int, default=1024, help="Hidden layer size")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.0,
        help="DQN confidence threshold before falling back to BFS",
    )
    parser.add_argument(
        "--policy",
        choices=["bfs", "dqn"],
        default="bfs",
        help="Control policy (bfs or dqn)",
    )
    return parser.parse_args()


def draw_grid(surface: pygame.Surface, grid_size: int, cell_size: int) -> None:
    width = grid_size * cell_size
    height = grid_size * cell_size
    grid_color = (40, 40, 40)
    for x in range(0, width + 1, cell_size):
        pygame.draw.line(surface, grid_color, (x, 0), (x, height))
    for y in range(0, height + 1, cell_size):
        pygame.draw.line(surface, grid_color, (0, y), (width, y))


def draw_snake(surface: pygame.Surface, snake: list[tuple[int, int]], cell_size: int) -> None:
    snake_color = (0, 200, 0)
    for x, y in snake:
        rect = pygame.Rect(x * cell_size, y * cell_size, cell_size, cell_size)
        pygame.draw.rect(surface, snake_color, rect)


def draw_food(surface: pygame.Surface, food: tuple[int, int], cell_size: int) -> None:
    food_color = (220, 0, 0)
    x, y = food
    rect = pygame.Rect(x * cell_size, y * cell_size, cell_size, cell_size)
    pygame.draw.rect(surface, food_color, rect)


def play() -> None:
    args = parse_args()
    pygame.init()
    font = pygame.font.SysFont(None, 24)

    window_size = args.grid * args.cell
    screen = pygame.display.set_mode((window_size, window_size))
    pygame.display.set_caption("Deep Learning Snake")
    clock = pygame.time.Clock()

    env = SnakeEnv(grid_size=args.grid)
    state_shape = env.get_state().shape
    use_conv = len(state_shape) == 3
    input_size = int(state_shape[0]) if not use_conv else 0
    agent = None
    if args.policy == "dqn":
        agent = DQNAgent(
            input_size=input_size,
            hidden_size=args.hidden,
            use_conv=use_conv,
            input_shape=state_shape if use_conv else None,
        )
        agent.model.load_state_dict(torch.load(args.weights, map_location=agent.device))
        agent.model.eval()

    running = True
    fps = max(1, args.fps)
    game_count = 0
    scores = []
    best_score = 0
    current_score = 0
    average_score = 0.0
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                    fps = min(1000, fps + 5)
                elif event.key in (pygame.K_MINUS, pygame.K_UNDERSCORE):
                    fps = max(1, fps - 5)

        if args.policy == "dqn":
            state = env.get_state()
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
        current_score = result.score
        if result.done:
            game_count += 1
            scores.append(result.score)
            best_score = max(best_score, result.score)
            average_score = sum(scores) / len(scores) if scores else 0.0
            env.reset()
            current_score = 0

        screen.fill((10, 10, 10))
        draw_grid(screen, args.grid, args.cell)
        draw_snake(screen, env.snake, args.cell)
        draw_food(screen, env.food, args.cell)

        # Draw stats
        text_lines = [
            f"Game: {game_count}",
            f"Current Score: {current_score}",
            f"Best Score: {best_score}",
            f"Average Score: {average_score:.2f}"
        ]
        for i, line in enumerate(text_lines):
            text = font.render(line, True, (255, 255, 255))
            screen.blit(text, (10, 10 + i * 30))

        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()


if __name__ == "__main__":
    play()