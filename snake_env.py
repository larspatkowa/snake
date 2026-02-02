from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple

import numpy as np


class Direction(Enum):
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)


Action = int
Point = Tuple[int, int]


@dataclass
class StepResult:
    reward: float
    done: bool
    score: int


class SnakeEnv:
    def __init__(self, grid_size: int = 17, seed: int | None = None):
        if grid_size < 5:
            raise ValueError("grid_size must be >= 5")
        if grid_size % 1 != 0:
            raise ValueError("grid_size must be an integer")
        self.grid_size = grid_size
        self.random = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        mid = self.grid_size // 2
        self.direction = Direction.RIGHT
        self.snake: List[Point] = [(mid, mid), (mid - 1, mid), (mid - 2, mid)]
        self.score = 0
        self.steps_since_food = 0
        self.place_food()

    def place_food(self) -> None:
        free_cells = {(x, y) for x in range(self.grid_size) for y in range(self.grid_size)}
        free_cells.difference_update(self.snake)
        if not free_cells:
            self.food = self.snake[0]
            return
        self.food = self.random.choice(list(free_cells))

    def is_collision(self, point: Point) -> bool:
        x, y = point
        if x < 0 or x >= self.grid_size or y < 0 or y >= self.grid_size:
            return True
        if point in self.snake[1:]:
            return True
        return False

    def step(self, action: Action) -> StepResult:
        # action: 0 straight, 1 right turn, 2 left turn
        self.change_direction(action)
        dx, dy = self.direction.value
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        prev_dist = abs(head_x - food_x) + abs(head_y - food_y)
        new_head = (head_x + dx, head_y + dy)
        self.steps_since_food += 1

        if self.is_collision(new_head):
            return StepResult(reward=-10.0, done=True, score=self.score)

        self.snake.insert(0, new_head)

        reward = -0.01
        done = False
        if new_head == self.food:
            self.score += 1
            reward = 10.0
            self.steps_since_food = 0
            self.place_food()
        else:
            new_dist = abs(new_head[0] - food_x) + abs(new_head[1] - food_y)
            if new_dist < prev_dist:
                reward += 0.02
            else:
                reward -= 0.02
            self.snake.pop()

        max_steps = self.grid_size * self.grid_size * 4
        if self.steps_since_food > max_steps:
            done = True
            reward = -5.0

        return StepResult(reward=reward, done=done, score=self.score)

    def change_direction(self, action: Action) -> None:
        if action not in (0, 1, 2):
            raise ValueError("action must be 0 (straight), 1 (right), 2 (left)")

        clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clockwise.index(self.direction)

        if action == 1:
            self.direction = clockwise[(idx + 1) % 4]
        elif action == 2:
            self.direction = clockwise[(idx - 1) % 4]

    def get_state(self) -> np.ndarray:
        def bfs_distance(
            start: Point,
            goal: Point,
            blocked: set[Point],
        ) -> int | None:
            if start == goal:
                return 0

            queue = [(start, 0)]
            visited = {start}
            while queue:
                (x, y), dist = queue.pop(0)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    next_point = (nx, ny)
                    if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                        continue
                    if next_point in blocked or next_point in visited:
                        continue
                    if next_point == goal:
                        return dist + 1
                    visited.add(next_point)
                    queue.append((next_point, dist + 1))
            return None

        def bfs_reachable_count(start: Point, blocked: set[Point]) -> int:
            queue = [start]
            visited = {start}
            count = 0
            while queue:
                x, y = queue.pop(0)
                count += 1
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    next_point = (nx, ny)
                    if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                        continue
                    if next_point in blocked or next_point in visited:
                        continue
                    visited.add(next_point)
                    queue.append(next_point)
            return count

        def simulate_action(action: Action) -> tuple[Point, list[Point], bool, bool]:
            clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
            current_idx = clockwise.index(self.direction)

            if action == 0:
                next_dir = self.direction
            elif action == 1:
                next_dir = clockwise[(current_idx + 1) % 4]
            else:
                next_dir = clockwise[(current_idx - 1) % 4]

            dx, dy = next_dir.value
            head_x, head_y = self.snake[0]
            new_head = (head_x + dx, head_y + dy)

            grew = new_head == self.food
            collision = (
                new_head[0] < 0
                or new_head[0] >= self.grid_size
                or new_head[1] < 0
                or new_head[1] >= self.grid_size
                or (new_head in self.snake[1:] and not (not grew and new_head == self.snake[-1]))
            )

            new_snake = [new_head] + self.snake[:]
            if not grew:
                new_snake.pop()

            return new_head, new_snake, grew, collision

        max_dist = float(self.grid_size * self.grid_size)
        features = []

        for action in (0, 1, 2):
            new_head, new_snake, grew, collision = simulate_action(action)
            blocked = set(new_snake[1:])
            tail = new_snake[-1]
            blocked_for_tail = blocked - {tail}

            if collision:
                dist_food = 1.0
                dist_tail = 1.0
                reachable = 0.0
            else:
                dist_food_val = bfs_distance(new_head, self.food, blocked)
                dist_tail_val = bfs_distance(new_head, tail, blocked_for_tail)
                reachable_val = bfs_reachable_count(new_head, blocked_for_tail)

                dist_food = 1.0 if dist_food_val is None else dist_food_val / max_dist
                dist_tail = 1.0 if dist_tail_val is None else dist_tail_val / max_dist
                reachable = reachable_val / max_dist

            features.extend([float(collision), dist_food, dist_tail, reachable])

        dir_l = self.direction == Direction.LEFT
        dir_r = self.direction == Direction.RIGHT
        dir_u = self.direction == Direction.UP
        dir_d = self.direction == Direction.DOWN
        length_norm = len(self.snake) / max_dist

        features.extend([dir_l, dir_r, dir_u, dir_d, length_norm])

        return np.array(features, dtype=np.float32)