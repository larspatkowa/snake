from __future__ import annotations

from collections import deque

from snake_env import Direction, SnakeEnv


def bfs_distance(
    start: tuple[int, int],
    goal: tuple[int, int],
    grid_size: int,
    blocked: set[tuple[int, int]],
) -> int | None:
    if start == goal:
        return 0

    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        (x, y), dist = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            next_point = (nx, ny)
            if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                continue
            if next_point in blocked or next_point in visited:
                continue
            if next_point == goal:
                return dist + 1
            visited.add(next_point)
            queue.append((next_point, dist + 1))
    return None


def bfs_reachable_count(
    start: tuple[int, int],
    grid_size: int,
    blocked: set[tuple[int, int]],
) -> int:
    queue = deque([start])
    visited = {start}
    count = 0
    while queue:
        x, y = queue.popleft()
        count += 1
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            next_point = (nx, ny)
            if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                continue
            if next_point in blocked or next_point in visited:
                continue
            visited.add(next_point)
            queue.append(next_point)
    return count


def bfs_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    grid_size: int,
    blocked: set[tuple[int, int]],
) -> list[tuple[int, int]] | None:
    if start == goal:
        return [start]

    queue = deque([start])
    visited = {start}
    parents: dict[tuple[int, int], tuple[int, int]] = {}

    while queue:
        x, y = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            next_point = (nx, ny)
            if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                continue
            if next_point in blocked or next_point in visited:
                continue
            parents[next_point] = (x, y)
            if next_point == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(parents[path[-1]])
                path.reverse()
                return path
            visited.add(next_point)
            queue.append(next_point)

    return None


def follow_path(
    snake: list[tuple[int, int]],
    food: tuple[int, int],
    path: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    virtual_snake = snake[:]
    for step in path[1:]:
        virtual_snake.insert(0, step)
        if step == food:
            break
        virtual_snake.pop()
    return virtual_snake


def simulate_action(env: SnakeEnv, action: int) -> tuple[tuple[int, int], list[tuple[int, int]], bool]:
    clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
    current_idx = clockwise.index(env.direction)

    if action == 0:
        next_dir = env.direction
    elif action == 1:
        next_dir = clockwise[(current_idx + 1) % 4]
    else:
        next_dir = clockwise[(current_idx - 1) % 4]

    dx, dy = next_dir.value
    head_x, head_y = env.snake[0]
    new_head = (head_x + dx, head_y + dy)

    new_snake = [new_head] + env.snake[:]
    grew = new_head == env.food
    if not grew:
        new_snake.pop()
    return new_head, new_snake, grew


def is_safe_action(env: SnakeEnv, action: int) -> bool:
    new_head, _, grew = simulate_action(env, action)
    if (
        new_head[0] < 0
        or new_head[0] >= env.grid_size
        or new_head[1] < 0
        or new_head[1] >= env.grid_size
    ):
        return False
    if new_head in env.snake[1:] and not (not grew and new_head == env.snake[-1]):
        return False
    return True


def choose_bfs_action(env: SnakeEnv) -> int:
    clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
    current_idx = clockwise.index(env.direction)
    evaluated = []

    for action in (0, 1, 2):
        new_head, new_snake, grew = simulate_action(env, action)
        if (
            new_head[0] < 0
            or new_head[0] >= env.grid_size
            or new_head[1] < 0
            or new_head[1] >= env.grid_size
        ):
            continue
        if new_head in env.snake[1:] and not (not grew and new_head == env.snake[-1]):
            continue

        blocked = set(new_snake[1:])
        tail = new_snake[-1]
        blocked_for_tail = blocked - {tail}

        path_to_food = bfs_path(new_head, env.food, env.grid_size, blocked)
        distance_to_food = None if path_to_food is None else len(path_to_food) - 1
        distance_to_tail = bfs_distance(new_head, tail, env.grid_size, blocked_for_tail)
        reachable = bfs_reachable_count(new_head, env.grid_size, blocked_for_tail)

        safe_food = False
        if path_to_food is not None:
            projected_snake = follow_path(new_snake, env.food, path_to_food)
            projected_tail = projected_snake[-1]
            projected_blocked = set(projected_snake[1:]) - {projected_tail}
            if bfs_distance(
                projected_snake[0],
                projected_tail,
                env.grid_size,
                projected_blocked,
            ) is not None:
                safe_food = True

        space_ok = reachable >= len(new_snake)

        evaluated.append(
            (action, distance_to_food, distance_to_tail, reachable, safe_food, space_ok)
        )

    safe_actions = [e for e in evaluated if e[2] is not None]
    if safe_actions:
        best_action = None
        best_score = None
        for action, dist_food, dist_tail, reachable, safe_food, space_ok in safe_actions:
            if dist_food is not None and space_ok:
                score = -float(dist_food) + 0.12 * reachable + 0.65 * float(dist_tail)
                if safe_food:
                    score += 6.0
            else:
                score = 0.3 * reachable + 0.35 * float(dist_tail)

            if best_score is None or score > best_score:
                best_score = score
                best_action = action

        if best_action is not None:
            return best_action

    for action in (0, 1, 2):
        if action == 0:
            next_dir = env.direction
        elif action == 1:
            next_dir = clockwise[(current_idx + 1) % 4]
        else:
            next_dir = clockwise[(current_idx - 1) % 4]
        dx, dy = next_dir.value
        head_x, head_y = env.snake[0]
        new_head = (head_x + dx, head_y + dy)
        if not env.is_collision(new_head):
            return action

    return 0
