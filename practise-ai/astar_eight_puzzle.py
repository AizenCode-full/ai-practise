import heapq
import time

GOAL_STATE = (1, 2, 3, 4, 5, 6, 7, 8, 0)

def manhattan_distance(state):
    """Допустимая эвристика: сумма манхэттенских расстояний всех плиток до целевых позиций."""
    distance = 0
    for idx, value in enumerate(state):
        if value == 0:
            continue
        goal_idx = value - 1
        cur_row, cur_col = divmod(idx, 3)
        goal_row, goal_col = divmod(goal_idx, 3)
        distance += abs(cur_row - goal_row) + abs(cur_col - goal_col)
    return distance

def get_neighbors(state):
    """Генерирует возможные ходы (перемещение пустой клетки 0)."""
    neighbors = []
    zero_idx = state.index(0)
    row, col = divmod(zero_idx, 3)
    moves = [(-1, 0, "Вверх"), (1, 0, "Вниз"), (0, -1, "Влево"), (0, 1, "Вправо")]

    for dr, dc, action in moves:
        nr, nc = row + dr, col + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            new_idx = nr * 3 + nc
            new_state = list(state)
            new_state[zero_idx], new_state[new_idx] = new_state[new_idx], new_state[zero_idx]
            neighbors.append((tuple(new_state), action))
    return neighbors

def a_star_search(start_state):
    """Реализация поиска A* на графе состояний."""
    start_time = time.perf_counter()
    frontier = [(manhattan_distance(start_state), 0, start_state, [])]
    visited_cost = {start_state: 0}
    expanded_nodes = 0

    while frontier:
        f_cost, g_cost, current, path = heapq.heappop(frontier)
        expanded_nodes += 1

        if current == GOAL_STATE:
            elapsed = (time.perf_counter() - start_time) * 1000
            return path, expanded_nodes, elapsed

        if g_cost > visited_cost.get(current, float('inf')):
            continue

        for next_state, action in get_neighbors(current):
            new_g = g_cost + 1
            if new_g < visited_cost.get(next_state, float('inf')):
                visited_cost[next_state] = new_g
                f = new_g + manhattan_distance(next_state)
                heapq.heappush(frontier, (f, new_g, next_state, path + [action]))

    return None, expanded_nodes, 0.0

def print_board(state):
    for i in range(0, 9, 3):
        print(" ", " ".join(str(x) if x != 0 else "_" for x in state[i:i+3]))

if __name__ == "__main__":
    initial_board = (1, 2, 3,
                     4, 0, 6,
                     7, 5, 8)  

    hard_board = (8, 6, 7,
                  2, 5, 4,
                  3, 0, 1)     

    for title, board in [("Тест 1 (простая конфигурация)", initial_board),
                         ("Тест 2 (максимально сложная конфигурация)", hard_board)]:
        print(f"=== {title} ===")
        print_board(board)
        actions, nodes, ms = a_star_search(board)
        print(f"Длина оптимального пути: {len(actions)} шагов")
        print(f"Раскрыто узлов графа: {nodes}")
        print(f"Время поиска: {ms:.2f} мс")
        if len(actions) <= 10:
            print(f"Последовательность ходов: {' -> '.join(actions)}")
        print()
