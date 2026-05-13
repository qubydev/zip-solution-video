import time
from typing import Dict, List, Tuple


class ZipSolver:

    def __init__(self, grid_size: int, solution_data: Dict[int, Tuple[int, int]]):
        self.N = grid_size
        self.targets = solution_data
        self.max_target = max(solution_data.keys())
        self.coord_to_target = {v: k for k, v in solution_data.items()}
        self.visited = [[False] * self.N for _ in range(self.N)]
        self.solution_path: List[Tuple[int, int]] = []
        self.total_cells = self.N * self.N

    def _manhattan(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> int:
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def _get_valid_neighbors(self, r: int, c: int) -> List[Tuple[int, int]]:
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.N and 0 <= nc < self.N and not self.visited[nr][nc]:
                neighbors.append((nr, nc))
        return neighbors

    def _has_dead_ends(self, current_target_coord: Tuple[int, int]) -> bool:
        for r in range(self.N):
            for c in range(self.N):
                if not self.visited[r][c]:
                    if (r, c) == current_target_coord:
                        continue
                    if len(self._get_valid_neighbors(r, c)) == 0:
                        return True
        return False

    def _dfs(
        self,
        curr: Tuple[int, int],
        path: List[Tuple[int, int]],
        next_target_num: int,
    ) -> bool:
        if len(path) == self.total_cells:
            if curr == self.targets[self.max_target]:
                self.solution_path = list(path)
                return True
            return False

        if curr == self.targets[next_target_num]:
            next_target_num += 1

        if curr in self.coord_to_target:
            hit_target = self.coord_to_target[curr]
            if hit_target >= next_target_num:
                return False

        if next_target_num <= self.max_target:
            target_coord = self.targets[next_target_num]
            dist = self._manhattan(curr, target_coord)
            cells_left = self.total_cells - len(path)
            if dist > cells_left:
                return False

        if len(path) < self.total_cells - 2 and self._has_dead_ends(
            self.targets[next_target_num]
            if next_target_num <= self.max_target
            else (-1, -1)
        ):
            return False

        neighbors = self._get_valid_neighbors(*curr)
        neighbors.sort(key=lambda n: len(self._get_valid_neighbors(*n)))

        for next_cell in neighbors:
            nr, nc = next_cell
            self.visited[nr][nc] = True
            path.append(next_cell)

            if self._dfs(next_cell, path, next_target_num):
                return True

            path.pop()
            self.visited[nr][nc] = False

        return False

    def solve(self) -> List[Tuple[int, int]]:
        start_coord = self.targets[1]
        self.visited[start_coord[0]][start_coord[1]] = True
        path = [start_coord]

        if self._dfs(start_coord, path, 2):
            return self.solution_path
        else:
            raise ValueError(
                "No valid solution found that satisfies all constraints."
            )