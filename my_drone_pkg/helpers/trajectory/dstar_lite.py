import math
import heapq
import time
import numpy as np
from collections import deque
from .grid import Grid3D

class DStarLitePlanner:
    def __init__(self, grid: Grid3D, clearance_grid, height_grid, clearance_incentive_grid,
                 start_w, goal_w, guidance_point_w,
                 safety_radius, penalties, history_path_points=None):
        self.grid = grid
        self.clearance_grid = clearance_grid
        self.height_grid = height_grid
        self.clearance_incentive_grid = clearance_incentive_grid
        self.safety_radius = safety_radius
        self.penalties = penalties

        # --- Data Structures (NumPy for speed) ---
        self.g_score = np.full(grid.dims, float('inf'), dtype=np.float32)
        self.rhs_score = np.full(grid.dims, float('inf'), dtype=np.float32)
        self.U = []  # Priority Queue (min-heap)
        self.km = 0.0

        # --- NEW: Path History Mask for Consistency ---
        # Stores True if a cell was part of the previous trajectory
        self.path_mask = np.zeros(grid.dims, dtype=bool)
        
        # Initialize mask from constructor argument if provided
        if history_path_points is not None:
            for p in history_path_points:
                idx = self.grid.world_to_idx(p)
                if self.grid.in_bounds(idx):
                    self.path_mask[idx] = True

        # --- Setup ---
        # Precompute neighbors *before* finding safe cells
        self._precompute_neighbors()

        # --- Snap all critical points to the nearest SAFE location ---
        raw_start_idx = self.grid.world_to_idx(start_w)
        raw_goal_idx = self.grid.world_to_idx(goal_w)
        raw_guidance_idx = self.grid.world_to_idx(guidance_point_w)

        self.start_idx = raw_start_idx
        
        # Pass reference_idx to enable forward projection
        # self.goal_idx = self._find_nearest_safe_cell(raw_goal_idx, reference_idx=raw_start_idx)
        self.goal_idx = raw_goal_idx
        self.guidance_idx = raw_guidance_idx

        self.guidance_penalty_grid = self._precompute_guidance_cost(self.guidance_idx)

        self.last_start_idx = self.start_idx

        self.rhs_score[self.goal_idx] = 0.0
        heapq.heappush(self.U, (self._calculate_key(self.goal_idx), self.goal_idx))
        

    def _precompute_guidance_cost(self, guidance_idx):
        """
        Calculates the guidance penalty for every cell in the grid *once*.
        """
        nx, ny, nz = self.grid.dims
        ix, iy, iz = np.indices((nx, ny, nz))
        
        dist_sq = (ix - guidance_idx[0])**2 + (iy - guidance_idx[1])**2 + (iz - guidance_idx[2])**2
        dist = np.sqrt(dist_sq) * self.grid.cell_size
        
        guidance_grid = 1.0 + self.penalties['guidance'] * (dist / 1000.0)
        
        return guidance_grid.astype(np.float32)

    def _precompute_neighbors(self):
        self.nbrs = []
        for dx, dy, dz in np.ndindex((3,3,3)):
            if dx == 1 and dy == 1 and dz == 1: continue
            dx, dy, dz = dx-1, dy-1, dz-1
            dist = math.sqrt(dx*dx + dy*dy + dz*dz) * self.grid.cell_size
            self.nbrs.append(((dx, dy, dz), dist))

    def _find_nearest_safe_cell(self, target_idx, reference_idx=None):
        """
        Checks if the target cell is safe.
        If it is unsafe, it iteratively projects the point 'forward' 
        (away from reference) by 3 cells until a safe spot is found.
        """
        def is_safe(idx):
            # Using 200 hardcoded as per your snippet, typically this should be self.safety_radius
            return (not self.grid.occ[idx]) and (self.clearance_grid[idx] >= 200)

        if is_safe(target_idx):
            return target_idx

        if reference_idx is None:
            return target_idx

        vec = np.array(target_idx) - np.array(reference_idx)
        dist = np.linalg.norm(vec)

        if dist < 1e-6:
            return target_idx

        direction = vec / dist
        step_size_cells = 3.0 
        max_attempts = 20

        for i in range(1, max_attempts + 1):
            current_step_dist = step_size_cells * i
            move_vec = direction * current_step_dist
            new_pos_float = np.array(target_idx) + move_vec
            candidate_idx = tuple(np.round(new_pos_float).astype(int))

            if not self.grid.in_bounds(candidate_idx):
                return target_idx

            if is_safe(candidate_idx):
                return candidate_idx
            
        return target_idx

    def _heuristic(self, a, b):
        dist = math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2 + (a[2] - b[2])**2)
      
        return dist * self.grid.cell_size * 2.0

    def _calculate_key(self, s):
        cost = min(self.g_score[s], self.rhs_score[s])
        return (cost + self._heuristic(self.start_idx, s) + self.km, cost)

    def _get_move_cost(self, u, v):
        """
        Calculates the full traversal cost using a stable ADDITIVE cost model.
        """
        if self.grid.occ[v]: return float('inf')

        proximity_penalty = 1.0
        dist_to_obs = self.clearance_grid[v]
        max_dist = self.safety_radius * 3.0
        if dist_to_obs < max_dist:
            proximity_penalty = 1.0 + self.penalties['proximity'] * ((max_dist - dist_to_obs) / max_dist)

        height_penalty = 1.0
        height = self.height_grid[v]
        min_h, max_h = 200, 500
    
        if not min_h < height < max_h:
            height_penalty = self.penalties['height']
       
        consistency_penalty = 1.0
        if not self.path_mask[v]:
            consistency_penalty = self.penalties.get('consistency', 1.5)

        return proximity_penalty + consistency_penalty + height_penalty

    def _update_vertex(self, u):
        if u != self.goal_idx:
            min_rhs = float('inf')
            for (dx, dy, dz), _ in self.nbrs:
                v = (u[0] + dx, u[1] + dy, u[2] + dz)
                if self.grid.in_bounds(v):
                    min_rhs = min(min_rhs, self._get_move_cost(v, u) + self.g_score[v])
            self.rhs_score[u] = min_rhs

        if self.g_score[u] != self.rhs_score[u]:
            heapq.heappush(self.U, (self._calculate_key(u), u))

    def _compute_shortest_path(self):
        start_time = time.time()
        max_iters = 500000
        iters = 0
        expanded_nodes = set()
        while self.U and (self.U[0][0] < self._calculate_key(self.start_idx) or self.rhs_score[self.start_idx] != self.g_score[self.start_idx]):
            if time.time() - start_time > 2:
                print("D* stop (timeout)!")
                return expanded_nodes

            if iters > max_iters: return expanded_nodes
            iters += 1
            
            k_old, u = heapq.heappop(self.U)
            expanded_nodes.add(u)
            calculated_key = self._calculate_key(u)
            
            if k_old >= calculated_key and self.g_score[u] == self.rhs_score[u]:
                 continue

            if k_old < calculated_key:
                heapq.heappush(self.U, (calculated_key, u))
            elif self.g_score[u] > self.rhs_score[u]:
                self.g_score[u] = self.rhs_score[u]
                for (dx, dy, dz), _ in self.nbrs:
                    s = (u[0] - dx, u[1] - dy, u[2] - dz)
                    if self.grid.in_bounds(s): self._update_vertex(s)
            else:
                self.g_score[u] = float('inf')
                self._update_vertex(u)
                for (dx, dy, dz), _ in self.nbrs:
                    s = (u[0] - dx, u[1] - dy, u[2] - dz)
                    if self.grid.in_bounds(s): self._update_vertex(s)
        return expanded_nodes
    
    def plan(self):
        expanded_nodes = self._compute_shortest_path()
        path = self._extract_path()
        return path, expanded_nodes

    def _extract_path(self):
        """--- 3. CORRECTED: Simple, fast greedy traversal over the final costmap ---"""
        start_time = time.time()
        if self.g_score[self.start_idx] == float('inf'): return None
        
        path_indices = [self.start_idx]
        current = self.start_idx
        
        max_steps = 5000
        steps = 0
        while current != self.goal_idx:
            if steps > max_steps: 
                break
            steps += 1

            min_cost = float('inf')
            best_succ = None
            
            # Greedily find the next step toward the goal along the computed cost landscape
            for (dx, dy, dz), base_cost in self.nbrs:
                succ = (current[0] + dx, current[1] + dy, current[2] + dz)
                if not self.grid.in_bounds(succ): continue

                cost = self._get_move_cost(succ, current) + self.g_score[succ] + base_cost / 10
                if cost < min_cost:
                    min_cost = cost
                    best_succ = succ
            
            if best_succ is None: return None # Path is blocked
            path_indices.append(best_succ)
            current = best_succ

        return [self.grid.idx_to_world_center(idx) for idx in path_indices]

    def update_start(self, new_start_w):
        self.start_idx = self.grid.world_to_idx(new_start_w)
        self.km += self._heuristic(self.last_start_idx, self.start_idx)
        self.last_start_idx = self.start_idx

    def update_goal(self, new_goal_w):
        self.rhs_score[self.goal_idx] = float('inf')
        self._update_vertex(self.goal_idx) 
        
        self.goal_idx = self._find_nearest_safe_cell(self.grid.world_to_idx(new_goal_w), reference_idx=self.start_idx)
        self.rhs_score[self.goal_idx] = 0.0
        self._update_vertex(self.goal_idx)

    def update_guidance_point(self, new_guidance_w):
        new_guidance_idx = self._find_nearest_safe_cell(self.grid.world_to_idx(new_guidance_w), reference_idx=self.start_idx)
        
        if np.array_equal(self.guidance_idx, new_guidance_idx):
            return 

        self.guidance_idx = new_guidance_idx
        self.guidance_penalty_grid = self._precompute_guidance_cost(self.guidance_idx)
        
        all_nodes = np.ndindex(self.grid.dims)
        for s in all_nodes:
            if not self.grid.occ[s]:
                self._update_vertex(s)
    
    def update_obstacles(self, changed_cells):
        for cell_idx, is_occupied in changed_cells:
            self.grid.occ[cell_idx] = is_occupied
            self._update_vertex(cell_idx)
            for (dx, dy, dz), _ in self.nbrs:
                neighbor_idx = (cell_idx[0] + dx, cell_idx[1] + dy, cell_idx[2] + dz)
                if self.grid.in_bounds(neighbor_idx):
                    self._update_vertex(neighbor_idx)

    # --- NEW METHOD: Update Previous Trajectory History ---
    def update_history_path(self, path_world_points):
        """
        Updates the path mask based on the provided path (from previous plan).
        Efficiently triggers D* Lite updates only for cells that changed status.
        """
        # 1. Create a new mask from the provided path
        new_mask = np.zeros(self.grid.dims, dtype=bool)
        
        if path_world_points is not None:
            for p in path_world_points:
                idx = self.grid.world_to_idx(p)
                if self.grid.in_bounds(idx):
                    new_mask[idx] = True
        
        # 2. Find differences (XOR)
        # These are cells that were path and are now not, or vice versa.
        changed_mask = np.logical_xor(self.path_mask, new_mask)
        
        # 3. Update the internal mask
        self.path_mask = new_mask
        
        # 4. Trigger D* Updates for changed cells
        # We must update the vertex so D* re-evaluates its rhs based on the new cost
        changed_indices = np.argwhere(changed_mask)
        
        if len(changed_indices) > 0:
            for idx in changed_indices:
                u = tuple(idx)
                if not self.grid.occ[u]:
                    self._update_vertex(u)
                    
                    for (dx, dy, dz), _ in self.nbrs:
                        v = (u[0] + dx, u[1] + dy, u[2] + dz)
                        if self.grid.in_bounds(v):
                            self._update_vertex(v)