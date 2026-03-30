import numpy as np

class Grid3D:
    def __init__(self, origin, dims, cell_size):
        """
        origin: (x,y,z) world coordinate of grid cell (0,0,0) corner (min)
        dims: (nx, ny, nz) integer cell counts
        cell_size: size of cubic cell (meters)
        """
        self.origin = np.array(origin, dtype=float)
        self.dims = tuple(int(d) for d in dims)
        self.cell_size = float(cell_size)
        self.occ = np.zeros(self.dims, dtype=bool)

    def world_to_idx(self, world_pt):
        """
        Converts a world point to a grid index, clamping the result to be
        within the grid boundaries to prevent IndexErrors.
        """
        # Calculate the relative position and initial index
        rel = (np.array(world_pt, dtype=float) - self.origin) / self.cell_size
        idx = np.floor(rel).astype(int)

        # Clamp the index to the valid range [0, dim-1] for each axis
        nx, ny, nz = self.dims
        clamped_idx = np.clip(idx, [0, 0, 0], [nx - 1, ny - 1, nz - 1])
        
        return tuple(clamped_idx.tolist())

    def idx_to_world_center(self, idx):
        idx = np.array(idx, dtype=int)
        center = self.origin + (idx + 0.5) * self.cell_size
        return center

    def idx_to_world_center_vec(self, ix, iy, iz):
        """
        Vectorized conversion of grid indices to world coordinates of cell centers.
        ix, iy, iz: np.ndarray of same shape
        returns: np.ndarray of shape (..., 3)
        """
        x = self.origin[0] + (ix + 0.5) * self.cell_size
        y = self.origin[1] + (iy + 0.5) * self.cell_size
        z = self.origin[2] + (iz + 0.5) * self.cell_size
        return np.stack([x, y, z], axis=-1)

    def in_bounds(self, idx):
        x, y, z = idx
        nx, ny, nz = self.dims
        return (0 <= x < nx) and (0 <= y < ny) and (0 <= z < nz)

    def set_occupied_sphere(self, center_world, radius_m):
        # mark all cells whose center within radius_m of center_world
        cx, cy, cz = center_world
        nx, ny, nz = self.dims
        # compute index box to check
        min_idx = self.world_to_idx([cx - radius_m, cy - radius_m, cz - radius_m])
        max_idx = self.world_to_idx([cx + radius_m, cy + radius_m, cz + radius_m])
        min_idx = np.maximum(min_idx, (0, 0, 0))
        max_idx = np.minimum(max_idx, (nx - 1, ny - 1, nz - 1))
        for ix in range(min_idx[0], max_idx[0] + 1):
            for iy in range(min_idx[1], max_idx[1] + 1):
                for iz in range(min_idx[2], max_idx[2] + 1):
                    wc = self.idx_to_world_center((ix, iy, iz))
                    if np.linalg.norm(wc - np.array([cx, cy, cz])) <= radius_m:
                        self.occ[ix, iy, iz] = True