"""Unit III: depth tensors, memory order, outer products and batched solve."""
import time
import numpy as np

def depth_tensor(snapshots, levels=5):
    """Return (time, side, level) tensor; side 0=bid, side 1=ask."""
    tensor = np.zeros((len(snapshots), 2, levels), dtype=np.float64)
    for i, s in enumerate(snapshots):
        tensor[i, 0, :min(levels, len(s["bid_sizes"]))] = s["bid_sizes"][:levels]
        tensor[i, 1, :min(levels, len(s["ask_sizes"]))] = s["ask_sizes"][:levels]
    return tensor

def compare_memory_layout(shape=(200, 2, 10)):
    data = np.random.default_rng(1).normal(size=shape)
    results = {}
    for order in ("C", "F"):
        arr = np.array(data, order=order)
        start = time.perf_counter()
        for _ in range(2000):
            _ = arr[:, 0, :].sum()
        results[order] = {"seconds": time.perf_counter()-start,
                          "strides": arr.strides, "contiguous": (arr.flags.c_contiguous if order == "C" else arr.flags.f_contiguous)}
    return results

def all_pairs_price_matrix(prices_a, prices_b):
    """Example NumPy ufunc.outer operation for pairwise price differences."""
    return np.subtract.outer(np.asarray(prices_a), np.asarray(prices_b))

def batched_linear_solver(A, b):
    """Solve batches of Ax=b; Numba acceleration is optional."""
    try:
        from numba import njit
        @njit
        def solve_batch(mats, rhs):
            out = np.empty_like(rhs)
            for i in range(mats.shape[0]):
                out[i] = np.linalg.solve(mats[i], rhs[i])
            return out
        return solve_batch(A, b)
    except Exception:
        return np.linalg.solve(A, b)

if __name__ == "__main__":
    print("Memory-layout benchmark:", compare_memory_layout())
    print("Pairwise matrix:\n", all_pairs_price_matrix([100, 101], [99, 102]))
    A = np.array([[[3., 1.], [1., 2.]], [[2., 0.], [0., 4.]]])
    b = np.array([[9., 8.], [2., 8.]])
    print("Batched solution:", batched_linear_solver(A, b))
