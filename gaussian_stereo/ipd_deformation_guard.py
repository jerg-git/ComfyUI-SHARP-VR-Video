"""Shape-agnostic conservative displacement limiter for the private benchmark.

Only attenuates a proposed inverse warp; never spreads displacement to pixels
where it was zero, changes its sign, or increases its magnitude. Bounds apply
to the sampled displacement grid, not to the scene's true 3-D geometry.
"""
import cv2
import numpy as np

DISPARITY_SLOPE = .08
RESIDUAL_SLOPE = .035
DEPTH_EDGE_PX = 2.5


def _envelope(a, step_x, step_y):
    # Separable min-plus distance envelope (Manhattan metric). Each pass only
    # reduces values; the orthogonal pass preserves the first axis bound.
    x = np.arange(a.shape[1], dtype=np.float32)[None, :] * step_x
    y = np.arange(a.shape[0], dtype=np.float32)[:, None] * step_y
    a = np.minimum.accumulate(a - x, axis=1) + x
    a = np.minimum.accumulate((a + x)[:, ::-1], axis=1)[:, ::-1] - x
    a = np.minimum.accumulate(a - y, axis=0) + y
    a = np.minimum.accumulate((a + y)[::-1, :], axis=0)[::-1, :] - y
    return np.maximum(a, 0.)


def limit_component(field, slope, spacing_x=1., spacing_y=1.):
    """Field and spacing in output-eye pixels; each axis slope <= slope.

    Opposite signs get half the budget each so even sign-crossing neighbors
    satisfy the bound. A constant translation in a large region is retained.
    """
    f = np.asarray(field, dtype=np.float32)
    if not np.any(f): return f.copy()
    p = _envelope(np.maximum(f, 0), slope*spacing_x*.5, slope*spacing_y*.5)
    n = _envelope(np.maximum(-f, 0), slope*spacing_x*.5, slope*spacing_y*.5)
    return np.where(f >= 0, np.minimum(p, f), -np.minimum(n, -f)).astype(np.float32)


def depth_safe(raw_half_disparity, valid, scale):
    """Conservatively reject neighborhoods spanning a measured depth step."""
    r = raw_half_disparity.astype(np.float32)*scale
    kernel = np.ones((3,3), np.uint8)
    high = cv2.dilate(np.where(valid,r,-1e6).astype(np.float32),kernel)
    low = cv2.erode(np.where(valid,r,1e6).astype(np.float32),kernel)
    return valid & ((high-low) <= DEPTH_EDGE_PX)


def field_stats(before, after):
    b = np.abs(before); a = np.abs(after)
    if b.ndim == 3: b = np.linalg.norm(before,axis=2); a = np.linalg.norm(after,axis=2)
    active = b > .05
    slopes = [np.max(np.abs(np.diff(after,axis=k))) for k in (0,1) if after.shape[k]>1]
    return dict(proposed_fraction=float(active.mean()),applied_fraction=float((a>.05).mean()),
                attenuated_fraction=float(((b-a)>.05).sum()/max(1,active.sum())),
                retained_displacement_ratio=float(a.sum()/b.sum()) if b.sum()>0 else None,
                max_component_neighbor_delta_px=float(max(slopes,default=0.)))
