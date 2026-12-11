"""Single source of truth for default hyperparameters and tolerances."""

from env import Q_MAX, RHO, STATE_DIM  # physical constants stay in env.py

# dimensions
Z_DIM = STATE_DIM + 1  # raw feature inputs [q, za, zu, u]

# data
DEFAULT_T, DEFAULT_M, EPISODE_SIZE = (
    20000,
    1,
    50,
)  # M = 1: sequential learners need one chain

# LQR
DEFAULT_MARGIN = 1.001

# policy iteration
DEFAULT_N_ITER = 10
DEFAULT_SELECTOR = "quadratic_in_u"
DEFAULT_GRID_K = 101

# step sizes
DEFAULT_ALPHA = 1e-2
DEFAULT_K0 = 1000.0
DEFAULT_POLY_POWER = 0.75

# learners
DEFAULT_LAM = 0.0
DEFAULT_LSTD_REG = 1e-8
DEFAULT_BRM_W = 1e-6

# exploration
DEFAULT_SIGMA_U = 50.0
DEFAULT_EPS = 0.1
DEFAULT_CORR = 0.9

# evaluation
EVAL_N_POINTS, EVAL_N_MC, EVAL_HORIZON, EVAL_SEED = 20, 2000, 200, 12345
STREAM = {"points": 0, "dyn_noise": 1, "policy": 2, "value_policy": 3}  # rng stream ids

# numerical tolerances (distinct meanings, kept apart)
CURVATURE_TOL = 1e-12  # selector: treat A <= tol as non-convex
RATIO_EPS = 1e-12  # q_errors denominator
GREEDY_TOL = 1e-6  # QLambda: |u - u*| <= tol counts as greedy
BOUND_TOL = 1e-9  # diagnostics: u at feasibility bound


# UI
EXPAND_DEFAULT = False
