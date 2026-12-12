"""Single source of truth for default hyperparameters and tolerances."""

# ENV

Q_MAX = 1000.0
RHO = 0.95  # discount factor
GAMMA = 0.06
OMEGA_A = 0.1
OMEGA_U = 0.2
SIGMA = 1.8
BETA = -0.048
STATE_DIM = 3
Z_DIM = STATE_DIM + 1  # raw feature inputs [q, za, zu, u]

# Features
DEFAULT_FEATURES = "linear+quadratic+saturation"
DEFAULT_Q_SCALE = 1000
DEFAULT_U_SCALE = 100
DEFAULT_SAT_SCALE = "unit"
DEFAULT_KNOT_DISTANCE = 0.2
DEFAULT_KNOTS = (DEFAULT_KNOT_DISTANCE, 1 - DEFAULT_KNOT_DISTANCE)

# data
DEFAULT_SEED = 0
DEFAULT_T, DEFAULT_M, EPISODE_SIZE = (
    20000,
    1,
    50,
)  # M = 1: sequential learners need one chain

# DEFAULT exploration
DEFAULT_DATA_INIT = "uniform"
DEFAULT_SIGMA_EXPLORE = 50.0

# LQR
DEFAULT_MARGIN = 1.001

# policy iteration
DEFAULT_N_ITER = 10
DEFAULT_SELECTOR = "quadratic_in_u"
DEFAULT_GRID_K = 101

# step sizes
DEFAULT_ALPHA = 1e-2
DEFAULT_K0 = 1000.0
DEFAULT_POLY_POWER = 1

# learners
DEFAULT_LAM = 0.0
DEFAULT_LSTD_REG = 1e-8
DEFAULT_BRM_W = 1e-6

# exploration
DEFAULT_SIGMA_U = 50.0
DEFAULT_EPS = 0.1
DEFAULT_CORR = 0.9

# evaluation
EVAL_N_POINTS, EVAL_N_MC, EVAL_HORIZON, EVAL_SEED = 20, 1000, 200, 12345
DEFAULT_Q_CUTS = (0.05, 0.25, 0.75, 0.95)
DEFAULT_ZA_CUTS = (-1, 1)
DEFAULT_EVAL_INIT = "uniform"
STREAM = {"points": 0, "dyn_noise": 1, "policy": 2, "value_policy": 3}  # rng stream ids

# numerical tolerances (distinct meanings, kept apart)
CURVATURE_TOL = 1e-12  # selector: treat A <= tol as non-convex
RATIO_EPS = 1e-12  # q_errors denominator
GREEDY_TOL = 1e-6  # QLambda: |u - u*| <= tol counts as greedy
BOUND_TOL = 1e-9  # diagnostics: u at feasibility bound


# UI
EXPAND_DEFAULT = False
