#! /usr/bin/python3

##--------------------------------------------------------------------\
#   pso_python
#   './pso_python/tests/test_state_machine.py'
#   Checks of the optimizer state machine, run by the CI
#   (.github/workflows/tests.yml) and locally with:
#
#       pip install numpy pandas pytest
#       pytest
#
#   These tests do NOT check how well the optimizer searches. They check
#   the rules that every run has to follow, whatever the objective function:
#       * the run always ends
#       * 'iter' is the number of objective function calls
#       * the reported best is a location that was really evaluated, and
#         it is the best one that was evaluated
#       * nothing outside the bounds or the constraints is evaluated
#       * a failed evaluation (noError=False) counts, and is never scored
#       * pausing (allow_update=False) and export/import do not change a run
#
#   Every run uses a fixed seed, so a failure can be repeated.
#
#   To reuse this file in another optimizer repo, change the
#   'OPTIMIZER UNDER TEST' block. The tests only use the shared interface.
##--------------------------------------------------------------------\

import contextlib
import copy
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, 'src')
sys.path.insert(0, SRC)

# ------------------------------------------------- OPTIMIZER UNDER TEST
from particle_swarm import swarm as Optimizer   # noqa: E402

# the values used in src/main_test.py
PARAMS = {'NO_OF_PARTICLES': 11,
          'T_MOD': 0.65,
          'WEIGHTS': [[0.5, 0.7, 0.78]],
          'VLIM': 1}
BOUNDARIES = [1, 2, 3, 4]         # 1 = random, 2 = reflecting, 3 = absorbing, 4 = invisible
POPULATION = 'NO_OF_PARTICLES'    # the parameter that sets the number of agents
SMALLEST_POPULATION = 2           # the time step is based on the spread of the swarm, so 1 is not valid
EXAMPLES = ['main_test.py', 'main_test_details.py']   # scripts in src/ that must run
# ----------------------------------------------------------------------

SEEDS = [0, 1]
MAX_PASSES = 20000    # passes of the control loop without a new evaluation = a hang


# ------------------------------------------------------ test problems
def himmelblau(x):
    return [(x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2]


def two_outputs(x):
    # 3 inputs, 2 outputs
    return [(x[0] - 0.5)**2, (x[1] - 0.3)**2 + x[2]]


def sphere(*center):
    return lambda x: [float(sum((a - b)**2 for a, b in zip(x, center)))]


@contextlib.contextmanager
def seeded(seed):
    """Create the optimizer with a seeded random generator.
    The optimizer makes its own unseeded generator and draws the starting locations
    with it, so setting 'opt.rng' afterwards is too late for a repeatable run. While
    the optimizer is created, this swaps the MT19937 it imported for a seeded one."""
    module = sys.modules[Optimizer.__module__]
    original = module.MT19937
    module.MT19937 = lambda *args: original(seed)
    np.random.seed(seed)        # for any use of the global numpy generator
    try:
        yield
    finally:
        module.MT19937 = original


class Run:
    """One optimizer and a record of every objective function call it makes."""

    def __init__(self, func=himmelblau, lb=(-5, -5), ub=(5, 5), targets=(0,),
                 maxit=300, tol=1e-12, boundary=1, seed=0, constraint=None,
                 fails=None, threshold=None, params=None, decimal_limit=4):
        self.func = func
        self.lb, self.ub = np.array(lb, float), np.array(ub, float)
        self.targets = np.array(targets, float)
        self.threshold = None if threshold is None else np.array(threshold)
        self.constraint = constraint or (lambda x: True)
        self.fails = fails or (lambda n, x: False)   # fails(call number, x) -> True to fail
        self.calls = []       # (x, succeeded) for every objective function call
        self.best = np.inf    # best distance from the targets over the successful calls
        self.best_x = None
        p = dict(PARAMS, BOUNDARY=boundary)
        p.update(params or {})
        with seeded(seed):
            self.opt = Optimizer([list(lb)], [list(ub)], list(targets), tol, maxit,
                                 self.objective, lambda X: bool(self.constraint(self.flat(X))),
                                 pd.DataFrame({k: [v] for k, v in p.items()}),
                                 parent=None,
                                 evaluate_threshold=threshold is not None,
                                 obj_threshold=threshold,
                                 decimal_limit=decimal_limit)

    @staticmethod
    def flat(X):
        return np.array(X, dtype=float).ravel()

    def distance(self, outputs):
        """Distance from the targets, by the rules in the README (target or threshold)."""
        out = np.array(outputs, float).ravel()
        d = np.abs(self.targets - out)
        if self.threshold is not None:
            eps = np.finfo(float).eps
            d = np.where((self.threshold == 1) & (out <= self.targets), eps, d)
            d = np.where((self.threshold == 2) & (out >= self.targets), eps, d)
        return float(np.linalg.norm(d))

    def objective(self, X, NO_OF_OUTS=1):
        x = self.flat(X)
        if self.fails(len(self.calls), x):
            self.calls.append((x.copy(), False))
            return [0.0] * len(self.targets), False
        self.calls.append((x.copy(), True))
        out = self.func(x)
        d = self.distance(out)
        if d < self.best:
            self.best, self.best_x = d, x.copy()
        return list(out), True

    def loop(self, passes=None, allow_update=True):
        """The control loop from the README. Fails the test if the run hangs."""
        idle = done = 0
        while not self.opt.complete() and (passes is None or done < passes):
            n = len(self.calls)
            self.opt.step(True)
            self.opt.call_objective(allow_update)
            done += 1
            idle = 0 if len(self.calls) != n else idle + 1
            assert idle < MAX_PASSES, \
                f'HANG: {MAX_PASSES} passes without an evaluation, iter={self.iter}, complete() never True'
        return self

    @property
    def iter(self):
        return int(self.opt.get_convergence_data()[0])

    @property
    def reported(self):
        return float(self.opt.get_convergence_data()[1])

    @property
    def solution(self):
        return self.flat(self.opt.get_optimized_soln())

    @property
    def points(self):
        return np.array([x for x, ok in self.calls])

    def check_result(self):
        """The reported best is the best evaluated location, with its own score."""
        assert self.best_x is not None, 'no successful evaluation in this run'
        assert self.reported == pytest.approx(self.best, rel=1e-9, abs=1e-12), \
            f'reported best {self.reported:.6g}, best evaluated {self.best:.6g}'
        sol = self.solution
        assert any(ok and np.allclose(x, sol, rtol=0, atol=1e-12) for x, ok in self.calls), \
            f'the reported solution {sol} was never evaluated'
        assert self.distance(self.func(sol)) == pytest.approx(self.reported, rel=1e-9, abs=1e-12), \
            'the reported solution does not give the reported score'
        assert self.constraint(sol), 'the reported solution does not meet the constraints'


def identical(a, b):
    """Two runs evaluated the same locations and report the same result."""
    assert a.iter == b.iter
    assert np.array_equal(a.points, b.points), 'the two runs evaluated different locations'
    assert np.array_equal(a.solution, b.solution)
    assert a.reported == b.reported


# ------------------------------------------------------------ the run ends
@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_run_ends_and_reports_the_best_evaluated_point(boundary, seed):
    r = Run(boundary=boundary, seed=seed).loop()
    assert r.opt.complete()
    r.check_result()


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_three_inputs_two_outputs(boundary, seed):
    r = Run(two_outputs, (0.21, 0, 0.1), (1, 1, 0.5), (0, 0), boundary=boundary, seed=seed).loop()
    r.check_result()


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_minimum_in_a_corner(boundary, seed):
    # agents overshoot the bounds often, which exercises the boundary handling
    r = Run(sphere(4.9, 4.9), boundary=boundary, seed=seed, maxit=600).loop()
    r.check_result()


def test_invisible_boundary_ends_when_every_agent_has_left():
    # forced, so that the result does not depend on the seed
    r = Run(boundary=4).loop(passes=50)
    r.opt.Active[:] = 0
    r.loop()
    assert r.opt.complete()
    assert r.iter < r.opt.maxit, 'the run should end early, not reach maxit'


def test_stops_at_maxit():
    r = Run(maxit=57).loop()
    assert r.iter == 57
    assert len(r.calls) == 57


def test_stops_when_converged():
    r = Run(sphere(1, 1), tol=1e-2, maxit=5000).loop()
    assert r.reported < 1e-2
    assert r.iter < 5000


def test_single_evaluation_is_reported():
    r = Run(maxit=1).loop()
    assert len(r.calls) == 1
    r.check_result()


# ------------------------------------------------------------- counting
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_iter_is_the_number_of_objective_calls(boundary):
    r = Run(boundary=boundary, maxit=250)
    for _ in range(40):
        r.loop(passes=5)
        assert r.iter == len(r.calls), f'iter={r.iter} after {len(r.calls)} objective function calls'


# ------------------------------------------------- bounds and constraints
@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_never_evaluates_outside_the_bounds(boundary, seed):
    r = Run(sphere(4.9, -4.9), boundary=boundary, seed=seed, maxit=600).loop()
    low = (r.points < r.lb - 1e-12).any(axis=1)
    high = (r.points > r.ub + 1e-12).any(axis=1)
    assert not (low | high).any(), f'{int((low | high).sum())} of {len(r.points)} evaluations were out of bounds'


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_never_evaluates_outside_the_constraints(boundary, seed):
    feasible = lambda x: x[0] + x[1] < 1          # noqa: E731
    r = Run(boundary=boundary, seed=seed, constraint=feasible).loop()
    bad = [x for x, ok in r.calls if not feasible(x)]
    assert not bad, f'{len(bad)} of {len(r.calls)} evaluations broke the constraint'
    r.check_result()


@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_small_feasible_region_does_not_hang(boundary):
    # 16% of the search space is feasible, and it is not near the diagonal
    r = Run(sphere(3, -2), boundary=boundary, constraint=lambda x: x[0] > 1 and x[1] < -1).loop()
    r.check_result()


@pytest.mark.parametrize('boundary', [2, 3])
def test_boundary_does_not_send_agents_to_the_upper_corner(boundary):
    r = Run(boundary=boundary, maxit=400).loop()
    corner = int((r.points == r.ub).all(axis=1).sum())
    assert corner <= 0.05 * len(r.points), f'{corner} of {len(r.points)} evaluations were exactly at the upper bounds'


def test_range_finer_than_decimal_limit():
    r = Run(sphere(1.5e-4, 1.5e-4), (1.1e-4, 1.1e-4), (1.9e-4, 1.9e-4), maxit=60).loop()
    out = ((r.points < 1.1e-4 - 1e-12) | (r.points > 1.9e-4 + 1e-12)).any(axis=1)
    assert not out.any(), f'{int(out.sum())} of {len(r.points)} evaluations were out of bounds'


# ------------------------------------------------------ failed evaluations
@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_failed_evaluations_count_and_are_never_scored(boundary, seed):
    coin = np.random.default_rng(seed + 99)
    r = Run(boundary=boundary, seed=seed, fails=lambda n, x: coin.random() < 0.3).loop()
    assert sum(not ok for x, ok in r.calls) > 20, 'the test did not produce failures'
    assert r.iter == len(r.calls), 'a failed evaluation has to count as an iteration'
    r.check_result()
    # no agent may hold a personal best that belongs to another location
    for p, f in zip(np.array(r.opt.Pb), np.array(r.opt.F_Pb)):
        score = float(np.linalg.norm(f))
        if score < 1e15:
            assert r.distance(r.func(r.flat(p))) == pytest.approx(score, rel=1e-6, abs=1e-9), \
                f'a personal best at {r.flat(p)} is stored with the score of another location'


def test_first_evaluation_fails():
    r = Run(fails=lambda n, x: n == 0).loop()
    assert r.iter == len(r.calls)
    r.check_result()


def test_a_location_that_always_fails_does_not_stop_the_run():
    first = []

    def fails(n, x):
        if not first:
            first.append(x.copy())
        return np.allclose(x, first[0])

    r = Run(fails=fails).loop()
    assert len(r.calls) > 50
    r.check_result()


def test_every_evaluation_fails():
    r = Run(fails=lambda n, x: True, maxit=80).loop()
    assert r.iter == 80
    assert r.best_x is None
    assert r.reported > 1e6, f'no evaluation succeeded, but a best of {r.reported} is reported'


# ---------------------------------------------------- pause, export, import
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_same_seed_gives_the_same_run(boundary):
    identical(Run(boundary=boundary, seed=3).loop(), Run(boundary=boundary, seed=3).loop())


@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_allow_update_false_changes_nothing(boundary):
    plain = Run(boundary=boundary, seed=5, maxit=200).loop()
    paused = Run(boundary=boundary, seed=5, maxit=200)
    while not paused.opt.complete():
        paused.loop(passes=7)
        n = len(paused.calls)
        # the controller holds the optimizer. The first held pass still finishes the
        # move that the last evaluation allowed; after that nothing may change
        paused.loop(passes=1, allow_update=False)
        before = (paused.iter, paused.reported, paused.solution.copy(), np.array(paused.opt.M).copy())
        paused.loop(passes=3, allow_update=False)
        after = (paused.iter, paused.reported, paused.solution.copy(), np.array(paused.opt.M).copy())
        assert before[0] == after[0], 'iter changed while allow_update was False'
        assert before[1] == after[1] and np.array_equal(before[2], after[2]), 'the best changed while paused'
        assert np.array_equal(before[3], after[3]), 'agents moved while allow_update was False'
        del paused.calls[n:]                              # those calls were not part of the run
    identical(plain, paused)


@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_export_then_import_continues_the_same_run(boundary):
    plain = Run(boundary=boundary, seed=7, maxit=240).loop()
    first = Run(boundary=boundary, seed=7, maxit=240).loop(passes=100)
    state = copy.deepcopy(first.opt.export_swarm())
    second = Run(boundary=boundary, seed=11, maxit=240)
    second.opt.import_swarm(state)
    second.opt.rng = first.opt.rng      # the random generator is not part of the export
    second.calls = list(first.calls)
    second.best, second.best_x = first.best, first.best_x
    second.loop()
    identical(plain, second)
    second.check_result()


# ------------------------------------------------------------- edge sizes
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_one_input(boundary):
    Run(sphere(1.2345), (-5,), (5,), boundary=boundary).loop().check_result()


@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_smallest_population(boundary):
    Run(boundary=boundary, params={POPULATION: SMALLEST_POPULATION}, maxit=100).loop().check_result()


@pytest.mark.parametrize('threshold', [(0, 0), (1, 1), (2, 2), (0, 1), (2, 0)])
def test_threshold_modes(threshold):
    # 0 = equal to the target, 1 = less than or equal, 2 = greater than or equal
    r = Run(two_outputs, (0.21, 0, 0.1), (1, 1, 0.5), (0.05, 0.4), threshold=list(threshold), maxit=200).loop()
    r.check_result()


def test_threshold_of_the_wrong_length_falls_back_to_targets():
    r = Run(two_outputs, (0.21, 0, 0.1), (1, 1, 0.5), (0, 0), threshold=[1], maxit=100)
    r.threshold = None          # the optimizer is expected to ignore it
    r.loop().check_result()


# ------------------------------------------------------------- numerics
def test_underflow_in_the_objective_does_not_crash():
    f = lambda x: [float(1 - np.exp(-1000 * np.float64(x[0]**2 + x[1]**2)))]   # noqa: E731
    Run(f, maxit=80).loop().check_result()


@pytest.mark.parametrize('scale', [1e-8, 1e8])
def test_objective_scale_does_not_crash(scale):
    Run(lambda x: [scale * himmelblau(x)[0]], maxit=300).loop().check_result()


def test_optimizer_does_not_change_numpy_error_settings():
    before = np.geterr()
    Run(maxit=30).loop()
    assert np.geterr() == before, 'the optimizer changed np.seterr() for the whole program'


# ------------------------------------------------------------- examples
@pytest.mark.parametrize('script', EXAMPLES)
def test_example_script_runs(script):
    done = subprocess.run([sys.executable, script], cwd=SRC, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
