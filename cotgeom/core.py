"""Exact (Fraction) lab: does the *order* of a reasoning trace carry the
correctness signal, isolated from length, bag-of-steps and endpoint?

Model
-----
A trace is a walk of ``n`` unit steps on the integer lattice, step alphabet
{E, N, W, S} -- a quantised semantic space, one sentence per step.  Two
classes generate traces by a first-order Markov chain over step directions:

* correct   : repeat previous step w.p. 1/2, reverse w.p. 1/8, turn 3/16 each
* incorrect : repeat w.p. 1/8, reverse w.p. 1/2, turn 3/16 each

The first step is uniform.  By symmetry both classes have *identical*
marginals: same length (fixed n), same per-position step distribution
(uniform), same expected bag-of-steps, same expected endpoint (0, 0).  The
only difference is the order in which steps follow each other -- persistence
versus reversal/looping.  Every quantity below is computed exactly by
enumeration over all 4**n traces with Fraction weights; no sampling.

This is a self-formalised toy inspired by arXiv:2612.40886 (abstract only);
it does not reproduce that paper's models, datasets or numbers.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import comb, factorial

DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))  # E, N, W, S

# (repeat, reverse, turn-each) transition probabilities.
CORRECT = (Fraction(1, 2), Fraction(1, 8), Fraction(3, 16))
INCORRECT = (Fraction(1, 8), Fraction(1, 2), Fraction(3, 16))


def rel_type(a, b):
    """0 = repeat, 1 = reverse, 2 = turn."""
    if a == b:
        return 0
    if (a - b) % 4 == 2:
        return 1
    return 2


def transition_counts(path):
    c = [0, 0, 0]
    for a, b in zip(path, path[1:]):
        c[rel_type(a, b)] += 1
    return tuple(c)


def points(path):
    x = y = 0
    pts = [(0, 0)]
    for d in path:
        x += DIRS[d][0]
        y += DIRS[d][1]
        pts.append((x, y))
    return pts


def path_prob(path, params):
    """Probability of one trace under (repeat, reverse, turn) params."""
    rep, rev, turn = params
    p = Fraction(1, 4)
    for a, b in zip(path, path[1:]):
        r = rel_type(a, b)
        p *= rep if r == 0 else rev if r == 1 else turn
    return p


def _features(path):
    pts = points(path)
    end = pts[-1]
    distinct = len(set(pts))
    collision = sum(v * v for v in Counter(pts).values())
    edges = {frozenset((pts[i], pts[i + 1])) for i in range(len(path))}
    counts = tuple(path.count(d) for d in range(4))
    tc = transition_counts(path)
    return {
        "length": len(path),
        "first_step": path[0],
        "endpoint": end,
        "drift_x": end[0],
        "drift_norm2": end[0] ** 2 + end[1] ** 2,
        "centroid_sum": (sum(q[0] for q in pts), sum(q[1] for q in pts)),
        "bag_steps": counts,
        "bag_steps_sorted": tuple(sorted(counts, reverse=True)),
        "bag_points": tuple(sorted(pts)),
        "distinct_points": distinct,
        "revisits": len(pts) - distinct,
        "collision": collision,
        "graph_edges": len(edges),
        "cyclomatic": len(edges) - distinct + 1,
        "energy": len(path),  # unit steps: sum of squared step lengths
        "turns": tc[2],
        "repeats": tc[0],
        "reversals": tc[1],
        "score": tc[0] - tc[1],
        "transition_counts": tc,
        "geom_subset": (len(pts) - distinct, end[0] ** 2 + end[1] ** 2, collision),
        "geom_plus_score": (len(pts) - distinct, end[0] ** 2 + end[1] ** 2,
                            collision, tc[0] - tc[1]),
        "full_sequence": path,
    }


_FEATURE_ORDER = (
    "length", "first_step", "endpoint", "drift_x", "drift_norm2",
    "centroid_sum", "bag_steps", "bag_steps_sorted", "bag_points",
    "distinct_points", "revisits", "collision", "graph_edges",
    "cyclomatic", "energy", "turns", "repeats", "reversals", "score",
    "transition_counts", "geom_subset", "geom_plus_score", "full_sequence",
)


@lru_cache(maxsize=None)
def _census(n):
    """Aggregate traces by (transition counts, feature tuple).

    Returns tuple of (transition_counts, features_dict_items, multiplicity).
    Probabilities depend on a trace only through its transition counts, so
    any (params_c, params_i) pair reweights this census exactly.
    """
    agg = Counter()
    for path in product(range(4), repeat=n):
        tc = transition_counts(path)
        feats = _features(path)
        agg[(tc, tuple(feats[k] for k in _FEATURE_ORDER))] += 1
    return tuple((tc, dict(zip(_FEATURE_ORDER, values)), mult)
                 for (tc, values), mult in agg.items())


@lru_cache(maxsize=None)
def _weight(tc, params):
    rep, rev, turn = params
    return Fraction(1, 4) * rep ** tc[0] * rev ** tc[1] * turn ** tc[2]


@lru_cache(maxsize=None)
def _feature_distribution_cached(n, feature, params):
    dist = defaultdict(Fraction)
    for tc, feats, mult in _census(n):
        dist[feats[feature]] += mult * _weight(tc, params)
    return tuple(dist.items())


def feature_distribution(n, feature, params):
    """Exact P(feature = v) under one class."""
    return dict(_feature_distribution_cached(n, feature, params))


def balanced_accuracy_from_dists(dist_c, dist_i):
    """Bayes balanced accuracy; ties broken by a fair coin."""
    total = Fraction(0)
    for v in set(dist_c) | set(dist_i):
        pc = dist_c.get(v, Fraction(0))
        pi = dist_i.get(v, Fraction(0))
        total += max(pc, pi) if pc != pi else pc  # tie: (pc/2 + pi/2)
    return total / 2


def feature_ba(n, feature, params_c=CORRECT, params_i=INCORRECT):
    return balanced_accuracy_from_dists(
        feature_distribution(n, feature, params_c),
        feature_distribution(n, feature, params_i))


def score_distribution(n, params):
    return feature_distribution(n, "score", params)


def threshold_ba(dist_c, dist_i, threshold=0):
    """BA of the rule 'predict correct iff score > threshold' (tie = coin)."""
    tpr = sum(p for s, p in dist_c.items() if s > threshold)
    tpr += sum(p for s, p in dist_c.items() if s == threshold) / 2
    tnr = sum(p for s, p in dist_i.items() if s < threshold)
    tnr += sum(p for s, p in dist_i.items() if s == threshold) / 2
    return (tpr + tnr) / 2


def params_with_gap(gap):
    """(correct, incorrect) params with repeat-reverse = +/- gap.

    Turn probability stays 3/16 each, so repeat + reverse = 5/8.
    """
    base = Fraction(5, 16)
    correct = (base + gap / 2, base - gap / 2, Fraction(3, 16))
    incorrect = (base - gap / 2, base + gap / 2, Fraction(3, 16))
    return correct, incorrect


# ---------------------------------------------------------------- shuffle

def _count_vectors(n):
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                yield (a, b, c, n - a - b - c)


def shuffled_score_distribution(n, params):
    """Distribution of score = repeats - reversals after a uniformly random
    permutation of the trace's steps (order destroyed, bag preserved)."""
    bag_dist = feature_distribution(n, "bag_steps", params)
    out = defaultdict(Fraction)
    for counts, p_bag in bag_dist.items():
        steps = []
        for d, k in enumerate(counts):
            steps.extend([d] * k)
        perms = set(permutations(steps))
        for perm in perms:
            tc = transition_counts(perm)
            out[tc[0] - tc[1]] += p_bag / len(perms)
    return dict(out)


def shuffled_transition_distribution(n, params):
    bag_dist = feature_distribution(n, "bag_steps", params)
    out = defaultdict(Fraction)
    for counts, p_bag in bag_dist.items():
        steps = []
        for d, k in enumerate(counts):
            steps.extend([d] * k)
        perms = set(permutations(steps))
        for perm in perms:
            out[transition_counts(perm)] += p_bag / len(perms)
    return dict(out)


# ---------------------------------------------------------------- verifier

def verifier_success(k, prevalence, rho, n=6,
                     params_c=CORRECT, params_i=INCORRECT):
    """Exact reranking success for k traces of one problem.

    Each trace is correct w.p. ``prevalence`` (then its answer is the true
    one); an incorrect trace gives the shared wrong answer w.p. ``rho``,
    else a unique wrong answer.  Verifier picks the trace with the highest
    geometry score (ties uniform); majority picks the plurality answer
    (ties uniform among tied answer groups).  Returns (verifier, majority).
    """
    dist_c = score_distribution(n, params_c)
    dist_i = score_distribution(n, params_i)
    # Per-trace categories: (kind, score, prob) kind 0=correct
    # 1=common-wrong 2=unique-wrong.  DP over traces with state
    # (votes_true, votes_common, n_unique, top_score, n_top, correct_top).
    cats = []
    for s, p in dist_c.items():
        cats.append((0, s, prevalence * p))
    for s, p in dist_i.items():
        cats.append((1, s, (1 - prevalence) * rho * p))
        cats.append((2, s, (1 - prevalence) * (1 - rho) * p))
    states = {(0, 0, 0, None, 0, 0): Fraction(1)}
    for _ in range(k):
        nxt = defaultdict(Fraction)
        for (vt, vc, nu, top, n_top, c_top), prob in states.items():
            for kind, s, p in cats:
                if p == 0:
                    continue
                if top is None or s > top:
                    ntop, nn, cn = s, 1, 1 if kind == 0 else 0
                elif s == top:
                    ntop, nn, cn = top, n_top + 1, c_top + (kind == 0)
                else:
                    ntop, nn, cn = top, n_top, c_top
                key = (vt + (kind == 0), vc + (kind == 1),
                       nu + (kind == 2), ntop, nn, cn)
                nxt[key] += prob * p
        states = nxt
    ver = Fraction(0)
    maj = Fraction(0)
    for (vt, vc, nu, top, n_top, c_top), prob in states.items():
        ver += prob * Fraction(c_top, n_top)
        groups = [vt, vc] + [1] * nu
        best = max(groups)
        if vt == best:
            maj += prob * Fraction(1, sum(1 for g in groups if g == best))
    return ver, maj


# ------------------------------------------------------------------ extras

def length_mixture_ba(length_dist_c, length_dist_i, feature="score"):
    """BA when trace length itself is drawn per class.

    feature='length' uses length alone; 'score' the geometry score alone;
    'both' the pair (length, score)."""
    dist_c = defaultdict(Fraction)
    dist_i = defaultdict(Fraction)
    for n, pn in length_dist_c.items():
        if feature == "length":
            dist_c[n] += pn
        else:
            for s, p in score_distribution(n, CORRECT).items():
                dist_c[(n, s) if feature == "both" else s] += pn * p
    for n, pn in length_dist_i.items():
        if feature == "length":
            dist_i[n] += pn
        else:
            for s, p in score_distribution(n, INCORRECT).items():
                dist_i[(n, s) if feature == "both" else s] += pn * p
    return balanced_accuracy_from_dists(dict(dist_c), dict(dist_i))


def brier_score(n, feature, prevalence):
    """Exact Brier score of the Bayes posterior from one feature."""
    dist_c = feature_distribution(n, feature, CORRECT)
    dist_i = feature_distribution(n, feature, INCORRECT)
    total = Fraction(0)
    for v in set(dist_c) | set(dist_i):
        pc = prevalence * dist_c.get(v, Fraction(0))
        pi = (1 - prevalence) * dist_i.get(v, Fraction(0))
        if pc + pi == 0:
            continue
        post = pc / (pc + pi)
        total += pc * (1 - post) ** 2 + pi * post ** 2
    return total


def energy_ba(n, p_big_c, p_big_i):
    """Step magnitudes 1 or 2 (independent of direction); energy = sum mag^2.

    Correct traces take big semantic jumps w.p. p_big_c per step, incorrect
    w.p. p_big_i.  Returns (energy alone, score+energy) Bayes BA; direction
    and magnitude are independent so the joint distribution factorises.
    """
    def energy_dist(p_big):
        out = {}
        for k in range(n + 1):  # k big steps, energy = n + 3k
            out[n + 3 * k] = (comb(n, k) * p_big ** k
                              * (1 - p_big) ** (n - k))
        return out

    e_c, e_i = energy_dist(p_big_c), energy_dist(p_big_i)
    s_c, s_i = score_distribution(n, CORRECT), score_distribution(n, INCORRECT)
    joint_c = {(s, e): ps * pe for s, ps in s_c.items() for e, pe in e_c.items()}
    joint_i = {(s, e): ps * pe for s, ps in s_i.items() for e, pe in e_i.items()}
    return (balanced_accuracy_from_dists(e_c, e_i),
            balanced_accuracy_from_dists(joint_c, joint_i))


def model_identity_ba(n=6):
    """Two models with different styles and base rates.

    Model A: prevalence 3/4, params as usual.  Model B: prevalence 1/4 and
    a reversal-heavy style for *both* classes (repeat/reverse shifted by
    -1/16/+1/16, gap preserved).  Equal model mix.  Returns dict of exact
    pooled balanced accuracies: model identity alone, score alone (pooled),
    score+model, and the mean within-model score BA.
    """
    shift = Fraction(1, 16)

    def shifted(params):
        return (params[0] - shift, params[1] + shift, params[2])

    models = [
        (Fraction(3, 4), CORRECT, INCORRECT),
        (Fraction(1, 4), shifted(CORRECT), shifted(INCORRECT)),
    ]
    # Pooled: TPR over all correct traces, TNR over all incorrect traces.
    # Weight of model m among correct = mix*prev / sum; among incorrect alike.
    mix = Fraction(1, 2)
    w_c = [mix * prev for prev, _, _ in models]
    w_i = [mix * (1 - prev) for prev, _, _ in models]
    tot_c, tot_i = sum(w_c), sum(w_i)

    def pooled(feature_of):
        dist_c = defaultdict(Fraction)
        dist_i = defaultdict(Fraction)
        for m, (prev, pc, pi) in enumerate(models):
            for s, p in score_distribution(n, pc).items():
                dist_c[feature_of(m, s)] += w_c[m] / tot_c * p
            for s, p in score_distribution(n, pi).items():
                dist_i[feature_of(m, s)] += w_i[m] / tot_i * p
        return balanced_accuracy_from_dists(dict(dist_c), dict(dist_i))

    within = sum(feature_ba(n, "score", pc, pi)
                 for _, pc, pi in models) / 2
    return {
        "identity_alone": pooled(lambda m, s: m),
        "score_pooled": pooled(lambda m, s: s),
        "score_plus_identity": pooled(lambda m, s: (m, s)),
        "within_model_mean": within,
    }


def expected_score(n, params):
    return sum(s * p for s, p in score_distribution(n, params).items())


def factorial_ratio_check(n):
    """Sanity: total probability mass of each class is exactly 1."""
    return (sum(feature_distribution(n, "score", CORRECT).values()),
            sum(feature_distribution(n, "score", INCORRECT).values()))




def abstention(n, min_abs_score):
    """Coverage and conditional BA of 'predict by sign(score), abstain when
    |score| < min_abs_score' (score 0 always abstains unless min is 0,
    where it is a fair coin)."""
    dist_c = score_distribution(n, CORRECT)
    dist_i = score_distribution(n, INCORRECT)
    if min_abs_score == 0:
        return Fraction(1), threshold_ba(dist_c, dist_i)
    cov_c = sum(p for s, p in dist_c.items() if abs(s) >= min_abs_score)
    cov_i = sum(p for s, p in dist_i.items() if abs(s) >= min_abs_score)
    hit_c = sum(p for s, p in dist_c.items() if s >= min_abs_score)
    hit_i = sum(p for s, p in dist_i.items() if s <= -min_abs_score)
    return (cov_c + cov_i) / 2, (hit_c / cov_c + hit_i / cov_i) / 2


def accuracy_at_prevalence(n, prevalence):
    """(accuracy of sign(score) rule, Bayes accuracy, always-majority)."""
    dist_c = score_distribution(n, CORRECT)
    dist_i = score_distribution(n, INCORRECT)
    tpr = sum(p for s, p in dist_c.items() if s > 0) + dist_c.get(0, 0) / 2
    tnr = sum(p for s, p in dist_i.items() if s < 0) + dist_i.get(0, 0) / 2
    sign_acc = prevalence * tpr + (1 - prevalence) * tnr
    bayes = sum(max(prevalence * dist_c.get(s, Fraction(0)),
                    (1 - prevalence) * dist_i.get(s, Fraction(0)))
                for s in set(dist_c) | set(dist_i))
    return sign_acc, bayes, max(prevalence, 1 - prevalence)

__all__ = [name for name in dir() if not name.startswith("_")]
