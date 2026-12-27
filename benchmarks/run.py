"""Print the 10 exact benchmark tables for cotgeom-lab.

Run: python3 -m benchmarks.run
All numbers are exact Fractions, printed rounded to 4 decimals.
"""

from fractions import Fraction

from cotgeom.core import (
    CORRECT, INCORRECT, abstention, accuracy_at_prevalence,
    balanced_accuracy_from_dists, brier_score, energy_ba, expected_score,
    feature_ba, feature_distribution, length_mixture_ba, model_identity_ba,
    params_with_gap, score_distribution, shuffled_score_distribution,
    shuffled_transition_distribution, threshold_ba, verifier_success,
)


def f(x):
    return f"{float(x):.4f}"


def table1_features():
    print("== 1. Bayes balanced accuracy by feature (n=6 steps) ==")
    for name in ("length", "first_step", "energy", "turns", "cyclomatic",
                 "bag_steps_sorted", "drift_x", "endpoint", "bag_steps",
                 "centroid_sum", "distinct_points", "revisits", "collision",
                 "graph_edges", "geom_subset", "repeats", "reversals",
                 "bag_points", "score", "transition_counts", "full_sequence"):
        print(f"  {name:20s} BA={f(feature_ba(6, name))}  "
              f"values={len(feature_distribution(6, name, CORRECT))}")


def table2_length_and_gap():
    print("== 2. Signal vs trace length n and persistence gap ==")
    for n in (2, 4, 6, 8):
        print(f"  n={n}: score={f(feature_ba(n, 'score'))} "
              f"bag_points={f(feature_ba(n, 'bag_points'))} "
              f"bag_steps={f(feature_ba(n, 'bag_steps'))} "
              f"geom={f(feature_ba(n, 'geom_subset'))}")
    for gap in (Fraction(0), Fraction(1, 8), Fraction(1, 4),
                Fraction(3, 8), Fraction(1, 2), Fraction(5, 8)):
        c, i = params_with_gap(gap)
        print(f"  gap={float(gap):.3f}: score={f(feature_ba(6, 'score', c, i))} "
              f"bag_points={f(feature_ba(6, 'bag_points', c, i))} "
              f"bag_steps={f(feature_ba(6, 'bag_steps', c, i))}")


def table3_shuffle():
    print("== 3. Shuffle ablation (n=6): destroy order, keep the bag ==")
    sc = shuffled_score_distribution(6, CORRECT)
    si = shuffled_score_distribution(6, INCORRECT)
    print(f"  original score BA            {f(feature_ba(6, 'score'))}")
    print(f"  shuffled, classifier applied {f(threshold_ba(sc, si))}")
    print(f"  shuffled, retrained on score {f(balanced_accuracy_from_dists(sc, si))}")
    print(f"  shuffled, retrained on transitions "
          f"{f(balanced_accuracy_from_dists(shuffled_transition_distribution(6, CORRECT), shuffled_transition_distribution(6, INCORRECT)))}")
    print(f"  order-free ceiling (bag of steps) {f(feature_ba(6, 'bag_steps'))}")
    print(f"  E[score] correct {f(expected_score(6, CORRECT))} -> shuffled "
          f"{f(sum(s * p for s, p in sc.items()))}; incorrect "
          f"{f(expected_score(6, INCORRECT))} -> shuffled "
          f"{f(sum(s * p for s, p in si.items()))}")


def table4_capacity():
    print("== 4. Capacity: distinct feature values vs BA (n=6) ==")
    for name in ("length", "score", "transition_counts", "geom_subset",
                 "bag_steps", "centroid_sum", "bag_points", "full_sequence"):
        print(f"  {name:20s} values={len(feature_distribution(6, name, CORRECT)):5d} "
              f"BA={f(feature_ba(6, name))}")


def table5_verifier():
    print("== 5. Verifier reranking vs majority vote (prevalence 1/2) ==")
    for k in (1, 3, 5, 7):
        row = []
        for rho in (Fraction(0), Fraction(1, 2), Fraction(1)):
            ver, maj = verifier_success(k, Fraction(1, 2), rho)
            row.append(f"rho={float(rho):.1f}: ver={f(ver)} maj={f(maj)}")
        print(f"  k={k}: " + " | ".join(row))
    for prev in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
        ver, maj = verifier_success(5, prev, Fraction(1, 2))
        print(f"  k=5 prevalence={float(prev):.2f}: ver={f(ver)} maj={f(maj)}")


def table6_ood():
    print("== 6. Out-of-distribution: test gap differs from train gap 3/8 ==")
    for gap in (Fraction(3, 8), Fraction(1, 4), Fraction(1, 8), Fraction(0),
                Fraction(-1, 8), Fraction(-3, 8)):
        c, i = params_with_gap(gap)
        applied = threshold_ba(score_distribution(6, c), score_distribution(6, i))
        print(f"  test gap={float(gap):+.3f}: applied BA={f(applied)} "
              f"retrained Bayes BA={f(feature_ba(6, 'score', c, i))}")


def table7_identity():
    print("== 7. Model-identity confound (two models, style + base rate differ) ==")
    for key, value in model_identity_ba().items():
        print(f"  {key:22s} {f(value)}")


def table8_length_mixture():
    print("== 8. When length itself differs by class ==")
    lc = {4: Fraction(1, 2), 6: Fraction(1, 3), 8: Fraction(1, 6)}
    li = {4: Fraction(1, 6), 6: Fraction(1, 3), 8: Fraction(1, 2)}
    for feat in ("length", "score", "both"):
        print(f"  {feat:8s} BA={f(length_mixture_ba(lc, li, feat))}")


def table9_calibration():
    print("== 9. Brier score and prevalence / abstention ==")
    for prev in (Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
        print(f"  prevalence={float(prev):.2f}: " + " ".join(
            f"{name}={f(brier_score(6, name, prev))}"
            for name in ("length", "bag_steps", "geom_subset", "bag_points", "score")))
    for prev in (Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
        sign_acc, bayes, majority = accuracy_at_prevalence(6, prev)
        print(f"  prevalence={float(prev):.1f}: sign-rule acc={f(sign_acc)} "
              f"Bayes acc={f(bayes)} always-majority={f(majority)}")
    for t in range(6):
        cov, ba = abstention(6, t)
        print(f"  abstain |score|<{t}: coverage={f(cov)} conditional BA={f(ba)}")


def table10_energy():
    print("== 10. Transition energy needs step-magnitude signal ==")
    for p_big_c, p_big_i in ((Fraction(1, 4), Fraction(1, 4)),
                             (Fraction(1, 4), Fraction(1, 2)),
                             (Fraction(1, 8), Fraction(1, 2))):
        alone, joint = energy_ba(6, p_big_c, p_big_i)
        print(f"  P(big|correct)={float(p_big_c):.3f} P(big|incorrect)={float(p_big_i):.3f}: "
              f"energy alone={f(alone)} score+energy={f(joint)}")


if __name__ == "__main__":
    for table in (table1_features, table2_length_and_gap, table3_shuffle,
                  table4_capacity, table5_verifier, table6_ood,
                  table7_identity, table8_length_mixture,
                  table9_calibration, table10_energy):
        table()
        print()
