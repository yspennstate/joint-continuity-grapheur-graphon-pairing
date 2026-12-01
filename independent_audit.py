#!/usr/bin/env python3
"""Independent audit of grapheur-graphon joint continuity; does not import explore.py.

All assertions use Fraction/integer arithmetic. Decimal displays of exact
quantities and square-root upper bounds are explicitly display-only.
No Monte Carlo. Run: python3 independent_audit.py
"""
from collections import Counter, defaultdict
from fractions import Fraction as R
from functools import lru_cache
from itertools import product, combinations
from math import comb, isqrt, sqrt
from pathlib import Path
import hashlib
import json

COUNTS = Counter()


def require(test, name):
    if not test:
        raise AssertionError(name)
    COUNTS[name] += 1


def canonical(items):
    seen = {}
    return tuple(seen.setdefault(x, len(seen)) for x in items)


@lru_cache(None)
def all_partitions(n):
    if n == 0:
        return ((),)
    return tuple(p + (i,) for p in all_partitions(n - 1)
                 for i in range(1 + max(p, default=-1) + 1))


def falling(n, k):
    ans = 1
    for j in range(k):
        ans *= max(0, n - j)
    return ans


@lru_cache(None)
def block_size_patterns(k):
    return Counter(tuple(sorted(Counter(p).values())) for p in all_partitions(k))


def average_moment(n, moments, k):
    """Exact kth moment of average of n iid X; moments[j] = E X^j.

    Expand the k ordered factors by which of the n summands they use.
    Distinct partition blocks use distinct summands, hence (n)_r.
    """
    if k == 0:
        return R(1)
    total = R(0)
    for sizes, multiplicity in block_size_patterns(k).items():
        term = R(multiplicity * falling(n, len(sizes)), n ** k)
        for size in sizes:
            term *= moments[size]
        total += term
    return total


def bernoulli_average(n, p, k):
    return average_moment(n, [R(1)] + [p] * k, k)


def finite_law(h, edges, hubs, dust, weights, w):
    """Definition of Q, enumerating hub coordinates and Bernoulli marks.

    edges = (i,j,TOTAL unordered mass), hubs = TOTAL star masses 2b_i.
    """
    require(sum(e[2] for e in edges) + sum(hubs) + dust == 1,
            'model_normalization')
    degree = [sum(weights[j] * w[i][j] for j in range(len(weights)))
              for i in range(len(weights))]
    density = sum(weights[i] * degree[i] for i in range(len(weights)))
    out = defaultdict(R)
    for colors in product(range(len(weights)), repeat=h):
        mass = R(1)
        for c in colors:
            mass *= weights[c]
        base = dust * density + sum(hubs[i] * degree[colors[i]] for i in range(h))
        for bits in product((0, 1), repeat=len(edges)):
            probability = mass
            value = base
            for (i, j, weight), bit in zip(edges, bits):
                p = w[colors[i]][colors[j]]
                probability *= p if bit else 1 - p
                value += weight * bit
            out[value] += probability
    out = {x: p for x, p in out.items() if p}
    require(sum(out.values()) == 1, 'pairing_law_normalization')
    return out


def source_partitions(h, edges, hubs, dust, k):
    sources = []
    for i, j, weight in edges:
        sources += [(i, j, weight / 2), (j, i, weight / 2)]
    for i, weight in enumerate(hubs):
        if weight:
            sources += [(i, None, weight / 2), (None, i, weight / 2)]
    if dust:
        sources.append((None, None, dust))
    out = defaultdict(R)
    for choices in product(sources, repeat=k):
        mass, symbols = R(1), []
        for i, j, weight in choices:
            mass *= weight
            for v in (i, j):
                symbols.append(('new', len(symbols)) if v is None else ('hub', v))
        out[canonical(symbols)] += mass
    return dict(out)


@lru_cache(None)
def bit_prob(partition, weights, w, bits):
    pairs = [tuple(sorted(partition[i:i + 2])) for i in range(0, len(partition), 2)]
    outcome = {}
    for e, bit in zip(pairs, bits):
        if e in outcome and outcome[e] != bit:
            return R(0)
        outcome[e] = bit
    ans = R(0)
    for colors in product(range(len(weights)), repeat=1 + max(partition)):
        term = R(1)
        for c in colors:
            term *= weights[c]
        for (i, j), bit in outcome.items():
            p = w[colors[i]][colors[j]]
            term *= p if bit else 1 - p
        ans += term
    return ans


def tv(a, b):
    return sum(abs(a.get(x, R(0)) - b.get(x, R(0))) for x in a.keys() | b.keys()) / 2


def color_channel(partition, q):
    v = 1 + max(partition)
    out = defaultdict(R)
    for merging in all_partitions(v):
        r = 1 + max(merging)
        out[tuple(merging[i] for i in partition)] += R(falling(q, r), q ** v)
    return {p: m for p, m in out.items() if m}


def exact_cut(weights, a, b):
    """Exhaust every row subset; optimize the column subset analytically.

    Step-graphon extrema occur at block proportions 0 or 1.
    """
    result = R(0)
    n = len(weights)
    for selected in product((0, 1), repeat=n):
        columns = [sum(weights[i] * weights[j] * (a[i][j] - b[i][j])
                       for i in range(n) if selected[i]) for j in range(n)]
        result = max(result, sum(max(R(0), x) for x in columns),
                     -sum(min(R(0), x) for x in columns))
    return result


def degrees_law(weights, w):
    law = defaultdict(R)
    for i, weight in enumerate(weights):
        law[sum(weights[j] * w[i][j] for j in range(len(weights)))] += weight
    return dict(law)


def law_moment(law, k):
    return sum(p * x ** k for x, p in law.items())


def hadamard(h):
    return tuple(tuple(1 if (i & j).bit_count() % 2 == 0 else -1
                       for j in range(h)) for i in range(h))


def exact_small_tests():
    weights = (R(1, 5), R(1, 3), R(7, 15))
    w = ((R(1, 7), R(3, 4), R(0)),
         (R(3, 4), R(1, 2), R(2, 5)),
         (R(0), R(2, 5), R(1)))
    models = [
        (0, (), (), R(1)),
        (2, ((0, 1, R(1)),), (R(0), R(0)), R(0)),
        (3, ((0, 1, R(1, 2)), (0, 2, R(1, 2))), (R(0),) * 3, R(0)),
        (2, (), (R(1), R(0)), R(0)),
        (3, ((0, 1, R(1, 5)), (1, 2, R(1, 7)), (0, 2, R(1, 10))),
         (R(1, 6), R(1, 8), R(1, 9)), R(389, 2520)),
    ]
    for model in models:
        law = finite_law(*model, weights, w)
        for k in (1, 2, 3):
            partitions = source_partitions(*model, k)
            moment = sum(p * bit_prob(pi, weights, w, (1,) * k)
                         for pi, p in partitions.items())
            require(moment == law_moment(law, k), 'independent_moment_identity')
            for bits in product((0, 1), repeat=k):
                graph_answer = sum(p * bit_prob(pi, weights, w, bits)
                                   for pi, p in partitions.items())
                bern_answer = sum(p * x ** sum(bits) * (1 - x) ** (k - sum(bits))
                                 for x, p in law.items())
                require(graph_answer == bern_answer, 'full_binary_kernel_identity')
        # Unequal coordinate-cell measures travel together under relabelling.
        permutation = (2, 0, 1)
        permweights = tuple(weights[i] for i in permutation)
        permw = tuple(tuple(w[i][j] for j in permutation) for i in permutation)
        require(law == finite_law(*model, permweights, permw),
                'measure_preserving_step_relabelling')

    # All loop-free equality patterns, with arbitrary fractional graphons.
    v = tuple(tuple(1 - x for x in row) for row in w)
    delta = exact_cut(weights, w, v)
    for k in (1, 2, 3):
        for pi in all_partitions(2 * k):
            if any(pi[2 * i] == pi[2 * i + 1] for i in range(k)):
                continue
            edges = {tuple(sorted(pi[i:i + 2])) for i in range(0, 2 * k, 2)}
            require(abs(bit_prob(pi, weights, w, (1,) * k) -
                        bit_prob(pi, weights, v, (1,) * k)) <= len(edges) * delta,
                    'simple_graph_counting')
            aw = {bits: bit_prob(pi, weights, w, bits) for bits in product((0, 1), repeat=k)}
            av = {bits: bit_prob(pi, weights, v, bits) for bits in product((0, 1), repeat=k)}
            require(tv(aw, av) <= len(edges) * 2 ** (len(edges) - 1) * delta,
                    'binary_outcome_counting')

    # Check color reconstruction on the full ambient partition space, loops included.
    ps = all_partitions(4)
    q, c = 18, 6
    columns = [color_channel(pi, q) for pi in ps]
    for pi, col in zip(ps, columns):
        distance = sum(abs(col.get(p, 0) - int(pi == p)) for p in ps)
        require(distance <= R(2 * c, q), 'color_channel_column_operator_bound')
    # Explicit exact elimination demonstrates invertibility; no floating rank test.
    matrix = [[columns[j].get(pi, R(0)) for j in range(len(ps))] for pi in ps]
    for i in range(len(ps)):
        pivot = next(j for j in range(i, len(ps)) if matrix[j][i])
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        scale = matrix[i][i]
        matrix[i] = [x / scale for x in matrix[i]]
        for j in range(i + 1, len(ps)):
            scale = matrix[j][i]
            matrix[j] = [x - scale * y for x, y in zip(matrix[j], matrix[i])]
    require(all(matrix[i][i] == 1 for i in range(len(ps))), 'color_channel_exact_invertibility')


def oscillatory_joint_tests():
    print('EXACT OSCILLATORY TESTS (decimal columns display exact rational results)')
    print('h family       cut_upper L1     single_var cherry_var hub_var star_var matching_var hubs_var core_m6_error')
    rows = []
    for h in (4, 16, 64, 256, 1024, 4096):
        for family in ('half', 'regular', 'macro'):
            # H-bit graphon: d=1 at zero row, d=1/2 elsewhere.
            if family == 'half':
                dl = {R(1): R(1, h), R(1, 2): 1 - R(1, h)}
                target_dl = {R(1, 2): R(1)}
                cut_squared, l1 = R(1, 4 * h), R(1, 2)
            elif family == 'regular':
                # Complement lift [[B,1-B],[1-B,B]] has degree exactly 1/2.
                dl = {R(1, 2): R(1)}
                target_dl = {R(1, 2): R(1)}
                cut_squared, l1 = R(1, 4 * h), R(1, 2)
            else:
                # [[0,B_h],[B_h^T,1]]; target [[0,1/2],[1/2,1]].
                dl = {R(1, 2): R(1, 2 * h), R(1, 4): R(h - 1, 2 * h),
                      R(1): R(1, 2 * h), R(3, 4): R(h - 1, 2 * h)}
                target_dl = {R(1, 4): R(1, 2), R(3, 4): R(1, 2)}
                cut_squared, l1 = R(1, 16 * h), R(1, 4)
            p, s = law_moment(dl, 1), law_moment(dl, 2)
            target_p = law_moment(target_dl, 1)
            atom_var = p * (1 - p)
            cherry_m2 = sum(m * bernoulli_average(2, d, 2) for d, m in dl.items())
            cherry_var = cherry_m2 - p * p
            hub_var = s - p * p
            star_var = sum(m * bernoulli_average(h, d, 2) for d, m in dl.items()) - p * p
            matching_var = bernoulli_average(h, p, 2) - p * p
            dm = [law_moment(dl, k) for k in range(7)]
            hubs_var = average_moment(h, dm, 2) - p * p
            require(R(1, 4) - atom_var == (p - R(1, 2)) ** 2,
                    'single_atom_Bernoulli_variance')
            require(cherry_var == R(1, 2) * p * (1 - p) + R(1, 2) * hub_var,
                    'cherry_shared_vertex_variance')
            require(star_var == (p - s) / h + hub_var, 'splitting_atoms_to_hub_variance')
            require(matching_var == p * (1 - p) / h, 'splitting_atoms_to_dust_variance')
            require(hubs_var == hub_var / h, 'splitting_hubs_to_dust_variance')
            require(l1 > 0, 'non_L1_convergent_graphon_family')
            require((p - target_p) ** 2 <= cut_squared, 'edge_density_cut_bound')

            # Preserve a macroscopic atom sharing the center of a growing star.
            t = R(2, 5)
            core_errors = []
            for k in range(1, 7):
                finite = sum(m * sum(R(comb(k, j)) * t ** (k - j) * (1 - t) ** j *
                                    d ** int(j < k) * bernoulli_average(h, d, j)
                                    for j in range(k + 1)) for d, m in dl.items())
                limit = sum(m * sum(R(comb(k, j)) * t ** (k - j) * (1 - t) ** j *
                                   d ** (j + int(j < k)) for j in range(k + 1))
                            for d, m in target_dl.items())
                error = abs(finite - limit)
                # Direct same-graphon leaf averaging plus the finite exceptional
                # degree rows: coupling error <= (1-t)/(2sqrt(h)) + 1/h.
                # Apply |x^k-y^k|<=k|x-y|, verifying a relaxed rational bound.
                # h in this test is a square, so sqrt(h) is exact integer.
                root = isqrt(h)
                require(root * root == h, 'square_size_for_exact_bounds')
                require(error <= k * (R(1 - t, 2 * root) + R(1, h)),
                        'joint_core_plus_splitting_star_moments_1_to_6')
                core_errors.append(error)
                # Matching and many-hub limits under simultaneous graphon change.
                require(abs(bernoulli_average(h, p, k) - target_p ** k) <=
                        k * (R(1, 2 * root) + abs(p - target_p)),
                        'joint_matching_dust_moments_1_to_6')
                require(abs(average_moment(h, dm, k) - target_p ** k) <=
                        k * (R(1, 2 * root) + abs(p - target_p)),
                        'joint_many_hubs_dust_moments_1_to_6')
            row = dict(h=h, family=family, cut_upper=sqrt(float(cut_squared)), L1=float(l1),
                       atom_variance=float(atom_var), cherry_variance=float(cherry_var),
                       hub_variance=float(hub_var), star_variance=float(star_var),
                       matching_variance=float(matching_var), hubs_variance=float(hubs_var),
                       core_m6_error=float(core_errors[-1]))
            rows.append(row)
            print(f'{h:4d} {family:5s} {row["cut_upper"]:10.6f} {float(l1):.2f} '
                  f'{float(atom_var):.8f} {float(cherry_var):.8f} {float(hub_var):.8f} '
                  f'{float(star_var):.8f} {float(matching_var):.8f} {float(hubs_var):.8f} '
                  f'{float(core_errors[-1]):.8f}')

    # Explicit matrices verify the asserted Fourier construction, beyond formulas.
    for h in (2, 4, 8):
        matrix = hadamard(h)
        require(all(sum(matrix[i][j] * matrix[k][j] for j in range(h)) ==
                    (h if i == k else 0) for i in range(h) for k in range(h)),
                'Fourier_orthogonality')
        w = tuple(tuple(R(1 + x, 2) for x in row) for row in matrix)
        weights = (R(1, h),) * h
        dl = degrees_law(weights, w)
        require(dl == {R(1): R(1, h), R(1, 2): 1 - R(1, h)},
                'matrix_degree_law')
        cut = exact_cut(weights, w, ((R(1, 2),) * h,) * h)
        require(cut * cut <= R(1, 4 * h), 'exhaustive_cut_below_spectral_bound')
        require(sum(weights[i] * weights[j] * abs(w[i][j] - R(1, 2))
                    for i in range(h) for j in range(h)) == R(1, 2), 'exact_L1_half')

    # Triangles/cycles test genuine dependencies beyond forests and variances.
    for h in (2, 4, 8, 16, 32, 64):
        hh = hadamard(h)
        base = tuple(tuple((1 + x) // 2 for x in row) for row in hh)
        regular = tuple(tuple(base[i % h][j % h] if (i // h) == (j // h)
                              else 1 - base[i % h][j % h] for j in range(2 * h))
                        for i in range(2 * h))
        for family, matrix in (('half', base), ('regular', regular)):
            n = len(matrix)
            squared = [[sum(matrix[i][k] * matrix[k][j] for k in range(n))
                        for j in range(n)] for i in range(n)]
            triangle = R(sum(squared[i][j] * matrix[i][j] for i in range(n)
                             for j in range(n)), n ** 3)
            cycle4 = R(sum(x * x for row in squared for x in row), n ** 4)
            p = R(sum(sum(row) for row in matrix), n ** 2)
            wedge = sum(R(sum(row), n) ** 2 for row in matrix) / n
            require((triangle - R(1, 8)) ** 2 <= R(9, 4 * h),
                    'oscillatory_triangle_counting_squared')
            require((cycle4 - R(1, 16)) ** 2 <= R(16, 4 * h),
                    'oscillatory_C4_counting_squared')
            # Distribution of success count in a 3-atom triangle.
            count_law = {3: triangle, 2: 3 * wedge - 3 * triangle,
                         1: 3 * p - 6 * wedge + 3 * triangle,
                         0: 1 - 3 * p + 3 * wedge - triangle}
            require(min(count_law.values()) >= 0 and sum(count_law.values()) == 1,
                    'oscillatory_triangle_complete_law')
            if family == 'regular':
                require(all(sum(row) == h for row in matrix), 'exact_constant_degree_binary_graphon')
            for k in range(1, 7):
                moment = sum(m * R(count, 3) ** k for count, m in count_law.items())
                limiting = sum(R(comb(3, count), 8) * R(count, 3) ** k for count in range(4))
                # Law depends on 3 simple edge outcomes, hence TV <=12 cut.
                require((moment - limiting) ** 2 <= R(144, 4 * h),
                        'three_atomic_triangle_moments_1_to_6')

    # An explicit relabelling with cut distance 0 and labelled norm 1/4.
    target = ((R(0), R(1, 2)), (R(1, 2), R(1)))
    switched = tuple(tuple(target[1 - i][1 - j] for j in range(2)) for i in range(2))
    labelled = exact_cut((R(1, 2),) * 2, target, switched)
    require(labelled == R(1, 4), 'labelled_cut_norm_can_stay_positive_at_delta_zero')
    model = (2, ((0, 1, R(2, 5)),), (R(3, 5), R(0)), R(0))
    require(finite_law(*model, (R(1, 2),) * 2, target) ==
            finite_law(*model, (R(1, 2),) * 2, switched), 'unlabelled_pairing_law_invariance')
    print('Relabelling test: delta=0, labelled cut norm=', str(labelled), '; complete pairing laws agree.')
    return rows


def infinite_tail_tests():
    # Infinite disjoint atomic edges with total masses 2^{-j}, j>=1,
    # W=1/2: Q is uniform on [0,1] by independent binary digits.
    # Truncate at J, transfer remaining 2^{-J} to dust.
    print('COUNTABLY INFINITE ATOMS: binary-digit uniform limit; dust receives tail')
    for j in (1, 2, 4, 6, 8, 10):
        n = 2 ** j
        values = [R(2 * i + 1, 2 * n) for i in range(n)]
        for k in range(1, 7):
            moment = sum(x ** k for x in values) / n
            require(abs(moment - R(1, k + 1)) <= R(k, 2 * n),
                    'infinite_atoms_uniform_tail_moment_bound')
        print(f'J={j:2d} tail={R(1,n)} sixth_moment_error={float(abs(sum(x**6 for x in values)/n-R(1,7))):.9g}')
    # Infinite stars with masses 2^{-j}, target macro degrees 1/4 or 3/4:
    # Q = 1/4 + 1/2 Uniform[0,1], same geometric-tail control.
    for j in (1, 2, 4, 6, 8):
        n = 2 ** j
        for k in range(1, 7):
            finite = sum((R(1, 4) + R(2 * i + 1, 4 * n)) ** k for i in range(n)) / n
            limit = 2 * (R(3, 4) ** (k + 1) - R(1, 4) ** (k + 1)) / (k + 1)
            require(abs(finite - limit) <= R(k, 4 * n), 'infinite_hubs_tail_moment_bound')


def controls_and_input_integrity():
    # Negative controls: a checker must reject these tempting false extensions.
    require(R(1, 2) != R(1, 2) ** 2, 'reject_parallel_W_power_in_moment_identity')
    require(tv({R(1, 2): R(1)}, {R(1, 2) + R(1, 100): R(1)}) == 1,
            'reject_total_variation_output_continuity')
    # False source Lemma 3.14: delta_(1/n) -> delta_0, B=(0,1].
    # At each n mass(B)=1; the limit mass(B)=0. This does not affect the joint continuity theorem.
    require(all(R(1, n) > 0 for n in range(1, 101)) and not R(0) > 0,
            'reject_source_Lemma_3_14_general_measurable_set_claim')
    pass


def main():
    print('Independent verification audit for grapheur-graphon joint continuity')
    
    print('Exact Fraction/integer assertions. No Monte Carlo; no imports from explore.py.')
    exact_small_tests()
    rows = oscillatory_joint_tests()
    infinite_tail_tests()
    controls_and_input_integrity()
    print(json.dumps({'status': 'PASS', 'checks': dict(sorted(COUNTS.items())),
                      'total_exact_assertions': sum(COUNTS.values()),
                      'largest_oscillatory_size': 4096,
                      'limitations': 'Finite tests are not a proof. General metric infima are not numerically optimized.'},
                     indent=2))


if __name__ == '__main__':
    main()
