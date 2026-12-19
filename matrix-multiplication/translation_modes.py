"""Exact cyclic-kernel and clock–shift checks for n = 3, 4, 5."""

from itertools import product


P = 61


def table(n, entry):
    return [[entry(i, j) % P for j in range(n)] for i in range(n)]


def matmul(a, b):
    n = len(a)
    cols = list(zip(*b))
    return table(n, lambda i, j: sum(x * y for x, y in zip(a[i], cols[j])))


def direct_twist(a, b, phase):
    n = len(a)
    return table(n, lambda k, ell: sum(
        a[u][v] * b[(k - u) % n][(ell - v) % n] * phase(v * (k - u))
        for u, v in product(range(n), repeat=2)))


def transform_rows(rows, phase, inverse=False):
    n = len(rows)
    sign, scale = (-1, pow(n, -1, P)) if inverse else (1, 1)
    return table(n, lambda shift, j: scale * sum(
        rows[shift][v] * phase(sign * v * j) for v in range(n)))


def batched_twist(a, b, phase):
    n = len(a)
    left, right = transform_rows(a, phase), transform_rows(b, phase)
    result = table(n, lambda k, j: sum(
        left[(k - c) % n][(j + c) % n] * right[c][j] for c in range(n)))
    return transform_rows(result, phase, inverse=True)


def check(n):
    phases = [pow(2, i * (60 // n), P) for i in range(n)]
    assert len(set(phases)) == n and pow(phases[1], n, P) == 1

    def phase(k):
        return phases[k % n]

    modes = list(product(range(n), repeat=2))
    inv = pow(n, -1, P)
    zero = table(n, lambda x, y: 0)

    def kernel(r, s):
        return table(n, lambda x, y: inv * phase(r * x - s * y))

    def weyl(u, v):
        return table(n, lambda i, j: phase(v * j) if (i - j) % n == u else 0)

    kernels = {mode: kernel(*mode) for mode in modes}
    weyls = {mode: weyl(*mode) for mode in modes}
    for (r, s), (t, u) in product(modes, repeat=2):
        expected = kernels[r, u] if s == t else zero
        assert matmul(kernels[r, s], kernels[t, u]) == expected
        target = weyls[(r + t) % n, (s + u) % n]
        assert matmul(weyls[r, s], weyls[t, u]) == table(
            n, lambda i, j: phase(s * t) * target[i][j])

    def circulant(spectrum):
        return table(n, lambda x, y: sum(
            spectrum[r] * kernels[r, r][x][y] for r in range(n)))

    f = [2 * r + 1 for r in range(n)]
    g = [r * r + 3 for r in range(n)]
    assert matmul(circulant(f), circulant(g)) == circulant([v * w for v, w in zip(f, g)])

    # At tensor depth two, alpha and beta have equal total character.
    alpha, beta = (1, 0), (0, 1)
    assert [phase(sum(alpha) * x) for x in range(n)] == [
        phase(sum(beta) * x) for x in range(n)]
    assert phase(alpha[0]) != phase(beta[0])
    assert sum(phase((beta[0] - alpha[0]) * x + (beta[1] - alpha[1]) * y)
               for x, y in modes) % P == 0
    assert sum(phase((sum(beta) - sum(alpha)) * x) for x in range(n)) % P == n

    # Dense nonsymmetric inputs specified in matrix coordinates.
    a = table(n, lambda i, j: pow(2 + 2 * i + j, i + j + 1, P))
    b = table(n, lambda i, j: pow(3 + i + 3 * j, 2 * i + j + 1, P))
    expected = matmul(a, b)
    assert expected != matmul(b, a)

    def coefficients(matrix):
        diagonals = table(n, lambda shift, j: matrix[(j + shift) % n][j])
        return transform_rows(diagonals, phase, inverse=True)

    def synthesize(coeff):
        return table(n, lambda i, j: sum(
            coeff[k][v] * weyls[k, v][i][j] for k, v in modes))

    left, right = coefficients(a), coefficients(b)
    assert synthesize(left) == a and synthesize(right) == b
    result = direct_twist(left, right, phase)
    assert result == batched_twist(left, right, phase) == coefficients(expected)
    assert synthesize(result) == expected
    return n, len(modes) ** 2, len(modes) ** 2, n ** 4, n ** 3, 3 * n


if __name__ == "__main__":
    print("n  kernel_pairs  weyl_pairs  direct_twist_products  batched_products  DFTs")
    for size in (3, 4, 5):
        print(*check(size))
