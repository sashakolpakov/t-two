"""Verify translated, alternating-section formulas for complex matrix products."""
from collections import Counter

from commutative import scheme, verify


def translate(point, step, n, klein):
    return point ^ step if klein else (point + step) % n


def compile_trace(n, origin, klein=False):
    """Build the scalar gates by following the translated, punctured trace."""
    size = n * n
    gates = []
    gate_ids = {}
    outputs = [dict() for _ in range(size)]

    def form(positive, negative=()):
        coeffs = [0] * (2 * size)
        for variable in positive:
            coeffs[variable] += 1
        for variable in negative:
            coeffs[variable] -= 1
        return tuple(coeffs)

    def use_product(output, left, right, weight):
        key = tuple(sorted((left, right)))
        if key not in gate_ids:
            gate_ids[key] = len(gates)
            gates.append(key)
        index = gate_ids[key]
        output[index] = output.get(index, 0) + weight

    for label in range(n):
        j = translate(origin, label, n, klein)
        for i in range(n):
            ij = n*i + j
            output = outputs[ij]
            subtract = []
            for step in range(1, n):
                k = translate(j, step, n, klein)
                ik = n*i + k
                bjk, bkj = size + n*j + k, size + n*k + j
                use_product(output, form((ij, bkj)), form((ik, bjk)), 1)
                use_product(output, form((bkj,)), form((bjk,)), -1)
                subtract.extend((ik, bjk))
            use_product(output, form((ij,)), form((size + n*j + j,), subtract), 1)
    return gates, outputs


def signed_gates(circuit):
    """Include every input coefficient and every signed output coefficient."""
    gates, outputs = circuit
    return Counter((tuple(sorted(pair)), tuple(output.get(index, 0) for output in outputs))
                   for index, pair in enumerate(gates))


def check_determinants(a, b, klein):
    """Evaluate the unsimplified two-point determinants on one integer fixture."""
    n = len(a)
    labels = [j*j + j + 1 for j in range(n)]

    def determinant(section, p, q):
        forward, reverse = section(p, q), section(q, p)
        return forward * (labels[q] * reverse) - (labels[p] * forward) * reverse

    def normalized(section, p, q):
        value = determinant(section, p, q)
        assert determinant(section, q, p) == -value
        quotient, remainder = divmod(value, labels[q] - labels[p])
        assert remainder == 0
        return quotient

    def pure(p, q):
        return b[q][p]

    for i, row in enumerate(a):
        def mixed(p, q):
            return row[p] + b[q][p]

        for j in range(n):
            assert determinant(mixed, j, j) == determinant(pure, j, j) == 0
            value = row[j] * b[j][j]
            subtraction = 0
            for step in range(1, n):
                k = translate(j, step, n, klein)
                value += normalized(mixed, j, k) - normalized(pure, j, k)
                subtraction += row[k] + b[j][k]
            value -= row[j] * subtraction
            assert value == sum(a[i][k] * b[k][j] for k in range(n))


def check_origins(a, b, klein, circuit):
    """Change the origins of the middle and output grids independently."""
    n = len(a)
    gates, outputs = circuit
    for middle_origin in range(n):
        middle = [translate(middle_origin, j, n, klein) for j in range(n)]
        for outer_origin in range(n):
            outer = [translate(outer_origin, j, n, klein) for j in range(n)]
            entries = [row[k] for row in a for k in middle]
            entries.extend(b[k][j] for k in middle for j in outer)

            def evaluate(form):
                return sum(weight * value for weight, value in zip(form, entries))

            values = [evaluate(left) * evaluate(right) for left, right in gates]
            for position, output in enumerate(outputs):
                i, j = divmod(position, n)
                expected = sum(a[i][k] * b[k][outer[j]] for k in range(n))
                assert sum(weight * values[g] for g, weight in output.items()) == expected


def main():
    for n, klein in ((3, False), (4, False), (4, True), (5, False)):
        reference = signed_gates(scheme(n))
        for origin in range(n):
            circuit = compile_trace(n, origin, klein)
            verify(n, *circuit)
            assert signed_gates(circuit) == reference
        a = [[3*i - j*j + i*j for j in range(n)] for i in range(n)]
        b = [[2*i + j*j - 3*i*j + 1 for j in range(n)] for i in range(n)]
        check_determinants(a, b, klein)
        check_origins(a, b, klein, circuit)
        action = "Klein four" if klein else f"cyclic {n}"
        print(f"{action}: {len(reference)} distinct products, {n*n} exact outputs, "
              f"signed gates verified, {n*n} pairs of grid origins checked")


if __name__ == "__main__":
    main()
