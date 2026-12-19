"""Certify both uniform orientations of the 16×16 rotated Lille circuit."""
import catalogue
from curve_corrections import check_curve, compile_orbits
from orbit_match import orbit_relations, right_forms
from shared_leaves import verify
from square_orientation import basis_relations, square


def transpose(entries, n):
    return tuple(entries[j*n+i] for i in range(n) for j in range(n))


def certify(outer, transposed):
    if transposed:
        # In trace convention reflect all three slots and reverse the inputs.
        # The right-side compiler now eliminates squares of the original left.
        outer = [(transpose(y, 4), transpose(x, 4), transpose(z, 4))
                 for x, y, z in outer]
    catalogue.verify(4, outer)
    forms = right_forms(outer)
    basis = basis_relations((i, square(f)) for i, f in forms.items())
    rank = sum(i in row for i, row in basis.items())
    relations = orbit_relations(outer)
    if len(forms) != 48 or rank != 46:
        raise ValueError("expected a two-dimensional space of square relations")
    if (len(relations) != 2 or any(len(r) != 8 for r in relations)
            or not set(relations[0]).isdisjoint(relations[1])):
        raise ValueError("expected two disjoint eight-line orbit relations")

    gates, outputs, initial = compile_orbits(outer, 4, 4, relations)
    if transposed:
        # Feed (Bᵀ, Aᵀ) to the reflected circuit and transpose its output.
        # This restores the outer blocks and flips each inner product only.
        variables = transpose(range(256, 512), 16) + transpose(range(256), 16)
        gates = [tuple(tuple((variables[i], c) for i, c in form) for form in gate)
                 for gate in gates]
        outputs = transpose(outputs, 16)

    used = {i for row in outputs for i, c in row.items() if c}
    if initial != 48*46 or len(gates) != 2196 or used != set(range(len(gates))):
        raise ValueError("unexpected product count after orbit substitution")
    sides = [{i//256 for form in gate for i, _ in form} for gate in gates]
    if sides.count({0} if transposed else {1}) != 6*rank or sides.count({0, 1}) != 48*40:
        raise ValueError("incorrect orientation or number of pure corrections")
    verify(16, gates, outputs)
    label = "transposed (left)" if transposed else "direct (right)"
    print(f"{label}: square rank {rank}, supports {[sorted(r) for r in relations]}")
    print(f"{initial} -> {len(gates)} products, all {len(outputs)} outputs verified exactly.")


if __name__ == "__main__":
    check_curve()
    rotated = [(v, w, u) for u, v, w in catalogue.load_scheme(4)]
    for transposed in (False, True):
        certify(rotated, transposed)
