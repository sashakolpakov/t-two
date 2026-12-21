"""Compare compact and original wide shaders without running Metal.

Run python3 -B check_compact_wide.py. A token represents a complete k by k
cut value. The lane expressions, register leaf, non-cut references and
arithmetic must match the original program. Replay physical writes and
reads in dispatch order without consulting the allocator's lifetimes.
"""
from itertools import product
import re

import compact_wide
import wide_metal


CUT = {"ca", "cb", "cc"}
POINTER = re.compile(r"device (const )?float \*(\w+)")
ACCESS = re.compile(r"\b(\w+)\[([ij])\+(\d+)u\]")


def kernels(source):
    """Keep everything through the optional register leaf byte-for-byte."""
    prefix, marker, maps = source.partition("kernel void front0(")
    assert marker
    result = {}
    for kernel in (marker + maps).split("kernel void ")[1:]:
        name, params = kernel.split("(", 1)
        args, body = params.split("uint i [[thread_position_in_grid]]) {", 1)
        assert name not in result and body.endswith("}\n") and args.rstrip().endswith(",")
        ptrs = []
        for arg in args.rstrip().removesuffix(",").split(","):
            match = POINTER.fullmatch(arg.strip())
            assert match, (name, arg)
            ptrs.append((match[2], bool(match[1])))
        result[name] = ptrs, body
    return prefix, result


def references(original, revised):
    """Match text between accesses, including assignment versus +=."""
    a = b = 0
    for old, new in zip(ACCESS.finditer(original), ACCESS.finditer(revised), strict=True):
        assert original[a:old.start()] == revised[b:new.start()]
        assert old[2] == new[2]
        a, b = old.end(), new.end()
        yield old[1], int(old[3]), new[1], int(new[3]), original.startswith("+=", a)
    assert original[a:] == revised[b:]


def check(d, k, reg, candidate):
    if not __debug__:
        raise RuntimeError("enable assertions")
    original, commands, scratch, expected = wide_metal.build(d, k, reg)
    source, plan, space, stats = candidate
    assert stats == expected and set(space) == set(scratch) == CUT | {"x", "y"}
    area = k*k
    cap = max(expected["batches"])
    assert all(type(n) is int and n > 0 and n % (4*area) == 0 for n in space.values())
    assert all(space[key] == scratch[key] == 4*area*cap for key in ("x", "y"))
    slots = {key: n//(4*area) for key, n in space.items()}
    slots["out"] = 4*d*d
    head, before = kernels(original)
    prefix, after = kernels(source)
    assert head == prefix and list(before) == list(after)

    contents = {}  # Physical slot -> logical value most recently stored.
    lifetime = {}  # Logical value -> first write and last use, by command.
    accumulations = {}
    visited = set()
    for step, (old, new) in enumerate(zip(commands, plan, strict=True)):
        name = old.get("name")
        if name in (None, "leaf"):
            assert old == new and old["buffers"] == ["x", "y", "out"]
            continue
        assert old | {"buffers": new["buffers"]} == new
        assert name not in visited and old["threads"] == area
        visited.add(name)
        old_args, old_body = before[name]
        args, body = after[name]
        assert old_args == [("x", True), ("y", False)]
        assert [arg for arg, _ in args] == new["buffers"]
        assert len(dict(args)) == len(args)
        reads, writes, written = [], [], set()
        for side, off, buf, pos, add in references(old_body, body):
            assert side in ("x", "y")
            read = side == "x"
            logical = old["buffers"][0 if read else 1]
            (reads if read else writes).append((buf, read))
            if logical not in CUT:
                assert (buf, pos) == (logical, off)
                continue

            assert off % area == pos % area == 0
            value = logical, off//area
            address = buf, pos//area
            assert value[1] < expected["live"]
            assert buf in CUT | {"out"} and address[1] < slots[buf]
            # The leaf overwrites the leading output slots. Finish writes
            # all of out with a different lane permutation from cut loads.
            assert buf != "out" or (address[1] >= cap and logical != "cc")
            if read or add:
                assert contents.get(address) == value, (name, address, value, contents.get(address))
                lifetime[value][1] = step
            else:
                assert value not in lifetime
                lifetime[value] = [step, step]
            if not read:
                assert address not in written
                written.add(address)
                contents[address] = value
                if logical == "cc":
                    assert name.startswith("adj")
                    accumulations.setdefault(step, set()).add(value)
        assert list(dict.fromkeys(reads + writes)) == args, name
    assert visited == before.keys()
    assert set(lifetime) == set(product(CUT, range(expected["live"])))
    assert all(start < end for start, end in lifetime.values())

    # Every simultaneously live value needs a distinct slot when leaf
    # buffers and the leading output slots are reserved for the whole run.
    peak = max(sum(a <= step <= b for a, b in lifetime.values()) for step in range(len(plan)))
    assert peak == sum(slots[key] for key in CUT) + slots["out"] - cap
    # Even allowing permutations that preserve the summand order on
    # every output wire, the first peak occurs in a forced prefix.
    edges = {j:{i for i in accumulations if i<j and accumulations[i] & outputs}
             for j,outputs in accumulations.items()}
    remaining = set(edges)
    forced = []
    while remaining:
        next_steps = [j for j in remaining if not remaining & edges[j]]
        assert next_steps
        if len(next_steps)>1:
            break
        step = next_steps[0]
        forced.append(step)
        remaining.remove(step)
    assert len(edges) == len(expected["batches"])
    assert forced == sorted(edges)[:{9:18,10:20}[d]]
    occupants = [sum(a<=step<=b for a,b in lifetime.values()) for step in forced]
    assert occupants.index(peak) == {9:6,10:12}[d]
    return dict(peak_cut=peak, forced=len(forced),
                original_bytes=12*(2*d*k)**2 + sum(scratch.values()),
                compact_bytes=12*(2*d*k)**2 + sum(space.values()))


def verify(d, k, reg):
    return check(d, k, reg, compact_wide.build(d, k, reg))


if __name__ == "__main__":
    for d, k, reg in product((9, 10), (64, 512), (False, True)):
        print(2*d, k, "register" if reg else "MPS", verify(d, k, reg))
