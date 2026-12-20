"""Group equal products using zero-filled short batches.

The positive prices include all linear maps internal to each batch.
They are additive. Charge the outer maps separately.
"""
from collections import Counter
from itertools import product


class Groups:
    """Compute a prefix. A repeated difference proves an exact tail."""
    def __init__(self, single, grids):
        if single <= 0:
            raise ValueError("expected a positive price")
        self.steps = [(1, single)]
        self.p, self.price = 1, single
        for p, cost in grids:
            if p <= 1 or cost <= 0:
                raise ValueError("invalid batch")
            if cost < p*single:
                self.steps.append((p, cost))
                if self.price*p > cost*self.p:
                    self.p, self.price = p, cost
        self.size = max(p for p, _ in self.steps)
        self.values = [0]
        self.trace = [0]
        self.run = 0
        self.closed = self.p == 1

    def _reduce(self, r):
        """Return a tabulated remainder and a number of cheapest full groups."""
        if r < 0:
            raise ValueError("negative product count")
        values = self.values
        while not self.closed and len(values) <= r:
            i = len(values)
            best = values[-1]+self.steps[0][1]
            group = 1
            for p, cost in self.steps[1:]:
                candidate = cost+(values[i-p] if i > p else 0)
                if candidate < best:
                    best, group = candidate, p
            values.append(best)
            self.trace.append(group)
            if i >= self.p and best == values[i-self.p]+self.price:
                self.run += 1
                self.closed = self.run == self.size
            else:
                self.run = 0
        if r < len(values):
            return r, 0
        k = (r-len(values))//self.p+1
        return r-k*self.p, k

    def bill(self, r):
        left, full = self._reduce(r)
        return self.values[left]+full*self.price

    def plan(self, r):
        left, full = self._reduce(r)
        counts = Counter()
        if full:
            counts[self.p] = full
        while left > 0:
            p = self.trace[left]
            counts[p] += 1
            left -= p
        cost = sum(counts[p]*price for p, price in self.steps)
        if cost != self.bill(r) or sum(p*k for p, k in counts.items()) < r:
            raise ArithmeticError("invalid grouping")
        return sorted(counts.items())


def check():
    """Compare the accelerated search with direct exact-capacity minimization."""
    for charges in product(*[(1, p*7-1, p*7, p*7+3) for p in (12, 14, 23, 24)]):
        options = [(1, 7), *zip((12, 14, 23, 24), charges)]
        groups = Groups(7, options[1:])
        # With positive costs the optimum can overshoot by at most 23.
        dp = [0]
        for i in range(1, 1025+23):
            dp.append(min(cost+dp[i-p] for p, cost in options if p <= i))
        for r in (0, 1, 12, 14, 23, 24, 48, 93, *range(1024, -1, -1)):
            if groups.bill(r) != min(dp[r:r+24]):
                raise ArithmeticError((charges, r))
        for r in (0, 1, 11, 47, 93, 1023, 14180, 10**12):
            groups.plan(r)
    print("256 price sets agree at every rank through 1024")


if __name__ == "__main__":
    check()
