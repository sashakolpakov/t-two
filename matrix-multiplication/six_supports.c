/* Stream all normalized eight-row supports passing necessary conditions
 * for cancellation by coordinate permutations. See paired-six.md.
 * No input and no dynamic storage. Compile with a C99 compiler.
 */
#include <stdio.h>
#include <stdlib.h>

enum { FULL = 63, CHOICES = 90, N = 8, MAX_EXTRA = 40 };
typedef struct { int v[3]; } Triple;
static Triple candidates[CHOICES], row[N], extra[MAX_EXTRA];
static int code[N], signature[MAX_EXTRA], pop[64];
static long long total[MAX_EXTRA+1], kept[MAX_EXTRA+1];

/* For each pair of coordinates omitted by one selected slot, record the
 * two projections' overlaps with their own diagonal rows. A relabeling
 * preserves all nine integers. Requiring these is only a filter.
 */
static int type(Triple x) {
    int result = 0;
    for (int s = 0; s < 3; ++s) {
        int a = row[x.v[s]].v[s];
        int b = row[x.v[(s+1)%3]].v[s];
        int c = row[x.v[(s+2)%3]].v[s];
        result = result * 27 + pop[a & b] + 3*pop[a & c] + 9*pop[a & b & c];
    }
    return result;
}

/* XOR with a common word fixes word zero on the first row. */
static int cube(int n, int used, int count) {
    if (n < N) {
        for (int i = 0; i < N; ++i) {
            if (used & (1 << i)) continue;
            code[n] = i;
            if (cube(n+1, used | (1 << i), count)) return 1;
        }
        return 0;
    }
    for (int i = 0; i < count; ++i) {
        const int *x = extra[i].v;
        int ok = 0;
        for (int j = 0; j < count; ++j) {
            const int *y = extra[j].v;
            if (signature[i] == signature[j] &&
                (code[x[0]] ^ code[y[0]]) == 1 &&
                (code[x[1]] ^ code[y[1]]) == 2 &&
                (code[x[2]] ^ code[y[2]]) == 4) {
                ok = 1;
                break;
            }
        }
        if (!ok) return 0;
    }
    return 1;
}

static void check(int count) {
    ++total[count];
    if (count % 2) return;
    int degree[3][N] = {{0}};
    for (int i = 0; i < count; ++i)
        for (int s = 0; s < 3; ++s)
            ++degree[s][extra[i].v[s]];
    for (int s = 0; s < 3; ++s) {
        unsigned odd = 0;
        for (int i = 0; i < N; ++i) {
            /* There are six possible completions, one diagonal. */
            if (degree[s][i] > 5) abort();
            odd ^= 1u << degree[s][i];
        }
        if (odd) return;
    }
    for (int i = 0; i < count; ++i) signature[i] = type(extra[i]);
    for (int i = 0; i < count; ++i) {
        int same = 0, possible = 0;
        for (int j = 0; j < count; ++j) {
            if (signature[i] != signature[j]) continue;
            ++same;
            const int *x = extra[i].v, *y = extra[j].v;
            if (x[0] != y[0] && x[1] != y[1] && x[2] != y[2]) possible = 1;
        }
        if (same % 2 || !possible) return;
    }
    if (!cube(1, 1, count)) return;
    ++kept[count];
    for (int i = 0; i < N; ++i)
        printf("%d %d %d ", row[i].v[0], row[i].v[1], row[i].v[2]);
    printf("%d\n", count);
}

static void append(int *count, int x, int y, int z) {
    if (*count >= MAX_EXTRA) abort();
    extra[(*count)++] = (Triple){{x, y, z}};
}

static void visit(int n, int start, int count) {
    if (n == N) {
        check(count);
        return;
    }
    for (int p = start; p <= CHOICES-(N-n); ++p) {
        const int *y = candidates[p].v;
        int valid = 1;
        for (int i = 0; i < n; ++i) {
            const int *a = row[i].v;
            if (a[0] == y[0] || a[1] == y[1] || a[2] == y[2]) {
                valid = 0;
                break;
            }
        }
        if (!valid) continue;
        row[n] = candidates[p];
        int h = count;
        /* Two indices on a disjoint triple determine the remaining mask.
         * Off-diagonal triples therefore use three distinct rows.
         */
        for (int i = 0; i < n; ++i) {
            const int *a = row[i].v;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                const int *b = row[j].v;
                if ((y[0] | a[1] | b[2]) == FULL) append(&h, n, i, j);
                if ((a[0] | y[1] | b[2]) == FULL) append(&h, i, n, j);
                if ((a[0] | b[1] | y[2]) == FULL) append(&h, i, j, n);
            }
        }
        visit(n+1, p+1, h);
    }
}

int main(void) {
    int count = 0;
    for (int i = 1; i <= FULL; ++i) pop[i] = pop[i/2] + i%2;
    for (int a = 0; a <= FULL; ++a) {
        if (pop[a] != 2) continue;
        for (int b = 0; b <= FULL; ++b) {
            if (pop[b] != 2 || (a & b)) continue;
            if (count >= CHOICES) abort();
            candidates[count++] = (Triple){{a, b, FULL ^ a ^ b}};
        }
    }
    if (count != CHOICES) abort();
    row[0] = candidates[0];
    visit(1, 1, 0);
    long long all = 0, pass = 0;
    for (int i = 0; i <= MAX_EXTRA; ++i) {
        all += total[i];
        pass += kept[i];
    }
    printf("total %lld %lld\n", all, pass);
    return ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
