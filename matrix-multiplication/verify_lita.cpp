// Verify a rational matrix multiplication tensor after differencing both
// indices of each linear form. Accumulate one slice in exact signed integers.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <iostream>
#include <stdexcept>
#include <vector>

using Wide = __int128;
struct Entry { int index; int64_t value; };
using Rows = std::vector<std::vector<Entry>>;

int64_t read_word() {
    int64_t value;
    if (!std::cin.read(reinterpret_cast<char*>(&value), sizeof(value)))
        throw std::runtime_error("truncated coefficient table");
    return value;
}

Rows read_axis(int rank, int n, bool transpose) {
    int dim = n*n;
    Rows rows(rank);
    for (auto &row : rows) {
        auto count = read_word();
        if (count <= 0 || count > dim) throw std::runtime_error("invalid row length");
        std::vector<int64_t> values(dim);
        for (int t = 0; t < count; ++t) {
            auto index = read_word();
            auto value = read_word();
            if (index < 0 || index >= dim || !value || values[index] ||
                value <= -(1LL << 35) || value >= (1LL << 35))
                throw std::runtime_error("invalid scaled coefficient");
            values[index] = value;
        }
        // Apply D X D^T. D takes consecutive differences within each half.
        // Flip the output into trace order before using the same convention.
        auto get = [&](int i, int j) { return values[transpose ? j*n+i : i*n+j]; };
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                int64_t v = get(i,j);
                if (i % (n/2)) v -= get(i-1,j);
                if (j % (n/2)) v -= get(i,j-1);
                if ((i % (n/2)) && (j % (n/2))) v += get(i-1,j-1);
                if (v) row.push_back({i*n+j, v});
            }
        }
    }
    return rows;
}

// Independence of all distinct projective squares except the last.
// Columns are representatives, rows are monomial positions (p,q).
// Any maximal minor nonzero modulo this prime is nonzero over Q.
void independent_squares(const Rows& axis, int dim) {
    constexpr int prime = 65521;
    int count = 13462;
    std::vector<int> reps(count);
    for (int i = 0; i < count; ++i) {
        auto r = read_word();
        if (r < 0 || r >= int(axis.size())-1 || (i && r <= reps[i-1]))
            throw std::runtime_error("invalid representative index");
        reps[i] = int(r);
    }
    std::stable_sort(reps.begin(), reps.end(), [&](int i, int j) {
        return axis[i].size() < axis[j].size();
    });
    Rows support(dim), pivots(count);
    std::vector<int> frequency(dim*dim);
    for (int i = 0; i < count; ++i) {
        const auto& v = axis[reps[i]];
        for (auto [p, a] : v) {
            support[p].push_back({i, (a%prime+prime)%prime});
            for (auto [q, b] : v) if (q >= p) ++frequency[p*dim+q];
        }
    }
    std::vector<int> inv(prime);
    inv[1] = 1;
    for (int i = 2; i < prime; ++i)
        inv[i] = prime - int(int64_t(prime/i)*inv[prime%i]%prime);

    // Sparse equations first. An empty normalized tail is still a pivot.
    std::vector<int64_t> residual(count);
    std::vector<bool> used(count);
    int rank = 0;
    auto insert = [&](const std::vector<Entry>& eq) {
        for (auto [i,a] : eq) residual[i] = a;
        int last = eq.back().index;
        for (int i = eq.front().index; i <= last; ++i) {
            auto z = residual[i]%prime;
            residual[i] = 0;
            if (!z) continue;
            if (used[i]) {
                // Each position receives at most count additions below prime^2.
                for (auto [j,b] : pivots[i]) {
                    residual[j] += (prime-z)*b;
                    last = std::max(j, last);
                }
            } else {
                for (int j = i+1; j <= last; ++j) {
                    auto b = residual[j]%prime;
                    residual[j] = 0;
                    if (b) pivots[i].push_back({j,b*inv[z]%prime});
                }
                used[i] = true;
                ++rank;
                break;
            }
        }
    };
    std::vector<int> order(dim);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) {
        return support[i].size() < support[j].size();
    });
    for (int limit = 10; limit <= 2560; limit *= 2) {
        for (int p : order) {
            Rows slice(dim);
            for (auto [i,a] : support[p]) {
                for (auto [q,b] : axis[reps[i]]) {
                    int degree = frequency[p*dim+q];
                    if (q >= p && degree <= limit && (limit == 10 || degree > limit/2))
                        slice[q].push_back({i, a*((b%prime+prime)%prime)%prime});
                }
            }
            for (const auto& eq : slice) {
                if (!eq.empty()) insert(eq);
                if (rank == count) {
                    std::cout << rank << " independent squares mod " << prime << ".\n";
                    return;
                }
            }
        }
    }
    throw std::runtime_error("square rank certificate incomplete");
}

void verify() {
    auto n = read_word(), rank = read_word(), scale = read_word();
    if (n != 32 || rank != 14180 || scale < 1 || scale >= (1<<30))
        throw std::runtime_error("invalid header");
    int dim = n*n;
    Rows u = read_axis(rank, n, false), v = read_axis(rank, n, false);
    Rows w = read_axis(rank, n, true);
    independent_squares(u, dim);
    independent_squares(v, dim);
    if (std::cin.peek() != EOF) throw std::runtime_error("unexpected trailing bytes");
    Rows terms(dim), gram(n);
    for (int t = 0; t < rank; ++t)
        for (auto a : u[t]) terms[a.index].push_back({t, a.value});

    // G = D D^T is tridiagonal on each half.
    for (int i = 0; i < n; ++i) {
        gram[i].push_back({i, i % (n/2) ? 2 : 1});
        if (i % (n/2)) gram[i].push_back({i-1,-1});
        if ((i+1) % (n/2)) gram[i].push_back({i+1,-1});
    }

    // Each differenced coefficient has magnitude below 2^37, and each
    // coordinate receives fewer than 2^14 terms. Signed 128 bits suffice.
    std::vector<Wide> slice(dim*dim);
    const Wide unit = Wide(scale)*scale*scale;
    uint64_t operations = 0;
    for (int a = 0; a < dim; ++a) {
        for (auto [t, x] : terms[a]) {
            for (auto [b,y] : v[t]) {
                auto row = slice.data() + b*dim;
                Wide xy = Wide(x)*y;
                for (auto [c,z] : w[t]) row[c] += xy*z;
                operations += w[t].size();
            }
        }
        // Compare with G[j,p] G[q,r] G[s,i] for A_ij B_pq C_rs.
        for (auto [p, x] : gram[a%n])
            for (int q = 0; q < n; ++q)
                for (auto [r, y] : gram[q])
                    for (auto [s, z] : gram[a/n])
                        slice[(p*n+q)*dim + r*n+s] -= unit*x*y*z;
        for (auto value : slice)
            if (value) throw std::runtime_error("tensor coefficient mismatch in slice " +
                                                std::to_string(a));
        // The zero residual is already the next slice's initial state.
    }
    std::cout << "All " << uint64_t(dim)*dim*dim << " coefficients agree, "
              << operations << " nonzero contributions.\n";
}

int main() {
    try { verify(); }
    catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
