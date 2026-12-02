#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

extern "C" {

// Exact Chebyshev-1 V-construction (top-cell filtration) 0D persistence hierarchical basin prominence.
// Processes equal-level batches simultaneously so multi-way saddles and plateaus are reflection-invariant,
// operates directly on raw float64 values (no [0, 1] rescaling), and emits both finite and essential bars.
//
// vals: length prod(dims) float64, NaN/Inf marks exterior cells.
// dims: [nx], [nx, ny], or [nx, ny, nz] for ndim in {1, 2, 3}.
// sign: +1 for sublevel minima prominence, -1 for superlevel maxima prominence.
// out_prom: length prod(dims) float64, overwritten with accumulated prominence (0 outside dying basins).
// out_bars_birth / out_bars_death: optional length max_bars arrays for finite + essential bars.
// Returns total count of bars written (finite + essential).
int compute_cubical_h0_prominence(
    const double* vals,
    int ndim,
    const int* dims,
    int sign,
    double* out_prom,
    double* out_bars_birth,
    double* out_bars_death,
    int max_bars
) {
    if (ndim < 1 || ndim > 3 || vals == nullptr || dims == nullptr || out_prom == nullptr) {
        return -1;
    }

    int64_t n_total = 1;
    for (int d = 0; d < ndim; ++d) {
        if (dims[d] <= 0) return -1;
        n_total *= dims[d];
    }
    for (int64_t i = 0; i < n_total; ++i) {
        out_prom[i] = 0.0;
    }

    std::vector<int32_t> grid_to_act(n_total, -1);
    std::vector<int64_t> act_to_grid;
    std::vector<double> f;
    act_to_grid.reserve(n_total);
    f.reserve(n_total);

    const double sgn = (sign >= 0) ? 1.0 : -1.0;
    for (int64_t i = 0; i < n_total; ++i) {
        double v = vals[i];
        if (std::isfinite(v)) {
            int32_t aid = static_cast<int32_t>(f.size());
            grid_to_act[i] = aid;
            act_to_grid.push_back(i);
            f.push_back(sgn * v);
        }
    }

    const int32_t n = static_cast<int32_t>(f.size());
    if (n == 0) return 0;

    std::vector<int32_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (f[a] != f[b]) return f[a] < f[b];
        return a < b;
    });

    std::vector<int32_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<int32_t> comp_size(n, 1);
    std::vector<int32_t> comp_creator(n);
    std::iota(comp_creator.begin(), comp_creator.end(), 0);
    std::vector<double> comp_birth = f;
    std::vector<std::vector<int32_t>> members(n);
    for (int32_t i = 0; i < n; ++i) {
        members[i].push_back(i);
    }
    std::vector<uint8_t> active(n, 0);
    std::vector<int32_t> aux_parent(n, -1);

    auto find = [&](int32_t x) -> int32_t {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };

    auto aux_find = [&](int32_t x) -> int32_t {
        while (aux_parent[x] != x) {
            aux_parent[x] = aux_parent[aux_parent[x]];
            x = aux_parent[x];
        }
        return x;
    };

    const int nx = dims[0];
    const int ny = (ndim >= 2) ? dims[1] : 1;
    const int nz = (ndim >= 3) ? dims[2] : 1;
    const int64_t s0 = static_cast<int64_t>(ny) * nz;
    const int64_t s1 = static_cast<int64_t>(nz);

    int bars_written = 0;
    std::vector<int32_t> roots;
    roots.reserve(27);
    std::vector<int32_t> batch_nodes;
    std::vector<std::pair<int32_t, int32_t>> grouped;

    auto kill_and_union = [&](const int32_t* cl_ptr, size_t cl_len, double h) {
        if (cl_len <= 1) return;
        int32_t r0 = cl_ptr[0];
        for (size_t ri = 1; ri < cl_len; ++ri) {
            const int32_t rc = cl_ptr[ri];
            if (comp_birth[rc] < comp_birth[r0] ||
                (comp_birth[rc] == comp_birth[r0] && comp_creator[rc] < comp_creator[r0])) {
                r0 = rc;
            }
        }
        const double surv_birth = comp_birth[r0];
        const int32_t surv_creator = comp_creator[r0];
        int32_t cur_root = r0;

        for (size_t ri = 0; ri < cl_len; ++ri) {
            const int32_t r = cl_ptr[ri];
            if (r == r0) continue;
            const double death = h - comp_birth[r];
            if (death > 0.0) {
                if (out_bars_birth != nullptr && out_bars_death != nullptr && bars_written < max_bars) {
                    out_bars_birth[bars_written] = comp_birth[r];
                    out_bars_death[bars_written] = h;
                }
                bars_written++;
                for (int32_t mx : members[r]) {
                    const double p_mx = h - f[mx];
                    if (p_mx > 0.0) {
                        out_prom[act_to_grid[mx]] += p_mx;
                    }
                }
            }
            if (comp_size[cur_root] < comp_size[r]) {
                members[r].insert(members[r].end(), members[cur_root].begin(), members[cur_root].end());
                std::vector<int32_t>().swap(members[cur_root]);
                parent[cur_root] = r;
                comp_size[r] += comp_size[cur_root];
                cur_root = r;
            } else {
                members[cur_root].insert(members[cur_root].end(), members[r].begin(), members[r].end());
                std::vector<int32_t>().swap(members[r]);
                parent[r] = cur_root;
                comp_size[cur_root] += comp_size[r];
            }
            comp_birth[cur_root] = surv_birth;
            comp_creator[cur_root] = surv_creator;
        }
    };

    auto collect_active_neighbor_roots = [&](int32_t u, auto&& fn) {
        const int64_t g = act_to_grid[u];
        int gx = 0, gy = 0, gz = 0;
        if (ndim == 1) {
            gx = static_cast<int>(g);
        } else if (ndim == 2) {
            gx = static_cast<int>(g / ny);
            gy = static_cast<int>(g % ny);
        } else {
            gx = static_cast<int>(g / s0);
            const int64_t rem = g % s0;
            gy = static_cast<int>(rem / s1);
            gz = static_cast<int>(rem % s1);
        }
        const int dx_lo = std::max(-1, -gx), dx_hi = std::min(1, nx - 1 - gx);
        const int dy_lo = (ndim >= 2) ? std::max(-1, -gy) : 0;
        const int dy_hi = (ndim >= 2) ? std::min(1, ny - 1 - gy) : 0;
        const int dz_lo = (ndim >= 3) ? std::max(-1, -gz) : 0;
        const int dz_hi = (ndim >= 3) ? std::min(1, nz - 1 - gz) : 0;
        for (int dx = dx_lo; dx <= dx_hi; ++dx) {
            for (int dy = dy_lo; dy <= dy_hi; ++dy) {
                for (int dz = dz_lo; dz <= dz_hi; ++dz) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    int64_t ng = 0;
                    if (ndim == 1) {
                        ng = static_cast<int64_t>(gx + dx);
                    } else if (ndim == 2) {
                        ng = static_cast<int64_t>(gx + dx) * ny + (gy + dy);
                    } else {
                        ng = static_cast<int64_t>(gx + dx) * s0 +
                             static_cast<int64_t>(gy + dy) * s1 +
                             (gz + dz);
                    }
                    const int32_t v = grid_to_act[ng];
                    if (v < 0 || !active[v]) continue;
                    fn(find(v));
                }
            }
        }
    };

    int32_t pos = 0;
    while (pos < n) {
        const double h = f[order[pos]];
        int32_t end = pos + 1;
        while (end < n && f[order[end]] == h) {
            ++end;
        }

        if (end - pos == 1) {
            const int32_t u = order[pos];
            active[u] = 1;
            roots.clear();
            roots.push_back(u);
            collect_active_neighbor_roots(u, [&](int32_t rv) {
                if (std::find(roots.begin(), roots.end(), rv) == roots.end()) {
                    roots.push_back(rv);
                }
            });
            kill_and_union(roots.data(), roots.size(), h);
        } else {
            batch_nodes.clear();
            for (int32_t bi = pos; bi < end; ++bi) {
                const int32_t u = order[bi];
                active[u] = 1;
                aux_parent[u] = u;
                batch_nodes.push_back(u);
            }
            for (int32_t bi = pos; bi < end; ++bi) {
                const int32_t u = order[bi];
                collect_active_neighbor_roots(u, [&](int32_t rv) {
                    if (aux_parent[rv] < 0) {
                        aux_parent[rv] = rv;
                        batch_nodes.push_back(rv);
                    }
                    const int32_t au = aux_find(u);
                    const int32_t av = aux_find(rv);
                    if (au != av) {
                        aux_parent[av] = au;
                    }
                });
            }
            grouped.clear();
            grouped.reserve(batch_nodes.size());
            for (int32_t x : batch_nodes) {
                grouped.emplace_back(aux_find(x), x);
            }
            std::sort(grouped.begin(), grouped.end());
            for (int32_t x : batch_nodes) {
                aux_parent[x] = -1;
            }
            size_t gi = 0;
            std::vector<int32_t> cl_buf;
            while (gi < grouped.size()) {
                const int32_t cid = grouped[gi].first;
                cl_buf.clear();
                while (gi < grouped.size() && grouped[gi].first == cid) {
                    cl_buf.push_back(grouped[gi].second);
                    ++gi;
                }
                kill_and_union(cl_buf.data(), cl_buf.size(), h);
            }
        }
        pos = end;
    }

    const double pos_inf = std::numeric_limits<double>::infinity();
    for (int32_t u = 0; u < n; ++u) {
        if (parent[u] == u) {
            if (out_bars_birth != nullptr && out_bars_death != nullptr && bars_written < max_bars) {
                out_bars_birth[bars_written] = comp_birth[u];
                out_bars_death[bars_written] = pos_inf;
            }
            bars_written++;
        }
    }

    return bars_written;
}

}  // extern "C"
