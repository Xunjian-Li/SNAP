// ==============================
// file: deps/repbh_api.cpp
// ==============================
#include "repbh_api.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace {

struct BHNode {
    double cx = 0.0;
    double cy = 0.0;
    double hw = 0.0;
    double mass = 0.0;
    double comx = 0.0;
    double comy = 0.0;

    int begin = 0;
    int end = 0;
    int child[4] = {-1, -1, -1, -1};

    bool is_leaf() const {
        return child[0] < 0 && child[1] < 0 && child[2] < 0 && child[3] < 0;
    }
};

} // namespace

struct repbh_handle_s {
    int N = 0;
    unsigned int nt = 1;
    repbh_kernel_params_t kp{};

    std::vector<int> perm;
    std::vector<BHNode> nodes;
};

namespace {

static inline double umap_rep_coeff(double r2, const repbh_kernel_params_t& kp) {
    const double s = std::max(r2, 1e-18);
    const double q = 1.0 / (1.0 + kp.a * std::pow(s, kp.b));
    return q / (s + kp.eps2);
}

static inline double tsne_q(double r2) {
    return 1.0 / (1.0 + r2);
}

static void node_accumulate_mass(
    BHNode& node,
    const std::vector<int>& perm,
    const double* Y
) {
    double m = 0.0;
    double sx = 0.0;
    double sy = 0.0;

    for (int t = node.begin; t < node.end; ++t) {
        const int i = perm[(size_t)t];
        sx += Y[2 * i];
        sy += Y[2 * i + 1];
        m += 1.0;
    }

    node.mass = m;
    if (m > 0.0) {
        node.comx = sx / m;
        node.comy = sy / m;
    } else {
        node.comx = node.cx;
        node.comy = node.cy;
    }
}

static int choose_quadrant(const BHNode& node, double x, double y) {
    const int right = (x >= node.cx) ? 1 : 0;
    const int up = (y >= node.cy) ? 1 : 0;
    return (up << 1) | right;
}

static void build_node(
    repbh_handle_s* h,
    int node_id,
    const double* Y,
    int leaf_cap = 32
) {
    BHNode& node = h->nodes[(size_t)node_id];
    node_accumulate_mass(node, h->perm, Y);

    const int cnt = node.end - node.begin;
    if (cnt <= leaf_cap) return;

    const double qhw = 0.5 * node.hw;
    if (!(qhw > 0.0)) return;

    int count[4] = {0, 0, 0, 0};
    for (int t = node.begin; t < node.end; ++t) {
        const int i = h->perm[(size_t)t];
        const int q = choose_quadrant(node, Y[2 * i], Y[2 * i + 1]);
        count[q]++;
    }

    if (count[0] == cnt || count[1] == cnt || count[2] == cnt || count[3] == cnt) {
        return;
    }

    int off[4];
    off[0] = node.begin;
    off[1] = off[0] + count[0];
    off[2] = off[1] + count[1];
    off[3] = off[2] + count[2];

    std::vector<int> tmp((size_t)cnt);
    int cur[4] = {0, 0, 0, 0};

    for (int t = node.begin; t < node.end; ++t) {
        const int i = h->perm[(size_t)t];
        const int q = choose_quadrant(node, Y[2 * i], Y[2 * i + 1]);
        tmp[(size_t)(off[q] - node.begin + cur[q])] = i;
        cur[q]++;
    }

    for (int k = 0; k < cnt; ++k) {
        h->perm[(size_t)(node.begin + k)] = tmp[(size_t)k];
    }

    for (int q = 0; q < 4; ++q) {
        if (count[q] == 0) continue;

        BHNode child;
        child.hw = qhw;
        child.begin = off[q];
        child.end = off[q] + count[q];
        child.cx = h->nodes[(size_t)node_id].cx + ((q & 1) ? +qhw : -qhw);
        child.cy = h->nodes[(size_t)node_id].cy + ((q & 2) ? +qhw : -qhw);

        const int cid = (int)h->nodes.size();
        h->nodes.push_back(child);
        h->nodes[(size_t)node_id].child[q] = cid;
    }

    for (int q = 0; q < 4; ++q) {
        const int cid = h->nodes[(size_t)node_id].child[q];
        if (cid >= 0) build_node(h, cid, Y, leaf_cap);
    }
}

static void build_tree(repbh_handle_s* h, const double* Y, int N) {
    h->perm.resize((size_t)N);
    for (int i = 0; i < N; ++i) h->perm[(size_t)i] = i;

    double xmin = Y[0], xmax = Y[0];
    double ymin = Y[1], ymax = Y[1];
    for (int i = 1; i < N; ++i) {
        const double x = Y[2 * i];
        const double y = Y[2 * i + 1];
        xmin = std::min(xmin, x);
        xmax = std::max(xmax, x);
        ymin = std::min(ymin, y);
        ymax = std::max(ymax, y);
    }

    BHNode root;
    root.cx = 0.5 * (xmin + xmax);
    root.cy = 0.5 * (ymin + ymax);
    root.hw = 0.5 * std::max(xmax - xmin, ymax - ymin) + 1e-9;
    root.begin = 0;
    root.end = N;

    h->nodes.clear();
    h->nodes.reserve((size_t)N * 2);
    h->nodes.push_back(root);

    build_node(h, 0, Y);
}

static inline void accumulate_pair_exact_umap(
    double dx,
    double dy,
    const repbh_kernel_params_t& kp,
    double& gx,
    double& gy
) {
    const double r2 = dx * dx + dy * dy;
    const double c = umap_rep_coeff(r2, kp);
    gx += c * dx;
    gy += c * dy;
}

static inline void accumulate_cell_umap(
    double dx,
    double dy,
    double mass,
    const repbh_kernel_params_t& kp,
    double& gx,
    double& gy
) {
    const double r2 = dx * dx + dy * dy;
    const double c = mass * umap_rep_coeff(r2, kp);
    gx += c * dx;
    gy += c * dy;
}

static inline void accumulate_pair_exact_tsne(
    double dx,
    double dy,
    double& gx,
    double& gy,
    double& sumq
) {
    const double r2 = dx * dx + dy * dy;
    const double q = tsne_q(r2);
    const double c = q * q;
    gx += c * dx;
    gy += c * dy;
    sumq += q;
}

static inline void accumulate_cell_tsne(
    double dx,
    double dy,
    double mass,
    double& gx,
    double& gy,
    double& sumq
) {
    const double r2 = dx * dx + dy * dy;
    const double q = tsne_q(r2);
    const double c = mass * q * q;
    gx += c * dx;
    gy += c * dy;
    sumq += mass * q;
}

static void eval_repulsive_one_umap(
    const repbh_handle_s* h,
    const double* Y,
    int i,
    double& gx,
    double& gy
) {
    gx = 0.0;
    gy = 0.0;

    const double xi = Y[2 * i];
    const double yi = Y[2 * i + 1];

    std::vector<int> stack;
    stack.reserve(128);
    stack.push_back(0);

    while (!stack.empty()) {
        const int nid = stack.back();
        stack.pop_back();

        const BHNode& node = h->nodes[(size_t)nid];
        if (node.mass <= 0.0) continue;

        if (node.is_leaf()) {
            for (int t = node.begin; t < node.end; ++t) {
                const int j = h->perm[(size_t)t];
                if (j == i) continue;
                const double dx = xi - Y[2 * j];
                const double dy = yi - Y[2 * j + 1];
                accumulate_pair_exact_umap(dx, dy, h->kp, gx, gy);
            }
            continue;
        }

        const bool contains_i =
            (xi >= node.cx - node.hw && xi <= node.cx + node.hw &&
             yi >= node.cy - node.hw && yi <= node.cy + node.hw);

        const double dx = xi - node.comx;
        const double dy = yi - node.comy;
        const double dist = std::sqrt(dx * dx + dy * dy + 1e-18);
        const double crit = (2.0 * node.hw) / dist;

        if (!contains_i && crit < h->kp.theta) {
            accumulate_cell_umap(dx, dy, node.mass, h->kp, gx, gy);
        } else {
            for (int q = 0; q < 4; ++q) {
                const int cid = node.child[q];
                if (cid >= 0) stack.push_back(cid);
            }
        }
    }
}

static void eval_repulsive_one_tsne(
    const repbh_handle_s* h,
    const double* Y,
    int i,
    double& gx,
    double& gy,
    double& sumq
) {
    gx = 0.0;
    gy = 0.0;
    sumq = 0.0;

    const double xi = Y[2 * i];
    const double yi = Y[2 * i + 1];

    std::vector<int> stack;
    stack.reserve(128);
    stack.push_back(0);

    while (!stack.empty()) {
        const int nid = stack.back();
        stack.pop_back();

        const BHNode& node = h->nodes[(size_t)nid];
        if (node.mass <= 0.0) continue;

        if (node.is_leaf()) {
            for (int t = node.begin; t < node.end; ++t) {
                const int j = h->perm[(size_t)t];
                if (j == i) continue;
                const double dx = xi - Y[2 * j];
                const double dy = yi - Y[2 * j + 1];
                accumulate_pair_exact_tsne(dx, dy, gx, gy, sumq);
            }
            continue;
        }

        const bool contains_i =
            (xi >= node.cx - node.hw && xi <= node.cx + node.hw &&
             yi >= node.cy - node.hw && yi <= node.cy + node.hw);

        const double dx = xi - node.comx;
        const double dy = yi - node.comy;
        const double dist = std::sqrt(dx * dx + dy * dy + 1e-18);
        const double crit = (2.0 * node.hw) / dist;

        if (!contains_i && crit < h->kp.theta) {
            accumulate_cell_tsne(dx, dy, node.mass, gx, gy, sumq);
        } else {
            for (int q = 0; q < 4; ++q) {
                const int cid = node.child[q];
                if (cid >= 0) stack.push_back(cid);
            }
        }
    }
}

} // namespace

extern "C" {

repbh_handle repbh_create(int N, unsigned int nt, repbh_kernel_params_t kp) {
    if (N <= 0) return nullptr;
    repbh_handle_s* h = new repbh_handle_s();
    h->N = N;
    h->nt = std::max(1u, nt);
    h->kp = kp;
    return h;
}

void repbh_free(repbh_handle h) {
    delete static_cast<repbh_handle_s*>(h);
}

int repbh_repulsive_full(repbh_handle h, const double* Y, int N, double* G) {
    auto* hh = static_cast<repbh_handle_s*>(h);
    if (!hh || !Y || !G || N != hh->N) return -101;
    if (hh->kp.kind != REPBH_KERNEL_TSNE && hh->kp.kind != REPBH_KERNEL_UMAP) return -201;

    build_tree(hh, Y, N);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(hh->nt)
#endif
    for (int i = 0; i < N; ++i) {
        double gx = 0.0;
        double gy = 0.0;

        if (hh->kp.kind == REPBH_KERNEL_UMAP) {
            eval_repulsive_one_umap(hh, Y, i, gx, gy);
        } else {
            double dummyZ = 0.0;
            eval_repulsive_one_tsne(hh, Y, i, gx, gy, dummyZ);
        }

        G[2 * i] = gx;
        G[2 * i + 1] = gy;
    }

    return 0;
}

int repbh_repulsive_full_tsne(repbh_handle h, const double* Y, int N, double* G, double* Z) {
    auto* hh = static_cast<repbh_handle_s*>(h);
    if (!hh || !Y || !G || !Z || N != hh->N) return -101;
    if (hh->kp.kind != REPBH_KERNEL_TSNE) return -201;

    build_tree(hh, Y, N);

    double Zacc = 0.0;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(hh->nt) reduction(+:Zacc)
#endif
    for (int i = 0; i < N; ++i) {
        double gx = 0.0;
        double gy = 0.0;
        double Zi = 0.0;

        eval_repulsive_one_tsne(hh, Y, i, gx, gy, Zi);

        G[2 * i] = gx;
        G[2 * i + 1] = gy;
        Zacc += Zi;
    }

    *Z = std::max(Zacc, 1e-300);
    return 0;
}

} // extern "C"