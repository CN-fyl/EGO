#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "dmrc_cpu.hpp" // Pure CPU C++17 DMRC initialization; zero CUDA dependency

using U = uint32_t;

namespace {

static thread_local const U* ext_audit_seed = nullptr;
static thread_local U ext_audit_seed_count = 0;
static thread_local double ext_audit_gain = 0.0;

static void set_err(char* e, size_t cap, const char* s) {
    if (e && cap) {
        std::strncpy(e, s, cap - 1);
        e[cap - 1] = '\0';
    }
}

struct UF {
    std::vector<U> p, sz;
    explicit UF(U n) : p(n), sz(n, 1) { std::iota(p.begin(), p.end(), 0); }
    U root(U x) {
        while (p[x] != x) {
            p[x] = p[p[x]];
            x = p[x];
        }
        return x;
    }
    bool join(U a, U b) {
        a = root(a);
        b = root(b);
        if (a == b) return false;
        if (sz[a] < sz[b] || (sz[a] == sz[b] && a > b)) std::swap(a, b);
        p[b] = a;
        sz[a] += sz[b];
        return true;
    }
};

struct Obs {
    uint64_t k;
    float a;
    U z;
};

constexpr int HBINS = 16;

struct EgoV3Graph {
    std::vector<U> uv;
    std::vector<float> x;
    std::vector<U> sp_vol;
    std::vector<U> contact;
    std::vector<U> hist;
    std::vector<U> sp_box;
    std::vector<float> edge_sheet;
};

struct PatchRec {
    uint32_t box;
    uint64_t vol;
    double wn;
};

struct PatchDelta {
    uint32_t box;
    int64_t dvol;
    double dwn;
};

struct TraceMoveRec {
    uint64_t step;
    uint8_t kind; // 0=merge, 1=evac, 2=fission, 3=audit
    uint32_t comp_a;
    uint32_t comp_b;
    double d_cut;
    double d_star;
    double d_vol;
    double d_tot;
    double d_fm;
    double d_fs;
    double cur_are;
    uint64_t vol_a;
    uint64_t vol_b;
    uint32_t pair_cnt;
    double pair_wp;
    double pair_wn;
};

struct TraceCtx {
    const uint32_t* sp_gt_off = nullptr;
    const uint32_t* sp_gt_id = nullptr;
    const uint32_t* sp_gt_cnt = nullptr;
    double sum_gt2 = 1.0;
    uint64_t stop_before_step = 0;
    double stop_on_fm_ge = -1.0;
    bool log_all_moves = false;
    double fm_log_thresh = 0.0;
    uint8_t stopped = 0;
    uint64_t stopped_step = 0;
    uint32_t stopped_a = 0;
    uint32_t stopped_b = 0;
    double stopped_dfm = 0.0;
    double stopped_dfs = 0.0;
    double stopped_dcut = 0.0;
    double stopped_dstar = 0.0;
    double stopped_dvol = 0.0;
    double stopped_de = 0.0;
    double final_are = 0.0;
    double final_fm = 0.0;
    double final_fs = 0.0;
    std::vector<TraceMoveRec> moves;
};

inline double psi_hinge(double wp, double wn, double r0) {
    if (wp <= 1e-12 || wn <= 1e-12) return 0.0;
    double r = (wp * wn) / (wp + wn);
    return (r0 > 0.0) ? ((r * r) / (r + r0)) : r;
}

inline void psi_grad(double wp, double wn, double r0, double& gp, double& gn) {
    if (wp <= 1e-12 || wn <= 1e-12) {
        gp = 0.0;
        gn = 0.0;
        return;
    }
    double s = wp + wn;
    double r = (wp * wn) / s;
    double phi_p = (r0 > 0.0) ? ((r * (r + 2.0 * r0)) / ((r + r0) * (r + r0))) : 1.0;
    double a = wn / s;
    double b = wp / s;
    gp = phi_p * a * a;
    gn = phi_p * b * b;
}

inline double psi_eval(double wp, double wn, double r0, int conflict_mode) {
    if (conflict_mode == 1) return std::min(wp, wn);
    if (conflict_mode == 2) return psi_hinge(wp, wn, 0.0);
    return psi_hinge(wp, wn, r0);
}

inline double scale_comp_sz(uint64_t vol, int conflict_mode) {
    return (conflict_mode == 3) ? (1.0 + 0.5 * std::log1p(static_cast<double>(vol) / 50000.0)) : 1.0;
}

inline void psi_grad_mode(double wp, double wn, double r0, int conflict_mode, double& gp, double& gn) {
    if (conflict_mode == 1) {
        if (wp <= 1e-12 && wn <= 1e-12) { gp = 0.0; gn = 0.0; }
        else if (wp < wn) { gp = 1.0; gn = 0.0; }
        else if (wn < wp) { gp = 0.0; gn = 1.0; }
        else { gp = 0.5; gn = 0.5; }
        return;
    }
    if (conflict_mode == 2) {
        psi_grad(wp, wn, 0.0, gp, gn);
        return;
    }
    psi_grad(wp, wn, r0, gp, gn);
}

inline double hist_quantile(const uint64_t* h, double alpha) {
    uint64_t tot = 0;
    for (int b = 0; b < HBINS; ++b) tot += h[b];
    if (tot == 0) return 0.5;
    double target = std::clamp(alpha, 0.001, 0.999) * static_cast<double>(tot);
    double cum = 0.0;
    for (int b = 0; b < HBINS; ++b) {
        double cnt = static_cast<double>(h[b]);
        if (cum + cnt >= target) {
            double frac = (cnt > 0.0) ? ((target - cum) / cnt) : 0.5;
            double q = (static_cast<double>(b) + std::clamp(frac, 0.0, 1.0)) / static_cast<double>(HBINS);
            return std::clamp(q, 0.0025, 0.9975);
        }
        cum += cnt;
    }
    return 0.9975;
}

inline double h_negent(uint64_t v) {
    return (v > 1ULL) ? (static_cast<double>(v) * std::log(static_cast<double>(v))) : 0.0;
}

struct FlatDinic {
    struct Arc {
        int to;
        int next;
        int64_t r_cap;
    };

    int N = 0;
    std::vector<int> head, ptr, lvl, q;
    std::vector<int64_t> tr_cap;
    std::vector<Arc> arcs;

    void init(int n_nodes, int reserve_edges = 0) {
        N = n_nodes;
        head.assign(N, -1);
        ptr.resize(N);
        lvl.resize(N);
        tr_cap.assign(N, 0);
        arcs.clear();
        if (reserve_edges > 0) arcs.reserve(reserve_edges * 2);
        q.clear();
        if (static_cast<int>(q.capacity()) < N) q.reserve(N);
    }

    inline void add_source_cap(int u, int64_t cap) { tr_cap[u] += cap; }
    inline void add_sink_cap(int u, int64_t cap) { tr_cap[u] -= cap; }

    inline void add_edge(int u, int v, int64_t cap_uv, int64_t cap_vu) {
        int e = static_cast<int>(arcs.size());
        arcs.push_back({v, head[u], cap_uv});
        head[u] = e;
        arcs.push_back({u, head[v], cap_vu});
        head[v] = e + 1;
    }

    bool bfs(int& sink_lvl) {
        std::fill(lvl.begin(), lvl.begin() + N, -1);
        q.clear();
        sink_lvl = std::numeric_limits<int>::max();
        for (int u = 0; u < N; ++u) {
            if (tr_cap[u] > 0) {
                lvl[u] = 0;
                q.push_back(u);
            }
        }
        size_t qi = 0;
        while (qi < q.size()) {
            int u = q[qi++];
            if (lvl[u] >= sink_lvl) break;
            int nl = lvl[u] + 1;
            for (int a = head[u]; a != -1; a = arcs[a].next) {
                if (arcs[a].r_cap <= 0) continue;
                int v = arcs[a].to;
                if (lvl[v] == -1) {
                    lvl[v] = nl;
                    if (tr_cap[v] < 0 && nl < sink_lvl) sink_lvl = nl;
                    q.push_back(v);
                }
            }
        }
        return sink_lvl < std::numeric_limits<int>::max();
    }

    int64_t dfs(int u, int64_t pushed, int sink_lvl) {
        if (pushed == 0) return 0;
        if (tr_cap[u] < 0) {
            int64_t tr = std::min(pushed, -tr_cap[u]);
            tr_cap[u] += tr;
            return tr;
        }
        if (lvl[u] >= sink_lvl) return 0;
        int64_t total = 0;
        for (int& cid = ptr[u]; cid != -1; cid = arcs[cid].next) {
            int v = arcs[cid].to;
            int64_t cap = arcs[cid].r_cap;
            if (cap <= 0 || lvl[v] != lvl[u] + 1) continue;
            int64_t tr = dfs(v, std::min(pushed - total, cap), sink_lvl);
            if (tr > 0) {
                arcs[cid].r_cap -= tr;
                arcs[cid ^ 1].r_cap += tr;
                total += tr;
                if (total == pushed) return total;
            }
        }
        return total;
    }

    void max_flow() {
        int sink_lvl = 0;
        while (bfs(sink_lvl)) {
            std::copy(head.begin(), head.begin() + N, ptr.begin());
            for (int u = 0; u < N; ++u) {
                while (tr_cap[u] > 0) {
                    int64_t f = dfs(u, tr_cap[u], sink_lvl);
                    if (f == 0) break;
                    tr_cap[u] -= f;
                }
            }
        }
    }

    void reachable_from_source(std::vector<uint8_t>& vis) {
        vis.assign(N, 0);
        q.clear();
        for (int u = 0; u < N; ++u) {
            if (tr_cap[u] > 0) {
                vis[u] = 1;
                q.push_back(u);
            }
        }
        size_t qi = 0;
        while (qi < q.size()) {
            int u = q[qi++];
            for (int a = head[u]; a != -1; a = arcs[a].next) {
                if (arcs[a].r_cap > 0) {
                    int v = arcs[a].to;
                    if (!vis[v]) {
                        vis[v] = 1;
                        q.push_back(v);
                    }
                }
            }
        }
    }
};

struct HeapItem {
    double pr;
    U a, b;
    bool operator<(const HeapItem& o) const {
        if (pr != o.pr) return pr < o.pr;
        if (a != o.a) return a > o.a;
        return b > o.b;
    }
};

struct PairRec {
    U a, b;
    uint32_t cnt;
    uint64_t contact_sum;
    double sum_w, wp, wn, delta_sum;
    int32_t head, tail;
    bool alive;
};

struct EvacResult {
    bool valid = false;
    bool is_fission = false;
    std::vector<U> stay;
    std::vector<U> evac;
    uint64_t v_stay = 0;
    uint64_t v_evac = 0;
    double gain = 0.0;
};

struct AdjEntry {
    U v;
    uint32_t eid;
};

template <typename FindRootFn>
EvacResult qpbo_evac_unified(
    U src, U dst,
    const int32_t* comp_head, const int32_t* sp_next,
    const uint64_t* comp_vol, const uint32_t* sp_vol,
    const std::vector<std::vector<AdjEntry>>& sp_adj,
    FindRootFn&& find_comp,
    const double* w_q,
    const double* u_wp_in, const double* u_wn_in,
    const PairRec& pair_ab,
    double lam, double r0, double beta, double max_evac_frac,
    int variant,
    int qpbo_mode,
    int allow_fission,
    int conflict_mode,
    std::vector<int32_t>& lmap,
    FlatDinic& bk,
    double SCALE = 1000.0
) {
    EvacResult best_cand;

    std::vector<U> all_src;
    for (int32_t u = comp_head[src]; u != -1; u = sp_next[u]) {
        lmap[u] = static_cast<int32_t>(all_src.size());
        all_src.push_back(static_cast<U>(u));
    }
    const int n_all = static_cast<int>(all_src.size());
    if (n_all < 2) {
        for (U u : all_src) lmap[u] = -1;
        return best_cand;
    }

    const uint64_t va = comp_vol[src];
    const uint64_t vb = comp_vol[dst];
    if (va < 2) {
        for (U u : all_src) lmap[u] = -1;
        return best_cand;
    }

    const int CORE_CAP = 640;
    std::vector<U> m_src;
    std::vector<int32_t> all_to_core(n_all, -1);

    std::vector<int> bd_all_idx;
    std::vector<double> bd_all_wp(n_all, 0.0), bd_all_wn(n_all, 0.0);
    bool has_pos = false;
    for (int ai = 0; ai < n_all; ++ai) {
        U u = all_src[ai];
        double pw = 0.0, nw = 0.0;
        bool touches_dst = false;
        for (const auto& ae : sp_adj[u]) {
            if (find_comp(ae.v) == dst) {
                touches_dst = true;
                double we = w_q[ae.eid];
                if (we > 0.0) { pw += we; has_pos = true; }
                else nw -= we;
            }
        }
        if (touches_dst) {
            bd_all_idx.push_back(ai);
            bd_all_wp[ai] = pw;
            bd_all_wn[ai] = nw;
        }
    }
    if (!has_pos) {
        for (U u : all_src) lmap[u] = -1;
        return best_cand;
    }

    double dOm_ab = beta * (h_negent(va + vb) - h_negent(va) - h_negent(vb));
    double gamma_a = std::max(1e-18, dOm_ab / static_cast<double>(std::max<uint64_t>(1, va)));
    const double max_ve = max_evac_frac * static_cast<double>(va);

    if (n_all <= CORE_CAP) {
        m_src = all_src;
        for (int i = 0; i < n_all; ++i) all_to_core[i] = i;
    } else {
        std::vector<double> tot_pos_in(n_all, 0.0), conn_c(n_all, 0.0);
        for (int ai = 0; ai < n_all; ++ai) {
            U u = all_src[ai];
            double tp = 0.0;
            for (const auto& ae : sp_adj[u]) {
                if (find_comp(ae.v) == src && w_q[ae.eid] > 0.0) tp += w_q[ae.eid];
            }
            tot_pos_in[ai] = tp;
        }
        std::vector<uint8_t> in_c(n_all, 0);
        struct CandC {
            double score;
            int ai;
            bool operator<(const CandC& o) const { return score < o.score; }
        };
        std::priority_queue<CandC> pq;
        auto push_core = [&](int ai) {
            if (in_c[ai]) return;
            in_c[ai] = 1;
            all_to_core[ai] = static_cast<int32_t>(m_src.size());
            m_src.push_back(all_src[ai]);
            for (const auto& ae : sp_adj[all_src[ai]]) {
                if (find_comp(ae.v) != src) continue;
                int aj = lmap[ae.v];
                if (aj < 0 || in_c[aj]) continue;
                double we = w_q[ae.eid];
                conn_c[aj] += (we > 0.0) ? we : (0.5 * (-we));
                double sc = conn_c[aj] / (tot_pos_in[aj] + 1.0);
                pq.push({sc, aj});
            }
        };
        for (int ai : bd_all_idx) {
            double net = bd_all_wp[ai] - bd_all_wn[ai];
            if (net > 0.0) push_core(ai);
        }
        for (int ai : bd_all_idx) push_core(ai);
        const int target_cap = std::max(CORE_CAP, static_cast<int>(bd_all_idx.size()));
        while (!pq.empty() && static_cast<int>(m_src.size()) < target_cap) {
            auto top = pq.top();
            pq.pop();
            if (!in_c[top.ai]) push_core(top.ai);
        }
    }

    const int n = static_cast<int>(m_src.size());
    for (int i = 0; i < n_all; ++i) {
        lmap[all_src[i]] = all_to_core[i];
    }

    struct LEdge { int j; double w; };
    std::vector<std::vector<LEdge>> nbrs(n);
    std::vector<double> bd_wp(n, 0.0), bd_wn(n, 0.0);
    std::vector<double> ext_stay_wp(n, 0.0), ext_stay_wn(n, 0.0);

    std::unordered_map<U, int> dst_map, ring_map;
    std::vector<U> dst_v_list, ring_v_list;
    struct DEdge { int i; double w; };
    std::vector<std::vector<DEdge>> d_edges, r_edges;
    int m_in_a = 0;
    uint64_t v_core_sum = 0;

    for (int i = 0; i < n; ++i) {
        U u = m_src[i];
        v_core_sum += sp_vol[u];
        double pw = 0.0, nw = 0.0;
        double ewp = 0.0, ewn = 0.0;
        for (const auto& ae : sp_adj[u]) {
            U cv = find_comp(ae.v);
            double we = w_q[ae.eid];
            if (cv == dst) {
                if (we > 0.0) pw += we;
                else nw -= we;
                auto it = dst_map.find(ae.v);
                int k;
                if (it == dst_map.end()) {
                    k = static_cast<int>(dst_v_list.size());
                    dst_map.emplace(ae.v, k);
                    dst_v_list.push_back(ae.v);
                    d_edges.emplace_back();
                } else {
                    k = it->second;
                }
                d_edges[k].push_back({i, we});
            } else if (cv == src) {
                int j = lmap[ae.v];
                if (j >= 0) {
                    nbrs[i].push_back({j, we});
                    if (i < j) ++m_in_a;
                } else {
                    if (we > 0.0) ewp += we;
                    else ewn -= we;
                    auto it = ring_map.find(ae.v);
                    int k;
                    if (it == ring_map.end()) {
                        k = static_cast<int>(ring_v_list.size());
                        ring_map.emplace(ae.v, k);
                        ring_v_list.push_back(ae.v);
                        r_edges.emplace_back();
                    } else {
                        k = it->second;
                    }
                    r_edges[k].push_back({i, we});
                }
            }
        }
        bd_wp[i] = pw;
        bd_wn[i] = nw;
        ext_stay_wp[i] = ewp;
        ext_stay_wn[i] = ewn;
    }
    const uint64_t va_anchor = va - v_core_sum;

    const int nd = static_cast<int>(dst_v_list.size());
    const int nr = static_cast<int>(ring_v_list.size());
    std::vector<double> d_base_wp(nd), d_base_wn(nd);
    std::vector<std::vector<DEdge>> src_to_dst(n);
    for (int k = 0; k < nd; ++k) {
        U dv = dst_v_list[k];
        d_base_wp[k] = u_wp_in[dv];
        d_base_wn[k] = u_wn_in[dv];
        for (const auto& de : d_edges[k]) src_to_dst[de.i].push_back({k, de.w});
    }
    std::vector<double> r_base_wp(nr), r_base_wn(nr);
    std::vector<std::vector<DEdge>> src_to_ring(n);
    for (int k = 0; k < nr; ++k) {
        U rv = ring_v_list[k];
        r_base_wp[k] = u_wp_in[rv];
        r_base_wn[k] = u_wn_in[rv];
        for (const auto& re : r_edges[k]) src_to_ring[re.i].push_back({k, re.w});
    }

    double sum_psi_src_0 = 0.0;
    for (int i = 0; i < n; ++i) sum_psi_src_0 += lam * psi_eval(u_wp_in[m_src[i]], u_wn_in[m_src[i]], r0, conflict_mode);
    double sum_psi_ring_0 = 0.0;
    for (int k = 0; k < nr; ++k) sum_psi_ring_0 += lam * psi_eval(r_base_wp[k], r_base_wn[k], r0, conflict_mode);
    double sum_psi_dst_0 = 0.0;
    for (int k = 0; k < nd; ++k) sum_psi_dst_0 += lam * psi_eval(d_base_wp[k], d_base_wn[k], r0, conflict_mode);
    double E_sep_ref = pair_ab.wp + sum_psi_src_0 + sum_psi_ring_0 + sum_psi_dst_0 + beta * (h_negent(va) + h_negent(vb));

    double sum_psi_src_m = 0.0;
    for (int i = 0; i < n; ++i) {
        U u = m_src[i];
        sum_psi_src_m += lam * psi_eval(u_wp_in[u] + bd_wp[i], u_wn_in[u] + bd_wn[i], r0, conflict_mode);
    }
    double sum_psi_dst_m = 0.0;
    for (int k = 0; k < nd; ++k) {
        double dwp = d_base_wp[k], dwn = d_base_wn[k];
        for (const auto& de : d_edges[k]) {
            if (de.w > 0.0) dwp += de.w;
            else dwn -= de.w;
        }
        sum_psi_dst_m += lam * psi_eval(dwp, dwn, r0, conflict_mode);
    }
    double E_mrg_ref = pair_ab.wn + sum_psi_src_m + sum_psi_ring_0 + sum_psi_dst_m + beta * h_negent(va + vb);
    double ref_best = std::min(E_sep_ref, E_mrg_ref);
    double best_target = ref_best - 1e-4;

    std::vector<double> th_bd, gp_mid, gn_mid;
    double alpha_cur = 0.1;
    if (variant == 1) {
        th_bd.assign(n, 0.0);
        gp_mid.assign(n, 0.0);
        gn_mid.assign(n, 0.0);
        uint64_t pos_bd_vol = 0;
        for (int i = 0; i < n; ++i) {
            U u = m_src[i];
            double dpsi_i = lam * (psi_eval(u_wp_in[u] - ext_stay_wp[i] + bd_wp[i], u_wn_in[u] - ext_stay_wn[i] + bd_wn[i], r0, conflict_mode)
                                 - psi_eval(u_wp_in[u], u_wn_in[u], r0, conflict_mode));
            double dpsi_b = 0.0;
            for (const auto& ke : src_to_dst[i]) {
                int k = ke.i;
                if (ke.w > 0.0) {
                    dpsi_b += lam * (psi_eval(d_base_wp[k] + ke.w, d_base_wn[k], r0, conflict_mode) - psi_eval(d_base_wp[k], d_base_wn[k], r0, conflict_mode));
                } else {
                    dpsi_b += lam * (psi_eval(d_base_wp[k], d_base_wn[k] - ke.w, r0, conflict_mode) - psi_eval(d_base_wp[k], d_base_wn[k], r0, conflict_mode));
                }
            }
            for (const auto& ke : src_to_ring[i]) {
                int k = ke.i;
                if (ke.w > 0.0) {
                    dpsi_b += lam * (psi_eval(std::max(0.0, r_base_wp[k] - ke.w), r_base_wn[k], r0, conflict_mode) - psi_eval(r_base_wp[k], r_base_wn[k], r0, conflict_mode));
                } else {
                    dpsi_b += lam * (psi_eval(r_base_wp[k], std::max(0.0, r_base_wn[k] + ke.w), r0, conflict_mode) - psi_eval(r_base_wp[k], r_base_wn[k], r0, conflict_mode));
                }
            }
            th_bd[i] = -(bd_wp[i] - bd_wn[i]) + (ext_stay_wp[i] - ext_stay_wn[i]) + dpsi_i + dpsi_b;
            if (th_bd[i] < 0.0) pos_bd_vol += sp_vol[u];
            psi_grad_mode(std::max(0.0, u_wp_in[u] - 0.5 * ext_stay_wp[i] + 0.5 * bd_wp[i]),
                          std::max(0.0, u_wn_in[u] - 0.5 * ext_stay_wn[i] + 0.5 * bd_wn[i]), r0, conflict_mode, gp_mid[i], gn_mid[i]);
        }
        alpha_cur = std::clamp(static_cast<double>(pos_bd_vol) / static_cast<double>(std::max<uint64_t>(1, va)), 0.05, 0.40);
    }

    auto calc_E = [&](uint64_t vs_, uint64_t ve_, double wp_se, double wn_se,
                      double wp_sb, double wn_eb, double s_psi, double r_psi, double d_psi) -> double {
        if (vs_ == 0 || ve_ == 0 || static_cast<double>(ve_) > max_ve) return 1e18;
        return wp_se + wp_sb + wn_eb - wn_se + s_psi + r_psi + d_psi
               + beta * (h_negent(vs_) + h_negent(vb + ve_));
    };

    const int n_passes = (qpbo_mode == 3) ? 1 : (variant == 1 ? 2 : 3);
    const double v1_mults[3] = {1.0, 2.5, 6.0};

    std::vector<uint8_t> vis;
    std::vector<int> x_side(n), unlabeled;
    std::vector<double> cur_swp(n), cur_swn(n), cur_dwp(nd), cur_dwn(nd), cur_rwp(nr), cur_rwn(nr);
    std::vector<double> cur_swp_fis, cur_swn_fis;
    if (variant == 1 && allow_fission) {
        cur_swp_fis.assign(n, 0.0);
        cur_swn_fis.assign(n, 0.0);
    }
    std::vector<double> src_psi(n), dst_psi(nd), ring_psi(nr);
    std::vector<uint8_t> in_cand(n), in_next(n);
    std::vector<int> cand_list, next_list;

    struct JUpd { int j; double jp, jn, pj; };
    struct KUpd { int k; double kp, kn, pk; };
    std::vector<JUpd> j_updates;
    std::vector<KUpd> k_updates, r_updates;

    for (int pass = 0; pass < n_passes; ++pass) {
        unlabeled.clear();
        if (qpbo_mode == 3) {
            for (int i = 0; i < n; ++i) {
                double th = (variant == 1) ? th_bd[i]
                                           : (-(bd_wp[i] - (1.0 + 0.5 * lam) * bd_wn[i]) + (ext_stay_wp[i] - (1.0 + 0.5 * lam) * ext_stay_wn[i]));
                x_side[i] = (th < 0.0) ? 1 : 0;
            }
        } else {
            double g_eff;
            if (variant == 1) {
                double ve_est = alpha_cur * static_cast<double>(va);
                double mu_om = beta * std::log(std::max(1.0, static_cast<double>(vb) + ve_est) / std::max(1.0, static_cast<double>(va) - ve_est));
                g_eff = std::max(gamma_a, mu_om + 2.0 * gamma_a);
            } else {
                g_eff = v1_mults[pass] * gamma_a;
            }

            if (qpbo_mode == 2) {
                bk.init(n, m_in_a);
                for (int i = 0; i < n; ++i) {
                    double theta = (variant == 1)
                        ? (th_bd[i] + g_eff * static_cast<double>(sp_vol[m_src[i]]))
                        : (g_eff * static_cast<double>(sp_vol[m_src[i]]) - (bd_wp[i] - (1.0 + 0.5 * lam) * bd_wn[i]) + (ext_stay_wp[i] - (1.0 + 0.5 * lam) * ext_stay_wn[i]));
                    if (theta > 0.0) bk.add_source_cap(i, std::max<int64_t>(1, std::llround(theta * SCALE)));
                    else if (theta < 0.0) bk.add_sink_cap(i, std::max<int64_t>(1, std::llround((-theta) * SCALE)));
                    for (const auto& le : nbrs[i]) {
                        int j = le.j;
                        if (i >= j || le.w <= 0.0) continue;
                        double w_eff = (variant == 1) ? le.w * std::max(0.05, 1.0 - 0.5 * lam * (gp_mid[i] + gp_mid[j])) : le.w;
                        int64_t cap = std::max<int64_t>(1, std::llround(w_eff * SCALE));
                        bk.add_edge(i, j, cap, cap);
                    }
                }
                bk.max_flow();
                bk.reachable_from_source(vis);
                for (int i = 0; i < n; ++i) x_side[i] = vis[i] ? 0 : 1;
            } else {
                bk.init(2 * n, 2 * m_in_a);
                bool any_edge = false;
                bool any_neg_theta = false;
                bool any_neg_edge = false;
                for (int i = 0; i < n; ++i) {
                    int ib = n + i;
                    double theta = (variant == 1)
                        ? (th_bd[i] + g_eff * static_cast<double>(sp_vol[m_src[i]]))
                        : (g_eff * static_cast<double>(sp_vol[m_src[i]]) - (bd_wp[i] - (1.0 + 0.5 * lam) * bd_wn[i]) + (ext_stay_wp[i] - (1.0 + 0.5 * lam) * ext_stay_wn[i]));
                    if (theta > 0.0) {
                        int64_t cap = std::max<int64_t>(1, std::llround(theta * SCALE));
                        bk.add_source_cap(i, cap);
                        bk.add_sink_cap(ib, cap);
                        any_edge = true;
                    } else if (theta < 0.0) {
                        int64_t cap = std::max<int64_t>(1, std::llround((-theta) * SCALE));
                        bk.add_sink_cap(i, cap);
                        bk.add_source_cap(ib, cap);
                        any_edge = true;
                        any_neg_theta = true;
                    }
                    for (const auto& le : nbrs[i]) {
                        int j = le.j;
                        if (i >= j) continue;
                        int jb = n + j;
                        double we = le.w;
                        if (we > 0.0) {
                            double w_eff = (variant == 1) ? we * std::max(0.05, 1.0 - 0.5 * lam * (gp_mid[i] + gp_mid[j])) : we;
                            int64_t cap = std::max<int64_t>(1, std::llround(w_eff * SCALE));
                            bk.add_edge(i, j, cap, cap);
                            bk.add_edge(ib, jb, cap, cap);
                        } else {
                            double w_eff = (variant == 1) ? (-we) * (1.0 + 0.5 * lam * (gn_mid[i] + gn_mid[j])) : (-we);
                            int64_t cap = std::max<int64_t>(1, std::llround(w_eff * SCALE));
                            bk.add_edge(i, jb, cap, cap);
                            bk.add_edge(ib, j, cap, cap);
                            any_neg_edge = true;
                        }
                        any_edge = true;
                    }
                }
                if (!any_edge || (!any_neg_theta && !any_neg_edge)) continue;

                bk.max_flow();
                bk.reachable_from_source(vis);
                for (int i = 0; i < n; ++i) {
                    if (!vis[i] && vis[n + i]) {
                        x_side[i] = 1;
                    } else {
                        x_side[i] = 0;
                        if (vis[i] == vis[n + i]) unlabeled.push_back(i);
                    }
                }
            }
        }

        uint64_t vs = va_anchor, ve = 0;
        double wp_cut_se = 0.0, wn_cut_se = 0.0, wp_st_b = 0.0, wn_ev_b = 0.0;
        std::fill(cur_swp.begin(), cur_swp.end(), 0.0);
        std::fill(cur_swn.begin(), cur_swn.end(), 0.0);
        if (variant == 1 && allow_fission) {
            std::fill(cur_swp_fis.begin(), cur_swp_fis.end(), 0.0);
            std::fill(cur_swn_fis.begin(), cur_swn_fis.end(), 0.0);
        }

        for (int i = 0; i < n; ++i) {
            uint64_t vi = sp_vol[m_src[i]];
            if (x_side[i] == 1) {
                ve += vi;
                wn_ev_b += bd_wn[i];
                wp_cut_se += ext_stay_wp[i];
                wn_cut_se += ext_stay_wn[i];
                cur_swp[i] += bd_wp[i];
                cur_swn[i] += bd_wn[i];
            } else {
                vs += vi;
                wp_st_b += bd_wp[i];
                cur_swp[i] += ext_stay_wp[i];
                cur_swn[i] += ext_stay_wn[i];
                if (variant == 1 && allow_fission) {
                    cur_swp_fis[i] += ext_stay_wp[i];
                    cur_swn_fis[i] += ext_stay_wn[i];
                }
            }
            for (const auto& le : nbrs[i]) {
                int j = le.j;
                double we = le.w;
                if (x_side[i] == x_side[j]) {
                    if (we > 0.0) {
                        cur_swp[i] += we;
                        if (variant == 1 && allow_fission) cur_swp_fis[i] += we;
                    } else {
                        cur_swn[i] += (-we);
                        if (variant == 1 && allow_fission) cur_swn_fis[i] += (-we);
                    }
                } else if (i < j) {
                    if (we > 0.0) wp_cut_se += we;
                    else wn_cut_se += (-we);
                }
            }
        }
        if (ve > 0 && variant == 1) {
            alpha_cur = std::clamp(static_cast<double>(ve) / static_cast<double>(std::max<uint64_t>(1, va)), 0.02, 0.45);
        }

        std::copy(r_base_wp.begin(), r_base_wp.end(), cur_rwp.begin());
        std::copy(r_base_wn.begin(), r_base_wn.end(), cur_rwn.begin());
        for (int i = 0; i < n; ++i) {
            if (x_side[i] == 1) {
                for (const auto& ke : src_to_ring[i]) {
                    if (ke.w > 0.0) cur_rwp[ke.i] = std::max(0.0, cur_rwp[ke.i] - ke.w);
                    else cur_rwn[ke.i] = std::max(0.0, cur_rwn[ke.i] + ke.w);
                }
            }
        }
        double sum_ring_psi = 0.0;
        for (int k = 0; k < nr; ++k) {
            ring_psi[k] = lam * psi_eval(cur_rwp[k], cur_rwn[k], r0, conflict_mode);
            sum_ring_psi += ring_psi[k];
        }

        if (variant == 1 && allow_fission && vs > 0 && ve > 0) {
            std::vector<int> x_fis = x_side;
            uint64_t vs_f = vs, ve_f = ve;
            double wp_se_f = wp_cut_se, wn_se_f = wn_cut_se;
            std::vector<double> rwp_f = cur_rwp, rwn_f = cur_rwn, rpsi_f = ring_psi;
            double sum_ring_f = sum_ring_psi;
            std::vector<double> src_psi_f(n);
            double sum_src_f = 0.0;
            for (int i = 0; i < n; ++i) {
                src_psi_f[i] = lam * psi_eval(cur_swp_fis[i], cur_swn_fis[i], r0, conflict_mode);
                sum_src_f += src_psi_f[i];
            }
            double cur_E_fis = pair_ab.wp + wp_se_f - wn_se_f + sum_psi_dst_0 + sum_ring_f + sum_src_f
                             + beta * (h_negent(vs_f) + h_negent(ve_f) + h_negent(vb));

            std::fill(in_cand.begin(), in_cand.end(), 0);
            cand_list.clear();
            auto add_fcand = [&](int idx) {
                if (!in_cand[idx]) { in_cand[idx] = 1; cand_list.push_back(idx); }
            };
            for (int i : unlabeled) add_fcand(i);
            for (int i = 0; i < n; ++i) {
                for (const auto& le : nbrs[i]) {
                    if (x_fis[i] != x_fis[le.j]) { add_fcand(i); add_fcand(le.j); }
                }
            }
            for (int sweep = 0; sweep < 2; ++sweep) {
                bool improved = false;
                std::fill(in_next.begin(), in_next.end(), 0);
                next_list.clear();
                for (int i : cand_list) {
                    uint64_t vi = sp_vol[m_src[i]];
                    int old_s = x_fis[i], new_s = 1 - old_s;
                    uint64_t vs2, ve2;
                    double d_wp_anchor, d_wn_anchor, i_wp2, i_wn2;
                    if (new_s == 1) {
                        if (vs_f <= vi) continue;
                        vs2 = vs_f - vi; ve2 = ve_f + vi;
                        d_wp_anchor = ext_stay_wp[i]; d_wn_anchor = ext_stay_wn[i];
                        i_wp2 = cur_swp_fis[i] - ext_stay_wp[i];
                        i_wn2 = cur_swn_fis[i] - ext_stay_wn[i];
                    } else {
                        if (ve_f <= vi) continue;
                        vs2 = vs_f + vi; ve2 = ve_f - vi;
                        d_wp_anchor = -ext_stay_wp[i]; d_wn_anchor = -ext_stay_wn[i];
                        i_wp2 = cur_swp_fis[i] + ext_stay_wp[i];
                        i_wn2 = cur_swn_fis[i] + ext_stay_wn[i];
                    }
                    double d_wp_se = d_wp_anchor, d_wn_se = d_wn_anchor, d_s_psi = 0.0;
                    j_updates.clear();
                    for (const auto& le : nbrs[i]) {
                        int j = le.j;
                        double we = le.w, jp, jn;
                        if (x_fis[j] == old_s) {
                            if (we > 0.0) { d_wp_se += we; i_wp2 -= we; jp = cur_swp_fis[j] - we; jn = cur_swn_fis[j]; }
                            else { double wn = -we; d_wn_se += wn; i_wn2 -= wn; jp = cur_swp_fis[j]; jn = cur_swn_fis[j] - wn; }
                        } else {
                            if (we > 0.0) { d_wp_se -= we; i_wp2 += we; jp = cur_swp_fis[j] + we; jn = cur_swn_fis[j]; }
                            else { double wn = -we; d_wn_se -= wn; i_wn2 += wn; jp = cur_swp_fis[j]; jn = cur_swn_fis[j] + wn; }
                        }
                        jp = std::max(0.0, jp); jn = std::max(0.0, jn);
                        double pj_new = lam * psi_eval(jp, jn, r0, conflict_mode);
                        d_s_psi += pj_new - src_psi_f[j];
                        j_updates.push_back({j, jp, jn, pj_new});
                    }
                    i_wp2 = std::max(0.0, i_wp2); i_wn2 = std::max(0.0, i_wn2);
                    double pi_new = lam * psi_eval(i_wp2, i_wn2, r0, conflict_mode);
                    d_s_psi += pi_new - src_psi_f[i];
                    double d_r_psi = 0.0;
                    r_updates.clear();
                    double sgn = (new_s == 1) ? 1.0 : -1.0;
                    for (const auto& ke : src_to_ring[i]) {
                        int k = ke.i;
                        double rp = rwp_f[k], rn = rwn_f[k];
                        if (ke.w > 0.0) rp -= sgn * ke.w;
                        else rn -= sgn * (-ke.w);
                        rp = std::max(0.0, rp); rn = std::max(0.0, rn);
                        double pk_new = lam * psi_eval(rp, rn, r0, conflict_mode);
                        d_r_psi += pk_new - rpsi_f[k];
                        r_updates.push_back({k, rp, rn, pk_new});
                    }
                    double new_E_f = pair_ab.wp + (wp_se_f + d_wp_se) - (wn_se_f + d_wn_se)
                                   + sum_psi_dst_0 + (sum_ring_f + d_r_psi) + (sum_src_f + d_s_psi)
                                   + beta * (h_negent(vs2) + h_negent(ve2) + h_negent(vb));
                    if (new_E_f < cur_E_fis - 1e-6) {
                        x_fis[i] = new_s;
                        cur_E_fis = new_E_f;
                        vs_f = vs2; ve_f = ve2;
                        wp_se_f += d_wp_se; wn_se_f += d_wn_se;
                        cur_swp_fis[i] = i_wp2; cur_swn_fis[i] = i_wn2; src_psi_f[i] = pi_new;
                        for (const auto& ju : j_updates) { cur_swp_fis[ju.j] = ju.jp; cur_swn_fis[ju.j] = ju.jn; src_psi_f[ju.j] = ju.pj; }
                        for (const auto& ru : r_updates) { rwp_f[ru.k] = ru.kp; rwn_f[ru.k] = ru.kn; rpsi_f[ru.k] = ru.pk; }
                        sum_src_f += d_s_psi; sum_ring_f += d_r_psi;
                        improved = true;
                        if (!in_next[i]) { in_next[i] = 1; next_list.push_back(i); }
                        for (const auto& le : nbrs[i]) {
                            if (!in_next[le.j]) { in_next[le.j] = 1; next_list.push_back(le.j); }
                        }
                    }
                }
                if (!improved) break;
                for (int c : cand_list) {
                    if (!in_next[c]) { in_next[c] = 1; next_list.push_back(c); }
                }
                cand_list.swap(next_list);
            }
            if (cur_E_fis < best_target) {
                best_target = cur_E_fis;
                best_cand.valid = true;
                best_cand.is_fission = true;
                best_cand.stay.clear();
                best_cand.evac.clear();
                for (U u : all_src) {
                    int ci = lmap[u];
                    if (ci >= 0 && x_fis[ci] == 1) best_cand.evac.push_back(u);
                    else best_cand.stay.push_back(u);
                }
                best_cand.v_stay = vs_f;
                best_cand.v_evac = ve_f;
                best_cand.gain = ref_best - cur_E_fis;
            }
        }

        // Repair degenerate ve==0 (seed best feasible candidate) or ve > max_ve (greedily drop excess) before E->B CD
        bool need_recompute = false;
        if (ve == 0) {
            int seed_i = -1;
            double best_sc = 1e18;
            auto consider_seed = [&](int idx) {
                uint64_t vi = sp_vol[m_src[idx]];
                if (vs <= vi || static_cast<double>(vi) > max_ve) return;
                double sc = (variant == 1) ? th_bd[idx]
                    : (-(bd_wp[idx] - (1.0 + 0.5 * lam) * bd_wn[idx]) + (ext_stay_wp[idx] - (1.0 + 0.5 * lam) * ext_stay_wn[idx]));
                if (sc < best_sc) { best_sc = sc; seed_i = idx; }
            };
            if (!unlabeled.empty()) {
                for (int idx : unlabeled) consider_seed(idx);
            } else {
                for (int idx = 0; idx < n; ++idx) {
                    if (bd_wp[idx] > 0.0) consider_seed(idx);
                }
            }
            if (seed_i >= 0) {
                x_side[seed_i] = 1;
                need_recompute = true;
            }
        } else if (static_cast<double>(ve) > max_ve) {
            std::vector<std::pair<double, int>> evac_nodes;
            for (int idx = 0; idx < n; ++idx) {
                if (x_side[idx] == 1) {
                    double sc = (variant == 1) ? th_bd[idx]
                        : (-(bd_wp[idx] - (1.0 + 0.5 * lam) * bd_wn[idx]) + (ext_stay_wp[idx] - (1.0 + 0.5 * lam) * ext_stay_wn[idx]));
                    evac_nodes.push_back({sc, idx});
                }
            }
            std::sort(evac_nodes.begin(), evac_nodes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& kv : evac_nodes) {
                if (static_cast<double>(ve) <= max_ve) break;
                x_side[kv.second] = 0;
                ve -= sp_vol[m_src[kv.second]];
                vs += sp_vol[m_src[kv.second]];
                need_recompute = true;
            }
        }
        if (need_recompute) {
            vs = va_anchor; ve = 0;
            wp_cut_se = wn_cut_se = wp_st_b = wn_ev_b = 0.0;
            std::fill(cur_swp.begin(), cur_swp.end(), 0.0);
            std::fill(cur_swn.begin(), cur_swn.end(), 0.0);
            for (int i = 0; i < n; ++i) {
                uint64_t vi = sp_vol[m_src[i]];
                if (x_side[i] == 1) {
                    ve += vi; wn_ev_b += bd_wn[i];
                    wp_cut_se += ext_stay_wp[i]; wn_cut_se += ext_stay_wn[i];
                    cur_swp[i] += bd_wp[i]; cur_swn[i] += bd_wn[i];
                } else {
                    vs += vi; wp_st_b += bd_wp[i];
                    cur_swp[i] += ext_stay_wp[i]; cur_swn[i] += ext_stay_wn[i];
                }
                for (const auto& le : nbrs[i]) {
                    int j = le.j; double we = le.w;
                    if (x_side[i] == x_side[j]) {
                        if (we > 0.0) cur_swp[i] += we; else cur_swn[i] += (-we);
                    } else if (i < j) {
                        if (we > 0.0) wp_cut_se += we; else wn_cut_se += (-we);
                    }
                }
            }
            std::copy(r_base_wp.begin(), r_base_wp.end(), cur_rwp.begin());
            std::copy(r_base_wn.begin(), r_base_wn.end(), cur_rwn.begin());
            for (int i = 0; i < n; ++i) {
                if (x_side[i] == 1) {
                    for (const auto& ke : src_to_ring[i]) {
                        if (ke.w > 0.0) cur_rwp[ke.i] = std::max(0.0, cur_rwp[ke.i] - ke.w);
                        else cur_rwn[ke.i] = std::max(0.0, cur_rwn[ke.i] + ke.w);
                    }
                }
            }
            sum_ring_psi = 0.0;
            for (int k = 0; k < nr; ++k) {
                ring_psi[k] = lam * psi_eval(cur_rwp[k], cur_rwn[k], r0, conflict_mode);
                sum_ring_psi += ring_psi[k];
            }
        }
        if (ve == 0 || vs == 0 || static_cast<double>(ve) > max_ve) continue;

        std::copy(d_base_wp.begin(), d_base_wp.end(), cur_dwp.begin());
        std::copy(d_base_wn.begin(), d_base_wn.end(), cur_dwn.begin());
        for (int i = 0; i < n; ++i) {
            if (x_side[i] == 1) {
                for (const auto& ke : src_to_dst[i]) {
                    if (ke.w > 0.0) cur_dwp[ke.i] += ke.w;
                    else cur_dwn[ke.i] -= ke.w;
                }
            }
        }
        double sum_src_psi = 0.0, sum_dst_psi = 0.0;
        for (int i = 0; i < n; ++i) {
            src_psi[i] = lam * psi_eval(cur_swp[i], cur_swn[i], r0, conflict_mode);
            sum_src_psi += src_psi[i];
        }
        for (int k = 0; k < nd; ++k) {
            dst_psi[k] = lam * psi_eval(cur_dwp[k], cur_dwn[k], r0, conflict_mode);
            sum_dst_psi += dst_psi[k];
        }

        double cur_E = calc_E(vs, ve, wp_cut_se, wn_cut_se, wp_st_b, wn_ev_b, sum_src_psi, sum_ring_psi, sum_dst_psi);

        std::fill(in_cand.begin(), in_cand.end(), 0);
        cand_list.clear();
        auto add_cand = [&](int idx) {
            if (!in_cand[idx]) {
                in_cand[idx] = 1;
                cand_list.push_back(idx);
            }
        };
        if (qpbo_mode == 3) {
            for (int i = 0; i < n; ++i) add_cand(i);
        } else {
            for (int i : unlabeled) add_cand(i);
            for (int i = 0; i < n; ++i) {
                if (bd_wp[i] > 0.0 || bd_wn[i] > 0.0) add_cand(i);
                for (const auto& le : nbrs[i]) {
                    if (x_side[i] != x_side[le.j]) {
                        add_cand(i);
                        add_cand(le.j);
                    }
                }
            }
        }

        const int max_cd_sweeps = (qpbo_mode == 3) ? 6 : 3;
        for (int sweep = 0; sweep < max_cd_sweeps; ++sweep) {
            bool improved = false;
            std::fill(in_next.begin(), in_next.end(), 0);
            next_list.clear();
            for (int i : cand_list) {
                uint64_t vi = sp_vol[m_src[i]];
                int old_s = x_side[i];
                int new_s = 1 - old_s;
                uint64_t vs2, ve2;
                double wp_sb2, wn_evb2, d_wp_anchor, d_wn_anchor, i_wp2, i_wn2;
                if (new_s == 1) {
                    if (vs <= vi) continue;
                    vs2 = vs - vi;
                    ve2 = ve + vi;
                    if (static_cast<double>(ve2) > max_ve) continue;
                    wp_sb2 = wp_st_b - bd_wp[i];
                    wn_evb2 = wn_ev_b + bd_wn[i];
                    d_wp_anchor = ext_stay_wp[i];
                    d_wn_anchor = ext_stay_wn[i];
                    i_wp2 = cur_swp[i] - ext_stay_wp[i] + bd_wp[i];
                    i_wn2 = cur_swn[i] - ext_stay_wn[i] + bd_wn[i];
                } else {
                    if (ve <= vi) continue;
                    vs2 = vs + vi;
                    ve2 = ve - vi;
                    wp_sb2 = wp_st_b + bd_wp[i];
                    wn_evb2 = wn_ev_b - bd_wn[i];
                    d_wp_anchor = -ext_stay_wp[i];
                    d_wn_anchor = -ext_stay_wn[i];
                    i_wp2 = cur_swp[i] + ext_stay_wp[i] - bd_wp[i];
                    i_wn2 = cur_swn[i] + ext_stay_wn[i] - bd_wn[i];
                }

                double d_wp_se = d_wp_anchor, d_wn_se = d_wn_anchor, d_s_psi = 0.0;
                j_updates.clear();
                for (const auto& le : nbrs[i]) {
                    int j = le.j;
                    double we = le.w;
                    double jp, jn;
                    if (x_side[j] == old_s) {
                        if (we > 0.0) { d_wp_se += we; i_wp2 -= we; jp = cur_swp[j] - we; jn = cur_swn[j]; }
                        else { double wn = -we; d_wn_se += wn; i_wn2 -= wn; jp = cur_swp[j]; jn = cur_swn[j] - wn; }
                    } else {
                        if (we > 0.0) { d_wp_se -= we; i_wp2 += we; jp = cur_swp[j] + we; jn = cur_swn[j]; }
                        else { double wn = -we; d_wn_se -= wn; i_wn2 += wn; jp = cur_swp[j]; jn = cur_swn[j] + wn; }
                    }
                    jp = std::max(0.0, jp);
                    jn = std::max(0.0, jn);
                    double pj_new = lam * psi_eval(jp, jn, r0, conflict_mode);
                    d_s_psi += pj_new - src_psi[j];
                    j_updates.push_back({j, jp, jn, pj_new});
                }
                i_wp2 = std::max(0.0, i_wp2);
                i_wn2 = std::max(0.0, i_wn2);
                double pi_new = lam * psi_eval(i_wp2, i_wn2, r0, conflict_mode);
                d_s_psi += pi_new - src_psi[i];

                double d_d_psi = 0.0;
                k_updates.clear();
                double sgn = (new_s == 1) ? 1.0 : -1.0;
                for (const auto& ke : src_to_dst[i]) {
                    int k = ke.i;
                    double kp = cur_dwp[k], kn = cur_dwn[k];
                    if (ke.w > 0.0) kp += sgn * ke.w;
                    else kn += sgn * (-ke.w);
                    kp = std::max(0.0, kp);
                    kn = std::max(0.0, kn);
                    double pk_new = lam * psi_eval(kp, kn, r0, conflict_mode);
                    d_d_psi += pk_new - dst_psi[k];
                    k_updates.push_back({k, kp, kn, pk_new});
                }

                double d_r_psi = 0.0;
                r_updates.clear();
                for (const auto& ke : src_to_ring[i]) {
                    int k = ke.i;
                    double rp = cur_rwp[k], rn = cur_rwn[k];
                    if (ke.w > 0.0) rp -= sgn * ke.w;
                    else rn -= sgn * (-ke.w);
                    rp = std::max(0.0, rp);
                    rn = std::max(0.0, rn);
                    double pk_new = lam * psi_eval(rp, rn, r0, conflict_mode);
                    d_r_psi += pk_new - ring_psi[k];
                    r_updates.push_back({k, rp, rn, pk_new});
                }

                double new_E = calc_E(vs2, ve2, wp_cut_se + d_wp_se, wn_cut_se + d_wn_se,
                                      wp_sb2, wn_evb2, sum_src_psi + d_s_psi, sum_ring_psi + d_r_psi, sum_dst_psi + d_d_psi);
                if (new_E < cur_E - 1e-6) {
                    x_side[i] = new_s;
                    cur_E = new_E;
                    vs = vs2; ve = ve2;
                    wp_cut_se += d_wp_se; wn_cut_se += d_wn_se;
                    wp_st_b = wp_sb2; wn_ev_b = wn_evb2;
                    cur_swp[i] = i_wp2; cur_swn[i] = i_wn2; src_psi[i] = pi_new;
                    for (const auto& ju : j_updates) {
                        cur_swp[ju.j] = ju.jp; cur_swn[ju.j] = ju.jn; src_psi[ju.j] = ju.pj;
                    }
                    for (const auto& ku : k_updates) {
                        cur_dwp[ku.k] = ku.kp; cur_dwn[ku.k] = ku.kn; dst_psi[ku.k] = ku.pk;
                    }
                    for (const auto& ru : r_updates) {
                        cur_rwp[ru.k] = ru.kp; cur_rwn[ru.k] = ru.kn; ring_psi[ru.k] = ru.pk;
                    }
                    sum_src_psi += d_s_psi;
                    sum_dst_psi += d_d_psi;
                    sum_ring_psi += d_r_psi;
                    improved = true;
                    if (!in_next[i]) { in_next[i] = 1; next_list.push_back(i); }
                    for (const auto& le : nbrs[i]) {
                        if (!in_next[le.j]) { in_next[le.j] = 1; next_list.push_back(le.j); }
                    }
                }
            }
            if (!improved) break;
            for (int c : cand_list) {
                if (!in_next[c]) { in_next[c] = 1; next_list.push_back(c); }
            }
            cand_list.swap(next_list);
        }

        if (ve > 0 && static_cast<double>(ve) <= max_ve && cur_E < best_target) {
            best_target = cur_E;
            best_cand.valid = true;
            best_cand.is_fission = false;
            best_cand.stay.clear();
            best_cand.evac.clear();
            for (U u : all_src) {
                int ci = lmap[u];
                if (ci >= 0 && x_side[ci] == 1) best_cand.evac.push_back(u);
                else best_cand.stay.push_back(u);
            }
            best_cand.v_stay = vs;
            best_cand.v_evac = ve;
            best_cand.gain = ref_best - cur_E;
        }
    }

    for (U u : all_src) lmap[u] = -1;
    return best_cand;
}

static void compute_edge_weights_and_consts(
    U n_sp, size_t m,
    const float* q,
    const uint32_t* sp_vol,
    const uint32_t* edge_contact,
    const float* edge_sheet,
    int sp_mode,
    double sp_alpha,
    double r0, double beta, double min_wn_qpbo,
    int scale_normalize,
    int b_mode,
    int area_mode,
    double v_ref,
    double a_ref,
    double w_ref,
    std::vector<double>& w_q,
    double& eff_r0,
    double& eff_beta,
    double& eff_min_wn
) {
    w_q.resize(m);
    double sum_wpos = 0.0;
    uint64_t total_vol = 0;
    for (U s = 0; s < n_sp; ++s) total_vol += sp_vol[s];

    for (size_t i = 0; i < m; ++i) {
        double pc = std::clamp(static_cast<double>(q[i]), 0.0025, 0.9975);
        double scale_e = 1.0;
        if (b_mode == 1 && edge_contact) {
            double c = static_cast<double>(std::max<uint32_t>(1, edge_contact[i]));
            if (area_mode == 1) {
                scale_e = c / a_ref;
            } else if (area_mode == 2) {
                scale_e = std::sqrt(c / a_ref);
            }
        }
        double we = std::log((1.0 - pc) / pc) * scale_e;
        if (sp_mode >= 2 && edge_sheet && sp_alpha > 0.0) {
            double sh = std::clamp(static_cast<double>(edge_sheet[i]), 0.0, 1.0);
            double excess = std::max(0.0, sh - std::max(pc, 0.30));
            we -= sp_alpha * scale_e * excess;
        }
        w_q[i] = we;
        if (we > 0.0) sum_wpos += we;
    }

    eff_r0 = r0;
    eff_beta = beta;
    eff_min_wn = min_wn_qpbo;
    if (b_mode == 1) {
        eff_beta = beta / std::max(1.0, v_ref);
        eff_r0 = r0 * std::max(1e-6, w_ref);
        eff_min_wn = min_wn_qpbo * std::max(1e-6, w_ref);
    } else if (scale_normalize) {
        double v_mean = std::max(1.0, static_cast<double>(total_vol) / static_cast<double>(n_sp));
        double wpos_vmean = std::max(1.0, (2.0 * sum_wpos) / static_cast<double>(n_sp));
        eff_beta = beta / v_mean;
        eff_r0 = r0 * wpos_vmean;
        eff_min_wn = min_wn_qpbo * wpos_vmean;
    }
}

static void apply_spatial_residual(
    size_t m,
    const uint32_t* edge_contact,
    const float* edge_sheet,
    const std::vector<double>& w_q,
    int b_mode, int area_mode,
    double a_ref,
    int sp_mode, double sp_eta, double sp_tau,
    std::vector<double>& edge_wn_res
) {
    if (sp_mode < 1 || !edge_sheet || sp_eta <= 0.0) return;
    const double denom = std::max(1e-6, 1.0 - sp_tau);
    for (size_t i = 0; i < m; ++i) {
        if (w_q[i] <= 0.0) continue;
        double sh = std::clamp(static_cast<double>(edge_sheet[i]), 0.0, 1.0);
        if (sh <= sp_tau) continue;
        double scale_e = 1.0;
        if (b_mode == 1 && edge_contact) {
            double c = static_cast<double>(std::max<uint32_t>(1, edge_contact[i]));
            if (area_mode == 1) scale_e = c / std::max(1e-6, a_ref);
            else if (area_mode == 2) scale_e = std::sqrt(c / std::max(1e-6, a_ref));
        }
        edge_wn_res[i] += sp_eta * scale_e * ((sh - sp_tau) / denom);
    }
}

static void compute_scheme_a_edge_data(
    size_t m,
    const float* q,
    const uint32_t* edge_contact,
    const uint32_t* edge_hist,
    const std::vector<double>& w_q,
    int b_mode, int area_mode,
    int calib_mode, int res_gate, double alpha_q,
    double a_ref, double eta_res,
    std::vector<double>& edge_delta_sum,
    std::vector<double>& edge_wn_res
) {
    edge_delta_sum.resize(m);
    edge_wn_res.assign(m, 0.0);
    if (!edge_hist) throw std::runtime_error("edge_hist required when a_mode > 0");
    static const double BIN_CB[HBINS] = {
        0.5/16., 1.5/16., 2.5/16., 3.5/16., 4.5/16., 5.5/16., 6.5/16., 7.5/16.,
        8.5/16., 9.5/16., 10.5/16., 11.5/16., 12.5/16., 13.5/16., 14.5/16., 15.5/16.
    };
    static const double BIN_LOGIT[HBINS] = {
        std::log((0.5/16.)/(1.-0.5/16.)), std::log((1.5/16.)/(1.-1.5/16.)),
        std::log((2.5/16.)/(1.-2.5/16.)), std::log((3.5/16.)/(1.-3.5/16.)),
        std::log((4.5/16.)/(1.-4.5/16.)), std::log((5.5/16.)/(1.-5.5/16.)),
        std::log((6.5/16.)/(1.-6.5/16.)), std::log((7.5/16.)/(1.-7.5/16.)),
        std::log((8.5/16.)/(1.-8.5/16.)), std::log((9.5/16.)/(1.-9.5/16.)),
        std::log((10.5/16.)/(1.-10.5/16.)), std::log((11.5/16.)/(1.-11.5/16.)),
        std::log((12.5/16.)/(1.-12.5/16.)), std::log((13.5/16.)/(1.-13.5/16.)),
        std::log((14.5/16.)/(1.-14.5/16.)), std::log((15.5/16.)/(1.-15.5/16.))
    };
    const bool need_res = (eta_res > 0.0);
    const bool need_pm = (calib_mode != 1) || (need_res && res_gate >= 1);
    for (size_t i = 0; i < m; ++i) {
        const uint32_t* h = edge_hist + i * HBINS;
        uint64_t tot = 0;
        double sum_p = 0.0;
        uint64_t hi_cnt = 0, hi13_cnt = 0;
        double hi_logit_sum = 0.0, hi13_logit_sum = 0.0;
        uint64_t h64[HBINS];
        for (int b = 0; b < HBINS; ++b) {
            uint64_t hb = h[b];
            h64[b] = hb;
            tot += hb;
            if (need_pm) sum_p += static_cast<double>(hb) * BIN_CB[b];
            if (need_res && hb > 0) {
                if (b >= 11) {
                    hi_cnt += hb;
                    hi_logit_sum += static_cast<double>(hb) * BIN_LOGIT[b];
                }
                if (b >= 13) {
                    hi13_cnt += hb;
                    hi13_logit_sum += static_cast<double>(hb) * BIN_LOGIT[b];
                }
            }
        }
        double denom = static_cast<double>(std::max<uint64_t>(1ULL, tot));
        double pm = need_pm ? std::clamp(sum_p / denom, 0.0025, 0.9975) : 0.5;
        double p_base = (calib_mode == 1) ? hist_quantile(h64, alpha_q) : pm;
        double qe = std::clamp(static_cast<double>(q[i]), 0.0025, 0.9975);
        double l_qe = std::log((1.0 - qe) / qe);
        double l_pm = need_pm ? std::log((1.0 - pm) / pm) : 0.0;
        double delta_e = l_qe - std::log((1.0 - p_base) / p_base);
        uint64_t c_use = edge_contact ? static_cast<uint64_t>(std::max<uint32_t>(1U, edge_contact[i])) : std::max<uint64_t>(1ULL, tot);
        edge_delta_sum[i] = static_cast<double>(c_use) * delta_e;

        // Organelle-filtered residual tail conflict for edges inside u^- == 0 blind spot
        if (need_res && w_q[i] > 0.0) {
            bool fire = false;
            double f_use = 0.0, l_use = 0.0;
            if (res_gate == 0 && c_use >= 6ULL) {
                double f_hi = static_cast<double>(hi_cnt) / denom;
                if (f_hi >= 0.20) {
                    fire = true;
                    f_use = f_hi;
                    l_use = hi_logit_sum / static_cast<double>(hi_cnt);
                }
            } else if (res_gate >= 1 && c_use >= 16ULL && hi13_cnt >= 6ULL) {
                double f13 = static_cast<double>(hi13_cnt) / denom;
                double supp_gap = l_qe - l_pm;
                if (f13 >= 0.25 && supp_gap >= 2.0) {
                    fire = true;
                    f_use = f13;
                    l_use = hi13_logit_sum / static_cast<double>(hi13_cnt);
                }
            }
            if (fire) {
                double thr = (res_gate >= 1) ? 0.25 : 0.20;
                double g = std::clamp((f_use - thr) / 0.30, 0.0, 1.0);
                double scale_e = 1.0;
                if (b_mode == 1) {
                    if (area_mode == 1) scale_e = static_cast<double>(c_use) / a_ref;
                    else if (area_mode == 2) scale_e = std::sqrt(static_cast<double>(c_use) / a_ref);
                }
                edge_wn_res[i] = eta_res * g * scale_e * f_use * l_use;
            }
        }
    }
}

inline double scheme_a_cut_weight(
    const uint64_t* H,
    double delta_sum,
    double sum_w,
    uint32_t cnt,
    uint64_t contact_sum,
    double alpha_q,
    double alpha_dyn,
    int b_mode, int area_mode,
    double a_ref
) {
    if (alpha_dyn <= 1e-12) return sum_w;
    double pa = hist_quantile(H, alpha_q);
    double c_use = static_cast<double>(std::max<uint64_t>(1ULL, contact_sum));
    double l_dyn = std::log((1.0 - pa) / pa) + (delta_sum / c_use);
    static const double L_MAX = std::log(0.9975 / 0.0025);
    l_dyn = std::clamp(l_dyn, -L_MAX, L_MAX);
    double scale = static_cast<double>(cnt);
    if (b_mode == 1) {
        if (area_mode == 1) scale = c_use / a_ref;
        else if (area_mode == 2) scale = std::sqrt(c_use / a_ref);
    }
    double w_dyn = scale * l_dyn;
    if (alpha_dyn >= 1.0 - 1e-12) return w_dyn;
    return alpha_dyn * w_dyn + (1.0 - alpha_dyn) * sum_w;
}

static int solve_internal_v3(
    U n_sp, size_t m,
    const U* uv,
    const float* raw_cost,
    const float* q,
    const uint32_t* sp_vol,
    const uint32_t* edge_contact,
    const uint32_t* edge_hist,
    const uint32_t* sp_box_in,
    const float* edge_sheet,
    double lam, double r0, double beta,
    double min_wn_qpbo, double max_evac_frac,
    int variant, int qpbo_mode, int init_mode,
    int allow_fission, int scale_normalize,
    int b_mode, int area_mode, int prio_mode,
    int a_mode, int conflict_mode,
    int calib_mode, int dyn_prio, int a3_guard, int res_gate,
    int sp_mode, int patch_mode,
    double v_ref, double a_ref, double w_ref,
    double alpha_q, double alpha_dyn, double eta_res, double a3_guard_frac,
    double sp_eta, double sp_tau, double sp_alpha, double patch_rho,
    int audit_mode, uint32_t audit_max_comp_sps, uint32_t audit_max_comp_edges,
    uint64_t audit_max_total_edges, double audit_budget_ms,
    U* out_labels,
    U* out_draft,
    uint64_t* stats,
    uint64_t* prof_us,
    uint64_t* audit_stats,
    char* err, size_t cap,
    TraceCtx* trace = nullptr
) {
    try {
        using Clock = std::chrono::steady_clock;
        // Enforce explicit CPU-supported initialization modes (16=DMRC, 7=Mutex-MSF, 0/2/11/12=ablations).
        if (init_mode != 0 && init_mode != 2 && init_mode != 7 &&
            init_mode != 11 && init_mode != 12 && init_mode != 16)
            throw std::runtime_error("Supported CPU init_mode values are 16 (DMRC), 7 (Mutex-MSF), and ablations 0/2/11/12");
        if (!n_sp || n_sp > 6000000 || m > 40000000) throw std::runtime_error("graph capacity exceeded");
        if (!uv || (m > 0 && (!raw_cost || !q)) || !sp_vol || !out_labels || !out_draft) {
            throw std::runtime_error("null pointer argument");
        }
        if (!std::isfinite(lam) || !std::isfinite(r0) || !std::isfinite(beta) || lam < 0 || r0 < 0 || beta < 0) {
            throw std::runtime_error("invalid solver hyperparameters");
        }
        if (m == 0) {
            for (U s = 0; s < n_sp; ++s) { out_labels[s] = s; out_draft[s] = s; }
            if (stats) std::fill(stats, stats + 8, 0ULL);
            return 0;
        }

        for (size_t i = 0; i < m; ++i) {
            U u = uv[2 * i], v = uv[2 * i + 1];
            if (u >= n_sp || v >= n_sp || u >= v || !std::isfinite(raw_cost[i]) || !std::isfinite(q[i]) || q[i] < 0 || q[i] > 1) {
                throw std::runtime_error("invalid graph edge input");
            }
        }

        auto elapsed_us = [](const Clock::time_point& a, const Clock::time_point& b) -> uint64_t {
            return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        };
        uint64_t p_edge_us = 0, p_draft_prep_us = 0, p_draft_dmrc_us = 0, p_draft_sort_us = 0;
        uint64_t p_adj_init_us = 0, p_pair_init_us = 0, p_heap_init_us = 0;
        uint64_t p_heap_loop_us = 0, p_merge_us = 0, p_audit_us = 0, p_post_heap_us = 0;
        uint64_t a_cands = 0, a_audited = 0, a_splits = 0, a_nodes_vis = 0, a_edges_vis = 0;
        auto t0 = Clock::now();

        std::vector<double> w_q;
        double eff_r0 = 0.0, eff_beta = 0.0, eff_min_wn = 0.0;
        compute_edge_weights_and_consts(
            n_sp, m, q, sp_vol, edge_contact, edge_sheet, sp_mode, sp_alpha,
            r0, beta, min_wn_qpbo,
            scale_normalize, b_mode, area_mode, v_ref, a_ref, w_ref,
            w_q, eff_r0, eff_beta, eff_min_wn);

        const bool has_res = (a_mode >= 1 || (sp_mode >= 1 && edge_sheet != nullptr));
        const bool track_hist = (a_mode == 1 || a_mode == 3 || a_mode == 4 || (a_mode == 2 && dyn_prio > 0));
        const bool cut_uses_hist = (a_mode == 1 || a_mode == 3 || a_mode == 4);
        std::vector<double> edge_delta_sum, edge_wn_res;
        if (track_hist || (a_mode >= 1 && eta_res > 0.0)) {
            compute_scheme_a_edge_data(
                m, q, edge_contact, edge_hist, w_q,
                b_mode, area_mode, calib_mode, res_gate, alpha_q, a_ref, eta_res,
                edge_delta_sum, edge_wn_res);
        } else {
            edge_delta_sum.assign(m, 0.0);
            edge_wn_res.assign(m, 0.0);
        }
        apply_spatial_residual(
            m, edge_contact, edge_sheet, w_q,
            b_mode, area_mode, a_ref,
            sp_mode, sp_eta, sp_tau, edge_wn_res);

        std::vector<uint32_t> sp_box;
        uint32_t n_boxes = 1;
        if (patch_mode >= 1) {
            sp_box.resize(n_sp, 0U);
            if (sp_box_in) {
                uint32_t mx_b = 0;
                for (U s_i = 0; s_i < n_sp; ++s_i) mx_b = std::max(mx_b, sp_box_in[s_i]);
                if (mx_b <= 2000000U) {
                    for (U s_i = 0; s_i < n_sp; ++s_i) sp_box[s_i] = sp_box_in[s_i];
                    n_boxes = mx_b + 1U;
                } else {
                    std::vector<uint32_t> uniq(sp_box_in, sp_box_in + n_sp);
                    std::sort(uniq.begin(), uniq.end());
                    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
                    for (U s_i = 0; s_i < n_sp; ++s_i) {
                        sp_box[s_i] = static_cast<uint32_t>(
                            std::lower_bound(uniq.begin(), uniq.end(), sp_box_in[s_i]) - uniq.begin());
                    }
                    n_boxes = static_cast<uint32_t>(std::max<size_t>(1, uniq.size()));
                }
            }
        }

        auto t_ew_end = Clock::now();
        p_edge_us = elapsed_us(t0, t_ew_end);
        std::vector<U> dc(n_sp);
        U n_comp = 0;
        const bool ext_audit_only = ext_audit_seed != nullptr;
        ext_audit_gain = 0.0;
        if (ext_audit_only) {
            if (ext_audit_seed_count != n_sp || init_mode != 16 || audit_mode != 3)
                throw std::runtime_error("Unsupported seed size or configuration for single-pass BBA plug-in");
            std::unordered_map<U, U> compact;
            compact.reserve(n_sp);
            for (U s = 0; s < n_sp; ++s) {
                U label = ext_audit_seed[s];
                auto found = compact.try_emplace(label, n_comp);
                n_comp += found.second;
                dc[s] = found.first->second;
                out_draft[s] = label;
            }
        } else if (init_mode == 1) {
            auto td0 = Clock::now();
            std::vector<ego_dmrc::Record> records(m);
            for (size_t i = 0; i < m; ++i) {
                records[i] = {uv[2 * i], uv[2 * i + 1], -std::abs(raw_cost[i]), U(i), uint8_t(raw_cost[i] >= 0.f), {0, 0, 0, 0, 0, 0, 0}};
            }
            auto td1 = Clock::now();
            p_draft_prep_us = elapsed_us(td0, td1);
            std::vector<U> proposal(n_sp);
            ego_dmrc::Stats ds;
            throw std::runtime_error("Unsupported legacy GPU initialization mode; use init_mode=16 (DMRC)");
            std::vector<ego_dmrc::Record>().swap(records);
            auto td2 = Clock::now();
            p_draft_dmrc_us = elapsed_us(td1, td2);

            struct CandSort1 { float w; U idx; };
            std::vector<CandSort1> order;
            order.reserve(m / 4 + 16);
            for (size_t i = 0; i < m; ++i) {
                if (raw_cost[i] > 0.f && proposal[uv[2 * i]] == proposal[uv[2 * i + 1]]) {
                    order.push_back({raw_cost[i], static_cast<U>(i)});
                }
            }
            std::sort(order.begin(), order.end(), [](const CandSort1& a, const CandSort1& b) {
                return a.w != b.w ? a.w > b.w : a.idx < b.idx;
            });
            UF initial(n_sp);
            for (const auto& c : order) {
                initial.join(uv[2 * size_t(c.idx)], uv[2 * size_t(c.idx) + 1]);
            }
            std::vector<int32_t> root_to_dc(n_sp, -1);
            for (U s = 0; s < n_sp; ++s) {
                U r = initial.root(s);
                out_draft[s] = r;
                if (root_to_dc[r] < 0) root_to_dc[r] = static_cast<int32_t>(n_comp++);
                dc[s] = static_cast<U>(root_to_dc[r]);
            }
            p_draft_sort_us = elapsed_us(td2, Clock::now());
        } else if (init_mode == 3 || init_mode == 4 || init_mode == 5 || init_mode == 6 || init_mode == 13 || init_mode == 14 || init_mode == 15 || init_mode == 16) {
            // init_mode=16: Sign-Preserving Deterministic Multi-Round Contraction (DMRC, Algorithm 1)
            // with coarsening area bias b_coarse=0.7 and 16-bin boundary histogram tail filter.
            auto td0 = Clock::now();
            // init_mode 4/5: conservative margin draft; init_mode 6/13/14/15: margin=0.7 + histogram no-tail guard.
            const bool uses_hist_draft = (init_mode == 6 || init_mode == 13 || init_mode == 14 || init_mode == 15 || init_mode == 16);
            if (uses_hist_draft && !edge_hist) throw std::runtime_error("edge_hist required for init_mode=6/13/14/15/16");
            const double draft_margin = (init_mode == 4) ? 1.1 : ((init_mode == 5 || uses_hist_draft) ? 0.7 : 0.0);
            std::vector<double> w_draft(m);
            std::vector<uint8_t> has_tail;
            if (uses_hist_draft) has_tail.assign(m, 0);
            for (size_t i = 0; i < m; ++i) {
                double scale_i = 1.0;
                if (b_mode == 1 && edge_contact) {
                    double c = static_cast<double>(std::max<uint32_t>(1, edge_contact[i]));
                    if (area_mode == 1) scale_i = c / a_ref;
                    else if (area_mode == 2) scale_i = std::sqrt(c / a_ref);
                }
                w_draft[i] = w_q[i] - draft_margin * scale_i;
                if (uses_hist_draft) {
                    const uint32_t* h = edge_hist + i * HBINS;
                    uint64_t tot = 0, hi = 0;
                    for (int b = 0; b < HBINS; ++b) {
                        tot += h[b];
                        if (b >= 11) hi += h[b];
                    }
                    if (hi >= 3 && static_cast<double>(hi) >= 0.10 * static_cast<double>(std::max<uint64_t>(1ULL, tot))) {
                        has_tail[i] = 1;
                    }
                }
            }
            std::vector<ego_dmrc::Record> records(m);
            for (size_t i = 0; i < m; ++i) {
                float wi = static_cast<float>(w_draft[i]);
                records[i] = {uv[2 * i], uv[2 * i + 1], -std::abs(wi), U(i), uint8_t(wi >= 0.f), {0, 0, 0, 0, 0, 0, 0}};
            }
            auto td1 = Clock::now();
            p_draft_prep_us = elapsed_us(td0, td1);
            std::vector<U> proposal(n_sp);
            ego_dmrc::Stats ds;
            if (init_mode == 16)
                ego_dmrc::run(n_sp, records.data(), m, proposal.data(), &ds);
            else
                throw std::runtime_error("Unsupported legacy GPU initialization mode; use init_mode=16 (DMRC)");
            std::vector<ego_dmrc::Record>().swap(records);
            auto td2 = Clock::now();
            p_draft_dmrc_us = elapsed_us(td1, td2);

            std::vector<uint8_t> unfreeze_prop;
            if (init_mode == 13 || init_mode == 14 || init_mode == 15) {
                U max_p = 0;
                for (U s = 0; s < n_sp; ++s) {
                    if (proposal[s] > max_p) max_p = proposal[s];
                }
                unfreeze_prop.assign(static_cast<size_t>(max_p) + 1ULL, 0);
                if (init_mode == 13) {
                    for (size_t i = 0; i < m; ++i) {
                        U pu = proposal[uv[2 * i]];
                        if (pu == proposal[uv[2 * i + 1]]) {
                            if (w_q[i] < 0.0 || (has_res && edge_wn_res[i] > 0.0)) {
                                unfreeze_prop[pu] = 1;
                            }
                        }
                    }
                } else if (init_mode == 14) {
                    std::vector<double> prop_neg_sum(static_cast<size_t>(max_p) + 1ULL, 0.0);
                    for (size_t i = 0; i < m; ++i) {
                        U pu = proposal[uv[2 * i]];
                        if (pu == proposal[uv[2 * i + 1]]) {
                            double wr = has_res ? edge_wn_res[i] : 0.0;
                            double neg_i = (w_q[i] < 0.0 ? -w_q[i] : 0.0) + (wr > 0.0 ? wr : 0.0);
                            if (neg_i > 0.0) prop_neg_sum[pu] += neg_i;
                            if ((w_q[i] - wr) < -0.5) unfreeze_prop[pu] = 1;
                        }
                    }
                    for (size_t p = 0; p < prop_neg_sum.size(); ++p) {
                        if (prop_neg_sum[p] > 0.5) unfreeze_prop[p] = 1;
                    }
                } else {
                    std::vector<double> prop_pos_sum(static_cast<size_t>(max_p) + 1ULL, 0.0);
                    std::vector<double> prop_neg_sum(static_cast<size_t>(max_p) + 1ULL, 0.0);
                    for (size_t i = 0; i < m; ++i) {
                        U pu = proposal[uv[2 * i]];
                        if (pu == proposal[uv[2 * i + 1]]) {
                            if (w_q[i] > 0.0) prop_pos_sum[pu] += w_q[i];
                            double wr = has_res ? edge_wn_res[i] : 0.0;
                            double neg_i = (w_q[i] < 0.0 ? -w_q[i] : 0.0) + (wr > 0.0 ? wr : 0.0);
                            if (neg_i > 0.0) prop_neg_sum[pu] += neg_i;
                        }
                    }
                    for (size_t p = 0; p < prop_neg_sum.size(); ++p) {
                        if (prop_neg_sum[p] > std::max(3.0, 0.10 * prop_pos_sum[p])) unfreeze_prop[p] = 1;
                    }
                }
            }

            struct CandSort { double w; U idx; };
            std::vector<CandSort> order;
            order.reserve(m / 4 + 16);
            for (size_t i = 0; i < m; ++i) {
                U pu = proposal[uv[2 * i]];
                if (w_draft[i] > 0.0 && pu == proposal[uv[2 * i + 1]]) {
                    if (uses_hist_draft && has_tail[i]) continue;
                    if ((init_mode == 13 || init_mode == 14 || init_mode == 15) && unfreeze_prop[pu]) continue;
                    order.push_back({w_draft[i], static_cast<U>(i)});
                }
            }
            std::sort(order.begin(), order.end(), [](const CandSort& a, const CandSort& b) {
                return a.w != b.w ? a.w > b.w : a.idx < b.idx;
            });
            UF initial(n_sp);
            for (const auto& c : order) {
                initial.join(uv[2 * size_t(c.idx)], uv[2 * size_t(c.idx) + 1]);
            }
            std::vector<int32_t> root_to_dc(n_sp, -1);
            for (U s = 0; s < n_sp; ++s) {
                U r = initial.root(s);
                out_draft[s] = r;
                if (root_to_dc[r] < 0) root_to_dc[r] = static_cast<int32_t>(n_comp++);
                dc[s] = static_cast<U>(root_to_dc[r]);
            }
            p_draft_sort_us = elapsed_us(td2, Clock::now());
        } else if (init_mode == 2) {
            auto td2 = Clock::now();
            // Confidence-ordered Mutex-MSF purely on calibrated q (mutexes win ties; per-face confidence |logit(q)|)
            std::vector<double> conf(m);
            for (size_t i = 0; i < m; ++i) {
                double pc = std::clamp(static_cast<double>(q[i]), 0.0025, 0.9975);
                conf[i] = std::abs(std::log((1.0 - pc) / pc));
            }
            std::vector<size_t> order(m);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (conf[a] != conf[b]) return conf[a] > conf[b];
                bool na = (w_q[a] <= 0.0), nb = (w_q[b] <= 0.0);
                if (na != nb) return na;
                uint32_t ca = edge_contact ? edge_contact[a] : 1U;
                uint32_t cb = edge_contact ? edge_contact[b] : 1U;
                if (ca != cb) return ca > cb;
                return a < b;
            });
            UF uf(n_sp);
            std::vector<std::unordered_set<U>> mutex_of(n_sp);
            for (size_t i : order) {
                U ru = uf.root(uv[2 * i]);
                U rv = uf.root(uv[2 * i + 1]);
                if (ru == rv) continue;
                double we = w_q[i];
                if (we <= 0.0) {
                    mutex_of[ru].insert(rv);
                    mutex_of[rv].insert(ru);
                } else {
                    if (mutex_of[ru].count(rv)) continue;
                    // Merge into root with larger mutex set or larger UF size
                    uf.join(ru, rv);
                    U keep = uf.root(ru);
                    U drop = (keep == ru) ? rv : ru;
                    for (U c : mutex_of[drop]) {
                        mutex_of[c].erase(drop);
                        if (c != keep) {
                            mutex_of[c].insert(keep);
                            mutex_of[keep].insert(c);
                        }
                    }
                    std::unordered_set<U>().swap(mutex_of[drop]);
                }
            }
            std::vector<std::unordered_set<U>>().swap(mutex_of);
            std::vector<int32_t> root_to_dc(n_sp, -1);
            for (U s = 0; s < n_sp; ++s) {
                U r = uf.root(s);
                out_draft[s] = r;
                if (root_to_dc[r] < 0) root_to_dc[r] = static_cast<int32_t>(n_comp++);
                dc[s] = static_cast<U>(root_to_dc[r]);
            }
            p_draft_sort_us = elapsed_us(td2, Clock::now());
        } else if (init_mode == 7) {
            // init_mode=7: Single-pass Mutex-MSF initialization ablation on coarsening scores with histogram tail filter.
            if (!edge_hist) throw std::runtime_error("edge_hist required for init_mode=7");
            auto td0 = Clock::now();
            struct FastEdge { float score; U idx; uint8_t is_pos; };
            std::vector<FastEdge> fedges;
            fedges.reserve(m);
            for (size_t i = 0; i < m; ++i) {
                double scale_i = 1.0;
                if (b_mode == 1 && edge_contact) {
                    double c = static_cast<double>(std::max<uint32_t>(1, edge_contact[i]));
                    if (area_mode == 1) scale_i = c / a_ref;
                    else if (area_mode == 2) scale_i = std::sqrt(c / a_ref);
                }
                double wd = w_q[i] - 0.7 * scale_i;
                const uint32_t* h = edge_hist + i * HBINS;
                uint64_t tot = 0, hi = 0;
                for (int b = 0; b < HBINS; ++b) {
                    tot += h[b];
                    if (b >= 11) hi += h[b];
                }
                bool tail = (hi >= 3 && static_cast<double>(hi) >= 0.10 * static_cast<double>(std::max<uint64_t>(1ULL, tot)));
                if (wd > 0.0 && !tail) {
                    fedges.push_back({static_cast<float>(wd), static_cast<U>(i), 1});
                } else if (w_q[i] <= 0.0) {
                    fedges.push_back({static_cast<float>(-w_q[i]), static_cast<U>(i), 0});
                }
            }
            auto td1 = Clock::now();
            p_draft_prep_us = elapsed_us(td0, td1);
            std::sort(fedges.begin(), fedges.end(), [](const FastEdge& a, const FastEdge& b) {
                if (a.score != b.score) return a.score > b.score;
                if (a.is_pos != b.is_pos) return a.is_pos < b.is_pos;
                return a.idx < b.idx;
            });
            auto td2 = Clock::now();
            p_draft_dmrc_us = elapsed_us(td1, td2);

            UF uf(n_sp);
            std::vector<std::vector<U>> mutex_of(n_sp);
            auto has_mutex = [&](U ru, U rv) -> bool {
                const auto& mu = (mutex_of[ru].size() <= mutex_of[rv].size()) ? mutex_of[ru] : mutex_of[rv];
                U tgt = (mutex_of[ru].size() <= mutex_of[rv].size()) ? rv : ru;
                return std::binary_search(mu.begin(), mu.end(), tgt);
            };
            auto insert_sorted = [](std::vector<U>& vec, U x) {
                auto it = std::lower_bound(vec.begin(), vec.end(), x);
                if (it == vec.end() || *it != x) vec.insert(it, x);
            };
            for (const auto& fe : fedges) {
                size_t i = static_cast<size_t>(fe.idx);
                U ru = uf.root(uv[2 * i]);
                U rv = uf.root(uv[2 * i + 1]);
                if (ru == rv) continue;
                if (!fe.is_pos) {
                    insert_sorted(mutex_of[ru], rv);
                    insert_sorted(mutex_of[rv], ru);
                } else {
                    if (has_mutex(ru, rv)) continue;
                    uf.join(ru, rv);
                    U keep = uf.root(ru);
                    U drop = (keep == ru) ? rv : ru;
                    for (U c : mutex_of[drop]) {
                        auto& mc = mutex_of[c];
                        auto it = std::lower_bound(mc.begin(), mc.end(), drop);
                        if (it != mc.end() && *it == drop) mc.erase(it);
                        if (c != keep) {
                            insert_sorted(mc, keep);
                            insert_sorted(mutex_of[keep], c);
                        }
                    }
                    std::vector<U>().swap(mutex_of[drop]);
                }
            }
            std::vector<int32_t> root_to_dc(n_sp, -1);
            for (U s = 0; s < n_sp; ++s) {
                U r = uf.root(s);
                out_draft[s] = r;
                if (root_to_dc[r] < 0) root_to_dc[r] = static_cast<int32_t>(n_comp++);
                dc[s] = static_cast<U>(root_to_dc[r]);
            }
            p_draft_sort_us = elapsed_us(td2, Clock::now());
        } else if (init_mode == 8) {
            // init_mode=8 (legacy ablation): Conflict-free pre-contraction.
            if (!edge_hist) throw std::runtime_error("edge_hist required for init_mode=8");
            auto td0 = Clock::now();
            std::vector<double> w_draft(m);
            std::vector<uint8_t> has_tail(m, 0);
            std::vector<uint8_t> node_has_neg(n_sp, 0);
            for (size_t i = 0; i < m; ++i) {
                double scale_i = 1.0;
                if (b_mode == 1 && edge_contact) {
                    double c = static_cast<double>(std::max<uint32_t>(1, edge_contact[i]));
                    if (area_mode == 1) scale_i = c / a_ref;
                    else if (area_mode == 2) scale_i = std::sqrt(c / a_ref);
                }
                w_draft[i] = w_q[i] - 0.7 * scale_i;
                const uint32_t* h = edge_hist + i * HBINS;
                uint64_t tot = 0, hi = 0;
                for (int b = 0; b < HBINS; ++b) {
                    tot += h[b];
                    if (b >= 11) hi += h[b];
                }
                if (hi >= 3 && static_cast<double>(hi) >= 0.10 * static_cast<double>(std::max<uint64_t>(1ULL, tot))) {
                    has_tail[i] = 1;
                }
                if (w_draft[i] <= 0.0 || has_tail[i]) {
                    node_has_neg[uv[2 * i]] = 1;
                    node_has_neg[uv[2 * i + 1]] = 1;
                }
            }
            UF pre_uf(n_sp);
            for (size_t i = 0; i < m; ++i) {
                if (w_draft[i] > 0.0 && !has_tail[i]) {
                    U u0 = uv[2 * i], v0 = uv[2 * i + 1];
                    if (!node_has_neg[u0] && !node_has_neg[v0]) {
                        pre_uf.join(u0, v0);
                    }
                }
            }
            std::vector<int32_t> qmap(n_sp, -1);
            U n_q = 0;
            for (U s = 0; s < n_sp; ++s) {
                U r = pre_uf.root(s);
                if (qmap[r] < 0) qmap[r] = static_cast<int32_t>(n_q++);
            }
            std::vector<U> node_to_q(n_sp);
            for (U s = 0; s < n_sp; ++s) node_to_q[s] = static_cast<U>(qmap[pre_uf.root(s)]);

            // Aggregate edges into quotient graph sorted by (qu, qv)
            struct QEdge { uint64_t key; double w; };
            std::vector<QEdge> qedges;
            qedges.reserve(m / 2 + 16);
            for (size_t i = 0; i < m; ++i) {
                U qu = node_to_q[uv[2 * i]], qv = node_to_q[uv[2 * i + 1]];
                if (qu == qv) continue;
                if (qu > qv) std::swap(qu, qv);
                qedges.push_back({(static_cast<uint64_t>(qu) << 32) | qv, w_draft[i]});
            }
            std::sort(qedges.begin(), qedges.end(), [](const QEdge& a, const QEdge& b) { return a.key < b.key; });
            std::vector<ego_dmrc::Record> records;
            records.reserve(qedges.size());
            std::vector<U> q_u, q_v;
            std::vector<double> q_w;
            q_u.reserve(qedges.size()); q_v.reserve(qedges.size()); q_w.reserve(qedges.size());
            for (size_t i = 0; i < qedges.size();) {
                size_t j = i;
                double sw = 0.0;
                while (j < qedges.size() && qedges[j].key == qedges[i].key) { sw += qedges[j].w; ++j; }
                U qu = static_cast<U>(qedges[i].key >> 32), qv = static_cast<U>(qedges[i].key);
                float wf = static_cast<float>(sw);
                U eid_q = static_cast<U>(records.size());
                records.push_back({qu, qv, -std::abs(wf), eid_q, uint8_t(wf >= 0.f), {0, 0, 0, 0, 0, 0, 0}});
                q_u.push_back(qu); q_v.push_back(qv); q_w.push_back(sw);
                i = j;
            }
            auto td1 = Clock::now();
            p_draft_prep_us = elapsed_us(td0, td1);
            std::vector<U> q_prop(n_q);
            if (!records.empty()) {
                ego_dmrc::Stats ds;
                throw std::runtime_error("Unsupported legacy GPU initialization mode; use init_mode=16 (DMRC)");
            } else {
                std::iota(q_prop.begin(), q_prop.end(), 0);
            }
            std::vector<ego_dmrc::Record>().swap(records);
            auto td2 = Clock::now();
            p_draft_dmrc_us = elapsed_us(td1, td2);

            UF initial(n_sp);
            for (size_t i = 0; i < m; ++i) {
                if (w_draft[i] > 0.0 && !has_tail[i]) {
                    U u0 = uv[2 * i], v0 = uv[2 * i + 1];
                    if (q_prop[node_to_q[u0]] == q_prop[node_to_q[v0]]) {
                        initial.join(u0, v0);
                    }
                }
            }
            std::vector<int32_t> root_to_dc(n_sp, -1);
            for (U s = 0; s < n_sp; ++s) {
                U r = initial.root(s);
                out_draft[s] = r;
                if (root_to_dc[r] < 0) root_to_dc[r] = static_cast<int32_t>(n_comp++);
                dc[s] = static_cast<U>(root_to_dc[r]);
            }
            p_draft_sort_us = elapsed_us(td2, Clock::now());
        } else if (init_mode == 9 || init_mode == 10) {
            if (!edge_hist) throw std::runtime_error("edge_hist required for init_mode=9/10");
            auto td0 = Clock::now();
            const double margin_k = (init_mode == 9) ? 0.7 : 0.0;
            std::vector<double> w_draft(m);
            std::vector<uint8_t> has_tail(m, 0);
            std::vector<ego_dmrc::Record> records(m);
            for (size_t i = 0; i < m; ++i) {
                double scale_i = 1.0;
                if (b_mode == 1 && edge_contact) {
                    double c = static_cast<double>(std::max<uint32_t>(1, edge_contact[i]));
                    if (area_mode == 1) scale_i = c / a_ref;
                    else if (area_mode == 2) scale_i = std::sqrt(c / a_ref);
                }
                double wd = w_q[i] - (has_res ? edge_wn_res[i] : 0.0) - margin_k * scale_i;
                w_draft[i] = wd;
                const uint32_t* h = edge_hist + i * HBINS;
                uint64_t tot = 0, hi = 0;
                for (int b = 0; b < HBINS; ++b) {
                    tot += h[b];
                    if (b >= 11) hi += h[b];
                }
                if (hi >= 3 && static_cast<double>(hi) >= 0.10 * static_cast<double>(std::max<uint64_t>(1ULL, tot))) {
                    has_tail[i] = 1;
                }
                float wf = static_cast<float>(wd);
                records[i] = {uv[2 * i], uv[2 * i + 1], -std::abs(wf), U(i), uint8_t(wf >= 0.f), {0, 0, 0, 0, 0, 0, 0}};
            }
            auto td1 = Clock::now();
            p_draft_prep_us = elapsed_us(td0, td1);
            std::vector<U> proposal(n_sp);
            ego_dmrc::Stats ds;
            throw std::runtime_error("Unsupported legacy GPU initialization mode; use init_mode=16 (DMRC)");
            std::vector<ego_dmrc::Record>().swap(records);
            auto td2 = Clock::now();
            p_draft_dmrc_us = elapsed_us(td1, td2);

            struct CandSort9 { double w; U idx; };
            std::vector<CandSort9> order;
            order.reserve(m / 4 + 16);
            for (size_t i = 0; i < m; ++i) {
                if (w_draft[i] > 0.0 && !has_tail[i] && proposal[uv[2 * i]] == proposal[uv[2 * i + 1]]) {
                    order.push_back({w_draft[i], static_cast<U>(i)});
                }
            }
            std::sort(order.begin(), order.end(), [](const CandSort9& a, const CandSort9& b) {
                return a.w != b.w ? a.w > b.w : a.idx < b.idx;
            });
            UF initial(n_sp);
            for (const auto& c : order) {
                initial.join(uv[2 * size_t(c.idx)], uv[2 * size_t(c.idx) + 1]);
            }
            std::vector<int32_t> root_to_dc(n_sp, -1);
            for (U s = 0; s < n_sp; ++s) {
                U r = initial.root(s);
                out_draft[s] = r;
                if (root_to_dc[r] < 0) root_to_dc[r] = static_cast<int32_t>(n_comp++);
                dc[s] = static_cast<U>(root_to_dc[r]);
            }
            p_draft_sort_us = elapsed_us(td2, Clock::now());
        } else {
            n_comp = n_sp;
            for (U s = 0; s < n_sp; ++s) {
                out_draft[s] = s;
                dc[s] = s;
            }
        }

        auto t1 = Clock::now();

        std::vector<U> deg(n_sp, 0);
        for (size_t i = 0; i < m; ++i) { ++deg[uv[2 * i]]; ++deg[uv[2 * i + 1]]; }
        std::vector<std::vector<AdjEntry>> sp_adj(n_sp);
        for (U s = 0; s < n_sp; ++s) sp_adj[s].reserve(deg[s]);
        std::vector<U>().swap(deg);
        for (size_t i = 0; i < m; ++i) {
            U u0 = uv[2 * i], v0 = uv[2 * i + 1];
            sp_adj[u0].push_back({v0, static_cast<U>(i)});
            sp_adj[v0].push_back({u0, static_cast<U>(i)});
        }

        std::vector<U> par(n_comp);
        std::iota(par.begin(), par.end(), 0);
        auto comp_root = [&](U c) -> U {
            while (par[c] != c) {
                par[c] = par[par[c]];
                c = par[c];
            }
            return c;
        };

        std::vector<int32_t> comp_head(n_comp, -1), comp_tail(n_comp, -1);
        std::vector<int32_t> sp_next(n_sp, -1);
        std::vector<uint64_t> comp_vol(n_comp, 0);

        for (U s = 0; s < n_sp; ++s) {
            U c = dc[s];
            comp_vol[c] += sp_vol[s];
            if (comp_head[c] == -1) {
                comp_head[c] = comp_tail[c] = static_cast<int32_t>(s);
            } else {
                sp_next[comp_tail[c]] = static_cast<int32_t>(s);
                comp_tail[c] = static_cast<int32_t>(s);
            }
        }

        // Optional move-trajectory tracing state (zero cost when trace == nullptr)
        std::vector<std::unordered_map<uint32_t, uint64_t>> comp_gt;
        std::vector<uint64_t> comp_gt_tot;
        double trace_tp = 0.0, trace_pp = 0.0;
        uint64_t trace_step = 0;
        bool trace_in_audit = false;
        if (trace) {
            comp_gt.resize(n_comp);
            comp_gt_tot.assign(n_comp, 0ULL);
            for (U s = 0; s < n_sp; ++s) {
                U c = dc[s];
                uint32_t b0 = trace->sp_gt_off[s], b1 = trace->sp_gt_off[s + 1];
                for (uint32_t p = b0; p < b1; ++p) {
                    uint32_t gid = trace->sp_gt_id[p];
                    uint64_t cnt = static_cast<uint64_t>(trace->sp_gt_cnt[p]);
                    comp_gt[c][gid] += cnt;
                    comp_gt_tot[c] += cnt;
                }
            }
            for (U c = 0; c < n_comp; ++c) {
                double tv = static_cast<double>(comp_gt_tot[c]);
                trace_pp += tv * (tv - 1.0);
                for (const auto& kv : comp_gt[c]) {
                    double gv = static_cast<double>(kv.second);
                    trace_tp += gv * (gv - 1.0);
                }
            }
        }
        auto trace_cur_are = [&](double tp, double pp) -> double {
            double prec = tp / std::max(pp, 1.0);
            double rec = tp / std::max(trace ? trace->sum_gt2 : 1.0, 1.0);
            return 1.0 - (2.0 * prec * rec) / std::max(prec + rec, 1e-30);
        };
        auto trace_eval_merge_gt = [&](U a, U b, double& dfm, double& dfs, double& next_are) {
            double dtp = 0.0;
            const auto& ma = comp_gt[a];
            const auto& mb = comp_gt[b];
            const auto& msmall = (ma.size() <= mb.size()) ? ma : mb;
            const auto& mlarge = (ma.size() <= mb.size()) ? mb : ma;
            for (const auto& kv : msmall) {
                auto it = mlarge.find(kv.first);
                if (it != mlarge.end()) {
                    dtp += 2.0 * static_cast<double>(kv.second) * static_cast<double>(it->second);
                }
            }
            double dpp = 2.0 * static_cast<double>(comp_gt_tot[a]) * static_cast<double>(comp_gt_tot[b]);
            dfm = dpp - dtp;
            dfs = -dtp;
            next_are = trace_cur_are(trace_tp + dtp, trace_pp + dpp);
        };
        auto trace_apply_merge_gt = [&](U keep_c, U drop_c) {
            double dtp = 0.0;
            for (const auto& kv : comp_gt[drop_c]) {
                auto& dst_ref = comp_gt[keep_c][kv.first];
                dtp += 2.0 * static_cast<double>(dst_ref) * static_cast<double>(kv.second);
                dst_ref += kv.second;
            }
            double dpp = 2.0 * static_cast<double>(comp_gt_tot[keep_c]) * static_cast<double>(comp_gt_tot[drop_c]);
            comp_gt_tot[keep_c] += comp_gt_tot[drop_c];
            comp_gt_tot[drop_c] = 0ULL;
            std::unordered_map<uint32_t, uint64_t>().swap(comp_gt[drop_c]);
            trace_tp += dtp;
            trace_pp += dpp;
        };

        std::vector<double> u_wp_in(n_sp, 0.0), u_wn_in(n_sp, 0.0);
        std::vector<std::vector<PatchRec>> comp_patches;
        std::vector<uint32_t> box_ts;
        uint32_t cur_box_ts = 0;
        std::vector<double> box_dwn;
        std::vector<uint32_t> touched_boxes;
        std::vector<PatchDelta> patch_dlist_buf;
        std::vector<PatchRec> patch_out_buf;
        if (patch_mode >= 1) {
            comp_patches.resize(n_comp);
            box_ts.assign(n_boxes, 0U);
            box_dwn.assign(n_boxes, 0.0);
            touched_boxes.reserve(64);
            patch_dlist_buf.reserve(128);
            patch_out_buf.reserve(256);
            for (U s_i = 0; s_i < n_sp; ++s_i) {
                comp_patches[dc[s_i]].push_back({sp_box[s_i], sp_vol[s_i], 0.0});
            }
        }
        auto wp_patch = [&](uint64_t vol) -> double {
            double vr = static_cast<double>(vol) / std::max(1.0, v_ref);
            if (patch_mode == 2) return patch_rho * std::sqrt(std::max(0.0, vr));
            return patch_rho * vr;
        };
        auto edge_wn_tot = [&](size_t eid) -> double {
            double we = w_q[eid];
            double wn = (we < 0.0) ? -we : 0.0;
            if (has_res && edge_wn_res[eid] > 0.0) wn += edge_wn_res[eid];
            return wn;
        };
        auto patch_find = [&](U c, uint32_t bx) -> std::pair<uint64_t, double> {
            const auto& vec = comp_patches[c];
            size_t lo = 0, hi = vec.size();
            while (lo < hi) {
                size_t mid = (lo + hi) >> 1;
                if (vec[mid].box < bx) lo = mid + 1;
                else hi = mid;
            }
            if (lo < vec.size() && vec[lo].box == bx) return {vec[lo].vol, vec[lo].wn};
            return {0ULL, 0.0};
        };
        auto coalesce_patches = [&](std::vector<PatchRec>& vec) {
            if (vec.size() <= 1) {
                if (vec.size() == 1 && vec[0].vol == 0ULL && vec[0].wn <= 1e-12) vec.clear();
                return;
            }
            std::sort(vec.begin(), vec.end(), [](const PatchRec& x, const PatchRec& y) { return x.box < y.box; });
            size_t wr_i = 0;
            for (size_t i = 0; i < vec.size();) {
                uint32_t bx = vec[i].box;
                uint64_t v_acc = 0;
                double w_acc = 0.0;
                while (i < vec.size() && vec[i].box == bx) {
                    v_acc += vec[i].vol;
                    w_acc += vec[i].wn;
                    ++i;
                }
                if (v_acc > 0ULL || w_acc > 1e-12) {
                    vec[wr_i++] = {bx, v_acc, w_acc};
                }
            }
            vec.resize(wr_i);
        };
        auto apply_patch_deltas = [&](U c, const std::vector<PatchDelta>& deltas) {
            if (deltas.empty()) return;
            const auto& src_v = comp_patches[c];
            patch_out_buf.clear();
            patch_out_buf.reserve(src_v.size() + deltas.size());
            size_t i = 0, j = 0;
            while (i < src_v.size() || j < deltas.size()) {
                if (j == deltas.size() || (i < src_v.size() && src_v[i].box < deltas[j].box)) {
                    patch_out_buf.push_back(src_v[i++]);
                } else if (i == src_v.size() || deltas[j].box < src_v[i].box) {
                    uint64_t nv = (deltas[j].dvol > 0) ? static_cast<uint64_t>(deltas[j].dvol) : 0ULL;
                    double nw = std::max(0.0, deltas[j].dwn);
                    if (nv > 0ULL || nw > 1e-12) patch_out_buf.push_back({deltas[j].box, nv, nw});
                    ++j;
                } else {
                    int64_t sv = static_cast<int64_t>(src_v[i].vol) + deltas[j].dvol;
                    uint64_t nv = (sv > 0) ? static_cast<uint64_t>(sv) : 0ULL;
                    double nw = std::max(0.0, src_v[i].wn + deltas[j].dwn);
                    if (nv > 0ULL || nw > 1e-12) patch_out_buf.push_back({src_v[i].box, nv, nw});
                    ++i; ++j;
                }
            }
            comp_patches[c].assign(patch_out_buf.begin(), patch_out_buf.end());
        };
        std::vector<std::unordered_map<U, int32_t>> sym(n_comp);
        std::vector<int32_t> edge_pid(m, -1), edge_prev(m, -1), edge_next(m, -1);
        std::vector<PairRec> pairs;
        pairs.reserve(std::min<size_t>(m, 2000000));
        std::vector<std::array<uint64_t, HBINS>> pair_hist;
        if (track_hist) pair_hist.reserve(std::min<size_t>(m, 2000000));
        std::vector<int32_t> free_pids;

        auto alloc_pair = [&](U a, U b) -> int32_t {
            if (a > b) std::swap(a, b);
            int32_t pid;
            if (!free_pids.empty()) {
                pid = free_pids.back();
                free_pids.pop_back();
                pairs[pid] = {a, b, 0, 0, 0.0, 0.0, 0.0, 0.0, -1, -1, true};
                if (track_hist) pair_hist[pid].fill(0ULL);
            } else {
                pid = static_cast<int32_t>(pairs.size());
                pairs.push_back({a, b, 0, 0, 0.0, 0.0, 0.0, 0.0, -1, -1, true});
                if (track_hist) pair_hist.push_back(std::array<uint64_t, HBINS>{});
            }
            sym[a].emplace(b, pid);
            sym[b].emplace(a, pid);
            return pid;
        };

        auto free_pair = [&](int32_t pid) {
            PairRec& pr = pairs[pid];
            sym[pr.a].erase(pr.b);
            sym[pr.b].erase(pr.a);
            pr.alive = false;
            pr.cnt = 0;
            pr.contact_sum = 0;
            pr.delta_sum = 0.0;
            pr.sum_w = 0.0;
            if (track_hist) pair_hist[pid].fill(0ULL);
            pr.head = pr.tail = -1;
            free_pids.push_back(pid);
        };

        auto edge_c = [&](size_t eid) -> uint64_t {
            return edge_contact ? static_cast<uint64_t>(std::max<uint32_t>(1, edge_contact[eid])) : 1ULL;
        };

        auto add_edge_internal = [&](size_t eid) {
            U u0 = uv[2 * eid], v0 = uv[2 * eid + 1];
            double we = w_q[eid];
            if (we > 0.0) { u_wp_in[u0] += we; u_wp_in[v0] += we; }
            else { double wn = -we; u_wn_in[u0] += wn; u_wn_in[v0] += wn; }
            if (has_res && edge_wn_res[eid] > 0.0) {
                double wr = edge_wn_res[eid];
                u_wn_in[u0] += wr; u_wn_in[v0] += wr;
            }
        };

        auto sub_edge_internal = [&](size_t eid) {
            U u0 = uv[2 * eid], v0 = uv[2 * eid + 1];
            double we = w_q[eid];
            if (we > 0.0) { u_wp_in[u0] -= we; u_wp_in[v0] -= we; }
            else { double wn = -we; u_wn_in[u0] -= wn; u_wn_in[v0] -= wn; }
            if (has_res && edge_wn_res[eid] > 0.0) {
                double wr = edge_wn_res[eid];
                u_wn_in[u0] -= wr; u_wn_in[v0] -= wr;
            }
        };

        auto link_edge = [&](int32_t pid, int32_t eid, double we) {
            PairRec& pr = pairs[pid];
            edge_pid[eid] = pid;
            edge_prev[eid] = pr.tail;
            edge_next[eid] = -1;
            if (pr.tail != -1) edge_next[pr.tail] = eid;
            else pr.head = eid;
            pr.tail = eid;
            ++pr.cnt;
            size_t se = static_cast<size_t>(eid);
            pr.contact_sum += edge_c(se);
            pr.sum_w += we;
            if (we > 0.0) pr.wp += we;
            else pr.wn -= we;
            if (track_hist) {
                pr.delta_sum += edge_delta_sum[se];
                const uint32_t* eh = edge_hist + se * HBINS;
                auto& ph = pair_hist[pid];
                for (int b = 0; b < HBINS; ++b) ph[b] += eh[b];
            }
        };

        auto unlink_edge = [&](int32_t eid, double we) {
            int32_t pid = edge_pid[eid];
            if (pid < 0) return;
            PairRec& pr = pairs[pid];
            int32_t pv = edge_prev[eid], nx = edge_next[eid];
            if (pv != -1) edge_next[pv] = nx;
            else pr.head = nx;
            if (nx != -1) edge_prev[nx] = pv;
            else pr.tail = pv;
            edge_prev[eid] = edge_next[eid] = edge_pid[eid] = -1;
            --pr.cnt;
            size_t se = static_cast<size_t>(eid);
            uint64_t ec = edge_c(se);
            pr.contact_sum = (pr.contact_sum > ec) ? (pr.contact_sum - ec) : 0ULL;
            pr.sum_w -= we;
            if (we > 0.0) pr.wp = std::max(0.0, pr.wp - we);
            else pr.wn = std::max(0.0, pr.wn + we);
            if (track_hist) {
                pr.delta_sum -= edge_delta_sum[se];
                const uint32_t* eh = edge_hist + se * HBINS;
                auto& ph = pair_hist[pid];
                for (int b = 0; b < HBINS; ++b) ph[b] = (ph[b] >= eh[b]) ? (ph[b] - eh[b]) : 0ULL;
            }
            if (pr.cnt == 0) free_pair(pid);
        };

        auto t_adj_end = Clock::now();
        p_adj_init_us = elapsed_us(t1, t_adj_end);
        for (size_t i = 0; i < m; ++i) {
            U u0 = uv[2 * i], v0 = uv[2 * i + 1];
            double we = w_q[i];
            U a = dc[u0], b = dc[v0];
            if (a == b) {
                add_edge_internal(i);
                if (patch_mode >= 1) {
                    double wnt = edge_wn_tot(i);
                    if (wnt > 0.0) {
                        comp_patches[a].push_back({sp_box[u0], 0ULL, wnt});
                        comp_patches[a].push_back({sp_box[v0], 0ULL, wnt});
                    }
                }
                continue;
            }
            auto it = sym[a].find(b);
            int32_t pid = (it == sym[a].end()) ? alloc_pair(a, b) : it->second;
            link_edge(pid, static_cast<int32_t>(i), we);
        }
        std::vector<double> comp_psi;
        if (patch_mode >= 1) {
            for (U c = 0; c < n_comp; ++c) coalesce_patches(comp_patches[c]);
            if (conflict_mode == 3) {
                comp_psi.assign(n_comp, 0.0);
                for (U c = 0; c < n_comp; ++c) {
                    double ps = 0.0;
                    for (const auto& r : comp_patches[c]) ps += lam * psi_eval(wp_patch(r.vol), r.wn, eff_r0, 0);
                    comp_psi[c] = ps;
                }
            }
        }
        auto t_pair_end = Clock::now();
        p_pair_init_us = elapsed_us(t_adj_end, t_pair_end);

        std::vector<uint32_t> seen_ts(n_sp, 0);
        uint32_t cur_ts = 0;
        std::vector<double> acc_p(n_sp, 0.0), acc_n(n_sp, 0.0);
        std::vector<U> touched;
        touched.reserve(256);

        struct MergeEval {
            double de;
            double ds;
            double prio_de;
            double d_cut;
            double d_vol;
        };
        auto delta_ego_merge = [&](int32_t pid) -> MergeEval {
            const PairRec& pr = pairs[pid];
            U a = pr.a, b = pr.b;
            uint64_t va = comp_vol[a], vb = comp_vol[b];
            ++cur_ts;
            if (cur_ts == 0) {
                std::fill(seen_ts.begin(), seen_ts.end(), 0);
                cur_ts = 1;
            }
            touched.clear();
            auto accum = [&](U u, double dp, double dn) {
                if (seen_ts[u] != cur_ts) {
                    seen_ts[u] = cur_ts;
                    acc_p[u] = dp;
                    acc_n[u] = dn;
                    touched.push_back(u);
                } else {
                    acc_p[u] += dp;
                    acc_n[u] += dn;
                }
            };
            double d_star = 0.0;
            if (patch_mode >= 1) {
                bool fast_done = false;
                if (comp_patches[a].size() == 1 && comp_patches[b].size() == 1) {
                    const PatchRec& ra = comp_patches[a][0];
                    const PatchRec& rb = comp_patches[b][0];
                    const uint32_t ba = ra.box, bb = rb.box;
                    bool same_box = (ba == bb);
                    double dwn_a = 0.0, dwn_b = 0.0;
                    bool clean_1box = true;
                    for (int32_t e = pr.head; e != -1; e = edge_next[e]) {
                        double wnt = edge_wn_tot(static_cast<size_t>(e));
                        if (wnt > 0.0) {
                            uint32_t bu = sp_box[uv[2 * e]], bv = sp_box[uv[2 * e + 1]];
                            if ((bu != ba && bu != bb) || (bv != ba && bv != bb)) {
                                clean_1box = false;
                                break;
                            }
                            if (same_box) {
                                dwn_a += 2.0 * wnt;
                            } else {
                                if (bu == ba) dwn_a += wnt; else dwn_b += wnt;
                                if (bv == ba) dwn_a += wnt; else dwn_b += wnt;
                            }
                        }
                    }
                    if (clean_1box) {
                        if (same_box) {
                            double e_old = psi_eval(wp_patch(ra.vol), ra.wn, eff_r0, conflict_mode)
                                         + psi_eval(wp_patch(rb.vol), rb.wn, eff_r0, conflict_mode);
                            double e_new = psi_eval(wp_patch(ra.vol + rb.vol), ra.wn + rb.wn + dwn_a, eff_r0, conflict_mode);
                            d_star += lam * (e_new - e_old);
                        } else {
                            if (dwn_a > 0.0) {
                                double e_old = psi_eval(wp_patch(ra.vol), ra.wn, eff_r0, conflict_mode);
                                double e_new = psi_eval(wp_patch(ra.vol), ra.wn + dwn_a, eff_r0, conflict_mode);
                                d_star += lam * (e_new - e_old);
                            }
                            if (dwn_b > 0.0) {
                                double e_old = psi_eval(wp_patch(rb.vol), rb.wn, eff_r0, conflict_mode);
                                double e_new = psi_eval(wp_patch(rb.vol), rb.wn + dwn_b, eff_r0, conflict_mode);
                                d_star += lam * (e_new - e_old);
                            }
                        }
                        fast_done = true;
                    }
                }
                if (!fast_done) {
                    ++cur_box_ts;
                    if (cur_box_ts == 0U) { std::fill(box_ts.begin(), box_ts.end(), 0U); cur_box_ts = 1U; }
                    touched_boxes.clear();
                    auto mark_box = [&](uint32_t bx, double dwn_add) {
                        if (box_ts[bx] != cur_box_ts) {
                            box_ts[bx] = cur_box_ts;
                            box_dwn[bx] = dwn_add;
                            touched_boxes.push_back(bx);
                        } else {
                            box_dwn[bx] += dwn_add;
                        }
                    };
                    for (int32_t e = pr.head; e != -1; e = edge_next[e]) {
                        double wnt = edge_wn_tot(static_cast<size_t>(e));
                        if (wnt > 0.0) {
                            mark_box(sp_box[uv[2 * e]], wnt);
                            mark_box(sp_box[uv[2 * e + 1]], wnt);
                        }
                    }
                    for (uint32_t bx : touched_boxes) {
                        auto [va_b, wna_b] = patch_find(a, bx);
                        auto [vb_b, wnb_b] = patch_find(b, bx);
                        double e_old = psi_eval(wp_patch(va_b), wna_b, eff_r0, conflict_mode)
                                     + psi_eval(wp_patch(vb_b), wnb_b, eff_r0, conflict_mode);
                        double e_new = psi_eval(wp_patch(va_b + vb_b), wna_b + wnb_b + box_dwn[bx], eff_r0, conflict_mode);
                        d_star += lam * (e_new - e_old);
                    }
                    U sp_small = (comp_patches[a].size() <= comp_patches[b].size()) ? a : b;
                    U sp_large = (sp_small == a) ? b : a;
                    for (const auto& rec : comp_patches[sp_small]) {
                        if (box_ts[rec.box] == cur_box_ts) continue;
                        auto [vl, wnl] = patch_find(sp_large, rec.box);
                        if (vl > 0ULL || wnl > 1e-12) {
                            uint64_t va_b = (sp_small == a) ? rec.vol : vl;
                            double wna_b = (sp_small == a) ? rec.wn : wnl;
                            uint64_t vb_b = (sp_small == b) ? rec.vol : vl;
                            double wnb_b = (sp_small == b) ? rec.wn : wnl;
                            double e_old = psi_eval(wp_patch(va_b), wna_b, eff_r0, conflict_mode)
                                         + psi_eval(wp_patch(vb_b), wnb_b, eff_r0, conflict_mode);
                            double e_new = psi_eval(wp_patch(va_b + vb_b), wna_b + wnb_b, eff_r0, conflict_mode);
                            d_star += lam * (e_new - e_old);
                        }
                    }
                }
            } else {
                for (int32_t e = pr.head; e != -1; e = edge_next[e]) {
                    double we = w_q[e];
                    double wr = has_res ? edge_wn_res[e] : 0.0;
                    if (we > 0.0) { accum(uv[2 * e], we, wr); accum(uv[2 * e + 1], we, wr); }
                    else { double wn = -we + wr; accum(uv[2 * e], 0.0, wn); accum(uv[2 * e + 1], 0.0, wn); }
                }
                for (U u : touched) {
                    d_star += lam * (psi_eval(u_wp_in[u] + acc_p[u], u_wn_in[u] + acc_n[u], eff_r0, conflict_mode)
                                   - psi_eval(u_wp_in[u], u_wn_in[u], eff_r0, conflict_mode));
                }
            }
            if (conflict_mode == 3 && patch_mode >= 1) {
                double sa = scale_comp_sz(va, 3);
                double sb = scale_comp_sz(vb, 3);
                double sab = scale_comp_sz(va + vb, 3);
                d_star = sab * d_star + (sab - sa) * comp_psi[a] + (sab - sb) * comp_psi[b];
            }
            if (conflict_mode == 4 && patch_mode >= 1) {
                // Local interface bridge guard: amplify ONLY newly created d_star by min(va, vb).
                uint64_t vmin = std::min(va, vb);
                d_star *= (1.0 + 0.8 * std::log1p(static_cast<double>(vmin) / 25000.0));
            }
            double d_vol = eff_beta * (h_negent(va + vb) - h_negent(va) - h_negent(vb));
            double de_cut_direct = pr.wn - pr.wp;
            double d_common = 0.0;
            if (cut_uses_hist) {
                de_cut_direct = -scheme_a_cut_weight(
                    pair_hist[pid].data(), pr.delta_sum, pr.sum_w, pr.cnt, pr.contact_sum,
                    alpha_q, alpha_dyn, b_mode, area_mode, a_ref);
                if (a_mode == 3 || a_mode == 4) {
                    U small_c = (sym[a].size() <= sym[b].size()) ? a : b;
                    U large_c = (small_c == a) ? b : a;
                    for (const auto& kv : sym[small_c]) {
                        U c = kv.first;
                        if (c == large_c) continue;
                        auto it_l = sym[large_c].find(c);
                        if (it_l == sym[large_c].end()) continue;
                        int32_t pid_s = kv.second;
                        int32_t pid_l = it_l->second;
                        const PairRec& ps = pairs[pid_s];
                        const PairRec& pl = pairs[pid_l];
                        std::array<uint64_t, HBINS> h_comb;
                        for (int bb = 0; bb < HBINS; ++bb) h_comb[bb] = pair_hist[pid_s][bb] + pair_hist[pid_l][bb];
                        double w_old = scheme_a_cut_weight(pair_hist[pid_s].data(), ps.delta_sum, ps.sum_w, ps.cnt, ps.contact_sum, alpha_q, alpha_dyn, b_mode, area_mode, a_ref)
                                     + scheme_a_cut_weight(pair_hist[pid_l].data(), pl.delta_sum, pl.sum_w, pl.cnt, pl.contact_sum, alpha_q, alpha_dyn, b_mode, area_mode, a_ref);
                        double w_new = scheme_a_cut_weight(h_comb.data(), ps.delta_sum + pl.delta_sum, ps.sum_w + pl.sum_w, ps.cnt + pl.cnt, ps.contact_sum + pl.contact_sum, alpha_q, alpha_dyn, b_mode, area_mode, a_ref);
                        d_common += (w_new - w_old);
                    }
                }
            }
            double de_direct = de_cut_direct + d_star + d_vol;
            double de_total = de_direct + d_common;
            if (a_mode == 4) {
                if (de_total >= -1e-6) {
                    return {1.0, d_star, 1.0, de_cut_direct, d_vol};
                }
                if (a3_guard >= 1 && de_direct >= -1e-6) {
                    return {1.0, d_star, 1.0, de_cut_direct, d_vol};
                }
                if (a3_guard >= 2 && (-d_common) > a3_guard_frac * (-de_direct)) {
                    return {1.0, d_star, 1.0, de_cut_direct, d_vol};
                }
            }
            double prio_de = de_total;
            if (a_mode == 2 && dyn_prio > 0) {
                if (de_total >= -1e-6) {
                    return {1.0, d_star, 1.0, de_cut_direct, d_vol};
                }
                double w_ab_dyn = scheme_a_cut_weight(
                    pair_hist[pid].data(), pr.delta_sum, pr.sum_w, pr.cnt, pr.contact_sum,
                    alpha_q, alpha_dyn, b_mode, area_mode, a_ref);
                double de_dyn = -w_ab_dyn + d_star + d_vol;
                if (dyn_prio == 1) {
                    prio_de = (de_dyn < 0.0) ? de_dyn : (1e-9 * de_total);
                } else {
                    prio_de = (de_dyn < 0.0) ? de_dyn : 1.0;
                }
            }
            return {de_total, d_star, prio_de, de_cut_direct + d_common, d_vol};
        };

        auto heap_prio = [&](int32_t pid) -> std::tuple<double, double, double> {
            MergeEval ev = delta_ego_merge(pid);
            double pr = -1.0;
            if (ev.de < 0.0 && ev.prio_de < 0.0) {
                if (prio_mode == 1) {
                    pr = -ev.prio_de / static_cast<double>(std::max<uint64_t>(1ULL, pairs[pid].contact_sum));
                } else if (prio_mode == 2) {
                    pr = -ev.prio_de;
                } else {
                    pr = -ev.prio_de / static_cast<double>(std::max<uint32_t>(1, pairs[pid].cnt));
                }
            }
            return {pr, ev.de, ev.ds};
        };

        std::vector<int32_t> lmap(n_sp, -1);
        std::vector<uint32_t> ev_mark(n_sp, 0);
        uint32_t ev_ts = 0;
        std::vector<U> touched_comps;
        FlatDinic bk;
        std::priority_queue<HeapItem> heap;

        uint64_t evacs = 0, merges = 0, qpbo_ns = 0, fissions = 0;

        auto collect_move_patch_deltas = [&](
            U src, U dst, const EvacResult& res,
            std::vector<PatchDelta>& sd, std::vector<PatchDelta>& dd
        ) -> void {
            sd.clear();
            dd.clear();
            for (U u0 : res.evac) {
                uint32_t bx = sp_box[u0];
                int64_t sv = static_cast<int64_t>(sp_vol[u0]);
                sd.push_back({bx, -sv, 0.0});
                dd.push_back({bx, +sv, 0.0});
                for (const auto& ae : sp_adj[u0]) {
                    double wnt = edge_wn_tot(ae.eid);
                    if (wnt <= 0.0) continue;
                    uint32_t bxb = sp_box[ae.v];
                    if (ev_mark[ae.v] == ev_ts) {
                        if (u0 < ae.v) {
                            sd.push_back({bx, 0, -wnt});
                            sd.push_back({bxb, 0, -wnt});
                            dd.push_back({bx, 0, +wnt});
                            dd.push_back({bxb, 0, +wnt});
                        }
                    } else {
                        U cv = comp_root(dc[ae.v]);
                        if (cv == src) {
                            sd.push_back({bx, 0, -wnt});
                            sd.push_back({bxb, 0, -wnt});
                        } else if (!res.is_fission && cv == dst) {
                            dd.push_back({bx, 0, +wnt});
                            dd.push_back({bxb, 0, +wnt});
                        }
                    }
                }
            }
            auto norm_deltas = [](std::vector<PatchDelta>& vec) {
                if (vec.size() <= 1) return;
                std::sort(vec.begin(), vec.end(), [](const PatchDelta& x, const PatchDelta& y) { return x.box < y.box; });
                size_t wr_i = 0;
                for (size_t i = 0; i < vec.size();) {
                    uint32_t bx = vec[i].box;
                    int64_t dv = 0;
                    double dw = 0.0;
                    while (i < vec.size() && vec[i].box == bx) {
                        dv += vec[i].dvol;
                        dw += vec[i].dwn;
                        ++i;
                    }
                    if (dv != 0 || std::abs(dw) > 1e-12) vec[wr_i++] = {bx, dv, dw};
                }
                vec.resize(wr_i);
            };
            norm_deltas(sd);
            norm_deltas(dd);
        };

        std::vector<PatchDelta> tmp_sd, tmp_dd;
        auto eval_patch_move_dstar = [&](U src, U dst, const EvacResult& res) -> double {
            collect_move_patch_deltas(src, dst, res, tmp_sd, tmp_dd);
            double ds_s = 0.0, ds_d = 0.0;
            for (const auto& d : tmp_sd) {
                auto [ov, ow] = patch_find(src, d.box);
                int64_t nsv = static_cast<int64_t>(ov) + d.dvol;
                uint64_t nv = (nsv > 0) ? static_cast<uint64_t>(nsv) : 0ULL;
                double nw = std::max(0.0, ow + d.dwn);
                ds_s += lam * (psi_eval(wp_patch(nv), nw, eff_r0, conflict_mode)
                             - psi_eval(wp_patch(ov), ow, eff_r0, conflict_mode));
            }
            for (const auto& d : tmp_dd) {
                auto [ov, ow] = res.is_fission ? std::pair<uint64_t, double>{0ULL, 0.0} : patch_find(dst, d.box);
                int64_t nsv = static_cast<int64_t>(ov) + d.dvol;
                uint64_t nv = (nsv > 0) ? static_cast<uint64_t>(nsv) : 0ULL;
                double nw = std::max(0.0, ow + d.dwn);
                ds_d += lam * (psi_eval(wp_patch(nv), nw, eff_r0, conflict_mode)
                             - psi_eval(wp_patch(ov), ow, eff_r0, conflict_mode));
            }
            if (conflict_mode == 3) {
                uint64_t vt_old = res.is_fission ? 0ULL : comp_vol[dst];
                double psi_s = comp_psi[src];
                double psi_d = res.is_fission ? 0.0 : comp_psi[dst];
                double es_new = scale_comp_sz(res.v_stay, 3) * (psi_s + ds_s) - scale_comp_sz(comp_vol[src], 3) * psi_s;
                double ed_new = scale_comp_sz(vt_old + res.v_evac, 3) * (psi_d + ds_d) - scale_comp_sz(vt_old, 3) * psi_d;
                return es_new + ed_new;
            }
            return ds_s + ds_d;
        };

        auto eval_move_energy_delta = [&](U src, U dst, EvacResult& res, bool need_additive_check) -> void {
            if (!res.valid) return;
            if (a_mode == 1) {
                ++ev_ts;
                if (ev_ts == 0) { std::fill(ev_mark.begin(), ev_mark.end(), 0); ev_ts = 1; }
                for (U u0 : res.evac) ev_mark[u0] = ev_ts;
                ++cur_ts;
                if (cur_ts == 0) { std::fill(seen_ts.begin(), seen_ts.end(), 0); cur_ts = 1; }
                touched.clear();
                auto mod_n1 = [&](U u, double dp_v, double dn_v) {
                    if (seen_ts[u] != cur_ts) {
                        seen_ts[u] = cur_ts; acc_p[u] = dp_v; acc_n[u] = dn_v; touched.push_back(u);
                    } else { acc_p[u] += dp_v; acc_n[u] += dn_v; }
                };
                std::array<uint64_t, HBINS> h_st{};
                double dsum_st = 0.0, sumw_st = 0.0;
                int64_t cnt_st = 0, csum_st = 0;
                double old_cut_st = 0.0;
                if (!res.is_fission) {
                    auto it_sd = sym[src].find(dst);
                    if (it_sd != sym[src].end()) {
                        int32_t opid = it_sd->second;
                        h_st = pair_hist[opid];
                        dsum_st = pairs[opid].delta_sum;
                        sumw_st = pairs[opid].sum_w;
                        cnt_st = static_cast<int64_t>(pairs[opid].cnt);
                        csum_st = static_cast<int64_t>(pairs[opid].contact_sum);
                        old_cut_st = scheme_a_cut_weight(
                            h_st.data(), dsum_st, sumw_st, static_cast<uint32_t>(cnt_st),
                            static_cast<uint64_t>(csum_st), alpha_q, alpha_dyn, b_mode, area_mode, a_ref);
                    }
                }
                for (U u0 : res.evac) {
                    for (const auto& ae : sp_adj[u0]) {
                        if (ev_mark[ae.v] == ev_ts) continue;
                        U cv = comp_root(dc[ae.v]);
                        double we = w_q[ae.eid], wr = edge_wn_res[ae.eid];
                        const uint32_t* eh = edge_hist + ae.eid * HBINS;
                        int64_t ec = static_cast<int64_t>(edge_c(ae.eid));
                        if (cv == src) {
                            if (we > 0.0) { mod_n1(u0, -we, -wr); mod_n1(ae.v, -we, -wr); }
                            else { mod_n1(u0, 0.0, we - wr); mod_n1(ae.v, 0.0, we - wr); }
                            for (int bb = 0; bb < HBINS; ++bb) h_st[bb] += eh[bb];
                            dsum_st += edge_delta_sum[ae.eid];
                            sumw_st += we;
                            cnt_st += 1;
                            csum_st += ec;
                        } else if (!res.is_fission && cv == dst) {
                            if (we > 0.0) { mod_n1(u0, we, wr); mod_n1(ae.v, we, wr); }
                            else { mod_n1(u0, 0.0, -we + wr); mod_n1(ae.v, 0.0, -we + wr); }
                            for (int bb = 0; bb < HBINS; ++bb) h_st[bb] = (h_st[bb] >= eh[bb]) ? (h_st[bb] - eh[bb]) : 0ULL;
                            dsum_st -= edge_delta_sum[ae.eid];
                            sumw_st -= we;
                            cnt_st -= 1;
                            csum_st -= ec;
                        }
                    }
                }
                double new_cut_st = 0.0;
                if (cnt_st > 0 && csum_st > 0) {
                    new_cut_st = scheme_a_cut_weight(
                        h_st.data(), dsum_st, sumw_st, static_cast<uint32_t>(cnt_st),
                        static_cast<uint64_t>(csum_st), alpha_q, alpha_dyn, b_mode, area_mode, a_ref);
                }
                double d_st1 = 0.0;
                if (patch_mode >= 1) {
                    d_st1 = eval_patch_move_dstar(src, dst, res);
                } else {
                    for (U u : touched) {
                        d_st1 += lam * (psi_eval(std::max(0.0, u_wp_in[u] + acc_p[u]), std::max(0.0, u_wn_in[u] + acc_n[u]), eff_r0, conflict_mode)
                                      - psi_eval(u_wp_in[u], u_wn_in[u], eff_r0, conflict_mode));
                    }
                }
                uint64_t vt1 = res.is_fission ? 0ULL : comp_vol[dst];
                double d_v1 = eff_beta * (h_negent(res.v_stay) + h_negent(vt1 + res.v_evac)
                                        - h_negent(comp_vol[src]) - h_negent(vt1));
                double local_de1 = (new_cut_st - old_cut_st) + d_st1 + d_v1;
                if (local_de1 < -1e-4) res.gain = -local_de1;
                else res.valid = false;
            } else if (a_mode == 2 || (a_mode == 0 && need_additive_check)) {
                ++ev_ts;
                if (ev_ts == 0) { std::fill(ev_mark.begin(), ev_mark.end(), 0); ev_ts = 1; }
                for (U u0 : res.evac) ev_mark[u0] = ev_ts;
                ++cur_ts;
                if (cur_ts == 0) { std::fill(seen_ts.begin(), seen_ts.end(), 0); cur_ts = 1; }
                touched.clear();
                auto mod_n2 = [&](U u, double dp_v, double dn_v) {
                    if (seen_ts[u] != cur_ts) {
                        seen_ts[u] = cur_ts; acc_p[u] = dp_v; acc_n[u] = dn_v; touched.push_back(u);
                    } else { acc_p[u] += dp_v; acc_n[u] += dn_v; }
                };
                double d_cut2 = 0.0;
                for (U u0 : res.evac) {
                    for (const auto& ae : sp_adj[u0]) {
                        if (ev_mark[ae.v] == ev_ts) continue;
                        U cv = comp_root(dc[ae.v]);
                        double we = w_q[ae.eid], wr = edge_wn_res[ae.eid];
                        if (cv == src) {
                            d_cut2 += we;
                            if (we > 0.0) { mod_n2(u0, -we, -wr); mod_n2(ae.v, -we, -wr); }
                            else { mod_n2(u0, 0.0, we - wr); mod_n2(ae.v, 0.0, we - wr); }
                        } else if (!res.is_fission && cv == dst) {
                            d_cut2 -= we;
                            if (we > 0.0) { mod_n2(u0, we, wr); mod_n2(ae.v, we, wr); }
                            else { mod_n2(u0, 0.0, -we + wr); mod_n2(ae.v, 0.0, -we + wr); }
                        }
                    }
                }
                double d_st2 = 0.0;
                if (patch_mode >= 1) {
                    d_st2 = eval_patch_move_dstar(src, dst, res);
                } else {
                    for (U u : touched) {
                        d_st2 += lam * (psi_eval(std::max(0.0, u_wp_in[u] + acc_p[u]), std::max(0.0, u_wn_in[u] + acc_n[u]), eff_r0, conflict_mode)
                                      - psi_eval(u_wp_in[u], u_wn_in[u], eff_r0, conflict_mode));
                    }
                }
                uint64_t vt2 = res.is_fission ? 0ULL : comp_vol[dst];
                double d_v2 = eff_beta * (h_negent(res.v_stay) + h_negent(vt2 + res.v_evac)
                                        - h_negent(comp_vol[src]) - h_negent(vt2));
                double true_de2 = d_cut2 + d_st2 + d_v2;
                if (true_de2 < -1e-4) res.gain = -true_de2;
                else res.valid = false;
            } else if (a_mode == 3 || a_mode == 4) {
                U sim_target = res.is_fission ? static_cast<U>(par.size()) : dst;
                ++ev_ts;
                if (ev_ts == 0) { std::fill(ev_mark.begin(), ev_mark.end(), 0); ev_ts = 1; }
                for (U u0 : res.evac) ev_mark[u0] = ev_ts;

                struct DeltaPairHist {
                    std::array<uint64_t, HBINS> hist{};
                    double delta_sum = 0.0;
                    double sum_w = 0.0;
                    int32_t d_cnt = 0;
                    int64_t d_contact = 0;
                    int32_t orig_pid = -1;
                };
                std::unordered_map<uint64_t, DeltaPairHist> dmap;
                auto pair_key = [](U x, U y) -> uint64_t {
                    if (x > y) std::swap(x, y);
                    return (static_cast<uint64_t>(x) << 32) | static_cast<uint64_t>(y);
                };
                const uint64_t direct_key = pair_key(src, sim_target);
                auto seed_pair = [&](U x, U y, int32_t pid) {
                    uint64_t k = pair_key(x, y);
                    auto& dp = dmap[k];
                    if (dp.orig_pid == -1 && pid >= 0) {
                        dp.orig_pid = pid;
                        dp.hist = pair_hist[pid];
                        dp.delta_sum = pairs[pid].delta_sum;
                        dp.sum_w = pairs[pid].sum_w;
                        dp.d_cnt = static_cast<int32_t>(pairs[pid].cnt);
                        dp.d_contact = static_cast<int64_t>(pairs[pid].contact_sum);
                    }
                };
                for (const auto& kv : sym[src]) seed_pair(src, kv.first, kv.second);
                if (!res.is_fission) {
                    for (const auto& kv : sym[dst]) seed_pair(dst, kv.first, kv.second);
                }
                double old_cut_direct = 0.0, old_cut_3rd = 0.0;
                for (const auto& kv : dmap) {
                    int32_t opid = kv.second.orig_pid;
                    if (opid >= 0) {
                        double w = scheme_a_cut_weight(
                            pair_hist[opid].data(), pairs[opid].delta_sum, pairs[opid].sum_w, pairs[opid].cnt,
                            pairs[opid].contact_sum, alpha_q, alpha_dyn, b_mode, area_mode, a_ref);
                        if (kv.first == direct_key) old_cut_direct += w;
                        else old_cut_3rd += w;
                    }
                }

                ++cur_ts;
                if (cur_ts == 0) { std::fill(seen_ts.begin(), seen_ts.end(), 0); cur_ts = 1; }
                touched.clear();
                auto mod_node = [&](U u, double dp_v, double dn_v) {
                    if (seen_ts[u] != cur_ts) {
                        seen_ts[u] = cur_ts; acc_p[u] = dp_v; acc_n[u] = dn_v; touched.push_back(u);
                    } else { acc_p[u] += dp_v; acc_n[u] += dn_v; }
                };
                auto mod_pair = [&](U x, U y, size_t eid, int sign) {
                    uint64_t k = pair_key(x, y);
                    auto& dp = dmap[k];
                    if (dp.orig_pid == -1) dp.orig_pid = -2;
                    const uint32_t* eh = edge_hist + eid * HBINS;
                    int64_t ec = static_cast<int64_t>(edge_c(eid));
                    if (sign > 0) {
                        for (int bb = 0; bb < HBINS; ++bb) dp.hist[bb] += eh[bb];
                        dp.delta_sum += edge_delta_sum[eid];
                        dp.sum_w += w_q[eid];
                        dp.d_cnt += 1;
                        dp.d_contact += ec;
                    } else {
                        for (int bb = 0; bb < HBINS; ++bb) dp.hist[bb] = (dp.hist[bb] >= eh[bb]) ? (dp.hist[bb] - eh[bb]) : 0ULL;
                        dp.delta_sum -= edge_delta_sum[eid];
                        dp.sum_w -= w_q[eid];
                        dp.d_cnt -= 1;
                        dp.d_contact -= ec;
                    }
                };

                for (U u0 : res.evac) {
                    for (const auto& ae : sp_adj[u0]) {
                        if (ev_mark[ae.v] == ev_ts) continue;
                        U cv = comp_root(dc[ae.v]);
                        double we = w_q[ae.eid], wr = edge_wn_res[ae.eid];
                        if (cv == src) {
                            if (we > 0.0) { mod_node(u0, -we, -wr); mod_node(ae.v, -we, -wr); }
                            else { mod_node(u0, 0.0, we - wr); mod_node(ae.v, 0.0, we - wr); }
                            mod_pair(src, sim_target, ae.eid, +1);
                        } else if (!res.is_fission && cv == dst) {
                            if (we > 0.0) { mod_node(u0, we, wr); mod_node(ae.v, we, wr); }
                            else { mod_node(u0, 0.0, -we + wr); mod_node(ae.v, 0.0, -we + wr); }
                            mod_pair(src, dst, ae.eid, -1);
                        } else {
                            mod_pair(src, cv, ae.eid, -1);
                            mod_pair(sim_target, cv, ae.eid, +1);
                        }
                    }
                }

                double new_cut_direct = 0.0, new_cut_3rd = 0.0;
                for (const auto& kv : dmap) {
                    const auto& dp = kv.second;
                    if (dp.d_cnt > 0 && dp.d_contact > 0) {
                        double w = scheme_a_cut_weight(
                            dp.hist.data(), dp.delta_sum, dp.sum_w, static_cast<uint32_t>(dp.d_cnt),
                            static_cast<uint64_t>(dp.d_contact), alpha_q, alpha_dyn, b_mode, area_mode, a_ref);
                        if (kv.first == direct_key) new_cut_direct += w;
                        else new_cut_3rd += w;
                    }
                }
                double d_star_ev = 0.0;
                if (patch_mode >= 1) {
                    d_star_ev = eval_patch_move_dstar(src, dst, res);
                } else {
                    for (U u : touched) {
                        d_star_ev += lam * (psi_eval(std::max(0.0, u_wp_in[u] + acc_p[u]), std::max(0.0, u_wn_in[u] + acc_n[u]), eff_r0, conflict_mode)
                                          - psi_eval(u_wp_in[u], u_wn_in[u], eff_r0, conflict_mode));
                    }
                }
                uint64_t vt_old = res.is_fission ? 0ULL : comp_vol[dst];
                double d_vol_ev = eff_beta * (h_negent(res.v_stay) + h_negent(vt_old + res.v_evac)
                                            - h_negent(comp_vol[src]) - h_negent(vt_old));
                double d_direct_ev = (new_cut_direct - old_cut_direct) + d_star_ev + d_vol_ev;
                double d_3rd_ev = new_cut_3rd - old_cut_3rd;
                double true_de_ev = d_direct_ev + d_3rd_ev;
                bool ev_ok = (true_de_ev < -1e-4);
                if (ev_ok && a_mode == 4) {
                    if (a3_guard >= 1 && d_direct_ev >= -1e-6) ev_ok = false;
                    if (ev_ok && a3_guard >= 2 && (-d_3rd_ev) > a3_guard_frac * (-d_direct_ev)) ev_ok = false;
                }
                if (ev_ok) res.gain = -true_de_ev;
                else res.valid = false;
            }
        };

        auto apply_evac_or_fission = [&](U src, U dst, const EvacResult& best_ev, bool push_to_heap) -> U {
            uint64_t ev_step = trace ? ++trace_step : 0ULL;
            double ev_dfm = 0.0, ev_dfs = 0.0;
            uint64_t src_v_old = comp_vol[src];
            uint64_t dst_v_old = best_ev.is_fission ? 0ULL : comp_vol[dst];
            U target_c;
            if (best_ev.is_fission) {
                target_c = static_cast<U>(par.size());
                par.push_back(target_c);
                comp_head.push_back(-1);
                comp_tail.push_back(-1);
                comp_vol.push_back(0);
                sym.emplace_back();
                if (patch_mode >= 1) comp_patches.emplace_back();
                if (conflict_mode == 3 && patch_mode >= 1) comp_psi.push_back(0.0);
                if (trace) {
                    comp_gt.emplace_back();
                    comp_gt_tot.push_back(0ULL);
                }
                ++fissions;
            } else {
                target_c = dst;
                ++evacs;
            }
            if (trace) {
                auto pair_sum2 = [&](const std::unordered_map<uint32_t, uint64_t>& mp) -> double {
                    double s = 0.0;
                    for (const auto& kv : mp) {
                        double c = static_cast<double>(kv.second);
                        s += c * (c - 1.0);
                    }
                    return s;
                };
                double tp_b = pair_sum2(comp_gt[src]) + (best_ev.is_fission ? 0.0 : pair_sum2(comp_gt[target_c]));
                double pp_b = static_cast<double>(comp_gt_tot[src]) * static_cast<double>(comp_gt_tot[src] > 0 ? comp_gt_tot[src] - 1 : 0)
                            + (best_ev.is_fission ? 0.0 : static_cast<double>(comp_gt_tot[target_c]) * static_cast<double>(comp_gt_tot[target_c] > 0 ? comp_gt_tot[target_c] - 1 : 0));
                for (U u0 : best_ev.evac) {
                    uint32_t b0 = trace->sp_gt_off[u0], b1 = trace->sp_gt_off[u0 + 1];
                    for (uint32_t p = b0; p < b1; ++p) {
                        uint32_t gid = trace->sp_gt_id[p];
                        uint64_t cnt = static_cast<uint64_t>(trace->sp_gt_cnt[p]);
                        auto it = comp_gt[src].find(gid);
                        if (it != comp_gt[src].end()) {
                            if (it->second <= cnt) comp_gt[src].erase(it);
                            else it->second -= cnt;
                        }
                        comp_gt_tot[src] -= cnt;
                        comp_gt[target_c][gid] += cnt;
                        comp_gt_tot[target_c] += cnt;
                    }
                }
                double tp_a = pair_sum2(comp_gt[src]) + pair_sum2(comp_gt[target_c]);
                double pp_a = static_cast<double>(comp_gt_tot[src]) * static_cast<double>(comp_gt_tot[src] > 0 ? comp_gt_tot[src] - 1 : 0)
                            + static_cast<double>(comp_gt_tot[target_c]) * static_cast<double>(comp_gt_tot[target_c] > 0 ? comp_gt_tot[target_c] - 1 : 0);
                double dtp = tp_a - tp_b;
                double dpp = pp_a - pp_b;
                trace_tp += dtp;
                trace_pp += dpp;
                ev_dfm = dpp - dtp;
                ev_dfs = -dtp;
                double cur_are = trace_cur_are(trace_tp, trace_pp);
                if (trace->log_all_moves || std::abs(ev_dfm) >= trace->fm_log_thresh || std::abs(ev_dfs) >= trace->fm_log_thresh) {
                    uint8_t knd = trace_in_audit ? 3 : (best_ev.is_fission ? 2 : 1);
                    trace->moves.push_back({ev_step, knd, src, target_c, 0.0, 0.0, 0.0, -best_ev.gain, ev_dfm, ev_dfs, cur_are, src_v_old, dst_v_old, 0U, 0.0, 0.0});
                }
            }

            ++ev_ts;
            if (ev_ts == 0) { std::fill(ev_mark.begin(), ev_mark.end(), 0); ev_ts = 1; }
            for (U u0 : best_ev.evac) {
                ev_mark[u0] = ev_ts;
            }
            if (patch_mode >= 1) {
                collect_move_patch_deltas(src, target_c, best_ev, tmp_sd, tmp_dd);
                apply_patch_deltas(src, tmp_sd);
                apply_patch_deltas(target_c, tmp_dd);
                if (conflict_mode == 3) {
                    auto recomp_psi = [&](U cid) {
                        double ps = 0.0;
                        for (const auto& r : comp_patches[cid]) ps += lam * psi_eval(wp_patch(r.vol), r.wn, eff_r0, 0);
                        comp_psi[cid] = ps;
                    };
                    recomp_psi(src);
                    recomp_psi(target_c);
                }
            }
            for (U u0 : best_ev.evac) {
                dc[u0] = target_c;
            }

            comp_head[src] = comp_tail[src] = -1;
            for (U u0 : best_ev.stay) {
                sp_next[u0] = -1;
                if (comp_head[src] == -1) comp_head[src] = comp_tail[src] = static_cast<int32_t>(u0);
                else { sp_next[comp_tail[src]] = static_cast<int32_t>(u0); comp_tail[src] = static_cast<int32_t>(u0); }
            }
            for (U u0 : best_ev.evac) {
                sp_next[u0] = -1;
                if (comp_head[target_c] == -1) comp_head[target_c] = comp_tail[target_c] = static_cast<int32_t>(u0);
                else { sp_next[comp_tail[target_c]] = static_cast<int32_t>(u0); comp_tail[target_c] = static_cast<int32_t>(u0); }
            }
            comp_vol[src] = best_ev.v_stay;
            comp_vol[target_c] += best_ev.v_evac;

            for (U u0 : best_ev.evac) {
                for (const auto& ae : sp_adj[u0]) {
                    if (ev_mark[ae.v] == ev_ts) continue;
                    U cv = comp_root(dc[ae.v]);
                    double we = w_q[ae.eid];
                    if (cv == src) {
                        sub_edge_internal(ae.eid);
                        auto it_sd = sym[src].find(target_c);
                        int32_t pid_sd = (it_sd == sym[src].end()) ? alloc_pair(src, target_c) : it_sd->second;
                        link_edge(pid_sd, static_cast<int32_t>(ae.eid), we);
                    } else if (cv == target_c) {
                        add_edge_internal(ae.eid);
                        unlink_edge(static_cast<int32_t>(ae.eid), we);
                    } else {
                        unlink_edge(static_cast<int32_t>(ae.eid), we);
                        auto it_dc = sym[target_c].find(cv);
                        int32_t pid_dc = (it_dc == sym[target_c].end()) ? alloc_pair(target_c, cv) : it_dc->second;
                        link_edge(pid_dc, static_cast<int32_t>(ae.eid), we);
                    }
                }
            }

            if (push_to_heap) {
                for (U xn : {src, target_c}) {
                    for (const auto& kv : sym[xn]) {
                        auto [pr_xy, _de, _ds] = heap_prio(kv.second);
                        (void)_de; (void)_ds;
                        if (pr_xy > 0.0) {
                            heap.push({pr_xy, std::min(xn, kv.first), std::max(xn, kv.first)});
                        }
                    }
                }
            }
            return target_c;
        };

        auto run_internal_fission_audit = [&](bool push_to_heap) -> uint64_t {
            trace_in_audit = true;
            auto ta0 = Clock::now();
            struct AuditCand {
                U cid;
                uint32_t n_nodes;
                double psi_sum;
                double wn_sum;
            };
            std::vector<AuditCand> cands;
            const U init_comps = static_cast<U>(par.size());
            cands.reserve(256);
            for (U c = 0; c < init_comps; ++c) {
                if (par[c] != c || comp_head[c] == -1) continue;
                uint32_t cnt = 0;
                double psum = 0.0, wns = 0.0;
                for (int32_t cur = comp_head[c]; cur != -1; cur = sp_next[cur]) {
                    ++cnt;
                }
                if (patch_mode >= 1) {
                    for (const auto& pr_c : comp_patches[c]) {
                        psum += psi_eval(wp_patch(pr_c.vol), pr_c.wn, eff_r0, conflict_mode);
                        wns += pr_c.wn;
                    }
                } else {
                    for (int32_t cur = comp_head[c]; cur != -1; cur = sp_next[cur]) {
                        U u = static_cast<U>(cur);
                        psum += psi_eval(u_wp_in[u], u_wn_in[u], eff_r0, conflict_mode);
                        wns += u_wn_in[u];
                    }
                    wns *= 0.5;
                }
                if (cnt >= 2 && cnt <= audit_max_comp_sps && wns > 1e-6 && psum > 1e-6) {
                    cands.push_back({c, cnt, psum, wns});
                }
            }
            a_cands += cands.size();
            std::sort(cands.begin(), cands.end(), [](const AuditCand& x, const AuditCand& y) {
                if (x.psi_sum != y.psi_sum) return x.psi_sum > y.psi_sum;
                return x.wn_sum > y.wn_sum;
            });

            struct LEdge { int32_t lu, lv; size_t eid; double w; double wr; };
            std::vector<U> nodes;
            std::vector<LEdge> int_edges;
            std::vector<std::vector<std::pair<int32_t, size_t>>> ladj;
            uint64_t splits_here = 0;
            uint64_t cum_edges = 0;

            for (const auto& ac : cands) {
                double elapsed_ms = static_cast<double>(elapsed_us(ta0, Clock::now())) / 1000.0;
                if (audit_budget_ms > 0.0 && elapsed_ms >= audit_budget_ms) break;
                if (audit_max_total_edges > 0 && cum_edges >= audit_max_total_edges) break;
                U c = ac.cid;
                if (par[c] != c || comp_head[c] == -1) continue;

                nodes.clear();
                for (int32_t cur = comp_head[c]; cur != -1; cur = sp_next[cur]) {
                    U u = static_cast<U>(cur);
                    lmap[u] = static_cast<int32_t>(nodes.size());
                    nodes.push_back(u);
                }
                const int32_t k = static_cast<int32_t>(nodes.size());
                if (k < 2 || static_cast<uint32_t>(k) > audit_max_comp_sps) {
                    for (U u : nodes) lmap[u] = -1;
                    continue;
                }

                int_edges.clear();
                ladj.assign(k, {});
                bool over_edge_cap = false;
                for (int32_t lu = 0; lu < k; ++lu) {
                    U u0 = nodes[lu];
                    for (const auto& ae : sp_adj[u0]) {
                        int32_t lv = lmap[ae.v];
                        if (lv > lu) {
                            int_edges.push_back({lu, lv, ae.eid, w_q[ae.eid], edge_wn_res[ae.eid]});
                            if (int_edges.size() > audit_max_comp_edges ||
                                (audit_max_total_edges > 0 && cum_edges + int_edges.size() > audit_max_total_edges)) {
                                over_edge_cap = true;
                                break;
                            }
                        }
                    }
                    if (over_edge_cap) break;
                }
                if (over_edge_cap || int_edges.empty()) {
                    for (U u : nodes) lmap[u] = -1;
                    continue;
                }

                ++a_audited;
                a_nodes_vis += static_cast<uint64_t>(k);
                a_edges_vis += static_cast<uint64_t>(int_edges.size());
                cum_edges += static_cast<uint64_t>(int_edges.size());

                for (size_t idx = 0; idx < int_edges.size(); ++idx) {
                    const auto& le = int_edges[idx];
                    ladj[le.lu].push_back({le.lv, idx});
                    ladj[le.lv].push_back({le.lu, idx});
                }

                std::vector<uint8_t> x_best(k, 0);
                double best_surr = 0.0;
                bool have_best = false;

                auto refine_and_score = [&](std::vector<uint8_t> x) {
                    std::vector<double> wp_A(k, 0.0), wn_A(k, 0.0), wp_B(k, 0.0), wn_B(k, 0.0);
                    uint64_t vol_A = 0, vol_B = 0;
                    int32_t cnt_B = 0;
                    for (int32_t i = 0; i < k; ++i) {
                        if (x[i]) { vol_B += sp_vol[nodes[i]]; ++cnt_B; }
                        else vol_A += sp_vol[nodes[i]];
                    }
                    if (cnt_B == 0 || cnt_B == k) return;

                    double cut_w = 0.0;
                    for (const auto& le : int_edges) {
                        bool ca = (x[le.lu] == 1), cb = (x[le.lv] == 1);
                        if (ca != cb) {
                            cut_w += le.w;
                        } else if (!ca) {
                            if (le.w > 0.0) { wp_A[le.lu] += le.w; wp_A[le.lv] += le.w; }
                            else { double wn = -le.w; wn_A[le.lu] += wn; wn_A[le.lv] += wn; }
                            if (has_res && le.wr > 0.0) { wn_A[le.lu] += le.wr; wn_A[le.lv] += le.wr; }
                        } else {
                            if (le.w > 0.0) { wp_B[le.lu] += le.w; wp_B[le.lv] += le.w; }
                            else { double wn = -le.w; wn_B[le.lu] += wn; wn_B[le.lv] += wn; }
                            if (has_res && le.wr > 0.0) { wn_B[le.lu] += le.wr; wn_B[le.lv] += le.wr; }
                        }
                    }

                    for (int pass = 0; pass < 2; ++pass) {
                        bool moved = false;
                        for (int32_t u = 0; u < k; ++u) {
                            int cur_s = x[u];
                            if ((cur_s == 0 && cnt_B == k - 1) || (cur_s == 1 && cnt_B == 1)) continue;
                            bool is_bd = false;
                            for (const auto& nb : ladj[u]) {
                                if (x[nb.first] != cur_s) { is_bd = true; break; }
                            }
                            if (!is_bd) continue;

                            double d_cut = 0.0;
                            double d_star_loc = 0.0;
                            double new_wp_u = 0.0, new_wn_u = 0.0;
                            for (const auto& nb : ladj[u]) {
                                int32_t v = nb.first;
                                const auto& le = int_edges[nb.second];
                                double w = le.w, wr = (has_res ? le.wr : 0.0);
                                double dp = (w > 0.0) ? w : 0.0;
                                double dn = ((w < 0.0) ? -w : 0.0) + wr;
                                double cur_psi_v = psi_eval(x[v] ? wp_B[v] : wp_A[v], x[v] ? wn_B[v] : wn_A[v], eff_r0, conflict_mode);
                                if (x[v] == cur_s) {
                                    d_cut += w;
                                    double vp = (x[v] ? wp_B[v] : wp_A[v]) - dp;
                                    double vn = (x[v] ? wn_B[v] : wn_A[v]) - dn;
                                    d_star_loc += lam * (psi_eval(std::max(0.0, vp), std::max(0.0, vn), eff_r0, conflict_mode) - cur_psi_v);
                                } else {
                                    d_cut -= w;
                                    new_wp_u += dp;
                                    new_wn_u += dn;
                                    double vp = (x[v] ? wp_B[v] : wp_A[v]) + dp;
                                    double vn = (x[v] ? wn_B[v] : wn_A[v]) + dn;
                                    d_star_loc += lam * (psi_eval(vp, vn, eff_r0, conflict_mode) - cur_psi_v);
                                }
                            }
                            double old_psi_u = psi_eval(cur_s ? wp_B[u] : wp_A[u], cur_s ? wn_B[u] : wn_A[u], eff_r0, conflict_mode);
                            double new_psi_u = psi_eval(new_wp_u, new_wn_u, eff_r0, conflict_mode);
                            d_star_loc += lam * (new_psi_u - old_psi_u);

                            uint64_t vu = sp_vol[nodes[u]];
                            uint64_t nva = cur_s ? (vol_A + vu) : (vol_A - vu);
                            uint64_t nvb = cur_s ? (vol_B - vu) : (vol_B + vu);
                            double d_vol_loc = eff_beta * (h_negent(nva) + h_negent(nvb) - h_negent(vol_A) - h_negent(vol_B));
                            double d_tot = d_cut + d_star_loc + d_vol_loc;
                            if (d_tot < -1e-7) {
                                moved = true;
                                cut_w += d_cut;
                                int new_s = 1 - cur_s;
                                x[u] = static_cast<uint8_t>(new_s);
                                vol_A = nva; vol_B = nvb;
                                cnt_B += (new_s == 1 ? 1 : -1);
                                if (cur_s == 0) { wp_A[u] = wn_A[u] = 0.0; wp_B[u] = new_wp_u; wn_B[u] = new_wn_u; }
                                else { wp_B[u] = wn_B[u] = 0.0; wp_A[u] = new_wp_u; wn_A[u] = new_wn_u; }
                                for (const auto& nb : ladj[u]) {
                                    int32_t v = nb.first;
                                    const auto& le = int_edges[nb.second];
                                    double w = le.w, wr = (has_res ? le.wr : 0.0);
                                    double dp = (w > 0.0) ? w : 0.0;
                                    double dn = ((w < 0.0) ? -w : 0.0) + wr;
                                    if (x[v] == cur_s) {
                                        if (x[v]) { wp_B[v] = std::max(0.0, wp_B[v] - dp); wn_B[v] = std::max(0.0, wn_B[v] - dn); }
                                        else { wp_A[v] = std::max(0.0, wp_A[v] - dp); wn_A[v] = std::max(0.0, wn_A[v] - dn); }
                                    } else {
                                        if (x[v]) { wp_B[v] += dp; wn_B[v] += dn; }
                                        else { wp_A[v] += dp; wn_A[v] += dn; }
                                    }
                                }
                            }
                        }
                        if (!moved) break;
                    }

                    double old_star = 0.0, new_star = 0.0;
                    for (int32_t i = 0; i < k; ++i) {
                        U u = nodes[i];
                        old_star += lam * psi_eval(u_wp_in[u], u_wn_in[u], eff_r0, conflict_mode);
                        new_star += lam * psi_eval(x[i] ? wp_B[i] : wp_A[i], x[i] ? wn_B[i] : wn_A[i], eff_r0, conflict_mode);
                    }
                    double surr_de = cut_w + (new_star - old_star)
                                   + eff_beta * (h_negent(vol_A) + h_negent(vol_B) - h_negent(comp_vol[c]));
                    if (!have_best || surr_de < best_surr) {
                        best_surr = surr_de;
                        x_best = std::move(x);
                        have_best = true;
                    }
                };

                {
                    std::vector<int32_t> comp_id(k, -1);
                    std::vector<int32_t> qbfs;
                    int32_t n_sub = 0;
                    uint64_t best_sub_vol = 0;
                    int32_t best_sub_id = -1;
                    for (int32_t i = 0; i < k; ++i) {
                        if (comp_id[i] != -1) continue;
                        qbfs.clear();
                        qbfs.push_back(i);
                        comp_id[i] = n_sub;
                        uint64_t sv = 0;
                        for (size_t qi = 0; qi < qbfs.size(); ++qi) {
                            int32_t u = qbfs[qi];
                            sv += sp_vol[nodes[u]];
                            for (const auto& nb : ladj[u]) {
                                if (int_edges[nb.second].w > 0.0 && comp_id[nb.first] == -1) {
                                    comp_id[nb.first] = n_sub;
                                    qbfs.push_back(nb.first);
                                }
                            }
                        }
                        if (sv > best_sub_vol) { best_sub_vol = sv; best_sub_id = n_sub; }
                        ++n_sub;
                    }
                    if (n_sub >= 2) {
                        std::vector<uint8_t> x0(k, 0);
                        for (int32_t i = 0; i < k; ++i) {
                            if (comp_id[i] != best_sub_id) x0[i] = 1;
                        }
                        refine_and_score(std::move(x0));
                    }
                }

                {
                    size_t best_neg_idx = 0;
                    double min_score = 1e30;
                    for (size_t idx = 0; idx < int_edges.size(); ++idx) {
                        double sc = int_edges[idx].w - (has_res ? int_edges[idx].wr : 0.0);
                        if (sc < min_score) { min_score = sc; best_neg_idx = idx; }
                    }
                    if (min_score < 0.0) {
                        int32_t ls = int_edges[best_neg_idx].lu;
                        int32_t lt = int_edges[best_neg_idx].lv;
                        static constexpr int64_t CAP_SCALE = 1000000LL;
                        static constexpr int64_t INF_CAP = 1000000000000000LL;
                        bk.init(k, static_cast<int>(int_edges.size()) + 4);
                        bk.add_source_cap(ls, INF_CAP);
                        bk.add_sink_cap(lt, INF_CAP);
                        for (const auto& le : int_edges) {
                            if (le.w > 0.0) {
                                int64_t cw = std::max<int64_t>(1LL, static_cast<int64_t>(std::llround(le.w * CAP_SCALE)));
                                bk.add_edge(le.lu, le.lv, cw, cw);
                            }
                        }
                        bk.max_flow();
                        std::vector<uint8_t> reach;
                        bk.reachable_from_source(reach);
                        std::vector<uint8_t> x1(k, 0);
                        int32_t cnt1 = 0;
                        for (int32_t i = 0; i < k; ++i) {
                            if (!reach[i]) { x1[i] = 1; ++cnt1; }
                        }
                        if (cnt1 > 0 && cnt1 < k) {
                            refine_and_score(std::move(x1));
                        }
                    }
                }

                for (U u : nodes) lmap[u] = -1;

                if (!have_best) continue;
                EvacResult cand_res;
                cand_res.valid = true;
                cand_res.is_fission = true;
                cand_res.gain = -best_surr;
                cand_res.v_stay = 0;
                cand_res.v_evac = 0;
                for (int32_t i = 0; i < k; ++i) {
                    U u = nodes[i];
                    if (x_best[i]) {
                        cand_res.evac.push_back(u);
                        cand_res.v_evac += sp_vol[u];
                    } else {
                        cand_res.stay.push_back(u);
                        cand_res.v_stay += sp_vol[u];
                    }
                }
                if (cand_res.stay.empty() || cand_res.evac.empty()) continue;

                eval_move_energy_delta(c, c, cand_res, /*need_additive_check=*/true);
                if (cand_res.valid) {
                    if (ext_audit_only) ext_audit_gain += cand_res.gain;
                    apply_evac_or_fission(c, c, cand_res, push_to_heap);
                    ++splits_here;
                    ++a_splits;
                }
            }
            p_audit_us += elapsed_us(ta0, Clock::now());
            trace_in_audit = false;
            return splits_here;
        };

        if (ext_audit_only || audit_mode == 1 || audit_mode == 3 || audit_mode == 5) {
            run_internal_fission_audit(false);
        }

        auto apply_merge_pair = [&](int32_t pid_ab, bool push_to_heap) {
            auto tm0 = Clock::now();
            U a = pairs[pid_ab].a, b = pairs[pid_ab].b;
            if (sym[a].size() < sym[b].size() || (sym[a].size() == sym[b].size() && a > b)) {
                std::swap(a, b);
            }
            if (trace) {
                trace_apply_merge_gt(a, b);
            }

            if (patch_mode >= 1) {
                ++cur_box_ts;
                if (cur_box_ts == 0U) { std::fill(box_ts.begin(), box_ts.end(), 0U); cur_box_ts = 1U; }
                touched_boxes.clear();
                auto mark_m = [&](uint32_t bx, double dwn_add) {
                    if (box_ts[bx] != cur_box_ts) {
                        box_ts[bx] = cur_box_ts;
                        box_dwn[bx] = dwn_add;
                        touched_boxes.push_back(bx);
                    } else {
                        box_dwn[bx] += dwn_add;
                    }
                };
                for (int32_t e = pairs[pid_ab].head; e != -1;) {
                    int32_t nxt = edge_next[e];
                    double wnt = edge_wn_tot(static_cast<size_t>(e));
                    if (wnt > 0.0) {
                        mark_m(sp_box[uv[2 * e]], wnt);
                        mark_m(sp_box[uv[2 * e + 1]], wnt);
                    }
                    add_edge_internal(static_cast<size_t>(e));
                    edge_prev[e] = edge_next[e] = edge_pid[e] = -1;
                    e = nxt;
                }
                free_pair(pid_ab);
                const auto& pb = comp_patches[b];
                if (touched_boxes.empty()) {
                    if (pb.size() == 1) {
                        const PatchRec& rb = pb[0];
                        if (rb.vol > 0ULL || rb.wn > 1e-12) {
                            auto& pa = comp_patches[a];
                            size_t lo = 0, hi = pa.size();
                            while (lo < hi) {
                                size_t mid = (lo + hi) >> 1;
                                if (pa[mid].box < rb.box) lo = mid + 1;
                                else hi = mid;
                            }
                            if (lo < pa.size() && pa[lo].box == rb.box) {
                                pa[lo].vol += rb.vol;
                                pa[lo].wn += rb.wn;
                            } else {
                                pa.insert(pa.begin() + static_cast<ptrdiff_t>(lo), rb);
                            }
                        }
                    } else if (!pb.empty()) {
                        if (comp_patches[a].empty()) {
                            comp_patches[a].swap(comp_patches[b]);
                        } else {
                            const auto& pa = comp_patches[a];
                            patch_out_buf.clear();
                            patch_out_buf.reserve(pa.size() + pb.size());
                            size_t ia = 0, ib = 0;
                            while (ia < pa.size() || ib < pb.size()) {
                                if (ib == pb.size() || (ia < pa.size() && pa[ia].box < pb[ib].box)) {
                                    patch_out_buf.push_back(pa[ia++]);
                                } else if (ia == pa.size() || pb[ib].box < pa[ia].box) {
                                    patch_out_buf.push_back(pb[ib++]);
                                } else {
                                    patch_out_buf.push_back({pa[ia].box, pa[ia].vol + pb[ib].vol, pa[ia].wn + pb[ib].wn});
                                    ++ia; ++ib;
                                }
                            }
                            comp_patches[a].assign(patch_out_buf.begin(), patch_out_buf.end());
                        }
                    }
                } else {
                    std::sort(touched_boxes.begin(), touched_boxes.end());
                    patch_dlist_buf.clear();
                    patch_dlist_buf.reserve(pb.size() + touched_boxes.size());
                    size_t ib = 0, it = 0;
                    while (ib < pb.size() || it < touched_boxes.size()) {
                        if (it == touched_boxes.size() || (ib < pb.size() && pb[ib].box < touched_boxes[it])) {
                            if (pb[ib].vol > 0ULL || pb[ib].wn > 1e-12) {
                                patch_dlist_buf.push_back({pb[ib].box, static_cast<int64_t>(pb[ib].vol), pb[ib].wn});
                            }
                            ++ib;
                        } else if (ib == pb.size() || touched_boxes[it] < pb[ib].box) {
                            uint32_t bx = touched_boxes[it++];
                            if (box_dwn[bx] > 1e-12) patch_dlist_buf.push_back({bx, 0, box_dwn[bx]});
                        } else {
                            uint32_t bx = pb[ib].box;
                            int64_t dv = static_cast<int64_t>(pb[ib].vol);
                            double dw = pb[ib].wn + box_dwn[bx];
                            if (dv != 0 || dw > 1e-12) patch_dlist_buf.push_back({bx, dv, dw});
                            ++ib; ++it;
                        }
                    }
                    apply_patch_deltas(a, patch_dlist_buf);
                }
                std::vector<PatchRec>().swap(comp_patches[b]);
                if (conflict_mode == 3) {
                    double ps = 0.0;
                    for (const auto& r : comp_patches[a]) ps += lam * psi_eval(wp_patch(r.vol), r.wn, eff_r0, 0);
                    comp_psi[a] = ps;
                    comp_psi[b] = 0.0;
                }
            } else {
                for (int32_t e = pairs[pid_ab].head; e != -1;) {
                    int32_t nxt = edge_next[e];
                    add_edge_internal(static_cast<size_t>(e));
                    edge_prev[e] = edge_next[e] = edge_pid[e] = -1;
                    e = nxt;
                }
                free_pair(pid_ab);
            }

            par[b] = a;
            comp_vol[a] += comp_vol[b];
            if (comp_head[b] != -1) {
                if (comp_head[a] == -1) {
                    comp_head[a] = comp_head[b];
                    comp_tail[a] = comp_tail[b];
                } else {
                    sp_next[comp_tail[a]] = comp_head[b];
                    comp_tail[a] = comp_tail[b];
                }
                comp_head[b] = comp_tail[b] = -1;
            }

            touched_comps.clear();
            for (const auto& kv : sym[b]) touched_comps.push_back(kv.first);
            for (U c : touched_comps) {
                int32_t pid_bc = sym[b][c];
                sym[c].erase(b);
                auto it_ac = sym[a].find(c);
                if (it_ac == sym[a].end()) {
                    pairs[pid_bc].a = std::min(a, c);
                    pairs[pid_bc].b = std::max(a, c);
                    sym[a].emplace(c, pid_bc);
                    sym[c].emplace(a, pid_bc);
                    if (push_to_heap) {
                        auto [pr_ac, _de, _ds] = heap_prio(pid_bc);
                        (void)_de; (void)_ds;
                        if (pr_ac > 0.0) heap.push({pr_ac, std::min(a, c), std::max(a, c)});
                    }
                } else {
                    int32_t pid_ac = it_ac->second;
                    int32_t keep_pid = pid_ac;
                    int32_t drop_pid = pid_bc;
                    if (pairs[pid_bc].cnt > pairs[pid_ac].cnt) {
                        keep_pid = pid_bc;
                        drop_pid = pid_ac;
                        sym[a][c] = keep_pid;
                        sym[c][a] = keep_pid;
                        pairs[keep_pid].a = std::min(a, c);
                        pairs[keep_pid].b = std::max(a, c);
                    }
                    PairRec& dst_p = pairs[keep_pid];
                    PairRec& src_p = pairs[drop_pid];
                    for (int32_t e = src_p.head; e != -1; e = edge_next[e]) edge_pid[e] = keep_pid;
                    if (src_p.head != -1) {
                        if (dst_p.tail != -1) {
                            edge_next[dst_p.tail] = src_p.head;
                            edge_prev[src_p.head] = dst_p.tail;
                            dst_p.tail = src_p.tail;
                        } else {
                            dst_p.head = src_p.head;
                            dst_p.tail = src_p.tail;
                        }
                    }
                    dst_p.cnt += src_p.cnt;
                    dst_p.contact_sum += src_p.contact_sum;
                    dst_p.sum_w += src_p.sum_w;
                    dst_p.wp += src_p.wp;
                    dst_p.wn += src_p.wn;
                    if (track_hist) {
                        dst_p.delta_sum += src_p.delta_sum;
                        for (int bb = 0; bb < HBINS; ++bb) pair_hist[keep_pid][bb] += pair_hist[drop_pid][bb];
                        pair_hist[drop_pid].fill(0ULL);
                    }
                    src_p.alive = false;
                    src_p.cnt = 0;
                    src_p.contact_sum = 0;
                    src_p.delta_sum = 0.0;
                    src_p.head = src_p.tail = -1;
                    free_pids.push_back(drop_pid);

                    if (push_to_heap) {
                        auto [pr_ac, _de, _ds] = heap_prio(keep_pid);
                        (void)_de; (void)_ds;
                        if (pr_ac > 0.0) heap.push({pr_ac, std::min(a, c), std::max(a, c)});
                    }
                }
            }
            if (push_to_heap && (a_mode == 3 || a_mode == 4 || (patch_mode >= 1 && sym[a].size() <= 64))) {
                for (const auto& kv : sym[a]) {
                    auto [pr_ac, _de, _ds] = heap_prio(kv.second);
                    (void)_de; (void)_ds;
                    if (pr_ac > 0.0) heap.push({pr_ac, std::min(a, kv.first), std::max(a, kv.first)});
                }
            }
            std::unordered_map<U, int32_t>().swap(sym[b]);
            ++merges;
            p_merge_us += elapsed_us(tm0, Clock::now());
        };

        // init_mode=11/12 (ablation): Reciprocal parallel contraction rounds
        if (init_mode == 11 || init_mode == 12) {
            auto t_rec0 = Clock::now();
            std::vector<double> best_pr(n_comp, 0.0);
            std::vector<U> best_nb(n_comp, std::numeric_limits<U>::max());
            std::vector<int32_t> best_pid(n_comp, -1);
            struct RecPair { double pr; int32_t pid; };
            std::vector<RecPair> rec_list;
            rec_list.reserve(n_comp / 2 + 16);
            for (int rnd = 0; rnd < 16; ++rnd) {
                std::fill(best_pr.begin(), best_pr.end(), 0.0);
                std::fill(best_nb.begin(), best_nb.end(), std::numeric_limits<U>::max());
                std::fill(best_pid.begin(), best_pid.end(), -1);
                for (size_t pid_i = 0; pid_i < pairs.size(); ++pid_i) {
                    if (!pairs[pid_i].alive) continue;
                    const PairRec& pr_ref = pairs[pid_i];
                    if (init_mode == 12 && rnd < 4 && pr_ref.wn > 0.1 * std::max(1.0, pr_ref.wp)) continue;
                    auto [pr, _de, _ds] = heap_prio(static_cast<int32_t>(pid_i));
                    (void)_de; (void)_ds;
                    if (pr <= 0.0) continue;
                    U u = pr_ref.a, v = pr_ref.b;
                    if (pr > best_pr[u] || (pr == best_pr[u] && v < best_nb[u])) {
                        best_pr[u] = pr; best_nb[u] = v; best_pid[u] = static_cast<int32_t>(pid_i);
                    }
                    if (pr > best_pr[v] || (pr == best_pr[v] && u < best_nb[v])) {
                        best_pr[v] = pr; best_nb[v] = u; best_pid[v] = static_cast<int32_t>(pid_i);
                    }
                }
                rec_list.clear();
                for (U u = 0; u < n_comp; ++u) {
                    if (par[u] != u) continue;
                    U v = best_nb[u];
                    if (v != std::numeric_limits<U>::max() && u < v && best_nb[v] == u) {
                        rec_list.push_back({best_pr[u], best_pid[u]});
                    }
                }
                if (rec_list.empty()) break;
                std::sort(rec_list.begin(), rec_list.end(), [](const RecPair& x, const RecPair& y) {
                    return (x.pr != y.pr) ? (x.pr > y.pr) : (x.pid < y.pid);
                });
                for (const auto& rp : rec_list) {
                    if (pairs[rp.pid].alive) apply_merge_pair(rp.pid, false);
                }
            }
            for (U s = 0; s < n_sp; ++s) out_draft[s] = comp_root(dc[s]);
            p_draft_dmrc_us = elapsed_us(t_rec0, Clock::now());
        }

        auto t_heap_b0 = Clock::now();
        if (!ext_audit_only) {
            for (size_t pid = 0; pid < pairs.size(); ++pid) {
                if (!pairs[pid].alive) continue;
                auto [pr, de, ds] = heap_prio(static_cast<int32_t>(pid));
                (void)de; (void)ds;
                if (pr > 0.0) heap.push({pr, pairs[pid].a, pairs[pid].b});
            }
        }
        auto t_heap_b1 = Clock::now();
        p_heap_init_us = elapsed_us(t_heap_b0, t_heap_b1);

        auto drain_heap = [&]() {
        while (!heap.empty()) {
            HeapItem h = heap.top();
            heap.pop();
            U a = h.a, b = h.b;
            if (par[a] != a || par[b] != b) continue;
            auto it_ab = sym[a].find(b);
            if (it_ab == sym[a].end()) continue;
            int32_t pid_ab = it_ab->second;
            auto [pr_now, de_now, ds_now] = heap_prio(pid_ab);
            (void)de_now;
            if (pr_now <= 0.0) continue;
            if (std::abs(pr_now - h.pr) > 1e-5) {
                heap.push({pr_now, std::min(a, b), std::max(a, b)});
                continue;
            }

            double conflict_drive = (variant == 1) ? (pairs[pid_ab].wn + ds_now) : pairs[pid_ab].wn;
            const uint64_t max_rev_moves = std::max<uint64_t>(50000ULL, static_cast<uint64_t>(n_sp) * 2ULL);
            if (qpbo_mode > 0 && conflict_drive >= eff_min_wn && (evacs + fissions) < max_rev_moves) {
                auto tq0 = Clock::now();
                EvacResult best_ev;
                U best_src = a, best_dst = b;
                for (int side = 0; side < 2; ++side) {
                    U src = (side == 0) ? a : b;
                    U dst = (side == 0) ? b : a;
                    EvacResult res = qpbo_evac_unified(
                        src, dst, comp_head.data(), sp_next.data(),
                        comp_vol.data(), sp_vol, sp_adj,
                        [&](U u) -> U { return comp_root(dc[u]); },
                        w_q.data(), u_wp_in.data(), u_wn_in.data(),
                        pairs[pid_ab], lam, eff_r0, eff_beta, max_evac_frac,
                        variant, qpbo_mode, allow_fission, conflict_mode, lmap, bk);
                    eval_move_energy_delta(src, dst, res, /*need_additive_check=*/(patch_mode >= 1 || sp_mode >= 1));
                    if (res.valid && (!best_ev.valid || res.gain > best_ev.gain)) {
                        best_ev = std::move(res);
                        best_src = src;
                        best_dst = dst;
                    }
                }
                qpbo_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - tq0).count();

                if (best_ev.valid) {
                    apply_evac_or_fission(best_src, best_dst, best_ev, true);
                    continue;
                }
            }

            if (trace) {
                ++trace_step;
                MergeEval mev = delta_ego_merge(pid_ab);
                double dfm = 0.0, dfs = 0.0, next_are = 0.0;
                trace_eval_merge_gt(a, b, dfm, dfs, next_are);
                bool hit_step = (trace->stop_before_step > 0 && trace_step == trace->stop_before_step);
                bool hit_fm = (trace->stop_on_fm_ge >= 0.0 && dfm >= trace->stop_on_fm_ge);
                if (hit_step || hit_fm) {
                    trace->stopped = 1;
                    trace->stopped_step = trace_step;
                    trace->stopped_a = a;
                    trace->stopped_b = b;
                    trace->stopped_dfm = dfm;
                    trace->stopped_dfs = dfs;
                    trace->stopped_dcut = mev.d_cut;
                    trace->stopped_dstar = mev.ds;
                    trace->stopped_dvol = mev.d_vol;
                    trace->stopped_de = mev.de;
                    return;
                }
                if (trace->log_all_moves || dfm >= trace->fm_log_thresh || std::abs(dfs) >= trace->fm_log_thresh) {
                    trace->moves.push_back({
                        trace_step, 0, a, b,
                        mev.d_cut, mev.ds, mev.d_vol, mev.de,
                        dfm, dfs, next_are,
                        comp_vol[a], comp_vol[b],
                        pairs[pid_ab].cnt, pairs[pid_ab].wp, pairs[pid_ab].wn
                    });
                }
            }

            apply_merge_pair(pid_ab, true);
        }
        };

        auto th0 = Clock::now();
        if (!ext_audit_only) drain_heap();
        p_heap_loop_us = elapsed_us(th0, Clock::now());

        if (!ext_audit_only && (!trace || !trace->stopped) && (audit_mode == 2 || audit_mode == 3 || audit_mode == 4 || audit_mode == 5)) {
            bool push_post = (audit_mode == 4 || audit_mode == 5);
            uint64_t sp_cnt = run_internal_fission_audit(push_post);
            if (push_post && sp_cnt > 0 && !heap.empty()) {
                auto tp0 = Clock::now();
                drain_heap();
                p_post_heap_us = elapsed_us(tp0, Clock::now());
            }
        }
        if (trace) {
            trace->final_are = trace_cur_are(trace_tp, trace_pp);
            trace->final_fm = trace_pp - trace_tp;
            trace->final_fs = trace->sum_gt2 - trace_tp;
        }

        for (U s = 0; s < n_sp; ++s) {
            out_labels[s] = comp_root(dc[s]);
        }

        auto t2 = Clock::now();
        if (stats) {
            stats[0] = n_comp;
            stats[1] = evacs;
            stats[2] = merges;
            stats[3] = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
            stats[4] = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
            stats[5] = qpbo_ns / 1000ULL;
            stats[6] = fissions;
            stats[7] = a_splits;
        }
        if (prof_us) {
            prof_us[0] = p_edge_us;
            prof_us[1] = p_draft_prep_us;
            prof_us[2] = p_draft_dmrc_us;
            prof_us[3] = p_draft_sort_us;
            prof_us[4] = p_adj_init_us;
            prof_us[5] = p_pair_init_us;
            prof_us[6] = p_heap_init_us;
            prof_us[7] = p_heap_loop_us;
            prof_us[8] = qpbo_ns / 1000ULL;
            prof_us[9] = p_merge_us;
            prof_us[10] = p_audit_us;
            prof_us[11] = p_post_heap_us;
        }
        if (audit_stats) {
            audit_stats[0] = a_cands;
            audit_stats[1] = a_audited;
            audit_stats[2] = a_splits;
            audit_stats[3] = a_nodes_vis;
            audit_stats[4] = a_edges_vis;
        }
        return 0;
    } catch (const std::exception& e) {
        set_err(err, cap, e.what());
        return 1;
    }
}

}  // namespace

extern "C" void ego_set_audit_seed(const U* labels, U n_sp) {
    ext_audit_seed = labels;
    ext_audit_seed_count = n_sp;
    ext_audit_gain = 0.0;
}

extern "C" double ego_read_audit_gain() {
    return ext_audit_gain;
}

extern "C" void* ego_v3_graph_v4(int nz, int ny, int nx, const float* a, const U* sp, U n, int build_hist, int build_spatial, uint64_t* prof_us, char* err, size_t cap) {
    try {
        using Clock = std::chrono::steady_clock;
        auto tg0 = Clock::now();
        const size_t N = size_t(nz) * ny * nx;
        constexpr size_t max_roi_voxels = 125ULL * 1250 * 1250;
        if (nz <= 0 || ny <= 0 || nx <= 0 || !N || N > max_roi_voxels || !n || n > N) {
            throw std::runtime_error("invalid graph capacity");
        }
        auto* g = new EgoV3Graph;
        g->sp_vol.assign(n, 0);
        if (build_spatial) {
            std::vector<uint64_t> sz(n, 0), sy(n, 0), sx(n, 0);
            size_t idx = 0;
            for (int z = 0; z < nz; ++z) {
                for (int y = 0; y < ny; ++y) {
                    for (int x = 0; x < nx; ++x, ++idx) {
                        U s = sp[idx];
                        if (s >= n) { delete g; throw std::runtime_error("bad atom"); }
                        ++g->sp_vol[s];
                        sz[s] += static_cast<uint64_t>(z);
                        sy[s] += static_cast<uint64_t>(y);
                        sx[s] += static_cast<uint64_t>(x);
                    }
                }
            }
            uint32_t nby = static_cast<uint32_t>((ny + 31) / 32);
            uint32_t nbx = static_cast<uint32_t>((nx + 31) / 32);
            g->sp_box.resize(n);
            for (U s = 0; s < n; ++s) {
                uint64_t v = std::max<uint64_t>(1ULL, g->sp_vol[s]);
                uint32_t bz = static_cast<uint32_t>((sz[s] / v) / 4ULL);
                uint32_t by = static_cast<uint32_t>((sy[s] / v) / 32ULL);
                uint32_t bx = static_cast<uint32_t>((sx[s] / v) / 32ULL);
                g->sp_box[s] = (bz * nby + by) * nbx + bx;
            }
        } else {
            for (size_t i = 0; i < N; ++i) {
                if (sp[i] >= n) { delete g; throw std::runtime_error("bad atom"); }
                ++g->sp_vol[sp[i]];
            }
        }
        auto tg1 = Clock::now();
        struct RawObs { U u; U vz; float a; float sh; };
        struct CompactObs { U vz; float a; float sh; };
        std::vector<RawObs> obs;
        obs.reserve(N);
        std::vector<size_t> u_off(size_t(n) + 1, 0);
        const size_t nyx = size_t(ny) * nx;
        size_t delta[3] = {nyx, size_t(nx), 1};
        auto ga = [&](const float* ac, size_t idx) -> float {
            return std::clamp(ac[idx], 0.f, 1.f);
        };
        for (int c = 0; c < 3; ++c) {
            const float* ac = a + c * N;
            const U zflag = (c == 0) ? 0x80000000U : 0U;
            const size_t dc_step = delta[c];
            for (int z = 0; z < nz; ++z) {
                for (int y = 0; y < ny; ++y) {
                    const size_t row_base = (size_t(z) * ny + y) * nx;
                    for (int x = 0; x < nx; ++x) {
                        const size_t i = row_base + x;
                        const float v = ac[i];
                        if (!std::isfinite(v)) { delete g; throw std::runtime_error("nonfinite boundary"); }
                        if ((c == 0 && !z) || (c == 1 && !y) || (c == 2 && !x)) continue;
                        U u = sp[i], w = sp[i - dc_step];
                        if (u == w) continue;
                        if (u > w) std::swap(u, w);
                        const float vc = std::clamp(v, 0.f, 1.f);
                        float sh_v = 0.0f;
                        if (build_spatial) {
                            float tsum = 0.0f;
                            int tcnt = 0;
                            if (c == 0) {
                                if (y > 0) { tsum += ga(ac, i - nx); ++tcnt; }
                                if (y + 1 < ny) { tsum += ga(ac, i + nx); ++tcnt; }
                                if (x > 0) { tsum += ga(ac, i - 1); ++tcnt; }
                                if (x + 1 < nx) { tsum += ga(ac, i + 1); ++tcnt; }
                            } else if (c == 1) {
                                if (x > 0) { tsum += ga(ac, i - 1); ++tcnt; }
                                if (x + 1 < nx) { tsum += ga(ac, i + 1); ++tcnt; }
                                if (x > 1) { tsum += ga(ac, i - 2); ++tcnt; }
                                if (x + 2 < nx) { tsum += ga(ac, i + 2); ++tcnt; }
                            } else {
                                if (y > 0) { tsum += ga(ac, i - nx); ++tcnt; }
                                if (y + 1 < ny) { tsum += ga(ac, i + nx); ++tcnt; }
                                if (y > 1) { tsum += ga(ac, i - 2 * size_t(nx)); ++tcnt; }
                                if (y + 2 < ny) { tsum += ga(ac, i + 2 * size_t(nx)); ++tcnt; }
                            }
                            sh_v = (tcnt > 0) ? (vc * (tsum / static_cast<float>(tcnt))) : (vc * vc);
                        }
                        ++u_off[u + 1];
                        obs.push_back({u, w | zflag, vc, sh_v});
                    }
                }
            }
        }
        auto tg2 = Clock::now();
        for (U u = 0; u < n; ++u) u_off[u + 1] += u_off[u];
        std::vector<CompactObs> buck(obs.size());
        {
            std::vector<size_t> cur = u_off;
            for (const auto& ro : obs) {
                buck[cur[ro.u]++] = {ro.vz, ro.a, ro.sh};
            }
        }
        std::vector<RawObs>().swap(obs);
        for (U u = 0; u < n; ++u) {
            size_t b = u_off[u], e = u_off[u + 1];
            if (e - b > 1) {
                std::sort(buck.begin() + b, buck.begin() + e, [](const CompactObs& p, const CompactObs& q) {
                    return (p.vz & 0x7FFFFFFFU) < (q.vz & 0x7FFFFFFFU);
                });
            }
        }
        auto tg3 = Clock::now();
        const size_t est_m = std::max<size_t>(n, buck.size() / 4);
        g->uv.reserve(est_m * 2);
        g->x.reserve(est_m * 12);
        g->contact.reserve(est_m);
        if (build_hist) g->hist.reserve(est_m * HBINS);
        if (build_spatial) g->edge_sheet.reserve(est_m);
        for (U u = 0; u < n; ++u) {
            size_t i = u_off[u], end_u = u_off[u + 1];
            while (i < end_u) {
                size_t j = i;
                const U v = buck[i].vz & 0x7FFFFFFFU;
                double s = 0, s2 = 0, s_sh = 0;
                float lo = 1, hi = 0;
                U strong = 0, zc = 0;
                U hbin[HBINS] = {};
                while (j < end_u && (buck[j].vz & 0x7FFFFFFFU) == v) {
                    float val = buck[j].a;
                    s += val; s2 += val * val; s_sh += buck[j].sh;
                    lo = std::min(lo, val); hi = std::max(hi, val);
                    strong += val > .5f; zc += (buck[j].vz >> 31);
                    if (build_hist) {
                        int bin = std::min(HBINS - 1, static_cast<int>(val * static_cast<float>(HBINS)));
                        ++hbin[bin];
                    }
                    ++j;
                }
                size_t cnt_u = j - i;
                double count = double(cnt_u), mean = s / count;
                double sd = std::sqrt(std::max(0., s2 / count - mean * mean));
                float small = float(std::min(g->sp_vol[u], g->sp_vol[v]));
                float large = float(std::max(g->sp_vol[u], g->sp_vol[v]));
                float features[12] = {
                    float(mean), float(sd), lo, hi, float(strong / count),
                    float(std::log1p(count)), std::log1p(small), std::log1p(large),
                    small / large, float(zc / count), float(mean * mean), float(mean * sd)
                };
                g->uv.push_back(u); g->uv.push_back(v);
                g->x.insert(g->x.end(), features, features + 12);
                g->contact.push_back(static_cast<U>(cnt_u));
                if (build_hist) g->hist.insert(g->hist.end(), hbin, hbin + HBINS);
                if (build_spatial) g->edge_sheet.push_back(float(s_sh / count));
                i = j;
            }
        }
        auto tg4 = Clock::now();
        if (prof_us) {
            prof_us[0] = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(tg1 - tg0).count());
            prof_us[1] = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(tg2 - tg1).count());
            prof_us[2] = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(tg3 - tg2).count());
            prof_us[3] = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(tg4 - tg3).count());
        }
        return g;
    } catch (const std::exception& e) {
        set_err(err, cap, e.what());
        return nullptr;
    }
}

extern "C" void* ego_v3_graph_ex(int nz, int ny, int nx, const float* a, const U* sp, U n, int build_hist, uint64_t* prof_us, char* err, size_t cap) {
    return ego_v3_graph_v4(nz, ny, nx, a, sp, n, build_hist, 0, prof_us, err, cap);
}

extern "C" void* ego_v3_graph(int nz, int ny, int nx, const float* a, const U* sp, U n, char* err, size_t cap) {
    return ego_v3_graph_v4(nz, ny, nx, a, sp, n, 1, 0, nullptr, err, cap);
}

extern "C" size_t ego_v3_graph_m(void* g) { return static_cast<EgoV3Graph*>(g)->uv.size() / 2; }
extern "C" const U* ego_v3_graph_uv(void* g) { return static_cast<EgoV3Graph*>(g)->uv.data(); }
extern "C" const float* ego_v3_graph_x(void* g) { return static_cast<EgoV3Graph*>(g)->x.data(); }
extern "C" const U* ego_v3_graph_vol(void* g) { return static_cast<EgoV3Graph*>(g)->sp_vol.data(); }
extern "C" const U* ego_v3_graph_contact(void* g) { return static_cast<EgoV3Graph*>(g)->contact.data(); }
extern "C" const U* ego_v3_graph_hist(void* g) { return static_cast<EgoV3Graph*>(g)->hist.data(); }
extern "C" const U* ego_v3_graph_sp_box(void* g) { return static_cast<EgoV3Graph*>(g)->sp_box.data(); }
extern "C" const float* ego_v3_graph_sheet(void* g) { return static_cast<EgoV3Graph*>(g)->edge_sheet.data(); }
extern "C" void ego_v3_graph_free(void* g) { delete static_cast<EgoV3Graph*>(g); }

extern "C" int ego_v3_eval_energy_v4(
    U n_sp, size_t m,
    const U* uv,
    const float* q,
    const U* sp_vol,
    const U* edge_contact,
    const uint32_t* edge_hist,
    const uint32_t* sp_box_in,
    const float* edge_sheet,
    const U* labels,
    double lam, double r0, double beta,
    int scale_normalize,
    int b_mode, int area_mode,
    int a_mode, int conflict_mode,
    int calib_mode, int res_gate,
    int sp_mode, int patch_mode,
    double v_ref, double a_ref, double w_ref,
    double alpha_q, double alpha_dyn, double eta_res,
    double sp_eta, double sp_tau, double sp_alpha, double patch_rho,
    double* out_terms,
    char* err, size_t cap
) {
    try {
        std::vector<double> w_q;
        double eff_r0 = 0.0, eff_beta = 0.0, eff_min_wn = 0.0;
        compute_edge_weights_and_consts(
            n_sp, m, q, sp_vol, edge_contact, edge_sheet, sp_mode, sp_alpha,
            r0, beta, 0.5,
            scale_normalize, b_mode, area_mode, v_ref, a_ref, w_ref,
            w_q, eff_r0, eff_beta, eff_min_wn);
        (void)eff_min_wn;

        const bool has_res = (a_mode >= 1 || (sp_mode >= 1 && edge_sheet != nullptr));
        const bool cut_uses_hist = (a_mode == 1 || a_mode == 3 || a_mode == 4);
        std::vector<double> edge_delta_sum, edge_wn_res;
        if (cut_uses_hist || (a_mode >= 1 && eta_res > 0.0)) {
            compute_scheme_a_edge_data(
                m, q, edge_contact, edge_hist, w_q,
                b_mode, area_mode, calib_mode, res_gate, alpha_q, a_ref, eta_res,
                edge_delta_sum, edge_wn_res);
        } else {
            edge_delta_sum.assign(m, 0.0);
            edge_wn_res.assign(m, 0.0);
        }
        apply_spatial_residual(
            m, edge_contact, edge_sheet, w_q,
            b_mode, area_mode, a_ref,
            sp_mode, sp_eta, sp_tau, edge_wn_res);

        struct CutAgg {
            std::array<uint64_t, HBINS> hist{};
            double delta_sum = 0.0;
            double sum_w = 0.0;
            uint32_t cnt = 0;
            uint64_t contact_sum = 0;
        };
        std::unordered_map<uint64_t, CutAgg> cut_map;
        if (cut_uses_hist) cut_map.reserve(m / 4 + 16);

        struct PatchVal { uint64_t vol = 0; double wn = 0.0; };
        std::unordered_map<uint64_t, PatchVal> patch_map;
        if (patch_mode >= 1) patch_map.reserve(n_sp / 2 + 16);
        auto pkey = [](U lbl, uint32_t bx) -> uint64_t {
            return (static_cast<uint64_t>(lbl) << 32) | static_cast<uint64_t>(bx);
        };
        if (patch_mode >= 1) {
            for (U s = 0; s < n_sp; ++s) {
                uint32_t bx = sp_box_in ? sp_box_in[s] : 0U;
                patch_map[pkey(labels[s], bx)].vol += sp_vol[s];
            }
        }

        std::vector<double> wp_in, wn_in;
        if (patch_mode == 0) {
            wp_in.assign(n_sp, 0.0);
            wn_in.assign(n_sp, 0.0);
        }
        double cut_e = 0.0;
        for (size_t i = 0; i < m; ++i) {
            U u = uv[2 * i], v = uv[2 * i + 1];
            double we = w_q[i];
            if (labels[u] != labels[v]) {
                if (cut_uses_hist) {
                    U lu = labels[u], lv = labels[v];
                    if (lu > lv) std::swap(lu, lv);
                    uint64_t k = (static_cast<uint64_t>(lu) << 32) | static_cast<uint64_t>(lv);
                    auto& agg = cut_map[k];
                    const uint32_t* eh = edge_hist + i * HBINS;
                    for (int bb = 0; bb < HBINS; ++bb) agg.hist[bb] += eh[bb];
                    agg.delta_sum += edge_delta_sum[i];
                    agg.sum_w += we;
                    ++agg.cnt;
                    agg.contact_sum += edge_contact ? static_cast<uint64_t>(std::max<uint32_t>(1U, edge_contact[i])) : 1ULL;
                } else {
                    cut_e += we;
                }
            } else {
                if (patch_mode >= 1) {
                    double wn = (we < 0.0) ? -we : 0.0;
                    if (has_res && edge_wn_res[i] > 0.0) wn += edge_wn_res[i];
                    if (wn > 0.0) {
                        uint32_t bxu = sp_box_in ? sp_box_in[u] : 0U;
                        uint32_t bxv = sp_box_in ? sp_box_in[v] : 0U;
                        patch_map[pkey(labels[u], bxu)].wn += wn;
                        patch_map[pkey(labels[v], bxv)].wn += wn;
                    }
                } else {
                    if (we > 0.0) { wp_in[u] += we; wp_in[v] += we; }
                    else { double wn = -we; wn_in[u] += wn; wn_in[v] += wn; }
                    if (has_res && edge_wn_res[i] > 0.0) {
                        wn_in[u] += edge_wn_res[i];
                        wn_in[v] += edge_wn_res[i];
                    }
                }
            }
        }
        if (cut_uses_hist) {
            for (const auto& kv : cut_map) {
                const auto& agg = kv.second;
                cut_e += scheme_a_cut_weight(
                    agg.hist.data(), agg.delta_sum, agg.sum_w, agg.cnt, agg.contact_sum,
                    alpha_q, alpha_dyn, b_mode, area_mode, a_ref);
            }
        }
        std::unordered_map<U, uint64_t> cvol;
        cvol.reserve(n_sp / 4 + 16);
        for (U s = 0; s < n_sp; ++s) cvol[labels[s]] += sp_vol[s];
        double vol_e = 0.0;
        for (const auto& kv : cvol) vol_e += eff_beta * h_negent(kv.second);

        double star_e = 0.0;
        if (patch_mode >= 1) {
            if (conflict_mode == 3) {
                std::unordered_map<U, double> cpsi;
                for (const auto& kv : patch_map) {
                    U lbl = static_cast<U>(kv.first >> 32);
                    double vr = static_cast<double>(kv.second.vol) / std::max(1.0, v_ref);
                    double wpp = (patch_mode == 2) ? (patch_rho * std::sqrt(std::max(0.0, vr))) : (patch_rho * vr);
                    cpsi[lbl] += lam * psi_eval(wpp, kv.second.wn, eff_r0, 0);
                }
                for (const auto& kv : cpsi) star_e += scale_comp_sz(cvol[kv.first], 3) * kv.second;
            } else {
                for (const auto& kv : patch_map) {
                    double vr = static_cast<double>(kv.second.vol) / std::max(1.0, v_ref);
                    double wpp = (patch_mode == 2) ? (patch_rho * std::sqrt(std::max(0.0, vr))) : (patch_rho * vr);
                    star_e += lam * psi_eval(wpp, kv.second.wn, eff_r0, conflict_mode);
                }
            }
        } else {
            for (U s = 0; s < n_sp; ++s) {
                star_e += lam * psi_eval(wp_in[s], wn_in[s], eff_r0, conflict_mode);
            }
        }

        out_terms[0] = cut_e + star_e + vol_e;
        out_terms[1] = cut_e;
        out_terms[2] = star_e;
        out_terms[3] = vol_e;
        return 0;
    } catch (const std::exception& e) {
        set_err(err, cap, e.what());
        return 1;
    }
}

extern "C" int ego_v3_eval_energy(
    U n_sp, size_t m,
    const U* uv,
    const float* q,
    const U* sp_vol,
    const U* edge_contact,
    const uint32_t* edge_hist,
    const U* labels,
    double lam, double r0, double beta,
    int scale_normalize,
    int b_mode, int area_mode,
    int a_mode, int conflict_mode,
    int calib_mode, int res_gate,
    double v_ref, double a_ref, double w_ref,
    double alpha_q, double alpha_dyn, double eta_res,
    double* out_terms,
    char* err, size_t cap
) {
    return ego_v3_eval_energy_v4(
        n_sp, m, uv, q, sp_vol, edge_contact, edge_hist, nullptr, nullptr, labels,
        lam, r0, beta, scale_normalize, b_mode, area_mode,
        a_mode, conflict_mode, calib_mode, res_gate, 0, 0,
        v_ref, a_ref, w_ref, alpha_q, alpha_dyn, eta_res,
        0.0, 0.35, 0.0, 2.0, out_terms, err, cap);
}

extern "C" int ego_v3_solve_v4(
    U n_sp, size_t m,
    const U* uv,
    const float* raw_cost,
    const float* q,
    const U* sp_vol,
    const U* edge_contact,
    const uint32_t* edge_hist,
    const uint32_t* sp_box_in,
    const float* edge_sheet,
    double lam, double r0, double beta,
    double min_wn_qpbo, double max_evac_frac,
    int variant, int qpbo_mode, int init_mode,
    int allow_fission, int scale_normalize,
    int b_mode, int area_mode, int prio_mode,
    int a_mode, int conflict_mode,
    int calib_mode, int dyn_prio, int a3_guard, int res_gate,
    int sp_mode, int patch_mode,
    double v_ref, double a_ref, double w_ref,
    double alpha_q, double alpha_dyn, double eta_res, double a3_guard_frac,
    double sp_eta, double sp_tau, double sp_alpha, double patch_rho,
    int audit_mode, uint32_t audit_max_comp_sps, uint32_t audit_max_comp_edges,
    uint64_t audit_max_total_edges, double audit_budget_ms,
    U* out_labels,
    U* out_draft,
    uint64_t* stats,
    uint64_t* prof_us,
    uint64_t* audit_stats,
    char* err, size_t cap
) {
    return solve_internal_v3(
        n_sp, m, uv, raw_cost, q, sp_vol, edge_contact, edge_hist, sp_box_in, edge_sheet,
        lam, r0, beta, min_wn_qpbo, max_evac_frac,
        variant, qpbo_mode, init_mode, allow_fission, scale_normalize,
        b_mode, area_mode, prio_mode, a_mode, conflict_mode,
        calib_mode, dyn_prio, a3_guard, res_gate, sp_mode, patch_mode,
        v_ref, a_ref, w_ref, alpha_q, alpha_dyn, eta_res, a3_guard_frac,
        sp_eta, sp_tau, sp_alpha, patch_rho,
        audit_mode, audit_max_comp_sps, audit_max_comp_edges, audit_max_total_edges, audit_budget_ms,
        out_labels, out_draft, stats, prof_us, audit_stats, err, cap);
}

extern "C" int ego_v3_solve_trace_v4(
    U n_sp, size_t m,
    const U* uv,
    const float* raw_cost,
    const float* q,
    const U* sp_vol,
    const U* edge_contact,
    const uint32_t* edge_hist,
    const uint32_t* sp_box_in,
    const float* edge_sheet,
    double lam, double r0, double beta,
    double min_wn_qpbo, double max_evac_frac,
    int variant, int qpbo_mode, int init_mode,
    int allow_fission, int scale_normalize,
    int b_mode, int area_mode, int prio_mode,
    int a_mode, int conflict_mode,
    int calib_mode, int dyn_prio, int a3_guard, int res_gate,
    int sp_mode, int patch_mode,
    double v_ref, double a_ref, double w_ref,
    double alpha_q, double alpha_dyn, double eta_res, double a3_guard_frac,
    double sp_eta, double sp_tau, double sp_alpha, double patch_rho,
    int audit_mode, uint32_t audit_max_comp_sps, uint32_t audit_max_comp_edges,
    uint64_t audit_max_total_edges, double audit_budget_ms,
    const uint32_t* sp_gt_off,
    const uint32_t* sp_gt_id,
    const uint32_t* sp_gt_cnt,
    double sum_gt2,
    uint64_t stop_before_step,
    double stop_on_fm_ge,
    int log_all_moves,
    double fm_log_thresh,
    size_t max_moves,
    size_t* out_n_moves,
    uint64_t* out_mv_u64,   // [max_moves * 3]: step, vol_a, vol_b
    uint32_t* out_mv_u32,   // [max_moves * 4]: kind, comp_a, comp_b, pair_cnt
    double* out_mv_f64,     // [max_moves * 9]: d_cut, d_star, d_vol, d_tot, d_fm, d_fs, cur_are, pair_wp, pair_wn
    double* out_stop_f64,   // [12]: stopped, stopped_step, stopped_a, stopped_b, dfm, dfs, dcut, dstar, dvol, de, final_are, final_fm
    U* out_labels,
    U* out_draft,
    uint64_t* stats,
    char* err, size_t cap
) {
    TraceCtx tctx;
    tctx.sp_gt_off = sp_gt_off;
    tctx.sp_gt_id = sp_gt_id;
    tctx.sp_gt_cnt = sp_gt_cnt;
    tctx.sum_gt2 = sum_gt2;
    tctx.stop_before_step = stop_before_step;
    tctx.stop_on_fm_ge = stop_on_fm_ge;
    tctx.log_all_moves = (log_all_moves != 0);
    tctx.fm_log_thresh = fm_log_thresh;
    int rc = solve_internal_v3(
        n_sp, m, uv, raw_cost, q, sp_vol, edge_contact, edge_hist, sp_box_in, edge_sheet,
        lam, r0, beta, min_wn_qpbo, max_evac_frac,
        variant, qpbo_mode, init_mode, allow_fission, scale_normalize,
        b_mode, area_mode, prio_mode, a_mode, conflict_mode,
        calib_mode, dyn_prio, a3_guard, res_gate, sp_mode, patch_mode,
        v_ref, a_ref, w_ref, alpha_q, alpha_dyn, eta_res, a3_guard_frac,
        sp_eta, sp_tau, sp_alpha, patch_rho,
        audit_mode, audit_max_comp_sps, audit_max_comp_edges, audit_max_total_edges, audit_budget_ms,
        out_labels, out_draft, stats, nullptr, nullptr, err, cap, &tctx);
    if (rc) return rc;
    size_t nm = std::min(max_moves, tctx.moves.size());
    if (out_n_moves) *out_n_moves = tctx.moves.size();
    for (size_t i = 0; i < nm; ++i) {
        const auto& mv = tctx.moves[i];
        out_mv_u64[3 * i + 0] = mv.step;
        out_mv_u64[3 * i + 1] = mv.vol_a;
        out_mv_u64[3 * i + 2] = mv.vol_b;
        out_mv_u32[4 * i + 0] = static_cast<uint32_t>(mv.kind);
        out_mv_u32[4 * i + 1] = mv.comp_a;
        out_mv_u32[4 * i + 2] = mv.comp_b;
        out_mv_u32[4 * i + 3] = mv.pair_cnt;
        out_mv_f64[9 * i + 0] = mv.d_cut;
        out_mv_f64[9 * i + 1] = mv.d_star;
        out_mv_f64[9 * i + 2] = mv.d_vol;
        out_mv_f64[9 * i + 3] = mv.d_tot;
        out_mv_f64[9 * i + 4] = mv.d_fm;
        out_mv_f64[9 * i + 5] = mv.d_fs;
        out_mv_f64[9 * i + 6] = mv.cur_are;
        out_mv_f64[9 * i + 7] = mv.pair_wp;
        out_mv_f64[9 * i + 8] = mv.pair_wn;
    }
    if (out_stop_f64) {
        out_stop_f64[0] = static_cast<double>(tctx.stopped);
        out_stop_f64[1] = static_cast<double>(tctx.stopped_step);
        out_stop_f64[2] = static_cast<double>(tctx.stopped_a);
        out_stop_f64[3] = static_cast<double>(tctx.stopped_b);
        out_stop_f64[4] = tctx.stopped_dfm;
        out_stop_f64[5] = tctx.stopped_dfs;
        out_stop_f64[6] = tctx.stopped_dcut;
        out_stop_f64[7] = tctx.stopped_dstar;
        out_stop_f64[8] = tctx.stopped_dvol;
        out_stop_f64[9] = tctx.stopped_de;
        out_stop_f64[10] = tctx.final_are;
        out_stop_f64[11] = tctx.final_fm;
    }
    return 0;
}

extern "C" int ego_v3_eval_candidate_merge(
    U n_sp, size_t m,
    const U* uv,
    const float* q,
    const U* sp_vol,
    const U* edge_contact,
    const uint32_t* edge_hist,
    const uint32_t* sp_box_in,
    const float* edge_sheet,
    const U* labels,
    U lbl_a, U lbl_b,
    double lam, double r0, double beta,
    int scale_normalize,
    int b_mode, int area_mode,
    int a_mode, int conflict_mode,
    int calib_mode, int res_gate,
    int sp_mode, int patch_mode,
    double v_ref, double a_ref, double w_ref,
    double alpha_q, double alpha_dyn, double eta_res,
    double sp_eta, double sp_tau, double sp_alpha, double patch_rho,
    double* out_diag,
    char* err, size_t cap
) {
    try {
        (void)alpha_q; (void)alpha_dyn; (void)eta_res; (void)edge_hist; (void)calib_mode; (void)res_gate; (void)a_mode;
        std::vector<double> w_q;
        double eff_r0 = 0.0, eff_beta = 0.0, eff_min_wn = 0.0;
        compute_edge_weights_and_consts(
            n_sp, m, q, sp_vol, edge_contact, edge_sheet, sp_mode, sp_alpha,
            r0, beta, 0.5, scale_normalize, b_mode, area_mode, v_ref, a_ref, w_ref,
            w_q, eff_r0, eff_beta, eff_min_wn);
        (void)eff_min_wn;
        const bool has_res = (sp_mode >= 1 && edge_sheet != nullptr);
        std::vector<double> edge_wn_res(m, 0.0);
        apply_spatial_residual(
            m, edge_contact, edge_sheet, w_q, b_mode, area_mode, a_ref,
            sp_mode, sp_eta, sp_tau, edge_wn_res);

        uint64_t vol_a = 0, vol_b = 0;
        std::unordered_map<uint32_t, std::pair<uint64_t, double>> box_a, box_b;
        std::unordered_map<uint32_t, double> box_dwn;
        for (U s = 0; s < n_sp; ++s) {
            U lb = labels[s];
            if (lb == lbl_a) {
                vol_a += sp_vol[s];
                if (patch_mode >= 1) box_a[sp_box_in ? sp_box_in[s] : 0U].first += sp_vol[s];
            } else if (lb == lbl_b) {
                vol_b += sp_vol[s];
                if (patch_mode >= 1) box_b[sp_box_in ? sp_box_in[s] : 0U].first += sp_vol[s];
            }
        }
        std::unordered_map<U, std::pair<double, double>> node_a, node_b; // (wp, wn)
        std::unordered_map<U, std::pair<double, double>> edge_delta_node;
        double cut_ab = 0.0, pair_wp = 0.0, pair_wn = 0.0, ext_wn_a = 0.0, ext_wn_b = 0.0;
        uint32_t pair_cnt = 0;
        for (size_t i = 0; i < m; ++i) {
            U u = uv[2 * i], v = uv[2 * i + 1];
            U lu = labels[u], lv = labels[v];
            bool ua = (lu == lbl_a), ub = (lu == lbl_b), va_f = (lv == lbl_a), vb_f = (lv == lbl_b);
            if (!(ua || ub || va_f || vb_f)) continue;
            double we = w_q[i];
            double wn_tot = ((we < 0.0) ? -we : 0.0) + (has_res ? edge_wn_res[i] : 0.0);
            double wp_pos = (we > 0.0) ? we : 0.0;
            if (lu == lv) {
                if (ua) {
                    if (patch_mode >= 1) {
                        if (wn_tot > 0.0) {
                            box_a[sp_box_in ? sp_box_in[u] : 0U].second += wn_tot;
                            box_a[sp_box_in ? sp_box_in[v] : 0U].second += wn_tot;
                        }
                    } else {
                        node_a[u].first += wp_pos; node_a[u].second += wn_tot;
                        node_a[v].first += wp_pos; node_a[v].second += wn_tot;
                    }
                } else if (ub) {
                    if (patch_mode >= 1) {
                        if (wn_tot > 0.0) {
                            box_b[sp_box_in ? sp_box_in[u] : 0U].second += wn_tot;
                            box_b[sp_box_in ? sp_box_in[v] : 0U].second += wn_tot;
                        }
                    } else {
                        node_b[u].first += wp_pos; node_b[u].second += wn_tot;
                        node_b[v].first += wp_pos; node_b[v].second += wn_tot;
                    }
                }
            } else if ((ua && vb_f) || (ub && va_f)) {
                ++pair_cnt;
                cut_ab += we;
                if (we > 0.0) pair_wp += we; else pair_wn -= we;
                if (patch_mode >= 1) {
                    if (wn_tot > 0.0) {
                        box_dwn[sp_box_in ? sp_box_in[u] : 0U] += wn_tot;
                        box_dwn[sp_box_in ? sp_box_in[v] : 0U] += wn_tot;
                    }
                } else {
                    auto& du = edge_delta_node[u];
                    auto& dv = edge_delta_node[v];
                    du.first += wp_pos; du.second += wn_tot;
                    dv.first += wp_pos; dv.second += wn_tot;
                }
            } else {
                if (ua || va_f) ext_wn_a += wn_tot;
                if (ub || vb_f) ext_wn_b += wn_tot;
            }
        }
        auto wp_patch_fn = [&](uint64_t vol) -> double {
            double vr = static_cast<double>(vol) / std::max(1.0, v_ref);
            if (patch_mode == 2) return patch_rho * std::sqrt(std::max(0.0, vr));
            return patch_rho * vr;
        };
        double d_star = 0.0, psi_old_sum = 0.0, psi_new_sum = 0.0;
        double sum_wp_a = 0.0, sum_wn_a = 0.0, sum_wp_b = 0.0, sum_wn_b = 0.0;
        double gp_sum = 0.0;
        uint32_t n_shared = 0, n_touched = 0;
        if (patch_mode >= 1) {
            std::unordered_set<uint32_t> check_bx;
            for (const auto& kv : box_dwn) check_bx.insert(kv.first);
            for (const auto& kv : box_a) if (box_b.count(kv.first)) check_bx.insert(kv.first);
            for (uint32_t bx : check_bx) {
                ++n_touched;
                auto ita = box_a.find(bx);
                auto itb = box_b.find(bx);
                bool has_a = (ita != box_a.end()), has_b = (itb != box_b.end());
                if (has_a && has_b) ++n_shared;
                uint64_t va_b = has_a ? ita->second.first : 0ULL;
                double wna_b = has_a ? ita->second.second : 0.0;
                uint64_t vb_b = has_b ? itb->second.first : 0ULL;
                double wnb_b = has_b ? itb->second.second : 0.0;
                auto itd = box_dwn.find(bx);
                double dwn = (itd != box_dwn.end()) ? itd->second : 0.0;
                double wpa = wp_patch_fn(va_b), wpb = wp_patch_fn(vb_b);
                double wpnew = wp_patch_fn(va_b + vb_b);
                double e_old = psi_eval(wpa, wna_b, eff_r0, conflict_mode)
                             + psi_eval(wpb, wnb_b, eff_r0, conflict_mode);
                double e_new = psi_eval(wpnew, wna_b + wnb_b + dwn, eff_r0, conflict_mode);
                psi_old_sum += lam * e_old;
                psi_new_sum += lam * e_new;
                d_star += lam * (e_new - e_old);
                sum_wp_a += wpa; sum_wn_a += wna_b;
                sum_wp_b += wpb; sum_wn_b += wnb_b;
                double gp_t = 0.0, gn_t = 0.0;
                psi_grad_mode(wpnew, wna_b + wnb_b + dwn, eff_r0, conflict_mode, gp_t, gn_t);
                gp_sum += gp_t;
            }
        } else {
            for (const auto& kv : edge_delta_node) {
                ++n_touched;
                U u = kv.first;
                auto ita = node_a.find(u);
                auto itb = node_b.find(u);
                double wpo = (ita != node_a.end()) ? ita->second.first : ((itb != node_b.end()) ? itb->second.first : 0.0);
                double wno = (ita != node_a.end()) ? ita->second.second : ((itb != node_b.end()) ? itb->second.second : 0.0);
                double e_old = psi_eval(wpo, wno, eff_r0, conflict_mode);
                double e_new = psi_eval(wpo + kv.second.first, wno + kv.second.second, eff_r0, conflict_mode);
                psi_old_sum += lam * e_old;
                psi_new_sum += lam * e_new;
                d_star += lam * (e_new - e_old);
            }
        }
        double d_cut = -cut_ab;
        double d_vol = eff_beta * (h_negent(vol_a + vol_b) - h_negent(vol_a) - h_negent(vol_b));
        double d_tot = d_cut + d_star + d_vol;
        out_diag[0] = d_tot;
        out_diag[1] = d_cut;
        out_diag[2] = d_star;
        out_diag[3] = d_vol;
        out_diag[4] = static_cast<double>(pair_cnt);
        out_diag[5] = pair_wp;
        out_diag[6] = pair_wn;
        out_diag[7] = static_cast<double>(vol_a);
        out_diag[8] = static_cast<double>(vol_b);
        out_diag[9] = ext_wn_a;
        out_diag[10] = ext_wn_b;
        out_diag[11] = static_cast<double>(n_shared);
        out_diag[12] = static_cast<double>(n_touched);
        out_diag[13] = sum_wp_a;
        out_diag[14] = sum_wn_a;
        out_diag[15] = sum_wp_b;
        out_diag[16] = sum_wn_b;
        out_diag[17] = n_touched ? (gp_sum / static_cast<double>(n_touched)) : 0.0;
        out_diag[18] = psi_old_sum;
        out_diag[19] = psi_new_sum;
        return 0;
    } catch (const std::exception& e) {
        set_err(err, cap, e.what());
        return 1;
    }
}

extern "C" int ego_v3_solve_ex(
    U n_sp, size_t m,
    const U* uv,
    const float* raw_cost,
    const float* q,
    const U* sp_vol,
    const U* edge_contact,
    const uint32_t* edge_hist,
    double lam, double r0, double beta,
    double min_wn_qpbo, double max_evac_frac,
    int variant, int qpbo_mode, int init_mode,
    int allow_fission, int scale_normalize,
    int b_mode, int area_mode, int prio_mode,
    int a_mode, int conflict_mode,
    int calib_mode, int dyn_prio, int a3_guard, int res_gate,
    double v_ref, double a_ref, double w_ref,
    double alpha_q, double alpha_dyn, double eta_res, double a3_guard_frac,
    int audit_mode, uint32_t audit_max_comp_sps, uint32_t audit_max_comp_edges,
    uint64_t audit_max_total_edges, double audit_budget_ms,
    U* out_labels,
    U* out_draft,
    uint64_t* stats,
    uint64_t* prof_us,
    uint64_t* audit_stats,
    char* err, size_t cap
) {
    return solve_internal_v3(
        n_sp, m, uv, raw_cost, q, sp_vol, edge_contact, edge_hist, nullptr, nullptr,
        lam, r0, beta, min_wn_qpbo, max_evac_frac,
        variant, qpbo_mode, init_mode, allow_fission, scale_normalize,
        b_mode, area_mode, prio_mode, a_mode, conflict_mode,
        calib_mode, dyn_prio, a3_guard, res_gate, 0, 0,
        v_ref, a_ref, w_ref, alpha_q, alpha_dyn, eta_res, a3_guard_frac,
        0.0, 0.35, 0.0, 2.0,
        audit_mode, audit_max_comp_sps, audit_max_comp_edges, audit_max_total_edges, audit_budget_ms,
        out_labels, out_draft, stats, prof_us, audit_stats, err, cap);
}

extern "C" int ego_v3_solve(
    U n_sp, size_t m,
    const U* uv,
    const float* raw_cost,
    const float* q,
    const U* sp_vol,
    const U* edge_contact,
    const uint32_t* edge_hist,
    double lam, double r0, double beta,
    double min_wn_qpbo, double max_evac_frac,
    int variant, int qpbo_mode, int init_mode,
    int allow_fission, int scale_normalize,
    int b_mode, int area_mode, int prio_mode,
    int a_mode, int conflict_mode,
    int calib_mode, int dyn_prio, int a3_guard, int res_gate,
    double v_ref, double a_ref, double w_ref,
    double alpha_q, double alpha_dyn, double eta_res, double a3_guard_frac,
    U* out_labels,
    U* out_draft,
    uint64_t* stats,
    char* err, size_t cap
) {
    return solve_internal_v3(
        n_sp, m, uv, raw_cost, q, sp_vol, edge_contact, edge_hist, nullptr, nullptr,
        lam, r0, beta, min_wn_qpbo, max_evac_frac,
        variant, qpbo_mode, init_mode, allow_fission, scale_normalize,
        b_mode, area_mode, prio_mode, a_mode, conflict_mode,
        calib_mode, dyn_prio, a3_guard, res_gate, 0, 0,
        v_ref, a_ref, w_ref, alpha_q, alpha_dyn, eta_res, a3_guard_frac,
        0.0, 0.35, 0.0, 2.0,
        0, 0, 0, 0ULL, 0.0,
        out_labels, out_draft, stats, nullptr, nullptr, err, cap);
}
