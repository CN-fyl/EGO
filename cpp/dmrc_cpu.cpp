// Sign-Preserving Deterministic Multi-Round Contraction (DMRC, Algorithm 1).
// Pure single-core C++17 implementation echoing positive-edge handshake matching
// (Abbas & Swoboda, CVPR 2022) while preserving non-positive quotient interfaces.
// Zero GPU/CUDA dependencies.
#include "dmrc_cpu.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
using U = std::uint32_t;
using Clock = std::chrono::steady_clock;

struct Edge {
    U u, v;
    float cost;
    U order;
};
static_assert(sizeof(Edge) == 16, "DMRC contraction edge layout");
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "IEEE-754 binary32 float required for deterministic surrogate encoding");

thread_local std::string last_stats = "null";

double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

// 64-bit order-preserving key from IEEE-754 binary32 magnitude and unique edge ID
// (Supplement Section S2.1).
std::uint64_t original_key(float w, U sid) {
    float p = -w;
    if (p == 0.0f) p = 0.0f;
    U b;
    std::memcpy(&b, &p, sizeof(b));
    U ord = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    return (std::uint64_t(ord) << 32) | (0xffffffffu - sid);
}

// In-place deterministic quotient parallel-edge reduction. Initial order is source edge ID;
// after each contraction round it is the previous lexicographic edge index.
// Retains negative and zero interfaces so repulsive evidence cancels attraction across rounds.
void fold_pairs(std::vector<Edge>& edges) {
    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
        if (a.u != b.u) return a.u < b.u;
        if (a.v != b.v) return a.v < b.v;
        return a.order < b.order;
    });
    std::size_t out = 0;
    for (std::size_t i = 0; i < edges.size();) {
        std::size_t j = i + 1;
        float sum = edges[i].cost;
        while (j < edges.size() && edges[j].u == edges[i].u && edges[j].v == edges[i].v) {
            sum += edges[j].cost;
            ++j;
        }
        if (!std::isfinite(sum)) throw std::runtime_error("Non-finite DMRC surrogate aggregate");
        edges[out] = {edges[i].u, edges[i].v, sum, U(out)};
        ++out;
        i = j;
    }
    edges.resize(out);
}

// Synchronous mutual positive-edge selection with deterministic (cost, -neighbor_id) tie-breaking.
int matching(U nodes, const std::vector<Edge>& edges, std::vector<U>& mapping) {
    constexpr U none = std::numeric_limits<U>::max();
    mapping.resize(nodes);
    std::iota(mapping.begin(), mapping.end(), U(0));
    std::vector<unsigned char> matched(nodes, 0);
    std::vector<U> best(nodes);
    std::vector<float> best_cost(nodes);
    int previous = 0;
    for (int pass = 0; pass < ego_dmrc::max_matching_passes; ++pass) {
        std::fill(best.begin(), best.end(), none);
        std::fill(best_cost.begin(), best_cost.end(), 0.0f);
        for (const auto& e : edges) {
            if (matched[e.u] || matched[e.v] || e.cost <= 0.0f) continue;
            auto consider = [&](U a, U b) {
                if (e.cost > best_cost[a] ||
                    (e.cost == best_cost[a] && b < best[a])) {
                    best_cost[a] = e.cost;
                    best[a] = b;
                }
            };
            consider(e.u, e.v);
            consider(e.v, e.u);
        }
        int added = 0;
        // Lock mutually selected vertex pairs simultaneously.
        for (U v = 0; v < nodes; ++v) {
            U b = best[v];
            if (b == none || b <= v || matched[v] || matched[b]) continue;
            if (best[b] == v) {
                mapping[b] = v;
                matched[v] = matched[b] = 1;
                added += 2;
            }
        }
        int current = previous + added;
        float relative = float(added) / (float(previous) + 1.0f);
        previous = current;
        if (added == 0 || relative < 0.1f) break;
    }
    return previous;
}

void publish_stats(const ego_dmrc::Stats& s) {
    std::ostringstream out;
    out.precision(17);
    out << "{\"backend\":\"dmrc_cpu_v1\",\"unique_pairs\":" << s.unique_pairs
        << ",\"removed_self_loops\":" << s.removed_self_loops
        << ",\"stop\":\"" << s.stop << "\",\"wall_ms\":" << s.wall_ms << ",\"rounds\":[";
    bool first = true;
    for (const auto& r : s.rounds) {
        if (!first) out << ',';
        first = false;
        out << "{\"input_nodes\":" << r.input_nodes << ",\"matched_vertices\":" << r.matched_vertices
            << ",\"output_nodes\":" << r.output_nodes << ",\"seconds\":" << r.seconds << '}';
    }
    out << "]}";
    last_stats = out.str();
}

}  // namespace

void ego_dmrc::run(U n, const void* records, std::size_t m, U* out, Stats* stats) {
    last_stats = "null";
    auto start = Clock::now();
    if (n >= U(INT32_MAX) || m >= std::size_t(INT32_MAX) || (n && !out) || (m && !records))
        throw std::runtime_error("DMRC invalid size or pointer argument");
    Stats result;
    std::vector<Edge> edges;
    edges.reserve(m);
    std::vector<U> source_ids;
    source_ids.reserve(m);
    for (std::size_t i = 0; i < m; ++i) {
        Record e;
        std::memcpy(&e, static_cast<const unsigned char*>(records) + sizeof(Record) * i, sizeof(e));
        if (e.u >= n || e.v >= n || e.positive > 1 || !std::isfinite(e.w) || e.sid >= 0x80000000u)
            throw std::runtime_error("Invalid DMRC edge record");
        source_ids.push_back(e.sid);
        if (e.u == e.v) {
            ++result.removed_self_loops;
            continue;
        }
        auto k = original_key(e.w, e.sid);
        float magnitude = static_cast<float>(std::ldexp(static_cast<double>(k) + 1.0, -64));
        if (!std::isfinite(magnitude) || magnitude <= 0.0f)
            throw std::runtime_error("Invalid DMRC surrogate magnitude");
        edges.push_back({std::min(e.u, e.v), std::max(e.u, e.v),
                         e.positive ? magnitude : -magnitude, e.sid});
    }
    std::sort(source_ids.begin(), source_ids.end());
    if (std::adjacent_find(source_ids.begin(), source_ids.end()) != source_ids.end())
        throw std::runtime_error("Duplicate DMRC source edge ID");
    std::vector<U>().swap(source_ids);
    fold_pairs(edges);
    result.unique_pairs = edges.size();

    std::vector<U> labels(n);
    std::iota(labels.begin(), labels.end(), U(0));
    result.stop = "max_rounds";
    U nodes = n;
    if (n == 0 || edges.empty()) {
        result.stop = "empty_graph";
    } else {
        for (int round = 0; round < max_rounds; ++round) {
            if (edges.empty()) {
                result.stop = "empty_edges";
                break;
            }
            auto round_start = Clock::now();
            std::vector<U> mapping;
            int matched = matching(nodes, edges, mapping);
            if (matched == 0) {
                result.stop = "no_matching";
                result.rounds.push_back({int(nodes), 0, int(nodes), seconds(round_start)});
                break;
            }
            // Reindex representatives contiguously in ascending order.
            std::vector<U> dense(nodes, UINT32_MAX);
            U next_nodes = 0;
            for (U v = 0; v < nodes; ++v) {
                if (mapping[v] == v) dense[v] = next_nodes++;
            }
            for (U v = 0; v < nodes; ++v) mapping[v] = dense[mapping[v]];
            for (auto& label : labels) label = mapping[label];

            std::size_t kept = 0;
            for (std::size_t i = 0; i < edges.size(); ++i) {
                Edge e = edges[i];
                U a = mapping[e.u], b = mapping[e.v];
                if (a == b) continue;
                edges[kept++] = {std::min(a, b), std::max(a, b), e.cost, U(i)};
            }
            edges.resize(kept);
            fold_pairs(edges);
            result.rounds.push_back({int(nodes), matched, int(next_nodes), seconds(round_start)});
            nodes = next_nodes;
        }
    }

    // Canonical group representative: minimum original vertex ID in each group.
    std::vector<U> minima(n, UINT32_MAX);
    for (U v = 0; v < n; ++v) minima[labels[v]] = std::min(minima[labels[v]], v);
    for (U v = 0; v < n; ++v) out[v] = minima[labels[v]];
    result.wall_ms = seconds(start) * 1000.0;
    publish_stats(result);
    if (stats) *stats = std::move(result);
}

extern "C" const char* ego_dmrc_backend() { return "dmrc_cpu_v1_init16"; }
extern "C" const char* ego_dmrc_last_stats_json() { return last_stats.c_str(); }
