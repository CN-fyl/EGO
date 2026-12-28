// Unit tests for Sign-Preserving Deterministic Multi-Round Contraction (DMRC, Algorithm 1).
#include "dmrc_cpu.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using U = std::uint32_t;
using R = ego_dmrc::Record;

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

static R edge(U u, U v, float magnitude, U id, bool positive) {
    return {u, v, -magnitude, id, std::uint8_t(positive), {0, 0, 0, 0, 0, 0, 0}};
}

static std::vector<U> run_dmrc(U n, const std::vector<R>& e, ego_dmrc::Stats* stats = nullptr) {
    std::vector<U> out(n);
    ego_dmrc::run(n, e.data(), e.size(), out.data(), stats);
    return out;
}

template <class F>
static void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::runtime_error&) {
        caught = true;
    }
    require(caught, "invalid input was accepted");
}

int main() {
    ego_dmrc::Stats s;
    ego_dmrc::run(0, nullptr, 0, nullptr, &s);
    require(s.stop == "empty_graph", "empty graph");

    require(run_dmrc(3, {}) == std::vector<U>({0, 1, 2}), "isolated nodes");
    require(run_dmrc(3, {edge(0, 1, 2, 0, false), edge(1, 2, 1, 1, false)}, &s) == std::vector<U>({0, 1, 2}),
            "negative-only graph");
    require(s.stop == "no_matching", "negative-only stop");

    auto chain = std::vector<R>{edge(0, 1, 10, 0, true), edge(2, 3, 9, 1, true), edge(1, 2, 1, 2, true)};
    auto result = run_dmrc(5, chain, &s);
    require(result == std::vector<U>({0, 0, 0, 0, 4}), "multiround composition/canonical labels");
    require(s.rounds.size() >= 2, "must contract beyond the first matching");
    for (const auto& r : s.rounds) {
        require(r.input_nodes - r.output_nodes == r.matched_vertices / 2, "pair accounting");
    }

    std::reverse(chain.begin(), chain.end());
    require(run_dmrc(5, chain) == result, "source-ID order must survive input permutation");

    // Positive bridge cancelled by stronger negative quotient evidence across rounds.
    auto cancellation = std::vector<R>{
        edge(0, 1, 10, 0, true),
        edge(2, 3, 9, 1, true),
        edge(0, 2, 1, 2, true),
        edge(0, 3, 8, 3, false),
        edge(1, 2, 7, 4, false),
    };
    require(run_dmrc(4, cancellation) == std::vector<U>({0, 0, 2, 2}),
            "negative interfaces lost during contraction");

    // Equal surrogate float32 magnitudes: smallest neighbor ID wins at vertex 2.
    require(run_dmrc(3, {edge(0, 2, 1, 0, true), edge(1, 2, 1, 1, true), edge(0, 1, 10, 2, false)})
            == std::vector<U>({0, 1, 0}),
            "equal-weight neighbour tie");

    require(run_dmrc(2, {edge(0, 1, 1, 0, true), edge(1, 0, 1, 1, false)}) == std::vector<U>({0, 1}),
            "zero folded interface must not match");
    require(run_dmrc(2, {edge(1, 1, 2, 0, true), edge(0, 1, 1, 1, true)}, &s) == std::vector<U>({0, 0}),
            "self-loop removal");
    require(s.removed_self_loops == 1 && s.unique_pairs == 1, "preprocess counters");

    rejects([] { run_dmrc(2, {edge(0, 1, 1, 0, true), edge(1, 0, 2, 0, false)}); });
    rejects([] { run_dmrc(2, {edge(0, 2, 1, 0, true)}); });
    rejects([] { run_dmrc(2, {edge(0, 1, std::numeric_limits<float>::infinity(), 0, true)}); });
    rejects([] { run_dmrc(2, {edge(0, 1, 1, 0x80000000u, true)}); });
    rejects([] {
        R r = edge(0, 1, 1, 0, true);
        r.positive = 2;
        run_dmrc(2, {r});
    });
    rejects([] { ego_dmrc::run(2, nullptr, 1, nullptr, nullptr); });

    std::cout << "[PASS] DMRC C++17 unit tests passed (all 13 assertions).\n";
    return 0;
}
