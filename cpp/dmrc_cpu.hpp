#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Sign-Preserving Deterministic Multi-Round Contraction (DMRC, Algorithm 1).
// Pure single-core C++17 CPU implementation with zero GPU/CUDA dependencies.
namespace ego_dmrc {

struct Record {
    std::uint32_t u, v;
    float w;
    std::uint32_t sid;
    std::uint8_t positive, pad[7];
};
static_assert(sizeof(Record) == 24, "DMRC input edge record layout must be 24 bytes");

struct Round {
    int input_nodes, matched_vertices, output_nodes;
    double seconds;
};

struct Stats {
    std::size_t unique_pairs = 0, removed_self_loops = 0;
    std::string stop;
    std::vector<Round> rounds;
    double wall_ms = 0;
};

inline constexpr int max_rounds = 16;
inline constexpr int max_matching_passes = 10;

// Runs deterministic multi-round mutual-matching quotient contraction on
// signed surrogate weights while preserving non-positive interfaces.
void run(std::uint32_t n, const void* records, std::size_t m,
         std::uint32_t* out, Stats* stats);

}  // namespace ego_dmrc

extern "C" const char* ego_dmrc_backend();
extern "C" const char* ego_dmrc_last_stats_json();
