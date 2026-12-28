// Streaming chunked 3D Region Adjacency Graph (RAG) builder for large EM volumes.
// Computes per-block interior superpixel statistics (volumes, 4x32x32 3D box IDs,
// contact counts, 16-bin boundary histograms, tangential sheet membrane responses,
// mean and upper-median boundary probabilities) and cross-block face-seam edges.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using U = uint32_t;
constexpr int HBINS = 16;

struct StreamEdgeResult {
    std::vector<U> uv;          // 2*m
    std::vector<U> contact;     // m
    std::vector<U> hist;        // 16*m
    std::vector<float> sheet;   // m
    std::vector<float> x0;      // m
    std::vector<float> q50;     // m
    std::vector<U> sp_vol;      // n_local (only for block interior)
    std::vector<U> sp_box;      // n_local (only for block interior)
};

struct RawObs {
    uint64_t key;  // (uint64_t(u) << 32) | v, u < v
    float a;
    float sh;
};

static inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static void aggregate_obs(std::vector<RawObs>& obs, StreamEdgeResult* res) {
    std::sort(obs.begin(), obs.end(), [](const RawObs& p, const RawObs& q) {
        if (p.key != q.key) return p.key < q.key;
        return p.a < q.a;
    });
    const size_t total = obs.size();
    const size_t est_m = std::max<size_t>(16, total / 8);
    res->uv.reserve(est_m * 2);
    res->contact.reserve(est_m);
    res->hist.reserve(est_m * HBINS);
    res->sheet.reserve(est_m);
    res->x0.reserve(est_m);
    res->q50.reserve(est_m);

    size_t i = 0;
    while (i < total) {
        const uint64_t key = obs[i].key;
        size_t j = i;
        double s = 0.0, s_sh = 0.0;
        U hbin[HBINS] = {};
        while (j < total && obs[j].key == key) {
            const float val = obs[j].a;
            s += val;
            s_sh += obs[j].sh;
            int bin = std::min(HBINS - 1, static_cast<int>(val * static_cast<float>(HBINS)));
            ++hbin[bin];
            ++j;
        }
        const size_t cnt = j - i;
        const U u = static_cast<U>(key >> 32);
        const U v = static_cast<U>(key & 0xFFFFFFFFULL);
        const float med_raw = obs[i + (cnt >> 1)].a;
        const float q50 = static_cast<float>(std::clamp(static_cast<double>(med_raw), 0.0025, 0.9975));

        res->uv.push_back(u);
        res->uv.push_back(v);
        res->contact.push_back(static_cast<U>(cnt));
        res->hist.insert(res->hist.end(), hbin, hbin + HBINS);
        res->sheet.push_back(static_cast<float>(s_sh / static_cast<double>(cnt)));
        res->x0.push_back(static_cast<float>(s / static_cast<double>(cnt)));
        res->q50.push_back(q50);
        i = j;
    }
}

}  // namespace

extern "C" {

void* ego_block_interior_rag(
    int bz, int by, int bx,
    int halo,
    int oz, int oy, int ox,
    int NZ, int NY, int NX,
    const float* aff_pad,  // shape (3, bz+2*halo, by+2*halo, bx+2*halo), boundary probabilities in [0, 1]
    const U* sp,           // shape (bz, by, bx), local IDs [0..n_local-1]
    U n_local,
    U id_offset
) {
    (void)NZ;
    auto* res = new StreamEdgeResult();
    res->sp_vol.assign(n_local, 0);
    std::vector<uint64_t> sz(n_local, 0), sy(n_local, 0), sx(n_local, 0);
    {
        size_t idx = 0;
        for (int z = 0; z < bz; ++z) {
            const uint64_t gz = static_cast<uint64_t>(oz + z);
            for (int y = 0; y < by; ++y) {
                const uint64_t gy = static_cast<uint64_t>(oy + y);
                for (int x = 0; x < bx; ++x, ++idx) {
                    const U s = sp[idx];
                    ++res->sp_vol[s];
                    sz[s] += gz;
                    sy[s] += gy;
                    sx[s] += static_cast<uint64_t>(ox + x);
                }
            }
        }
        const U nby = static_cast<U>((NY + 31) / 32);
        const U nbx = static_cast<U>((NX + 31) / 32);
        res->sp_box.resize(n_local);
        for (U s = 0; s < n_local; ++s) {
            const uint64_t v = std::max<uint64_t>(1ULL, res->sp_vol[s]);
            const U b_z = static_cast<U>((sz[s] / v) / 4ULL);
            const U b_y = static_cast<U>((sy[s] / v) / 32ULL);
            const U b_x = static_cast<U>((sx[s] / v) / 32ULL);
            res->sp_box[s] = (b_z * nby + b_y) * nbx + b_x;
        }
    }

    const int pz = bz + 2 * halo;
    const int py = by + 2 * halo;
    const int px = bx + 2 * halo;
    const size_t p_plane = static_cast<size_t>(py) * px;
    const size_t p_vol = static_cast<size_t>(pz) * p_plane;
    const size_t s_plane = static_cast<size_t>(by) * bx;

    std::vector<RawObs> obs;
    obs.reserve(static_cast<size_t>(bz) * by * bx / 2);

    auto ga = [&](const float* ac, int zz, int yy, int xx) -> float {
        return clamp01(ac[(static_cast<size_t>(zz) * py + yy) * px + xx]);
    };

    for (int c = 0; c < 3; ++c) {
        const float* ac = aff_pad + c * p_vol;
        const size_t dc_sp = (c == 0) ? s_plane : ((c == 1) ? static_cast<size_t>(bx) : 1ULL);
        const int z0 = (c == 0) ? 1 : 0;
        const int y0 = (c == 1) ? 1 : 0;
        const int x0 = (c == 2) ? 1 : 0;
        for (int z = z0; z < bz; ++z) {
            const int az = z + halo;
            for (int y = y0; y < by; ++y) {
                const int ay = y + halo;
                const int gy = oy + y;
                const size_t sp_row = static_cast<size_t>(z) * s_plane + static_cast<size_t>(y) * bx;
                for (int x = x0; x < bx; ++x) {
                    const size_t si = sp_row + x;
                    U u = sp[si];
                    U w = sp[si - dc_sp];
                    if (u == w) continue;
                    if (u > w) std::swap(u, w);
                    const int ax = x + halo;
                    const int gx = ox + x;
                    const float vc = ga(ac, az, ay, ax);
                    float tsum = 0.0f;
                    int tcnt = 0;
                    if (c == 0) {
                        if (gy > 0)      { tsum += ga(ac, az, ay - 1, ax); ++tcnt; }
                        if (gy + 1 < NY) { tsum += ga(ac, az, ay + 1, ax); ++tcnt; }
                        if (gx > 0)      { tsum += ga(ac, az, ay, ax - 1); ++tcnt; }
                        if (gx + 1 < NX) { tsum += ga(ac, az, ay, ax + 1); ++tcnt; }
                    } else if (c == 1) {
                        if (gx > 0)      { tsum += ga(ac, az, ay, ax - 1); ++tcnt; }
                        if (gx + 1 < NX) { tsum += ga(ac, az, ay, ax + 1); ++tcnt; }
                        if (gx > 1)      { tsum += ga(ac, az, ay, ax - 2); ++tcnt; }
                        if (gx + 2 < NX) { tsum += ga(ac, az, ay, ax + 2); ++tcnt; }
                    } else {
                        if (gy > 0)      { tsum += ga(ac, az, ay - 1, ax); ++tcnt; }
                        if (gy + 1 < NY) { tsum += ga(ac, az, ay + 1, ax); ++tcnt; }
                        if (gy > 1)      { tsum += ga(ac, az, ay - 2, ax); ++tcnt; }
                        if (gy + 2 < NY) { tsum += ga(ac, az, ay + 2, ax); ++tcnt; }
                    }
                    const float sh_v = (tcnt > 0) ? (vc * (tsum / static_cast<float>(tcnt))) : (vc * vc);
                    const uint64_t key = (static_cast<uint64_t>(u + id_offset) << 32) | static_cast<uint64_t>(w + id_offset);
                    obs.push_back({key, vc, sh_v});
                }
            }
        }
    }

    aggregate_obs(obs, res);
    return res;
}

void* ego_face_seam_rag(
    int axis,               // 0=Z (h=y,w=x), 1=Y (h=z,w=x), 2=X (h=z,w=y)
    int h_dim, int w_dim,
    int thalo,              // >= 2
    int oh, int ow,
    int NH, int NW,
    const float* aff_face,  // shape (h_dim + 2*thalo, w_dim + 2*thalo), boundary probabilities in [0, 1]
    const U* sp_pos,        // shape (h_dim, w_dim), GLOBAL IDs
    const U* sp_neg         // shape (h_dim, w_dim), GLOBAL IDs
) {
    auto* res = new StreamEdgeResult();
    const int pw = w_dim + 2 * thalo;
    auto ga = [&](int hh, int ww) -> float {
        return clamp01(aff_face[static_cast<size_t>(hh) * pw + ww]);
    };

    std::vector<RawObs> obs;
    obs.reserve(static_cast<size_t>(h_dim) * w_dim);

    for (int h = 0; h < h_dim; ++h) {
        const int ah = h + thalo;
        const int gh = oh + h;
        const size_t row = static_cast<size_t>(h) * w_dim;
        for (int w = 0; w < w_dim; ++w) {
            const size_t si = row + w;
            U u = sp_pos[si], v = sp_neg[si];
            if (u == v) continue;
            if (u > v) std::swap(u, v);
            const int aw = w + thalo;
            const int gw = ow + w;
            const float vc = ga(ah, aw);
            float tsum = 0.0f;
            int tcnt = 0;
            if (axis == 0) {
                if (gh > 0)      { tsum += ga(ah - 1, aw); ++tcnt; }
                if (gh + 1 < NH) { tsum += ga(ah + 1, aw); ++tcnt; }
                if (gw > 0)      { tsum += ga(ah, aw - 1); ++tcnt; }
                if (gw + 1 < NW) { tsum += ga(ah, aw + 1); ++tcnt; }
            } else {
                // Both axis==1 (Y-seam, w=x) and axis==2 (X-seam, w=y) sample +-1, +-2 along w
                if (gw > 0)      { tsum += ga(ah, aw - 1); ++tcnt; }
                if (gw + 1 < NW) { tsum += ga(ah, aw + 1); ++tcnt; }
                if (gw > 1)      { tsum += ga(ah, aw - 2); ++tcnt; }
                if (gw + 2 < NW) { tsum += ga(ah, aw + 2); ++tcnt; }
            }
            const float sh_v = (tcnt > 0) ? (vc * (tsum / static_cast<float>(tcnt))) : (vc * vc);
            const uint64_t key = (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
            obs.push_back({key, vc, sh_v});
        }
    }

    aggregate_obs(obs, res);
    return res;
}

size_t ego_stream_res_m(void* p) { return static_cast<StreamEdgeResult*>(p)->contact.size(); }
const U* ego_stream_res_uv(void* p) { return static_cast<StreamEdgeResult*>(p)->uv.data(); }
const U* ego_stream_res_contact(void* p) { return static_cast<StreamEdgeResult*>(p)->contact.data(); }
const U* ego_stream_res_hist(void* p) { return static_cast<StreamEdgeResult*>(p)->hist.data(); }
const float* ego_stream_res_sheet(void* p) { return static_cast<StreamEdgeResult*>(p)->sheet.data(); }
const float* ego_stream_res_x0(void* p) { return static_cast<StreamEdgeResult*>(p)->x0.data(); }
const float* ego_stream_res_q50(void* p) { return static_cast<StreamEdgeResult*>(p)->q50.data(); }
const U* ego_stream_res_sp_vol(void* p) { return static_cast<StreamEdgeResult*>(p)->sp_vol.data(); }
const U* ego_stream_res_sp_box(void* p) { return static_cast<StreamEdgeResult*>(p)->sp_box.data(); }
void ego_stream_res_free(void* p) { delete static_cast<StreamEdgeResult*>(p); }

}  // extern "C"
