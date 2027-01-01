// Twindragon quantizers must write the same bytes here and in the Rust engine.
// Both repositories hold the same input and the same fingerprints: the counterpart is
// verify_quantizer_fingerprints_match_twindragon_cpp in crates/twindragon-runtime/src/gguf.rs.
// If a quantizer changes on purpose, change both and update both tables.

#include "ggml.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint64_t splitmix64(uint64_t & s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int main() {
    const int rows = 8, cols = 512;
    std::vector<float> w(rows * cols), imp(cols);
    uint64_t s = 0x5457494E;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            // sum of four uniforms, with one all-zero row, one tiny row and one row with an outlier
            int32_t v = 0;
            for (int k = 0; k < 4; ++k) { v += (int32_t) (splitmix64(s) >> 58) - 32; }
            float x = (float) v / 256.0f;
            if (r == 2)            { x = 0.0f; }
            if (r == 4)            { x *= 1.0f / 65536.0f; }
            if (r == 5 && c == 77) { x = 24.0f; }
            w[r*cols + c] = x;
        }
    }
    for (int c = 0; c < cols; ++c) { imp[c] = (float) ((splitmix64(s) >> 56) + 1) / 64.0f; }

    const struct { ggml_type type; uint64_t plain; uint64_t weighted; } cases[] = {
        { GGML_TYPE_TD_H1,       0x958F80E6B117CF58ULL, 0x28AE7BE1E7203829ULL },
        { GGML_TYPE_TD_F24,      0xD401CB472F25E217ULL, 0xC62A44D12319F655ULL },
        { GGML_TYPE_TD_F600,     0x3A7AA5450071FEB0ULL, 0xC99A7923F53CA802ULL },
        { GGML_TYPE_TD_H2,       0xCB9AFEE64D945C1FULL, 0x466D9C47BBC0F562ULL },
        { GGML_TYPE_TD_H3,       0x75FCA92C82352518ULL, 0x58D1A66CFC0DBDAFULL },
        { GGML_TYPE_TD_H4,       0x68F8B2BB2812BDD0ULL, 0x4BDCEA1F40732BE4ULL },
        { GGML_TYPE_TD_H5,       0x92868EFF0DAC343DULL, 0x1CD8A332DCDF96FBULL },
        { GGML_TYPE_TD_C2G_O15,  0x174016DD0D3A42A4ULL, 0x174016DD0D3A42A4ULL },
        { GGML_TYPE_TD_C3G_O15,  0xD381ED0BFF2911E6ULL, 0xD381ED0BFF2911E6ULL },
    };

    int failed = 0;
    for (const auto & t : cases) {
        std::vector<uint8_t> out(rows * ggml_row_size(t.type, cols));
        for (int pass = 0; pass < 2; ++pass) {
            ggml_quantize_chunk(t.type, w.data(), out.data(), 0, rows, cols, pass ? imp.data() : nullptr);
            uint64_t h = 0xCBF29CE484222325ULL; // FNV-1a
            for (const uint8_t b : out) { h = (h ^ b) * 0x100000001B3ULL; }
            const uint64_t want = pass ? t.weighted : t.plain;
            if (h != want) {
                printf("%s %s: got 0x%016" PRIX64 ", want 0x%016" PRIX64 "\n", ggml_type_name(t.type), pass ? "imatrix" : "plain", h, want);
                failed++;
            }
        }
    }
    printf("%d mismatches\n", failed);
    return failed ? 1 : 0;
}
