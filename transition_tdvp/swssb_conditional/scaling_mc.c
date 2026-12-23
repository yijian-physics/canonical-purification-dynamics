/* Independent continuous-time SWSSB observer. The caller supplies independent
   Poisson event counts in each interval. No tensor data enter this simulation. */
#include <stdint.h>

static uint64_t next(uint64_t *x) {
    uint64_t z = (*x += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

/* Multiply-high draws an index from an odd or even number of sites. The
   finite-word discretization is at most one count in 2^64 per outcome. */
static unsigned index_of(uint64_t *rng, unsigned size) {
    return (unsigned)(((__uint128_t)next(rng) * size) >> 64);
}

void advance(uint8_t *words, int samples, int n, double alpha,
             const int64_t *counts, uint64_t seed) {
    const uint8_t odd[] = {1, 2, 4, 7};
    const uint8_t even[] = {3, 5, 6};
    for (int i = 0; i < samples; ++i) {
        uint8_t *word = words + (int64_t)i * n;
        for (int64_t k = 0; k < counts[i]; ++k) {
            int center = index_of(&seed, n);
            int left = center ? center - 1 : n - 1;
            int right = center + 1 < n ? center + 1 : 0;
            if ((next(&seed) >> 11) * 0x1p-53 >= alpha) {
                word[left] ^= word[center];
                word[center] = 0;
                continue;
            }
            int pattern = 4 * word[left] + 2 * word[center] + word[right];
            if (pattern) {
                int parity = word[left] ^ word[center] ^ word[right];
                pattern = parity ? odd[index_of(&seed, 4)] : even[index_of(&seed, 3)];
                word[left] = pattern >> 2;
                word[center] = (pattern >> 1) & 1;
                word[right] = pattern & 1;
            }
        }
    }
}
