#include "basis.h"
#include <cstdint>
#if defined(__AVX2__) || defined(__AVX__)
#include <immintrin.h>
#endif

float cal_inner_product(float* __restrict__ v1, float* __restrict__ v2, int dim)
{
#if defined(__AVX2__) || defined(__AVX__)
    __m256 sum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 a = _mm256_loadu_ps(v1 + i);
        __m256 b = _mm256_loadu_ps(v2 + i);
        sum = _mm256_fmadd_ps(a, b, sum);
    }
    __m128 sum_hi = _mm256_extractf128_ps(sum, 1);
    __m128 sum_lo = _mm256_castps256_ps128(sum);
    sum_lo = _mm_add_ps(sum_lo, sum_hi);
    sum_lo = _mm_hadd_ps(sum_lo, sum_lo);
    sum_lo = _mm_hadd_ps(sum_lo, sum_lo);
    float res = _mm_cvtss_f32(sum_lo);
    for (; i < dim; ++i) {
        res += v1[i] * v2[i];
    }
    return res;
#else
    float res = 0.0f;
    for (int i = 0; i < dim; ++i) {
        res += v1[i] * v2[i];
    }
    return res;
#endif
}

float cal_inner_product_trans(float* v1, float** mat, int dim)
{
	float res = 0.0f;
	return res;
}
