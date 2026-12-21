/* gguf_ops.c — GGUF v3 dequantization + block-wise FP32 matmul (C99 + OpenMP)
 *
 * Supported GGUF tensor types:
 *   0  F32      : 4 bytes / element
 *   1  F16      : 2 bytes / element
 *   8  Q8_0     : 34 bytes / 32 elements  (f16 d + 32 int8)
 *   20 IQ4_NL   : 18 bytes / 32 elements  (f16 d + 16 packed nibble bytes)
 *
 * IQ4_NL nibble layout matches ggml dequantize_row_iq4_nl:
 *   qs[j] low  nibble -> element j       (0..15)
 *   qs[j] high nibble -> element 16 + j  (16..31)
 *
 * Build:
 *   gcc -O3 -march=native -fopenmp -shared -fPIC -o libgguf_ops.so gguf_ops.c
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define GGUF_TYPE_F32    0
#define GGUF_TYPE_F16    1
#define GGUF_TYPE_Q8_0   8
#define GGUF_TYPE_IQ4_NL 20

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static inline float load_f16(const void *p) {
    uint16_t h;
    memcpy(&h, p, sizeof(h));
    return fp16_to_fp32(h);
}

/* bytes per row for a tensor of `cols` elements (cols must be multiple of 32 for quant types) */
int64_t gguf_row_bytes(int type, int64_t cols) {
    switch (type) {
        case GGUF_TYPE_F32:    return cols * 4;
        case GGUF_TYPE_F16:    return cols * 2;
        case GGUF_TYPE_Q8_0:   return (cols / 32) * 34;
        case GGUF_TYPE_IQ4_NL: return (cols / 32) * 18;
        default: return -1;
    }
}

int64_t gguf_tensor_bytes(int type, const int64_t *shape, int ndim) {
    int64_t ne0 = shape[0];
    int64_t rows = 1;
    for (int i = 1; i < ndim; i++) rows *= shape[i];
    int64_t rb = gguf_row_bytes(type, ne0);
    if (rb < 0) return -1;
    return rb * rows;
}

static void dequant_row(int type, const uint8_t *src, float *dst, int64_t cols) {
    if (type == GGUF_TYPE_F32) {
        memcpy(dst, src, (size_t)cols * sizeof(float));
    } else if (type == GGUF_TYPE_F16) {
        const uint16_t *s = (const uint16_t *)src;
        for (int64_t i = 0; i < cols; i++) dst[i] = fp16_to_fp32(s[i]);
    } else if (type == GGUF_TYPE_Q8_0) {
        int64_t nb = cols / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *blk = src + b * 34;
            float d = load_f16(blk);
            const int8_t *qs = (const int8_t *)(blk + 2);
            float *out = dst + b * 32;
            for (int i = 0; i < 32; i++) out[i] = d * (float)qs[i];
        }
    } else if (type == GGUF_TYPE_IQ4_NL) {
        int64_t nb = cols / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *blk = src + b * 18;
            float d = load_f16(blk);
            const uint8_t *qs = blk + 2;
            float *out = dst + b * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t byte = qs[j];
                out[j]      = d * (float)kvalues_iq4nl[byte & 0x0f];
                out[16 + j] = d * (float)kvalues_iq4nl[byte >> 4];
            }
        }
    }
}

/* Dequantize n elements (contiguous) to FP32. */
void gguf_dequant(int type, const void *src, float *dst, int64_t n) {
    if (n <= 0) return;
    if (type == GGUF_TYPE_F32) {
        memcpy(dst, src, (size_t)n * sizeof(float));
        return;
    }
    if (type == GGUF_TYPE_F16) {
        const uint16_t *s = (const uint16_t *)src;
        #pragma omp parallel for schedule(static) if(n > 8192)
        for (int64_t i = 0; i < n; i++) dst[i] = fp16_to_fp32(s[i]);
        return;
    }
    if (type == GGUF_TYPE_Q8_0 || type == GGUF_TYPE_IQ4_NL) {
        int64_t nb = n / 32;
        int bs = (type == GGUF_TYPE_Q8_0) ? 34 : 18;
        const uint8_t *base = (const uint8_t *)src;
        #pragma omp parallel for schedule(static) if(nb > 256)
        for (int64_t b = 0; b < nb; b++) {
            dequant_row(type, base + b * bs, dst + b * 32, 32);
        }
        return;
    }
    /* unsupported: zero fill */
    memset(dst, 0, (size_t)n * sizeof(float));
}

/* Y[t, r] = sum_c W[r, c] * X[t, c]
 * W is row-major [rows, cols] in GGUF layout (ne0 = cols contiguous),
 * each row starts at w + r * row_stride_bytes.
 * X is [n_tok, cols], Y is [n_tok, rows], all float32.
 */
void gguf_matmul(int type, const void *w, const float *X, float *Y,
                 int64_t rows, int64_t cols, int64_t n_tok,
                 int64_t row_stride_bytes) {
    if (rows <= 0 || cols <= 0 || n_tok <= 0) return;
    int64_t rb = (row_stride_bytes > 0) ? row_stride_bytes : gguf_row_bytes(type, cols);
    const uint8_t *base = (const uint8_t *)w;

    #pragma omp parallel
    {
        float *rowbuf = (float *)malloc((size_t)cols * sizeof(float));
        if (!rowbuf) {
            #pragma omp critical
            { }
            /* fallback: abort parallel region via single? simpler: cannot malloc, skip */
        }
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < rows; r++) {
            if (!rowbuf) continue;
            const uint8_t *row = base + r * rb;
            dequant_row(type, row, rowbuf, cols);
            for (int64_t t = 0; t < n_tok; t++) {
                const float *x = X + t * cols;
                double acc = 0.0;
                for (int64_t c = 0; c < cols; c++) acc += (double)rowbuf[c] * (double)x[c];
                Y[t * rows + r] = (float)acc;
            }
        }
        free(rowbuf);
    }
}

/* Single-vector convenience: y[r] = dot(W[r], x) */
void gguf_matvec(int type, const void *w, const float *x, float *y,
                 int64_t rows, int64_t cols, int64_t row_stride_bytes) {
    gguf_matmul(type, w, x, y, rows, cols, 1, row_stride_bytes);
}

/* Round a float32 buffer to float16 precision in-place (for activation simulation). */
void gguf_round_fp16(float *buf, int64_t n) {
    #pragma omp parallel for schedule(static) if(n > 16384)
    for (int64_t i = 0; i < n; i++) {
        uint16_t h;
        float f = buf[i];
        uint32_t bits;
        memcpy(&bits, &f, 4);
        uint32_t sign = (bits >> 16) & 0x8000u;
        int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
        uint32_t mant = bits & 0x7fffffu;
        if (((bits >> 23) & 0xffu) == 0xffu) {
            h = (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0));
        } else if (exp <= 0) {
            if (exp < -10) h = (uint16_t)sign;
            else {
                mant |= 0x800000u;
                int shift = 14 - exp;
                uint32_t m = mant >> shift;
                uint32_t rem = mant & ((1u << shift) - 1u);
                uint32_t half = 1u << (shift - 1);
                if (rem > half || (rem == half && (m & 1u))) m++;
                h = (uint16_t)(sign | m);
            }
        } else if (exp >= 31) {
            h = (uint16_t)(sign | 0x7c00u);
        } else {
            uint32_t m = mant >> 13;
            uint32_t rem = mant & 0x1fffu;
            if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
                m++;
                if (m == 0x400u) { m = 0; exp++; }
            }
            if (exp >= 31) h = (uint16_t)(sign | 0x7c00u);
            else h = (uint16_t)(sign | ((uint32_t)exp << 10) | m);
        }
        buf[i] = fp16_to_fp32(h);
    }
}

/* Per-output-channel (row-wise) quantization simulation.
 * mode 0 = INT8 symmetric: s = max|row| / 127, q = clamp(round(w/s), -127, 127)
 * mode 1 = INT4 symmetric-ish: s = max|row| / 7.5, q = clamp(round(w/s + 8), 0, 15) - 8
 * W and Wq are [rows, cols] float32.
 */
void gguf_quant_rows(const float *W, float *Wq, int64_t rows, int64_t cols, int mode) {
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; r++) {
        const float *wr = W + r * cols;
        float *wqr = Wq + r * cols;
        float amax = 0.0f;
        for (int64_t c = 0; c < cols; c++) {
            float a = fabsf(wr[c]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            memset(wqr, 0, (size_t)cols * sizeof(float));
            continue;
        }
        if (mode == 0) {
            float s = amax / 127.0f;
            for (int64_t c = 0; c < cols; c++) {
                float q = nearbyintf(wr[c] / s);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                wqr[c] = q * s;
            }
        } else if (mode == 1) {
            float s = amax / 7.5f;
            for (int64_t c = 0; c < cols; c++) {
                float q = nearbyintf(wr[c] / s + 8.0f);
                if (q > 15.0f) q = 15.0f;
                if (q < 0.0f) q = 0.0f;
                q -= 8.0f;
                wqr[c] = q * s;
            }
        } else {
            /* mode == 2: MSE-optimal per-OC INT4 scale (hardware-identical WMODE_I4 + per-OC KG scale) */
            double best_err = 1e300;
            float best_s = amax / 7.5f;
            for (int step = 0; step <= 20; step++) {
                float alpha = 0.40f + 0.03f * (float)step;
                float s0 = alpha * amax / 7.5f;
                if (s0 <= 0.0f) continue;
                float inv_s0 = 1.0f / s0;
                double wq_sum = 0.0, qq_sum = 0.0;
                for (int64_t c = 0; c < cols; c++) {
                    float w = wr[c];
                    float q = nearbyintf(w * inv_s0 + 8.0f);
                    if (q > 15.0f) q = 15.0f;
                    if (q < 0.0f) q = 0.0f;
                    q -= 8.0f;
                    wq_sum += (double)w * (double)q;
                    qq_sum += (double)q * (double)q;
                }
                if (qq_sum <= 0.0) continue;
                float s_opt = (float)(wq_sum / qq_sum);
                if (s_opt <= 0.0f) continue;
                float inv_opt = 1.0f / s_opt;
                double err = 0.0;
                for (int64_t c = 0; c < cols; c++) {
                    float w = wr[c];
                    float q = nearbyintf(w * inv_opt + 8.0f);
                    if (q > 15.0f) q = 15.0f;
                    if (q < 0.0f) q = 0.0f;
                    q -= 8.0f;
                    double d = (double)w - (double)(q * s_opt);
                    err += d * d;
                }
                if (err < best_err) {
                    best_err = err;
                    best_s = s_opt;
                }
            }
            float inv_best = 1.0f / best_s;
            for (int64_t c = 0; c < cols; c++) {
                float q = nearbyintf(wr[c] * inv_best + 8.0f);
                if (q > 15.0f) q = 15.0f;
                if (q < 0.0f) q = 0.0f;
                q -= 8.0f;
                wqr[c] = q * best_s;
            }
        }
    }
}
