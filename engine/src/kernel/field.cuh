// Arithmetic in GF(p), p = 2^255 - 19, with eight saturated 32-bit limbs.
//
//     a = v[0] + v[1]*2^32 + ... + v[7]*2^224
//
// Values live anywhere in [0, 2^256) and are only canonicalised by
// `fe_freeze`. Products are folded with 2^256 = 38 (mod p).
//
// Every carry chain is a single inline-asm statement: the PTX carry flag does
// not survive between statements, so a chain must never be split.

typedef unsigned char      u8;
typedef unsigned int       u32;
typedef int                i32;
typedef unsigned long long u64;

#define FE_LIMBS 8

struct fe {
    u32 v[FE_LIMBS];
};

__device__ __forceinline__ fe fe_from_u32(u32 value) {
    fe out = {};
    out.v[0] = value;
    return out;
}

// a + k, where an overflow past 2^256 wraps back in as another 38.
__device__ __forceinline__ fe fe_add_small(fe a, u32 k) {
    u32 carry = 0;

    asm("add.cc.u32  %0, %0, %9;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.cc.u32 %7, %7, 0;\n\t"
        "addc.u32    %8, 0, 0;"
        : "+r"(a.v[0]), "+r"(a.v[1]), "+r"(a.v[2]), "+r"(a.v[3]),
          "+r"(a.v[4]), "+r"(a.v[5]), "+r"(a.v[6]), "+r"(a.v[7]), "=r"(carry)
        : "r"(k));

    // A second wrap leaves the low limb tiny, so adding 38 cannot carry again.
    a.v[0] += carry * 38u;
    return a;
}

__device__ __forceinline__ fe fe_add(const fe &a, const fe &b) {
    fe out;
    u32 carry;

    asm("add.cc.u32  %0, %9,  %17;\n\t"
        "addc.cc.u32 %1, %10, %18;\n\t"
        "addc.cc.u32 %2, %11, %19;\n\t"
        "addc.cc.u32 %3, %12, %20;\n\t"
        "addc.cc.u32 %4, %13, %21;\n\t"
        "addc.cc.u32 %5, %14, %22;\n\t"
        "addc.cc.u32 %6, %15, %23;\n\t"
        "addc.cc.u32 %7, %16, %24;\n\t"
        "addc.u32    %8, 0, 0;"
        : "=r"(out.v[0]), "=r"(out.v[1]), "=r"(out.v[2]), "=r"(out.v[3]),
          "=r"(out.v[4]), "=r"(out.v[5]), "=r"(out.v[6]), "=r"(out.v[7]), "=r"(carry)
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]),
          "r"(a.v[4]), "r"(a.v[5]), "r"(a.v[6]), "r"(a.v[7]),
          "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]),
          "r"(b.v[4]), "r"(b.v[5]), "r"(b.v[6]), "r"(b.v[7]));

    return fe_add_small(out, carry * 38u);
}

__device__ __forceinline__ fe fe_sub(const fe &a, const fe &b) {
    fe out;
    u32 borrow;

    asm("sub.cc.u32  %0, %9,  %17;\n\t"
        "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t"
        "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t"
        "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t"
        "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32    %8, 0, 0;"
        : "=r"(out.v[0]), "=r"(out.v[1]), "=r"(out.v[2]), "=r"(out.v[3]),
          "=r"(out.v[4]), "=r"(out.v[5]), "=r"(out.v[6]), "=r"(out.v[7]), "=r"(borrow)
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]),
          "r"(a.v[4]), "r"(a.v[5]), "r"(a.v[6]), "r"(a.v[7]),
          "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]),
          "r"(b.v[4]), "r"(b.v[5]), "r"(b.v[6]), "r"(b.v[7]));

    // A borrow means the result is 2^256 too large; 2^256 = 38, so take 38
    // off, and fold a second borrow the same way.
    u32 second;

    asm("sub.cc.u32  %0, %0, %9;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.cc.u32 %6, %6, 0;\n\t"
        "subc.cc.u32 %7, %7, 0;\n\t"
        "subc.u32    %8, 0, 0;"
        : "+r"(out.v[0]), "+r"(out.v[1]), "+r"(out.v[2]), "+r"(out.v[3]),
          "+r"(out.v[4]), "+r"(out.v[5]), "+r"(out.v[6]), "+r"(out.v[7]), "=r"(second)
        : "r"(borrow & 38u));

    out.v[0] -= second & 38u;
    return out;
}

__device__ __forceinline__ fe fe_neg(const fe &a) {
    return fe_sub(fe_from_u32(0), a);
}

// One row of the schoolbook product: t[0..9] += a * b, where the low halves of
// the eight partial products land on t[0..7] and the high halves on t[1..8].
// Each half is its own carry chain, and each chain's final carry is kept, so
// the row is exact.
__device__ __forceinline__ void fe_mul_row(u32 &t0, u32 &t1, u32 &t2, u32 &t3, u32 &t4,
                                           u32 &t5, u32 &t6, u32 &t7, u32 &t8, u32 &t9,
                                           u32 a, const fe &b) {
    asm("mad.lo.cc.u32  %0, %10, %11, %0;\n\t"
        "madc.lo.cc.u32 %1, %10, %12, %1;\n\t"
        "madc.lo.cc.u32 %2, %10, %13, %2;\n\t"
        "madc.lo.cc.u32 %3, %10, %14, %3;\n\t"
        "madc.lo.cc.u32 %4, %10, %15, %4;\n\t"
        "madc.lo.cc.u32 %5, %10, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %10, %17, %6;\n\t"
        "madc.lo.cc.u32 %7, %10, %18, %7;\n\t"
        "addc.u32       %8, %8, 0;\n\t"
        "mad.hi.cc.u32  %1, %10, %11, %1;\n\t"
        "madc.hi.cc.u32 %2, %10, %12, %2;\n\t"
        "madc.hi.cc.u32 %3, %10, %13, %3;\n\t"
        "madc.hi.cc.u32 %4, %10, %14, %4;\n\t"
        "madc.hi.cc.u32 %5, %10, %15, %5;\n\t"
        "madc.hi.cc.u32 %6, %10, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %10, %17, %7;\n\t"
        "madc.hi.cc.u32 %8, %10, %18, %8;\n\t"
        "addc.u32       %9, %9, 0;"
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4),
          "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9)
        : "r"(a), "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]),
          "r"(b.v[4]), "r"(b.v[5]), "r"(b.v[6]), "r"(b.v[7]));
}

// Fold a 512-bit product into [0, 2^256): low + 38 * high.
__device__ __forceinline__ fe fe_reduce(const u32 (&t)[17]) {
    fe out;
    u32 carry = 0;
    const u32 k = 38u;

    #pragma unroll
    for (int i = 0; i < FE_LIMBS; i++) {
        out.v[i] = t[i];
    }

    asm("mad.lo.cc.u32  %0, %9,  %17, %0;\n\t"
        "madc.lo.cc.u32 %1, %10, %17, %1;\n\t"
        "madc.lo.cc.u32 %2, %11, %17, %2;\n\t"
        "madc.lo.cc.u32 %3, %12, %17, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %17, %4;\n\t"
        "madc.lo.cc.u32 %5, %14, %17, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %17, %6;\n\t"
        "madc.lo.cc.u32 %7, %16, %17, %7;\n\t"
        "addc.u32       %8, %8, 0;\n\t"
        "mad.hi.cc.u32  %1, %9,  %17, %1;\n\t"
        "madc.hi.cc.u32 %2, %10, %17, %2;\n\t"
        "madc.hi.cc.u32 %3, %11, %17, %3;\n\t"
        "madc.hi.cc.u32 %4, %12, %17, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %17, %5;\n\t"
        "madc.hi.cc.u32 %6, %14, %17, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %17, %7;\n\t"
        "madc.hi.u32    %8, %16, %17, %8;"
        : "+r"(out.v[0]), "+r"(out.v[1]), "+r"(out.v[2]), "+r"(out.v[3]),
          "+r"(out.v[4]), "+r"(out.v[5]), "+r"(out.v[6]), "+r"(out.v[7]), "+r"(carry)
        : "r"(t[8]), "r"(t[9]), "r"(t[10]), "r"(t[11]),
          "r"(t[12]), "r"(t[13]), "r"(t[14]), "r"(t[15]), "r"(k));

    // `carry` counts whole multiples of 2^256 left over, at most about 38.
    return fe_add_small(out, carry * 38u);
}

__device__ __forceinline__ fe fe_mul(const fe &a, const fe &b) {
    u32 t[17] = {};

    #pragma unroll
    for (int i = 0; i < FE_LIMBS; i++) {
        fe_mul_row(t[i], t[i + 1], t[i + 2], t[i + 3], t[i + 4],
                   t[i + 5], t[i + 6], t[i + 7], t[i + 8], t[i + 9], a.v[i], b);
    }

    return fe_reduce(t);
}

__device__ __forceinline__ fe fe_sqr(const fe &a) {
    return fe_mul(a, a);
}

__device__ __noinline__ fe fe_sqr_n(fe a, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; i++) {
        a = fe_sqr(a);
    }
    return a;
}

// z^(2^250 - 1), the shared stem of inversion and square roots, with
// z^11 handed back for inversion's tail.
__device__ __forceinline__ fe fe_pow_2_250_1(const fe &z, fe &z11) {
    const fe z2 = fe_sqr(z);
    const fe z9 = fe_mul(fe_sqr_n(z2, 2), z);
    z11 = fe_mul(z9, z2);

    const fe z_5_0 = fe_mul(fe_sqr(z11), z9);
    const fe z_10_0 = fe_mul(fe_sqr_n(z_5_0, 5), z_5_0);
    const fe z_20_0 = fe_mul(fe_sqr_n(z_10_0, 10), z_10_0);
    const fe z_40_0 = fe_mul(fe_sqr_n(z_20_0, 20), z_20_0);
    const fe z_50_0 = fe_mul(fe_sqr_n(z_40_0, 10), z_10_0);
    const fe z_100_0 = fe_mul(fe_sqr_n(z_50_0, 50), z_50_0);
    const fe z_200_0 = fe_mul(fe_sqr_n(z_100_0, 100), z_100_0);

    return fe_mul(fe_sqr_n(z_200_0, 50), z_50_0);
}

// 1/z = z^(p - 2) = z^(2^255 - 21).
__device__ __noinline__ fe fe_invert(const fe z) {
    fe z11;
    const fe z_250_0 = fe_pow_2_250_1(z, z11);

    return fe_mul(fe_sqr_n(z_250_0, 5), z11);
}

// z^((p - 5) / 8) = z^(2^252 - 3), the core of a square root.
__device__ __noinline__ fe fe_pow22523(const fe z) {
    fe z11;
    const fe z_250_0 = fe_pow_2_250_1(z, z11);

    return fe_mul(fe_sqr_n(z_250_0, 2), z);
}

// The canonical representative, in [0, p).
__device__ __forceinline__ fe fe_freeze(fe a) {
    // a = high * 2^255 + low, and 2^255 = 19.
    const u32 high = a.v[7] >> 31;
    a.v[7] &= 0x7fffffffu;
    a = fe_add_small(a, high * 19u);

    // Now a < 2^255 + 19, so it is at least p exactly when a + 19 reaches 2^255.
    fe probe = fe_add_small(a, 19u);
    if (probe.v[7] >> 31) {
        probe.v[7] &= 0x7fffffffu;
        return probe;
    }
    return a;
}

__device__ __forceinline__ bool fe_equal(const fe &a, const fe &b) {
    const fe x = fe_freeze(a);
    const fe y = fe_freeze(b);

    u32 difference = 0;
    #pragma unroll
    for (int i = 0; i < FE_LIMBS; i++) {
        difference |= x.v[i] ^ y.v[i];
    }
    return difference == 0;
}

__device__ __forceinline__ bool fe_is_zero(const fe &a) {
    return fe_equal(a, fe_from_u32(0));
}

__device__ __forceinline__ bool fe_is_odd(const fe &a) {
    return fe_freeze(a).v[0] & 1u;
}

// The low 64 bits of the canonical value, which are the first eight bytes of
// an encoded public key. Skips the rare final subtraction of p, which only
// matters when a lies within 38 of p: a 2^-250 chance of a missed candidate,
// and never a wrong one, since every hit is re-derived on the host.
__device__ __forceinline__ u64 fe_low64(const fe &a) {
    const u32 high = a.v[7] >> 31;
    u32 lo = a.v[0];
    u32 hi = a.v[1];

    asm("add.cc.u32 %0, %0, %2;\n\t"
        "addc.u32   %1, %1, 0;"
        : "+r"(lo), "+r"(hi)
        : "r"(high * 19u));

    return ((u64)hi << 32) | lo;
}

// One column of the schoolbook product: the sum of a[i] * b[j] over i + j = k,
// kept as separate sums of the products' low and high halves so that neither
// can overflow. Callers that read only one half pay for only that half.
struct Column {
    u64 low;
    u64 high;
};

__device__ __forceinline__ Column fe_mul_column(const fe &a, const fe &b, int k) {
    Column column = {};

    #pragma unroll
    for (int i = 0; i < FE_LIMBS; i++) {
        const int j = k - i;
        if (j < 0 || j >= FE_LIMBS) {
            continue;
        }

        const u64 product = (u64)a.v[i] * b.v[j];
        column.low += (u32)product;
        column.high += product >> 32;
    }

    return column;
}

// fe_low64(fe_mul(a, b)) for about a third of the multiplications.
//
// Write the 512-bit product as lo + 2^256 * hi. The reduced value is
// lo + 38 * hi, plus 38 for each carry out of bit 256, plus 19 if bit 255 is
// then set. Its low 64 bits therefore need the low 64 bits of lo and of hi,
// and a look at the top limb to count those carries: columns 0-1, 6-9 and
// 13-14 of the product, out of fifteen.
//
// Limb k of the product is column k's low halves plus column k - 1's high
// halves plus a carry from below. The carries into limbs 7 and 14 are left
// out, since following them would take every lower column. They are at most
// 16, so the answer is wrong only when a sum lands within 16 of a power of
// two. Measured against the exact product over 7.5 * 10^10 candidates, that
// is 1 in 4 * 10^8, which are then missed. A wrong value can never become a
// wrong key, because the host re-derives every hit.
__device__ __forceinline__ u64 fe_mul_low64(const fe &a, const fe &b) {
    const Column c6 = fe_mul_column(a, b, 6);
    const Column c7 = fe_mul_column(a, b, 7);
    const Column c8 = fe_mul_column(a, b, 8);
    const Column c9 = fe_mul_column(a, b, 9);
    const Column c13 = fe_mul_column(a, b, 13);
    const Column c14 = fe_mul_column(a, b, 14);

    const u64 a_low = ((u64)a.v[1] << 32) | a.v[0];
    const u64 b_low = ((u64)b.v[1] << 32) | b.v[0];
    const u64 lo_low = a_low * b_low;

    const u64 limb7 = c7.low + c6.high;
    const u64 hi_low = c8.low + c7.high + (limb7 >> 32) + ((c9.low + c8.high) << 32);

    const u64 limb14 = c14.low + c13.high;
    const u64 limb15 = c14.high + (limb14 >> 32);

    // Limb 7 of lo + 38 * hi, with whatever overflows it.
    const u64 top = (u32)limb7 + 38 * limb15 + ((38 * (u64)(u32)limb14) >> 32);
    const u64 wraps = top >> 32;
    const u64 bit255 = (top >> 31) & 1;

    return lo_low + 38 * hi_low + 38 * wraps + 19 * bit255;
}

// Load and store eight little-endian limbs as two 16-byte vectors.
__device__ __forceinline__ fe fe_load(const fe *__restrict__ source) {
    const uint4 *vectors = reinterpret_cast<const uint4 *>(source);
    const uint4 low = __ldg(vectors);
    const uint4 high = __ldg(vectors + 1);

    fe out;
    out.v[0] = low.x;
    out.v[1] = low.y;
    out.v[2] = low.z;
    out.v[3] = low.w;
    out.v[4] = high.x;
    out.v[5] = high.y;
    out.v[6] = high.z;
    out.v[7] = high.w;
    return out;
}

__device__ __forceinline__ fe fe_from_bytes(const u8 *bytes) {
    fe out;

    #pragma unroll
    for (int i = 0; i < FE_LIMBS; i++) {
        out.v[i] = (u32)bytes[4 * i]
                 | ((u32)bytes[4 * i + 1] << 8)
                 | ((u32)bytes[4 * i + 2] << 16)
                 | ((u32)bytes[4 * i + 3] << 24);
    }
    return out;
}
