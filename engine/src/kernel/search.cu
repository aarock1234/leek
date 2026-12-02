// The search: each thread walks its own run of public keys and reports the
// ones whose address starts with a requested prefix.
//
// ## What a batch computes
//
// A batch is centred on a base point P = (x1, y1) and covers P and P +- Q_j for
// the offsets Q_j = j * 8B, j = 1..HALF. Only y is needed, since the address
// prefix is the start of y's encoding. The dual addition law gives it without
// the curve constant:
//
//     y(P + Q) = (x1 y1 - x2 y2) / (x1 y2 - y1 x2)
//
// Dividing through by y1 y2, with the per-offset table values w = x2 / y2 and
// v = 1 / y2, and the per-batch values r = x1 / y1 and m = x1 y1 * v:
//
//     y(P + Q) = (m - x2) / (y1 (r - w))
//     y(P - Q) = (m + x2) / (y1 (r + w))
//
// A pair's two denominators multiply to D = (r - w)(r + w) = r^2 - w^2, which
// costs nothing once w^2 is in the table. So each pair needs only one
// inversion, of y1 D, and then
//
//     y(P + Q) = (m - x2)(r + w) / (y1 D)
//     y(P - Q) = (m + x2)(r - w) / (y1 D)
//
// ## One inversion per batch
//
// Montgomery's trick turns the HALF pair inversions into one. The forward pass
// is nothing but the running product of the D values, recorded as it goes; the
// backward pass unwinds it, recovering each pair's 1 / (y1 D) and finishing
// both candidates. Two interleaved chains, over even and odd pairs, halve the
// critical path. The next batch's base point (P plus the giant step, in
// projective form) is folded into the same inversion, and so is 1 / y1.
//
// The last multiplication for each candidate feeds only the prefix test, which
// reads 64 bits, so it is done by `fe_mul_low64` at about a third of the cost.
//
// Per candidate: three field multiplications and one shortened one, with one
// stored field element per pair.
//
// ## What the device is trusted with
//
// Nothing secret. It sees public points only and reports (thread, batch, step)
// positions. The host rebuilds each key from its own scalar, re-derives it with
// an independent implementation, and re-checks it before writing anything.

#ifndef HALF
#define HALF 512
#endif

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

// Blocks the search kernel must fit per multiprocessor, which caps registers.
#ifndef MIN_BLOCKS
#define MIN_BLOCKS 1
#endif

static_assert(HALF % 2 == 0, "pairs alternate between two chains, so HALF must be even");

#define CANDIDATES_PER_BATCH (2 * HALF + 1)

#define STATUS_BAD_POINT 1u
#define STATUS_SINGULAR  2u
#define STATUS_OVERFLOW  4u

// A walk's base point for its next batch, in the form a batch consumes.
struct Base {
    fe x;
    fe y;
    fe ratio;      // x / y
    fe y_inverse;  // 1 / y
};

// An addend in the form mixed addition wants: (y + x, y - x, 2d x y).
struct Niels {
    fe y_plus_x;
    fe y_minus_x;
    fe xy2d;
};

// Entry j describes the offset (j + 1) * 8B.
struct Table {
    const fe *__restrict__ x;
    const fe *__restrict__ w;   // x / y
    const fe *__restrict__ v;   // 1 / y
    const fe *__restrict__ w2;  // (x / y)^2
};

// A prefix test: (low 64 bits of y & mask) == target.
struct Filter {
    u64 mask;
    u64 target;
};

// A candidate the host should verify. The key is the thread's walk at
// `batch * CANDIDATES_PER_BATCH + step` steps of 8B past the launch's start.
struct Hit {
    u32 thread;
    u32 batch;
    i32 step;
    u32 filter;
};

// Tests candidates against the filters and records the ones that pass. A
// candidate is the low 64 bits of its y, which hold the address prefix.
struct Sink {
    const Filter *__restrict__ filters;
    u32 num_filters;
    Hit *__restrict__ hits;
    u32 *__restrict__ hit_count;
    u32 max_hits;
    u32 *__restrict__ status;
    u32 thread;

    __device__ __forceinline__ void check(u64 key, u32 batch, i32 step) const {
        for (u32 index = 0; index < num_filters; index++) {
            const Filter filter = filters[index];

            if ((key & filter.mask) != filter.target) {
                continue;
            }

            const u32 slot = atomicAdd(hit_count, 1u);
            if (slot < max_hits) {
                hits[slot] = Hit{thread, batch, step, index};
            } else {
                atomicOr(status, STATUS_OVERFLOW);
            }
        }
    }
};

__device__ __forceinline__ Base make_base(const fe &x, const fe &y) {
    Base base;
    base.x = x;
    base.y = y;
    base.y_inverse = fe_invert(y);
    base.ratio = fe_mul(x, base.y_inverse);
    return base;
}

// Build the offset table and the giant step from `step` = 8B.
//
// The giant step is (2 * HALF + 1) * 8B, the distance between consecutive
// batch centres, so the ranges [-HALF, +HALF] around them tile the walk with
// no gap or overlap.
//
// One thread does it all: HALF inversions, a few milliseconds, once per run.
extern "C" __global__ void leek_build_table(fe *__restrict__ table_x,
                                            fe *__restrict__ table_w,
                                            fe *__restrict__ table_v,
                                            fe *__restrict__ table_w2,
                                            Niels *__restrict__ giant,
                                            const u8 *__restrict__ step_bytes,
                                            u32 *__restrict__ status) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    const CurveConstants constants = curve_constants();

    Affine step;
    if (!point_decompress(step, step_bytes, constants)) {
        atomicOr(status, STATUS_BAD_POINT);
        return;
    }

    const Point step_point = point_from_affine(step);
    Point multiple = step_point;

    #pragma unroll 1
    for (int j = 0; j < HALF; j++) {
        const Affine affine = point_to_affine(multiple);
        const fe y_inverse = fe_invert(affine.y);
        const fe w = fe_mul(affine.x, y_inverse);

        table_x[j] = affine.x;
        table_w[j] = w;
        table_v[j] = y_inverse;
        table_w2[j] = fe_sqr(w);

        multiple = point_add(multiple, step_point, constants.d2);
    }

    // `multiple` is now (HALF + 1) * 8B; HALF more steps reach the giant step.
    #pragma unroll 1
    for (int j = 0; j < HALF; j++) {
        multiple = point_add(multiple, step_point, constants.d2);
    }

    const Affine affine = point_to_affine(multiple);

    giant->y_plus_x = fe_add(affine.y, affine.x);
    giant->y_minus_x = fe_sub(affine.y, affine.x);
    giant->xy2d = fe_mul(fe_mul(affine.x, affine.y), constants.d2);
}

// Place each walk: thread t starts at origin + t * stride.
extern "C" __global__ void __launch_bounds__(BLOCK_SIZE) leek_start_walks(
    Base *__restrict__ states,
    u32 num_threads,
    const u8 *__restrict__ origin_bytes,
    const u8 *__restrict__ stride_bytes,
    u32 *__restrict__ status) {
    const u32 thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= num_threads) {
        return;
    }

    const CurveConstants constants = curve_constants();

    Affine origin;
    Affine stride;
    if (!point_decompress(origin, origin_bytes, constants)
        || !point_decompress(stride, stride_bytes, constants)) {
        atomicOr(status, STATUS_BAD_POINT);
        return;
    }

    const Point offset = point_mul_small(point_from_affine(stride), thread, constants.d2);
    const Point start = point_add(point_from_affine(origin), offset, constants.d2);
    const Affine affine = point_to_affine(start);

    states[thread] = make_base(affine.x, affine.y);
}

// The projective sum of a base point and the giant step (mixed addition with
// Z1 = 1). Only X, Y and Z are needed.
struct Projective {
    fe X;
    fe Y;
    fe Z;
};

__device__ __forceinline__ Projective advance(const Base &base, const fe &xy,
                                              const Niels *__restrict__ giant) {
    const fe a = fe_mul(fe_sub(base.y, base.x), fe_load(&giant->y_minus_x));
    const fe b = fe_mul(fe_add(base.y, base.x), fe_load(&giant->y_plus_x));
    const fe c = fe_mul(xy, fe_load(&giant->xy2d));
    const fe two = fe_from_u32(2);

    const fe e = fe_sub(b, a);
    const fe h = fe_add(b, a);
    const fe f = fe_sub(two, c);
    const fe g = fe_add(two, c);

    Projective next;
    next.X = fe_mul(e, f);
    next.Y = fe_mul(g, h);
    next.Z = fe_mul(f, g);
    return next;
}

// The per-batch values every pair is computed from.
struct Batch {
    u32 index;
    fe xy;     // x1 y1
    fe ratio;  // r = x1 / y1
    fe r2;     // r^2
};

// Pair j's product of denominators, D = r^2 - w^2.
__device__ __forceinline__ fe pair_denominator(const Batch &batch, const Table &table, int j) {
    return fe_sub(batch.r2, fe_load(table.w2 + j));
}

// Finish pair j in the backward pass. `acc` is 1 / (y1 * the chain's product
// up to and including pair j); `partial` is the chain's product before pair j.
__device__ __forceinline__ void unwind_pair(int j, fe &acc, const fe &partial,
                                            const Batch &batch, const Table &table,
                                            const Sink &sink) {
    const fe inverse = fe_mul(acc, partial);  // 1 / (y1 D)
    acc = fe_mul(acc, pair_denominator(batch, table, j));

    const fe x2 = fe_load(table.x + j);
    const fe w = fe_load(table.w + j);
    const fe m = fe_mul(batch.xy, fe_load(table.v + j));

    const fe plus = fe_mul(fe_sub(m, x2), fe_add(batch.ratio, w));
    const fe minus = fe_mul(fe_add(m, x2), fe_sub(batch.ratio, w));

    // Only the low 64 bits of each y are ever read, so only they are computed.
    sink.check(fe_mul_low64(plus, inverse), batch.index, j + 1);
    sink.check(fe_mul_low64(minus, inverse), batch.index, -(j + 1));
}

extern "C" __global__ void __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
leek_search(Base *__restrict__ states,
            u32 num_threads,
            u32 batches,
            const fe *__restrict__ table_x,
            const fe *__restrict__ table_w,
            const fe *__restrict__ table_v,
            const fe *__restrict__ table_w2,
            const Niels *__restrict__ giant,
            const Filter *__restrict__ filters,
            u32 num_filters,
            Hit *__restrict__ hits,
            u32 *__restrict__ hit_count,
            u32 max_hits,
            u32 *__restrict__ status) {
    const u32 thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= num_threads) {
        return;
    }

    const Table table = {
        table_x,
        table_w,
        table_v,
        table_w2,
    };

    const Sink sink = {
        filters,
        num_filters,
        hits,
        hit_count,
        max_hits,
        status,
        thread,
    };

    // The product of the chain's denominators before each pair.
    fe partials[HALF];

    #pragma unroll 1
    for (u32 index = 0; index < batches; index++) {
        const Base base = states[thread];

        Batch batch;
        batch.index = index;
        batch.xy = fe_mul(base.x, base.y);
        batch.ratio = base.ratio;
        batch.r2 = fe_sqr(base.ratio);

        sink.check(fe_low64(base.y), index, 0);

        // Forward: record each chain's running product of pair denominators.
        fe run_even = fe_from_u32(1);
        fe run_odd = fe_from_u32(1);

        #pragma unroll 1
        for (int j = 0; j < HALF; j += 2) {
            partials[j] = run_even;
            partials[j + 1] = run_odd;

            run_even = fe_mul(run_even, pair_denominator(batch, table, j));
            run_odd = fe_mul(run_odd, pair_denominator(batch, table, j + 1));
        }

        // One inversion for both chains and the next base point's Y and Z.
        const Projective next = advance(base, batch.xy, giant);

        const fe chains = fe_mul(run_even, run_odd);
        const fe yz = fe_mul(next.Y, next.Z);
        const fe total = fe_mul(chains, yz);

        if (fe_is_zero(total)) {
            // A denominator vanished: a base point met one of its own offsets,
            // which a valid walk cannot do. Treat it as a fault.
            atomicOr(status, STATUS_SINGULAR);
            return;
        }

        const fe inverse = fe_invert(total);

        // 1 / (chains * y1): each chain's accumulator starts from the other
        // chain's product, carrying the shared 1 / y1.
        const fe chains_inverse = fe_mul(fe_mul(inverse, yz), base.y_inverse);
        fe acc_even = fe_mul(chains_inverse, run_odd);
        fe acc_odd = fe_mul(chains_inverse, run_even);

        // The next base point: 1 / (Y Z) splits into 1 / Y and 1 / Z.
        const fe yz_inverse = fe_mul(inverse, chains);
        const fe y_inverse = fe_mul(yz_inverse, next.Z);
        const fe z_inverse = fe_mul(yz_inverse, next.Y);

        Base following;
        following.x = fe_mul(next.X, z_inverse);
        following.y = fe_mul(next.Y, z_inverse);
        following.ratio = fe_mul(next.X, y_inverse);
        following.y_inverse = fe_mul(next.Z, y_inverse);
        states[thread] = following;

        // Backward: unwind both chains, finishing two candidates per pair.
        #pragma unroll 1
        for (int j = HALF - 2; j >= 0; j -= 2) {
            unwind_pair(j + 1, acc_odd, partials[j + 1], batch, table, sink);
            unwind_pair(j, acc_even, partials[j], batch, table, sink);
        }
    }
}
