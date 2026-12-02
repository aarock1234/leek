// The Ed25519 curve, -x^2 + y^2 = 1 + d x^2 y^2, over GF(2^255 - 19).
//
// These routines run during setup, never in the search loop, so they favour
// plainness over speed. The curve constants are derived from their
// definitions rather than pasted in as magic numbers.

struct CurveConstants {
    fe d;        // -121665 / 121666
    fe d2;       // 2d
    fe sqrt_m1;  // a square root of -1
};

__device__ __forceinline__ CurveConstants curve_constants() {
    CurveConstants constants;

    constants.d = fe_mul(fe_neg(fe_from_u32(121665)), fe_invert(fe_from_u32(121666)));
    constants.d2 = fe_add(constants.d, constants.d);

    // 2 is not a square mod p, so 2^((p - 1) / 4) squares to -1, and
    // (p - 1) / 4 = 2 * (p - 5) / 8 + 1.
    const fe two = fe_from_u32(2);
    constants.sqrt_m1 = fe_mul(fe_sqr(fe_pow22523(two)), two);

    return constants;
}

// Extended coordinates: x = X/Z, y = Y/Z, x*y = T/Z.
struct Point {
    fe X;
    fe Y;
    fe Z;
    fe T;
};

struct Affine {
    fe x;
    fe y;
};

__device__ __forceinline__ Point point_identity() {
    Point p;
    p.X = fe_from_u32(0);
    p.Y = fe_from_u32(1);
    p.Z = fe_from_u32(1);
    p.T = fe_from_u32(0);
    return p;
}

__device__ __forceinline__ Point point_from_affine(const Affine &a) {
    Point p;
    p.X = a.x;
    p.Y = a.y;
    p.Z = fe_from_u32(1);
    p.T = fe_mul(a.x, a.y);
    return p;
}

// Unified addition (Hisil-Wong-Carter-Dawson, a = -1). Complete on Ed25519, so
// it also doubles.
__device__ __noinline__ Point point_add(const Point p, const Point q, const fe d2) {
    const fe a = fe_mul(fe_sub(p.Y, p.X), fe_sub(q.Y, q.X));
    const fe b = fe_mul(fe_add(p.Y, p.X), fe_add(q.Y, q.X));
    const fe c = fe_mul(fe_mul(p.T, d2), q.T);
    const fe zz = fe_mul(p.Z, q.Z);
    const fe d = fe_add(zz, zz);

    const fe e = fe_sub(b, a);
    const fe f = fe_sub(d, c);
    const fe g = fe_add(d, c);
    const fe h = fe_add(b, a);

    Point out;
    out.X = fe_mul(e, f);
    out.Y = fe_mul(g, h);
    out.Z = fe_mul(f, g);
    out.T = fe_mul(e, h);
    return out;
}

// k * p by double-and-add.
__device__ __forceinline__ Point point_mul_small(const Point &p, u32 k, const fe &d2) {
    Point out = point_identity();

    #pragma unroll 1
    for (int bit = 31; bit >= 0; bit--) {
        out = point_add(out, out, d2);
        if ((k >> bit) & 1u) {
            out = point_add(out, p, d2);
        }
    }
    return out;
}

__device__ __forceinline__ Affine point_to_affine(const Point &p) {
    const fe z_inverse = fe_invert(p.Z);

    Affine a;
    a.x = fe_mul(p.X, z_inverse);
    a.y = fe_mul(p.Y, z_inverse);
    return a;
}

// Decode a compressed public key: y in the low 255 bits, the sign of x on top.
// Returns false if the bytes are not a point on the curve.
__device__ __forceinline__ bool point_decompress(Affine &out, const u8 *bytes,
                                                 const CurveConstants &constants) {
    fe y = fe_from_bytes(bytes);
    const u32 sign = y.v[7] >> 31;
    y.v[7] &= 0x7fffffffu;

    // x^2 = u / v with u = y^2 - 1 and v = d y^2 + 1 (RFC 8032, 5.1.3).
    const fe yy = fe_sqr(y);
    const fe u = fe_sub(yy, fe_from_u32(1));
    const fe v = fe_add(fe_mul(constants.d, yy), fe_from_u32(1));

    const fe v3 = fe_mul(fe_sqr(v), v);
    const fe uv7 = fe_mul(fe_mul(u, fe_sqr(v3)), v);
    fe x = fe_mul(fe_mul(u, v3), fe_pow22523(uv7));

    const fe vxx = fe_mul(v, fe_sqr(x));
    if (!fe_equal(vxx, u)) {
        if (!fe_equal(vxx, fe_neg(u))) {
            return false;
        }
        x = fe_mul(x, constants.sqrt_m1);
    }

    if (fe_is_odd(x) != (sign == 1u)) {
        x = fe_neg(x);
    }

    out.x = fe_freeze(x);
    out.y = y;
    return true;
}
