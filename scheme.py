"""Approximate real 4×4 matrix multiplication using 39 input-dependent products.

The 13-product outer formula is Alekseev–Smirnov, Theorem 1 (doi:10.4213/spm47).
Its left inputs are 1×2 rows, its right inputs are 2×2 blocks.
"""

from operator import mul


def left_forms(a11, a12, a21, a22, a31, a32, a41, a42, t):
    return (
        -t*a12 + a22 + a42,
        t*a12 - a22,
        t**2*a11 + t*a12 - t*a21 - a22 - a42,
        -t*a41 - t*a12 + a22 + a42,
        a42,
        a21,
        t**2*a31 + t*a32 + a42,
        (t + t**2)*a31 + a41,
        t*a32 + a42,
        t**2*a11 + a22,
        a21 + a22,
        t*a32 - t*a31 + a42 - a41,
        a22,
    )


def right_forms(b11, b12, b21, b22, t):
    return (
        -b11 + b22,
        -t*b21 + b22,
        b11,
        -b11 + t*b21,
        b22,
        -t*b11 + t*b21 + b12,
        b12 - t*b21,
        t*b11 + b12 - t**2*b21,
        -b12 + t*b21 + t*b22,
        b12 - t**2*b21 + t*b22,
        b12 + t*b21,
        b12,
        b12,
    )


def decode(d, t):
    d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13 = d
    return [
        [(-d1-d2+d3+d5-d6+d11-d13)/t**2, (t*d2+d10-d13)/t**2],
        [(-d6+d11-d13)/t, d1-d3-d5+d6],
        [(d1+d2-d4-d5-d7+d8+d12)/t**2, (-t*d5+d7+d9)/t**2],
        [(-d1-d2+d4+d5)/t, d5+d8],
    ]


def multiply_approx(a, b, t, gate=mul):
    """Return a 4×4 matrix converging to AB as nonzero t tends to zero."""
    left = [
        left_forms(*(a[i][2*k+s] for i in range(4) for k in range(2)), t)
        for s in range(2)
    ]
    right = [
        [right_forms(*(b[2*k+s][2*j+c] for k in range(2) for j in range(2)), t)
         for c in range(2)]
        for s in range(2)
    ]
    eta = t**3
    products = [[], []]
    for g in range(13):
        x, y = left[0][g], left[1][g]
        base = gate(x, y)
        for c in range(2):
            v, w = right[0][c][g], right[1][c][g]
            mixed = gate(x + eta*w, y + eta*v)
            products[c].append((mixed-base)/eta)

    decoded = [decode(values, t) for values in products]
    return [
        [decoded[c][i][j] for j in range(2) for c in range(2)]
        for i in range(4)
    ]


def verify():
    # Sparse integer polynomials keep all input monomials and powers of t.
    from sympy.polys.domains import ZZ
    from sympy.polys.rings import ring

    names = ["t"] + [f"{side}{i}{j}" for side in "ab" for i in range(4) for j in range(4)]
    _, t, *variables = ring(",".join(names), ZZ)
    a = [variables[4*i:4*i+4] for i in range(4)]
    b = [variables[16+4*i:20+4*i] for i in range(4)]
    calls = 0

    def counted(x, y):
        nonlocal calls
        calls += 1
        return x*y

    result = multiply_approx(a, b, t, counted)
    assert calls == 39
    degrees = set()
    for i in range(4):
        for j in range(4):
            expected = sum(a[i][k]*b[k][j] for k in range(4))
            error = result[i][j] - expected
            for powers in error:
                assert powers[0] >= 1 and sum(powers[1:]) == 2
                degrees.add(powers[0])
    print(f"gates={calls}, constant quadratic coefficients={16*32*33//2}, "
          f"error degrees={sorted(degrees)}")


if __name__ == "__main__":
    verify()
