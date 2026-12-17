package kernel

import "math"

// Erf sets out to the error function of x, element by element.
func Erf[T Float](out, x []T) { bestTile[T]().erf(out, x) }

func erfGo[T Float](out, x []T) {
	for i, v := range x {
		out[i] = T(math.Erf(float64(v)))
	}
}

// Binary is an operation on two numbers.
type Binary byte

// The operations.
const (
	Add Binary = '+'
	Sub Binary = '-'
	Mul Binary = '*'
	Div Binary = '/'
)

func binaryGo[T Float](op Binary, out, a []T, da int, b []T, db int) {
	switch op {
	case Add:
		for i := range out {
			out[i] = a[i*da] + b[i*db]
		}
	case Sub:
		for i := range out {
			out[i] = a[i*da] - b[i*db]
		}
	case Mul:
		for i := range out {
			out[i] = a[i*da] * b[i*db]
		}
	case Div:
		for i := range out {
			out[i] = a[i*da] / b[i*db]
		}
	}
}

// Broadcast sets out, which has the given shape, to a op b. The shapes of a and
// b have as many dimensions as out has. Where one is 1 and that of out is not,
// the elements repeat.
func Broadcast[T Float](op Binary, out, a, b []T, shape, shapeA, shapeB []int) {
	broadcast(bestTile[T](), op, out, a, b, shape, shapeA, shapeB)
}

func broadcast[T Float](t tile[T], op Binary, out, a, b []T, shape, shapeA, shapeB []int) {
	if len(out) == 0 {
		return
	}
	// The dimensions, the last one first, with how far a step along each moves
	// in a and b. Those that one loop can cover are merged.
	type dim struct{ n, da, db int }
	dims := make([]dim, 0, len(shape))
	sizeA, sizeB := 1, 1
	for i := len(shape) - 1; i >= 0; i-- {
		d := dim{n: shape[i]}
		if shapeA[i] > 1 {
			d.da = sizeA
		}
		if shapeB[i] > 1 {
			d.db = sizeB
		}
		sizeA, sizeB = sizeA*shapeA[i], sizeB*shapeB[i]
		if d.n == 1 {
			continue
		}
		if k := len(dims) - 1; k >= 0 && d.da == dims[k].n*dims[k].da && d.db == dims[k].n*dims[k].db {
			dims[k].n *= d.n
			continue
		}
		dims = append(dims, d)
	}
	if len(dims) == 0 {
		dims = append(dims, dim{n: 1})
	}
	// The strides of the last dimension that is not 1 can only be 0 or 1.
	inner, outer := dims[0], dims[1:]
	at := make([]int, len(outer))
	atA, atB := 0, 0
	for {
		t.binary(op, out[:inner.n], a[atA:], inner.da, b[atB:], inner.db)
		if out = out[inner.n:]; len(out) == 0 {
			return
		}
		for i, d := range outer {
			at[i]++
			atA, atB = atA+d.da, atB+d.db
			if at[i] < d.n {
				break
			}
			at[i] = 0
			atA, atB = atA-d.n*d.da, atB-d.n*d.db
		}
	}
}
