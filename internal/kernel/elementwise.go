package kernel

import "math"

// Erf sets out to the error function of x, element by element, with up to the
// given number of threads.
func Erf[T Float](threads int, out, x []T) {
	t := bestTile[T]()
	Elementwise(threads, len(x), func(from, to int) { t.erf(out[from:to], x[from:to]) })
}

func erfGo[T Float](out, x []T) {
	for i, v := range x {
		out[i] = T(math.Erf(float64(v)))
	}
}

// Gelu sets out to x * (erf(x/sqrt(2)) + 1) / 2, element by element, with up to the
// given number of threads.
func Gelu[T Float](threads int, out, x []T) {
	t := bestTile[T]()
	Elementwise(threads, len(x), func(from, to int) { t.gelu(out[from:to], x[from:to]) })
}

func geluGo[T Float](out, x []T) {
	for i, v := range x {
		out[i] = v * (T(math.Erf(float64(v*(1/math.Sqrt2)))) + 1) * 0.5
	}
}

// Relu sets out to 0 where x is less than that and to x elsewhere, with up to the
// given number of threads. NaN and -0 are not less.
func Relu[T Float](threads int, out, x []T) {
	t := bestTile[T]()
	Elementwise(threads, len(x), func(from, to int) { t.relu(out[from:to], x[from:to]) })
}

func reluGo[T Float](out, x []T) {
	out = out[:len(x)]
	for i, v := range x {
		if v < 0 {
			v = 0
		}
		out[i] = v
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
// the elements repeat. It uses up to the given number of threads.
func Broadcast[T Float](threads int, op Binary, out, a, b []T, shape, shapeA, shapeB []int) {
	broadcast(bestTile[T](), limit(threads, len(out), minElements), op, out, a, b, shape, shapeA, shapeB)
}

func broadcast[T Float](t tile[T], threads int, op Binary, out, a, b []T, shape, shapeA, shapeB []int) {
	if len(out) == 0 {
		return
	}
	// The dimensions, the last one first, with how far a step along each moves
	// in a and b. Those that one loop can cover are merged.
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
	parallel(threads, len(out), func(_, from, to int) { broadcastRange(t, op, out, a, b, dims, from, to) })
}

// dim is a dimension of a result, with how far a step along it moves in the
// operands.
type dim struct{ n, da, db int }

// broadcastRange computes the elements of out from one up to another.
func broadcastRange[T Float](t tile[T], op Binary, out, a, b []T, dims []dim, from, to int) {
	// The strides of the last dimension that is not 1 can only be 0 or 1.
	inner, outer := dims[0], dims[1:]
	at, atA, atB := make([]int, len(outer)), 0, 0
	for i, rest := 0, from/inner.n; i < len(outer); i++ {
		d := outer[i]
		at[i] = rest % d.n
		rest /= d.n
		atA, atB = atA+at[i]*d.da, atB+at[i]*d.db
	}
	for skip := from % inner.n; from < to; skip = 0 {
		n := inner.n - skip
		if n > to-from {
			n = to - from
		}
		t.binary(op, out[from:from+n], a[atA+skip*inner.da:], inner.da, b[atB+skip*inner.db:], inner.db)
		from += n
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
