// Package kernel computes convolutions, matrix products and some elementwise
// functions.
//
// Convolutions and matrix products come down to the same thing: every output is a sum of products over k
// terms. The outputs are computed a tile at a time, M that use different
// weights by N that use different inputs, small enough for the sums to stay in
// registers. For that the weights are packed once into panels of M (Pack), and
// the inputs a tile needs are gathered right before it is computed.
//
// The loops over the k terms have versions in C for amd64 and arm64 and one in
// Go for everything else. Results can differ between them in the
// last bits, because only some of them fuse multiplications with additions.
package kernel

// Float are the types the package computes with. Only float32 has C versions.
type Float interface{ float32 | float64 }

// tile is one version of the innermost loops.
type tile[T Float] struct {
	name string
	m, n int
	// run adds to acc, which is (panels, m, n), the products of k terms:
	// acc[p][i][j] += w[p][t][i] * x[t][j]. The panels of w are stride apart.
	run func(acc, w []T, stride int, x []T, k, panels int)
	// row adds to every element of y the sum of a[t]*x[i+t*step] over all t.
	row func(y, x, a []T, step int)
	// gather copies the n elements of src that start at each point of the grid
	// to dst, one after the other.
	gather func(dst, src []T, g grid, n int)
	// erf sets out to the error function of x.
	erf func(out, x []T)
	// binary sets out[i] to a[i*da] op b[i*db]. da and db are 0 or 1.
	binary func(op Binary, out, a []T, da int, b []T, db int)
}

// grid is where the elements of a filter fall on its input: kw columns dx apart
// in kh rows dy apart in planes that are plane apart.
type grid struct{ planes, plane, kh, dy, kw, dx int }

// blockTerms is how many terms are summed before moving on to the next panel.
// The inputs of a block, at most 16 KiB, stay in the L1 cache for all panels.
const blockTerms = 256

// tiles32 lists the versions this CPU can run, the fastest last.
var tiles32 = []tile[float32]{{name: "go", m: 4, n: 4, run: tileGo[float32], row: rowGo[float32], gather: gatherGo[float32], erf: erfGo[float32], binary: binaryGo[float32]}}

var tile64 = tile[float64]{name: "go", m: 4, n: 4, run: tileGo[float64], row: rowGo[float64], gather: gatherGo[float64], erf: erfGo[float64], binary: binaryGo[float64]}

func bestTile[T Float]() tile[T] {
	if t, ok := any(tiles32[len(tiles32)-1]).(tile[T]); ok {
		return t
	}
	return any(tile64).(tile[T])
}

func rowGo[T Float](y, x, a []T, step int) {
	for t, s := range a {
		for i, v := range x[t*step:][:len(y)] {
			y[i] += s * v
		}
	}
}

func gatherGo[T Float](dst, src []T, g grid, n int) {
	for p := 0; p < g.planes; p++ {
		for y := 0; y < g.kh; y++ {
			for x := 0; x < g.kw; x++ {
				copy(dst[:n], src[p*g.plane+y*g.dy+x*g.dx:])
				dst = dst[n:]
			}
		}
	}
}

func tileGo[T Float](acc, w []T, stride int, x []T, k, panels int) {
	for p := 0; p < panels; p++ {
		a, wp := acc[p*16:p*16+16], w[p*stride:][:4*k]
		for row := 0; row < 4; row++ {
			r := a[4*row : 4*row+4]
			r0, r1, r2, r3 := r[0], r[1], r[2], r[3]
			xp := x[:4*k]
			for i := row; i < len(wp) && len(xp) >= 4; i += 4 {
				s := wp[i]
				r0 += s * xp[0]
				r1 += s * xp[1]
				r2 += s * xp[2]
				r3 += s * xp[3]
				xp = xp[4:]
			}
			r[0], r[1], r[2], r[3] = r0, r1, r2, r3
		}
	}
}

// Weights are the weights of a number of outputs, packed for a tile.
type Weights[T Float] struct {
	tile       tile[T]
	outputs, k int
	panels     int
	data       []T // (panels, k, m), the last panel filled up with zeros
}

// Pack packs the weights of outputs sums over k terms. The weight of term t in
// output o is w[o*outputStride+t*termStride].
func Pack[T Float](w []T, outputs, outputStride, k, termStride int) *Weights[T] {
	return pack(bestTile[T](), w, outputs, outputStride, k, termStride)
}

func pack[T Float](t tile[T], w []T, outputs, outputStride, k, termStride int) *Weights[T] {
	p := &Weights[T]{tile: t, outputs: outputs, k: k, panels: (outputs + t.m - 1) / t.m}
	p.data = make([]T, p.panels*k*t.m)
	for o := 0; o < outputs; o++ {
		dst := p.data[o/t.m*k*t.m+o%t.m:]
		for i := 0; i < k; i++ {
			dst[i*t.m] = w[o*outputStride+i*termStride]
		}
	}
	return p
}

// scratch holds the gathered inputs and the sums of a tile.
type scratch[T Float] struct{ x, acc []T }

func (s *scratch[T]) grow(w *Weights[T]) {
	if n := w.k * w.tile.n; cap(s.x) < n {
		s.x = make([]T, n)
	}
	if n := w.panels * w.tile.m * w.tile.n; cap(s.acc) < n {
		s.acc = make([]T, n)
	}
	s.x, s.acc = s.x[:w.k*w.tile.n], s.acc[:w.panels*w.tile.m*w.tile.n]
}

// sum computes every output for the n inputs gathered in s.x, into s.acc: the
// sums of output o start at o*n. They start from bias, or from 0 without one.
func (w *Weights[T]) sum(s *scratch[T], bias []T) {
	n := w.tile.n
	for o := 0; o < len(s.acc)/n; o++ {
		var b T
		if o < len(bias) {
			b = bias[o]
		}
		row := s.acc[o*n : o*n+n]
		if n == 8 {
			*(*[8]T)(row) = [8]T{b, b, b, b, b, b, b, b}
			continue
		}
		for i := range row {
			row[i] = b
		}
	}
	for k0 := 0; k0 < w.k; k0 += blockTerms {
		k := w.k - k0
		if k > blockTerms {
			k = blockTerms
		}
		w.tile.run(s.acc, w.data[k0*w.tile.m:], w.k*w.tile.m, s.x[k0*n:], k, w.panels)
	}
}

// MatMul multiplies matrices with a right operand that stays the same.
type MatMul[T Float] struct {
	w *Weights[T]
	s scratch[T]
}

// NewMatMul prepares products with w, which is (k, n).
func NewMatMul[T Float](w []T, k, n int) *MatMul[T] {
	return &MatMul[T]{w: Pack(w, n, 1, k, n)}
}

// Run sets out, which is (m, n), to the product of a, which is (m, k), and the
// matrix m was made for.
func (m *MatMul[T]) Run(out, a []T) {
	k, cols, n := m.w.k, m.w.outputs, m.w.tile.n
	if len(out) == 0 {
		return
	}
	m.s.grow(m.w)
	for r0 := 0; r0*cols < len(out); r0 += n {
		rows := len(out)/cols - r0
		if rows > n {
			rows = n
		}
		for i := 0; i < n; i++ {
			if i >= rows {
				for t := 0; t < k; t++ {
					m.s.x[t*n+i] = 0
				}
				continue
			}
			for t, v := range a[(r0+i)*k : (r0+i+1)*k] {
				m.s.x[t*n+i] = v
			}
		}
		m.w.sum(&m.s, nil)
		for i := 0; i < rows; i++ {
			dst := out[(r0+i)*cols : (r0+i+1)*cols]
			for c := range dst {
				dst[c] = m.s.acc[c*n+i]
			}
		}
	}
}
