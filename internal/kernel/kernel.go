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
	// wide, if there is one, is faster for enough outputs and terms; see tileFor.
	wide *tile[T]
	// run computes panels*m rows of n sums, row elements apart in out:
	// out[p*m+i][j] = bias[p*m+i] + the sum over t of w[p][t][i] * x[t][j].
	// The panels of w are stride apart. Without a bias the sums are added to
	// what is in out.
	run func(out []T, row int, bias, w []T, stride int, x []T, k, panels int)
	// row adds to every element of y the sum of a[t]*x[i+t*step] over all t.
	row func(y, x, a []T, step int)
	// rows computes l.rows rows of l.n elements for each of l.groups groups, one
	// after the other in out. With i, r and g the numbers of the element, row and
	// group, an element is bias[g] + the sum over t of
	// w[g*l.gw+t] * x[g*l.gx+r*l.dx+off[t]+i].
	// Without a bias the sums are added to what is in out.
	rows func(l lines, out, bias, x, w []T, off []int64)
	// gather copies the n elements of src that start at each point of the grid
	// to dst, one after the other.
	gather func(dst, src []T, g grid, n int)
	// erf sets out to the error function of x.
	erf func(out, x []T)
	// gelu sets out to x * (erf(x/sqrt(2)) + 1) / 2.
	gelu func(out, x []T)
	// relu sets out to 0 where x is less than that and to x elsewhere.
	relu func(out, x []T)
	// max sets out to the largest element of each row of n elements of x, or to
	// NaN if one of them is.
	max func(out, x []T, n int)
	// binary sets the rows of out, n elements each, to a op b.
	binary func(op Binary, out []T, n int, a, b operand[T])
}

// grid is where the elements of a filter fall on its input: kw columns dx apart
// in kh rows dy apart in planes that are plane apart.
type grid struct{ planes, plane, kh, dy, kw, dx int }

// lines says how many rows to compute, and how far apart their inputs and weights are.
type lines struct{ n, rows, dx, groups, gx, gw int }

// check panics if the last element of anything that is used does not exist.
func (l lines) check(out, x, w int, off []int64) {
	far := 0
	for _, o := range off {
		if int(o) > far {
			far = int(o)
		}
	}
	if out < l.groups*l.rows*l.n || x < (l.groups-1)*l.gx+(l.rows-1)*l.dx+far+l.n || w < (l.groups-1)*l.gw+len(off) {
		panic("kernel: slice is too short")
	}
}

// blockTerms is how many terms are summed before moving on to the next panel.
// The inputs of a block, at most 16 KiB, stay in the L1 cache for all panels.
const blockTerms = 256

// tiles32 lists the versions this CPU can run, the fastest last.
var tiles32 = []tile[float32]{{name: "go", m: 4, n: 4, run: tileGo[float32], row: rowGo[float32], rows: rowsGo[float32], gather: gatherGo[float32], erf: erfGo[float32], gelu: geluGo[float32], relu: reluGo[float32], max: maxGo[float32], binary: binaryGo[float32]}}

var tile64 = tile[float64]{name: "go", m: 4, n: 4, run: tileGo[float64], row: rowGo[float64], rows: rowsGo[float64], gather: gatherGo[float64], erf: erfGo[float64], gelu: geluGo[float64], relu: reluGo[float64], max: maxGo[float64], binary: binaryGo[float64]}

func bestTile[T Float]() tile[T] {
	if t, ok := any(tiles32[len(tiles32)-1]).(tile[T]); ok {
		return t
	}
	return any(tile64).(tile[T])
}

// tileFor returns the version to use for sums over k terms. A wide one takes more
// preparation, which has to be shared by many outputs, and needs them to fill its
// panels.
func tileFor[T Float](outputs, k int) tile[T] {
	t := bestTile[T]()
	if t.wide != nil && k >= 64 && outputs >= 32 && outputs%t.wide.m == 0 {
		return *t.wide
	}
	return t
}

func rowGo[T Float](y, x, a []T, step int) {
	for t, s := range a {
		for i, v := range x[t*step:][:len(y)] {
			y[i] += s * v
		}
	}
}

func rowsGo[T Float](l lines, out, bias, x, w []T, off []int64) {
	for g := 0; g < l.groups; g++ {
		for r := 0; r < l.rows; r++ {
			y := out[(g*l.rows+r)*l.n:][:l.n]
			if bias != nil {
				for i := range y {
					y[i] = bias[g]
				}
			}
			for t, s := range w[g*l.gw:][:len(off)] {
				for i, v := range x[g*l.gx+r*l.dx+int(off[t]):][:len(y)] {
					y[i] += s * v
				}
			}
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

func tileGo[T Float](out []T, row int, bias, w []T, stride int, x []T, k, panels int) {
	for i := 0; i < panels*4; i++ {
		r := out[i*row:][:4]
		if bias != nil {
			b := bias[i]
			r[0], r[1], r[2], r[3] = b, b, b, b
		}
		r0, r1, r2, r3 := r[0], r[1], r[2], r[3]
		wp, xp := w[i/4*stride:][:4*k], x[:4*k]
		for t := i % 4; t < len(wp) && len(xp) >= 4; t += 4 {
			s := wp[t]
			r0 += s * xp[0]
			r1 += s * xp[1]
			r2 += s * xp[2]
			r3 += s * xp[3]
			xp = xp[4:]
		}
		r[0], r[1], r[2], r[3] = r0, r1, r2, r3
	}
}

// weights are the weights of a number of outputs, packed for a tile.
type weights[T Float] struct {
	tile       tile[T]
	outputs, k int
	panels     int
	data       []T // (panels, k, m), the last panel filled up with zeros
	bias       []T // (panels, m), filled up the same way
}

// pack packs the weights of outputs sums over k terms. The weight of term t in
// output o is w[o*outputStride+t*termStride]. Each sum starts from its bias, or
// from 0 if there is none.
func pack[T Float](t tile[T], w []T, outputs, outputStride, k, termStride int, bias []T) *weights[T] {
	p := &weights[T]{tile: t, outputs: outputs, k: k, panels: (outputs + t.m - 1) / t.m}
	p.data, p.bias = make([]T, p.panels*k*t.m), make([]T, p.panels*t.m)
	copy(p.bias, bias)
	p.fill(w, outputStride, termStride)
	return p
}

// fill replaces the weights, but not the bias.
func (p *weights[T]) fill(w []T, outputStride, termStride int) {
	m, k := p.tile.m, p.k
	if k == 0 {
		return
	}
	for o := 0; o < p.outputs; o++ {
		dst := p.data[o/m*k*m+o%m:]
		for i := 0; i < k; i++ {
			dst[i*m] = w[o*outputStride+i*termStride]
		}
	}
}

// scratch holds the gathered inputs and the sums of a tile.
type scratch[T Float] struct{ x, acc []T }

func (s *scratch[T]) grow(w *weights[T]) {
	if n := w.k * w.tile.n; cap(s.x) < n {
		s.x = make([]T, n)
	}
	if n := w.panels * w.tile.m * w.tile.n; cap(s.acc) < n {
		s.acc = make([]T, n)
	}
	s.x, s.acc = s.x[:w.k*w.tile.n], s.acc[:w.panels*w.tile.m*w.tile.n]
}

// sum computes the outputs of the panels from first up to last, for the n inputs
// gathered in x. The sums of each output are next to each other and those of the
// next one row elements further in out.
func (w *weights[T]) sum(out []T, row int, x []T, first, last int) {
	m, n := w.tile.m, w.tile.n
	if first == last {
		return
	}
	bias := w.bias[first*m : last*m]
	if w.k == 0 {
		for o, b := range bias {
			for i := 0; i < n; i++ {
				out[o*row+i] = b
			}
		}
	}
	for k0 := 0; k0 < w.k; k0 += blockTerms {
		k := w.k - k0
		if k > blockTerms {
			k = blockTerms
		}
		w.tile.run(out, row, bias, w.data[(first*w.k+k0)*m:], w.k*m, x[k0*n:], k, last-first)
		bias = nil
	}
}

// MatMul multiplies matrices with a right operand that stays the same until Set
// replaces it.
type MatMul[T Float] struct {
	w       *weights[T]
	scratch []scratch[T] // one per thread
}

// NewMatMul prepares products with w, which is (k, n).
func NewMatMul[T Float](w []T, k, n int) *MatMul[T] {
	return &MatMul[T]{w: pack(tileFor[T](n, k), w, n, 1, k, n, nil)}
}

// Set replaces the right operand by w, which has the same shape.
func (m *MatMul[T]) Set(w []T) { m.w.fill(w, 1, m.w.outputs) }

// Run sets out, which is (m, n), to the product of a, which is (m, k), and the
// matrix m was made for, with up to the given number of threads.
func (m *MatMul[T]) Run(threads int, out, a []T) {
	if len(out) == 0 {
		return
	}
	m.run(limit(threads, len(out)*m.w.k, minTerms), out, a)
}

func (m *MatMul[T]) run(threads int, out, a []T) {
	for len(m.scratch) < threads {
		m.scratch = append(m.scratch, scratch[T]{})
	}
	cols, n := m.w.outputs, m.w.tile.n
	rows := len(out) / cols
	parallel(threads, (rows+n-1)/n, func(worker, from, to int) {
		s := &m.scratch[worker]
		s.grow(m.w)
		for r := from * n; r < to*n && r < rows; r += n {
			end := r + n
			if end > rows {
				end = rows
			}
			m.rows(s, out[r*cols:end*cols], a[r*m.w.k:end*m.w.k])
		}
	})
}

// rows computes as many rows as fit in a tile.
func (m *MatMul[T]) rows(s *scratch[T], out, a []T) {
	k, cols, n := m.w.k, m.w.outputs, m.w.tile.n
	rows := len(out) / cols
	for i := 0; i < n; i++ {
		if i >= rows {
			for t := 0; t < k; t++ {
				s.x[t*n+i] = 0
			}
			continue
		}
		for t, v := range a[i*k : (i+1)*k] {
			s.x[t*n+i] = v
		}
	}
	m.w.sum(s.acc, n, s.x, 0, m.w.panels)
	for i := 0; i < rows; i++ {
		dst := out[i*cols : (i+1)*cols]
		for c := range dst {
			dst[c] = s.acc[c*n+i]
		}
	}
}

// rowTerms is how many rows of a matrix MulRows goes through before moving on to
// the next columns.
const rowTerms = 64

// MulRows sets out, which is (m, n), to the product of a (m, k) and w (k, n), with
// up to the given number of threads. Unlike a MatMul it doesn't prepare w, which
// takes longer than the product if there are few rows in a.
func MulRows[T Float](threads int, out, a, w []T, k, n int) {
	if len(out) == 0 {
		return
	}
	t := bestTile[T]()
	parallel(limit(threads, len(out)*k, minTerms), n, func(_, from, to int) {
		for i := 0; i*n < len(out); i++ {
			y := out[i*n+from : i*n+to]
			for j := range y {
				y[j] = 0
			}
		}
		for at := 0; at < k; at += rowTerms {
			end := at + rowTerms
			if end > k {
				end = k
			}
			for i := 0; i*n < len(out); i++ {
				t.row(out[i*n+from:i*n+to], w[at*n+from:(end-1)*n+to], a[i*k+at:i*k+end], n)
			}
		}
	})
}
