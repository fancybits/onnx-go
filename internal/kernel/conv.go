package kernel

// Shape describes a two-dimensional convolution: the dimensions of its input
// (N, C, H, W), its filter (Out, C/Group, KH, KW) and its output
// (N, Out, OH, OW). The output decides how much padding there is at the end.
type Shape struct {
	N, C, H, W           int
	Out, KH, KW          int
	OH, OW               int
	Group                int
	PadH, PadW           int // at the beginning
	StrideH, StrideW     int
	DilationH, DilationW int
}

// Conv is a convolution with a filter and bias that stay the same.
type Conv[T Float] struct {
	Shape
	tile         tile[T]
	filter, bias []T
	groups       []*weights[T] // nil if the convolution is depthwise
	scratch      []scratch[T]  // one per thread
}

// NewConv prepares a convolution. bias has an element per output channel, or is
// nil.
func NewConv[T Float](s Shape, filter, bias []T) *Conv[T] {
	return newConv(tileFor[T](s.Out/s.Group, s.C/s.Group*s.KH*s.KW), s, filter, bias)
}

func newConv[T Float](t tile[T], s Shape, filter, bias []T) *Conv[T] {
	c := &Conv[T]{Shape: s, tile: t, filter: filter, bias: bias}
	if s.Out == s.Group {
		// One output channel per group leaves nothing to share the gathered
		// inputs, so they are used where they are.
		return c
	}
	out, k := s.Out/s.Group, s.C/s.Group*s.KH*s.KW
	for g := 0; g < s.Group; g++ {
		var b []T
		if bias != nil {
			b = bias[g*out : (g+1)*out]
		}
		c.groups = append(c.groups, pack(t, filter[g*out*k:], out, k, k, 1, b))
	}
	return c
}

// Run computes the convolution of x into out with up to the given number of
// threads. The result does not depend on how many.
func (c *Conv[T]) Run(threads int, out, x []T) {
	if len(out) == 0 {
		return
	}
	c.run(limit(threads, len(out)*(c.C/c.Group*c.KH*c.KW), minTerms), out, x)
}

func (c *Conv[T]) run(threads int, out, x []T) {
	for len(c.scratch) < threads {
		c.scratch = append(c.scratch, scratch[T]{})
	}
	// The work is a number of tiles: so many to a row, rows to a group, and
	// groups to an input. A depthwise convolution does entire rows.
	n, tiles := c.tile.n, 1
	if c.groups != nil {
		tiles = (c.OW + n - 1) / n
	}
	in, res := c.C/c.Group*c.H*c.W, c.Out/c.Group*c.OH*c.OW
	parallel(threads, c.N*c.Group*c.OH*tiles, func(worker, from, to int) {
		s := &c.scratch[worker]
		for ; from < to; from++ {
			tile, oy, i := from%tiles, from/tiles%c.OH, from/tiles/c.OH
			g, out, x := i%c.Group, out[i*res:(i+1)*res], x[i*in:(i+1)*in]
			if c.groups != nil {
				c.dense(s, c.groups[g], out, x, oy, tile*n)
				continue
			}
			var bias T
			if c.bias != nil {
				bias = c.bias[g]
			}
			c.single(s, out[oy*c.OW:(oy+1)*c.OW], x, c.filter[g*len(c.filter)/c.Group:], bias, oy)
		}
	})
}

// single computes row oy of the one output channel of a group.
func (c *Conv[T]) single(s *scratch[T], out, x, filter []T, bias T, oy int) {
	for i := range out {
		out[i] = bias
	}
	// The part of a row of x that the filter passes over, padding included.
	// With a stride only the elements that are needed, one run per column of
	// the filter.
	step, length := c.DilationW, c.OW+(c.KW-1)*c.DilationW
	if c.StrideW > 1 {
		step, length = c.OW, c.OW*c.KW
	}
	if cap(s.x) < length {
		s.x = make([]T, length)
	}
	line := s.x[:length]
	for plane := 0; plane < c.C/c.Group; plane++ {
		for ky := 0; ky < c.KH; ky++ {
			iy := oy*c.StrideH + ky*c.DilationH - c.PadH
			if iy < 0 || iy >= c.H {
				continue
			}
			src := x[(plane*c.H+iy)*c.W:][:c.W]
			if c.StrideW == 1 {
				pick(line, src, -c.PadW, 1)
			} else {
				for kx := 0; kx < c.KW; kx++ {
					pick(line[kx*c.OW:][:c.OW], src, kx*c.DilationW-c.PadW, c.StrideW)
				}
			}
			c.tile.row(out, line, filter[(plane*c.KH+ky)*c.KW:][:c.KW], step)
		}
	}
}

// pick sets dst to every stride-th element of src from start on, and to 0
// where that is outside of src.
func pick[T Float](dst, src []T, start, stride int) {
	if stride == 1 && start >= 0 && start+len(dst) <= len(src) {
		copy(dst, src[start:])
		return
	}
	for i := range dst {
		dst[i] = 0
		if at := start + i*stride; at >= 0 && at < len(src) {
			dst[i] = src[at]
		}
	}
}

// dense computes the tile at (oy, ox) of the output channels of w, each from all
// input channels in x.
func (c *Conv[T]) dense(s *scratch[T], w *weights[T], out, x []T, oy, ox int) {
	s.grow(w)
	n, plane := w.tile.n, c.OH*c.OW
	c.gather(s.x, x, oy, ox, n)
	at, cols, direct := oy*c.OW+ox, c.OW-ox, 0
	if cols >= n {
		cols = n
		// The panels that are full go right where they belong.
		direct = w.outputs / w.tile.m
		w.sum(out[at:], plane, s.x, 0, direct)
	}
	w.sum(s.acc, n, s.x, direct, w.panels)
	for o := direct * w.tile.m; o < w.outputs; o++ {
		copy(out[o*plane+at:][:cols], s.acc[(o-direct*w.tile.m)*n:])
	}
}

// gather collects in dst, for the n outputs from (oy, ox) on, the inputs under every
// element of the filter. What lies outside of x is 0.
func (c *Conv[T]) gather(dst, x []T, oy, ox, n int) {
	planes := c.C / c.Group
	y0, x0 := oy*c.StrideH-c.PadH, ox*c.StrideW-c.PadW
	if c.StrideW == 1 && y0 >= 0 && y0+(c.KH-1)*c.DilationH < c.H && x0 >= 0 && x0+(c.KW-1)*c.DilationW+n <= c.W {
		c.tile.gather(dst, x[y0*c.W+x0:], grid{planes, c.H * c.W, c.KH, c.DilationH * c.W, c.KW, c.DilationW}, n)
		return
	}
	for plane := 0; plane < planes; plane++ {
		for ky := 0; ky < c.KH; ky++ {
			to := dst[:c.KW*n]
			dst = dst[c.KW*n:]
			iy := y0 + ky*c.DilationH
			if iy < 0 || iy >= c.H {
				for i := range to {
					to[i] = 0
				}
				continue
			}
			src := x[(plane*c.H+iy)*c.W:][:c.W]
			for kx := 0; kx < c.KW; kx++ {
				pick(to[kx*n:][:n], src, x0+kx*c.DilationW, c.StrideW)
			}
		}
	}
}
