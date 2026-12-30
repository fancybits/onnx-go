package kernel

// Shape describes a two-dimensional convolution: the dimensions of its input
// (N, C, H, W), its filter (Out, C/Group, KH, KW) and its output
// (N, Out, OH, OW). The output decides how much padding there is at the end. Padding
// is zeros, which are multiplied like the rest: with an infinite weight that is NaN.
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
	groups       []*weights[T] // nil if every group has a single output channel
	single       single        // for that case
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
		// One output channel per group leaves nothing to share gathered inputs.
		if c.bias == nil {
			c.bias = make([]T, s.Out)
		}
		c.single = newSingle(s)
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
	in, res := c.C/c.Group*c.H*c.W, c.Out/c.Group*c.OH*c.OW
	if c.groups == nil {
		parallel(threads, c.N*c.Group*c.OH, func(worker, from, to int) {
			for from < to {
				from += c.rows(&c.scratch[worker], out[from*c.OW:to*c.OW], x[from/c.OH*in:], from/c.OH%c.Group, from%c.OH)
			}
		})
		return
	}
	// The work is a number of tiles: so many to a row, rows to a group, and
	// groups to an input.
	n := c.tile.n
	tiles := (c.OW + n - 1) / n
	parallel(threads, c.N*c.Group*c.OH*tiles, func(worker, from, to int) {
		s := &c.scratch[worker]
		for ; from < to; from++ {
			tile, oy, i := from%tiles, from/tiles%c.OH, from/tiles/c.OH
			c.dense(s, c.groups[i%c.Group], out[i*res:(i+1)*res], x[i*in:(i+1)*in], oy, tile*n)
		}
	})
}

// single is how a convolution with one output channel per group uses its input.
//
// The rows of the input are copied with their padding, so that every output is
// computed the same way, whatever the filter covers. If there is a stride, a copy has the elements
// that are a stride apart next to each other: first those from the first element
// on, then those from the second on, and so on. So the inputs that an element of the
// filter needs for a row of outputs always follow each other.
type single struct {
	copied bool
	part   int     // number of elements that a row has for each of the starts
	row    int     // distance between rows
	off    []int64 // where the inputs start for each element of the filter
	starts []int   // those that the filter needs, less than StrideW

	// Row r of the outputs has row ky of the filter where row r+shift has row ky-back.
	back, shift int
}

func newSingle(s Shape) single {
	reachH, reachW := (s.KH-1)*s.DilationH, (s.KW-1)*s.DilationW
	l := single{
		copied: s.StrideW > 1 || s.PadW > 0 || s.PadH > 0 || s.OW+reachW > s.W || (s.OH-1)*s.StrideH+reachH >= s.H,
		part:   s.OW + reachW/s.StrideW, row: s.W,
	}
	slots := make([]int, s.KW) // for each column of the filter, where its start is in starts
	for x := range slots {
		start := x * s.DilationW % s.StrideW
		for slots[x] < len(l.starts) && l.starts[slots[x]] != start {
			slots[x]++
		}
		if slots[x] == len(l.starts) {
			l.starts = append(l.starts, start)
		}
	}
	if l.copied {
		l.row = l.part * len(l.starts)
	}
	for l.back = 1; l.back < s.KH && l.back*s.DilationH%s.StrideH != 0; l.back++ {
	}
	l.shift = l.back * s.DilationH / s.StrideH
	for y := 0; y < s.KH; y++ {
		for x, slot := range slots {
			l.off = append(l.off, int64(y*s.DilationH*l.row+slot*l.part+x*s.DilationW/s.StrideW))
		}
	}
	return l
}

// blockInputs is about how many inputs are copied before they are used. They stay in the
// L1 cache.
const blockInputs = 4096

// rows computes rows of a convolution with one output channel per group, from row oy of
// group g on, and returns how many. That is up to as many as out has. x starts with
// the input of the group.
func (c *Conv[T]) rows(s *scratch[T], out, x []T, g, oy int) int {
	planes, reach := c.C/c.Group, (c.KH-1)*c.DilationH
	l := lines{n: c.OW, rows: len(out) / c.OW, groups: 1, gx: planes * c.H * c.W, dx: c.StrideH * c.W, gw: planes * len(c.single.off)}
	block := l.rows
	if c.single.copied {
		// Each block copies the rows again that it shares with the one before. So it has
		// at least as many of its own, and a few.
		least := reach/c.StrideH + 1
		if least < 8 {
			least = 8
		}
		if block = (blockInputs/c.single.row-reach-1)/c.StrideH + 1; block < least {
			block = least
		}
	}
	if oy == 0 && l.rows >= c.OH && block >= c.OH {
		if l.groups = l.rows / c.OH; l.groups > c.Group-g {
			l.groups = c.Group - g
		}
		l.rows = c.OH
		if size := ((c.OH-1)*c.StrideH + reach + 1) * c.single.row; c.single.copied && l.groups > 1 && l.groups*size > blockInputs {
			if l.groups = blockInputs / size; l.groups == 0 {
				l.groups = 1
			}
		}
	} else {
		if l.rows > c.OH-oy {
			l.rows = c.OH - oy
		}
		if l.rows > block {
			l.rows = block
		}
	}
	bias := c.bias[g : g+l.groups]
	if planes == 0 {
		for i := range out[:l.groups*l.rows*l.n] {
			out[i] = bias[i/(l.rows*l.n)]
		}
	}
	for plane := 0; plane < planes; plane++ {
		in := x[plane*c.H*c.W:]
		l := l
		if c.single.copied {
			in = c.copyRows(s, &l, in, oy)
		} else {
			in = in[oy*l.dx:]
		}
		c.tile.rows(l, out, bias, in, c.filter[g*l.gw+plane*len(c.single.off):], c.single.off)
		bias = nil // the others are added
	}
	return l.groups * l.rows
}

// copyRows copies the inputs that l needs from output row oy on, a plane for each group.
func (c *Conv[T]) copyRows(s *scratch[T], l *lines, x []T, oy int) []T {
	height := (l.rows-1)*c.StrideH + (c.KH-1)*c.DilationH + 1
	size := height * c.single.row
	if cap(s.x) < l.groups*size {
		s.x = make([]T, l.groups*size)
	}
	to := s.x[:l.groups*size]
	for g := 0; g < l.groups; g++ {
		for ky := 0; ky < c.KH; ky++ {
			r := 0
			if ky >= c.single.back && l.rows > c.single.shift {
				r = l.rows - c.single.shift // the rows before are there already
			}
			for ; r < l.rows; r++ {
				y := ky*c.DilationH + r*c.StrideH
				var src []T // of zeros
				if iy := oy*c.StrideH - c.PadH + y; iy >= 0 && iy < c.H {
					src = x[g*l.gx+iy*c.W:][:c.W]
				}
				dst := to[(g*height+y)*c.single.row:]
				for i, start := range c.single.starts {
					pick(dst[i*c.single.part:][:c.single.part], src, start-c.PadW, c.StrideW)
				}
			}
		}
	}
	l.gx, l.dx = size, c.StrideH*c.single.row
	return to
}

// pick sets dst to every stride-th element of src from start on, and to 0
// where that is outside of src.
func pick[T Float](dst, src []T, start, stride int) {
	if stride == 1 && start >= 0 && start+len(dst) <= len(src) {
		copy(dst, src[start:])
		return
	}
	from, to := 0, 0 // the part that is inside
	if start < 0 {
		from = (-start-1)/stride + 1
	}
	if start < len(src) {
		to = (len(src)-start-1)/stride + 1
	}
	if to > len(dst) {
		to = len(dst)
	}
	if from > to {
		from = to
	}
	for i := range dst[:from] {
		dst[i] = 0
	}
	if stride == 1 && from < to {
		copy(dst[from:to], src[start+from:])
	} else {
		for i := from; i < to; i++ {
			dst[i] = src[start+i*stride]
		}
	}
	for i := to; i < len(dst); i++ {
		dst[i] = 0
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
	if planes == 0 {
		return
	}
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
