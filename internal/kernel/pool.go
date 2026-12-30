package kernel

import "math"

// Mean sets out to the average of each row of x, which has n elements per element
// of out, with up to the given number of threads. n must not be 0.
func Mean[T Float](threads int, out, x []T, n int) {
	parallel(limit(threads, len(x), minElements), len(out), func(_, from, to int) {
		for i := from; i < to; i++ {
			out[i] = sum(x[i*n:(i+1)*n]) / T(n)
		}
	})
}

// sum adds up x. It keeps eight sums, which the CPU can add to at the same time.
func sum[T Float](x []T) T {
	var s0, s1, s2, s3, s4, s5, s6, s7 T
	for ; len(x) >= 8; x = x[8:] {
		s0 += x[0]
		s1 += x[1]
		s2 += x[2]
		s3 += x[3]
		s4 += x[4]
		s5 += x[5]
		s6 += x[6]
		s7 += x[7]
	}
	for _, v := range x {
		s0 += v
	}
	return (s0 + s1 + s2 + s3) + (s4 + s5 + s6 + s7)
}

// Pool is a window that moves over planes of (H, W), which gives planes of
// (OH, OW).
type Pool struct {
	H, W, OH, OW     int
	KH, KW           int
	PadH, PadW       int // at the beginning
	StrideH, StrideW int
}

// MaxPool sets out to the largest element of x in each window, with up to the given
// number of threads. Elements that are NaN don't count. It is -Inf if there are no
// others, for example if a window covers only padding.
func MaxPool[T Float](threads int, p Pool, out, x []T) {
	size := p.OH * p.OW
	if size == 0 || len(out) == 0 {
		return
	}
	// By row, because there can be few planes
	rows := len(out) / p.OW
	parallel(limit(threads, len(out)*p.KH*p.KW, minElements), rows, func(_, from, to int) {
		for r := from; r < to; r++ {
			plane := x[r/p.OH*p.H*p.W:][:p.H*p.W]
			top, bottom := clip(r%p.OH*p.StrideH-p.PadH, p.KH, p.H)
			maxPoolRow(p, out[r*p.OW:(r+1)*p.OW], plane[top*p.W:bottom*p.W])
		}
	})
}

// clip returns the part of n elements from start that is within [0, size).
func clip(start, n, size int) (from, to int) {
	from, to = start, start+n
	if from < 0 {
		from = 0
	}
	if to > size {
		to = size
	}
	if from > to {
		return 0, 0
	}
	return from, to
}

// maxPoolRow computes a row of the result from the rows of x that it covers.
func maxPoolRow[T Float](p Pool, out, x []T) {
	lowest := T(math.Inf(-1))
	for i := range out {
		left, right := clip(i*p.StrideW-p.PadW, p.KW, p.W)
		best := lowest
		if left < right {
			for at := 0; at < len(x); at += p.W {
				for _, v := range x[at+left : at+right] {
					if v > best {
						best = v
					}
				}
			}
		}
		out[i] = best
	}
}
