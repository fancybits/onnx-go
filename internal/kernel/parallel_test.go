package kernel

import (
	"math/rand"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestParallel(t *testing.T) {
	for _, threads := range []int{-1, 0, 1, 2, 7, 64} {
		for _, n := range []int{0, 1, 2, 5, 100, 1001} {
			seen := make([]int32, n)
			parallel(threads, n, func(worker, from, to int) {
				assert.True(t, worker == 0 || worker < threads, "worker %d of %d", worker, threads)
				for ; from < to; from++ {
					atomic.AddInt32(&seen[from], 1)
				}
			})
			for i, times := range seen {
				assert.Equal(t, int32(1), times, "%d threads: %d of %d", threads, i, n)
			}
		}
	}
}

// Callers recover from panics, which they cannot in another goroutine.
func TestParallelPanic(t *testing.T) {
	assert.PanicsWithValue(t, "oops", func() {
		parallel(4, 100, func(_, from, to int) {
			if from <= 60 && 60 < to {
				panic("oops")
			}
		})
	})
}

func TestLimit(t *testing.T) {
	assert.Equal(t, 1, limit(0, 1<<30, 10))
	assert.Equal(t, 1, limit(8, 9, 10))
	assert.Equal(t, 3, limit(8, 39, 10))
	assert.Equal(t, 8, limit(8, 1000, 10))
}

func TestErfThreads(t *testing.T) {
	x := random[float32](rand.New(rand.NewSource(1)), 10*minElements+3)
	one, four := make([]float32, len(x)), make([]float32, len(x))
	Erf(1, one, x)
	Erf(4, four, x)
	assert.Equal(t, one, four)
}
