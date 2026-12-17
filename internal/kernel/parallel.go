package kernel

import (
	"sync"
	"sync/atomic"
)

// The work that is worth a goroutine of its own. Starting one takes a few
// microseconds, and tens on a slow CPU.
const (
	minTerms    = 1 << 18 // products to sum
	minElements = 1 << 14 // elements of a function or an operation
)

// limit lowers threads to what is worth it for some work, of which each thread
// should have at least min.
func limit(threads, work, min int) int {
	if n := work / min; threads > n {
		threads = n
	}
	if threads < 1 {
		return 1
	}
	return threads
}

// parallel calls fn for ranges that cover [0, n), from up to threads goroutines
// with the numbers 0, 1, ... The calling one is among them. It returns when all
// are done, and a panic in any of them continues in the caller.
//
// There are more ranges than goroutines, each taking the next one when it is
// done: cores can be of different speeds or busy with something else.
func parallel(threads, n int, fn func(worker, from, to int)) {
	if threads > n {
		threads = n
	}
	if threads <= 1 {
		if n > 0 {
			fn(0, 0, n)
		}
		return
	}
	ranges := 4 * threads
	if ranges > n {
		ranges = n
	}
	var (
		next     int64
		wg       sync.WaitGroup
		once     sync.Once
		panicked interface{}
	)
	start := func(i int) int { // i*n/ranges could overflow on a 32-bit CPU
		if rest := n % ranges; i > rest {
			return n/ranges*i + rest
		}
		return n/ranges*i + i
	}
	work := func(worker int) {
		defer func() {
			if r := recover(); r != nil {
				once.Do(func() { panicked = r })
			}
		}()
		for {
			i := int(atomic.AddInt64(&next, 1)) - 1
			if i >= ranges {
				return
			}
			fn(worker, start(i), start(i+1))
		}
	}
	for worker := 1; worker < threads; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			work(worker)
		}(worker)
	}
	work(0)
	wg.Wait()
	if panicked != nil {
		panic(panicked)
	}
}

// Elementwise calls fn for ranges that cover n elements, from up to threads
// goroutines at once.
func Elementwise(threads, n int, fn func(from, to int)) {
	parallel(limit(threads, n, minElements), n, func(_, from, to int) { fn(from, to) })
}
