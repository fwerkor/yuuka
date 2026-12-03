// Package native implements an experimental streaming content index.
// It is not wired into the production inference engine.
package native

import (
	"fmt"
	"math"
	"sort"
)

// Codebook contains unit assignment centroids and raw-space scoring centroids.
// Each flattened matrix has Buckets rows of Dim elements.
type Codebook struct {
	Buckets   int
	Unit, Raw []float32
}

// Index stores completed remote blocks, excluding the first (sink) block.
// The caller advances it only after a block leaves the local causal window.
// It is session-local and intentionally not concurrent.
type Index struct {
	dim      int
	books    []Codebook
	keys     []float32
	codes    []int
	postings [][][]int
}

func New(dim int, books []Codebook) (*Index, error) {
	if dim <= 0 || len(books) == 0 {
		return nil, fmt.Errorf("invalid index dimensions")
	}
	x := &Index{dim: dim, books: make([]Codebook, len(books)), postings: make([][][]int, len(books))}
	for t, b := range books {
		if b.Buckets <= 0 || len(b.Unit)/dim != b.Buckets || len(b.Unit)%dim != 0 || len(b.Raw) != len(b.Unit) || !finite(b.Unit) || !finite(b.Raw) {
			return nil, fmt.Errorf("invalid codebook %d", t)
		}
		x.books[t] = Codebook{b.Buckets, append([]float32(nil), b.Unit...), append([]float32(nil), b.Raw...)}
		x.postings[t] = make([][]int, b.Buckets)
	}
	return x, nil
}

func finite(v []float32) bool {
	for _, f := range v {
		if math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) {
			return false
		}
	}
	return true
}

func dot(a, b []float32) float32 {
	var sum float32
	for i, v := range a {
		sum += v * b[i]
	}
	return sum
}

// Len returns the number of remote blocks (logical IDs 1 through Len).
func (x *Index) Len() int { return len(x.keys) / x.dim }

// Append inserts exactly one newly eligible block. It never scans old keys.
// Normalizing the query-independent key would not change the assignment argmax.
func (x *Index) Append(block int, key []float32) error {
	if block != x.Len()+1 || len(key) != x.dim || !finite(key) {
		return fmt.Errorf("invalid remote block %d: expected %d", block, x.Len()+1)
	}
	for t, b := range x.books {
		best := 0
		score := dot(key, b.Unit[:x.dim])
		for i := 1; i < b.Buckets; i++ {
			s := dot(key, b.Unit[i*x.dim:(i+1)*x.dim])
			if s > score {
				score, best = s, i
			}
		}
		x.codes = append(x.codes, best)
		x.postings[t][best] = append(x.postings[t][best], block)
	}
	x.keys = append(x.keys, key...)
	return nil
}

// Truncate removes a suffix after a sequence rollback. Work is proportional
// to the number of removed blocks, not the retained context length.
func (x *Index) Truncate(n int) error {
	if n < 0 || n > x.Len() {
		return fmt.Errorf("invalid rollback length %d", n)
	}
	for block := x.Len(); block > n; block-- {
		for t := range x.books {
			c := x.codes[(block-1)*len(x.books)+t]
			p := x.postings[t][c]
			x.postings[t][c] = p[:len(p)-1]
		}
	}
	x.keys = x.keys[:n*x.dim]
	x.codes = x.codes[:n*len(x.books)]
	return nil
}

type Config struct {
	Exact, Probes, Pool, Uniform int
}

type Result struct {
	Blocks   []int
	Reranked int
}

type scored struct {
	id    int
	score float32
}

func rank(v []scored) {
	sort.Slice(v, func(i, j int) bool {
		if v[i].score == v[j].score {
			return v[i].id < v[j].id
		}
		return v[i].score > v[j].score
	})
}

func sample(n, limit int, emit func(int)) {
	if limit > n {
		limit = n
	}
	if limit <= 0 {
		return
	}
	if limit == 1 {
		emit(0)
		return
	}
	for i := 0; i < limit; i++ {
		emit(int(int64(i) * int64(n-1) / int64(limit-1)))
	}
}

// Select ranks a bounded number of nonempty buckets per table, samples
// positions across the entire history of each posting, and reranks the
// bounded union in original key space. Its work is independent of Len when
// dimension, number of buckets, tables, and budgets are fixed.
func (x *Index) Select(query []float32, c Config) (Result, error) {
	if len(query) != x.dim || !finite(query) || c.Exact < 0 || c.Probes <= 0 || c.Pool <= 0 || c.Uniform < 0 {
		return Result{}, fmt.Errorf("invalid query or budget")
	}
	for _, b := range x.books {
		if c.Probes > b.Buckets {
			return Result{}, fmt.Errorf("probe count exceeds buckets")
		}
	}
	if c.Exact == 0 || x.Len() == 0 {
		return Result{}, nil
	}
	seen := make(map[int]struct{})
	add := func(id int) { seen[id] = struct{}{} }
	sample(x.Len(), c.Uniform, func(i int) { add(i + 1) })
	for t, b := range x.books {
		r := make([]scored, 0, b.Buckets)
		for i, p := range x.postings[t] {
			if len(p) > 0 {
				r = append(r, scored{i, dot(query, b.Raw[i*x.dim:(i+1)*x.dim])})
			}
		}
		rank(r)
		if len(r) > c.Probes {
			r = r[:c.Probes]
		}
		for _, s := range r {
			p := x.postings[t][s.id]
			sample(len(p), c.Pool, func(i int) { add(p[i]) })
		}
	}
	if len(seen) < c.Exact {
		sample(x.Len(), c.Exact, func(i int) { add(i + 1) })
	}
	r := make([]scored, 0, len(seen))
	for id := range seen {
		r = append(r, scored{id, dot(query, x.keys[(id-1)*x.dim:id*x.dim])})
	}
	count := len(r)
	rank(r)
	if len(r) > c.Exact {
		r = r[:c.Exact]
	}
	result := Result{Blocks: make([]int, len(r)), Reranked: count}
	for i, s := range r {
		result.Blocks[i] = s.id
	}
	return result, nil
}
