package native

import (
	"fmt"
	"math/rand"
	"reflect"
	"testing"
)

func fixture(t testing.TB, n, d, buckets, tables int) (*Index, [][]float32, []float32) {
	t.Helper()
	r := rand.New(rand.NewSource(2026))
	vec := func(n int) []float32 {
		a := make([]float32, n)
		for i := range a {
			a[i] = float32(r.NormFloat64())
		}
		return a
	}
	books := make([]Codebook, tables)
	for i := range books {
		books[i] = Codebook{buckets, vec(buckets * d), vec(buckets * d)}
	}
	x, e := New(d, books)
	if e != nil {
		t.Fatal(e)
	}
	keys := make([][]float32, n)
	for i := range keys {
		keys[i] = vec(d)
	}
	return x, keys, vec(d)
}

func appendKeys(t testing.TB, x *Index, k [][]float32) {
	t.Helper()
	for _, a := range k {
		if e := x.Append(x.Len()+1, a); e != nil {
			t.Fatal(e)
		}
	}
}

func TestCausalBoundsAndRollback(t *testing.T) {
	x, k, q := fixture(t, 513, 16, 16, 2)
	cfg := Config{Exact: 20, Probes: 4, Pool: 8, Uniform: 4}
	appendKeys(t, x, k[:51])
	a, e := x.Select(q, cfg)
	if e != nil {
		t.Fatal(e)
	}
	appendKeys(t, x, k[51:])
	b, e := x.Select(q, cfg)
	if e != nil {
		t.Fatal(e)
	}
	for _, r := range []Result{a, b} {
		if len(r.Blocks) > cfg.Exact || r.Reranked > 2*cfg.Probes*cfg.Pool+cfg.Uniform+cfg.Exact {
			t.Fatalf("budget violation %+v", r)
		}
		s := map[int]bool{}
		for _, id := range r.Blocks {
			if id <= 0 || s[id] {
				t.Fatalf("invalid or duplicate id %d", id)
			}
			s[id] = true
		}
	}
	for _, id := range a.Blocks {
		if id > 51 {
			t.Fatal("future block selected")
		}
	}
	if e := x.Truncate(51); e != nil {
		t.Fatal(e)
	}
	got, e := x.Select(q, cfg)
	if e != nil {
		t.Fatal(e)
	}
	if !reflect.DeepEqual(got, a) {
		t.Fatalf("rollback changed result: %+v %+v", a, got)
	}
	appendKeys(t, x, k[51:])
	got, e = x.Select(q, cfg)
	if e != nil {
		t.Fatal(e)
	}
	if !reflect.DeepEqual(got, b) {
		t.Fatal("replay changed result")
	}
	if e := x.Append(x.Len()+2, k[0]); e == nil {
		t.Fatal("accepted noncontiguous append")
	}
}

func TestExactSmallPrefix(t *testing.T) {
	x, k, q := fixture(t, 9, 8, 8, 2)
	appendKeys(t, x, k)
	r, e := x.Select(q, Config{Exact: 20, Probes: 2, Pool: 2, Uniform: 0})
	if e != nil {
		t.Fatal(e)
	}
	if len(r.Blocks) != 9 {
		t.Fatalf("expected all nine remote blocks, got %v", r.Blocks)
	}
	for i := 1; i < len(r.Blocks); i++ {
		if dot(k[r.Blocks[i-1]-1], q) < dot(k[r.Blocks[i]-1], q) {
			t.Fatal("wrong score order")
		}
	}
}

func BenchmarkSelect(b *testing.B) {
	for _, n := range []int{1024, 4096, 16384, 65536} {
		b.Run(fmt.Sprintf("blocks=%d", n), func(b *testing.B) {
			x, k, q := fixture(b, n, 256, 64, 2)
			appendKeys(b, x, k)
			cfg := Config{Exact: 27, Probes: 16, Pool: 32, Uniform: 32}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, e := x.Select(q, cfg); e != nil {
					b.Fatal(e)
				}
			}
		})
	}
}
