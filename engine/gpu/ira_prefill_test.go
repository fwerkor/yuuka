//go:build hip && linux

package gpu

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// enableIRAPrefill reads research-only environment switches. Runtime users
// configure IRA explicitly through IRAOptions instead.
func iraTestOptions(dir string) (IRAOptions, error) {
	opts := IRAOptions{Books: dir, PrefillBudget: 1024, Refresh: 16, Wide: os.Getenv("YUUKA_IRA_WIDE") == "1", Balanced: os.Getenv("YUUKA_IRA_BALANCED") == "1"}
	for _, setting := range []struct {
		name string
		dest *int
	}{
		{"YUUKA_IRA_BUDGET", &opts.PrefillBudget},
		{"YUUKA_IRA_DECODE_BUDGET", &opts.DecodeBudget},
		{"YUUKA_IRA_REFRESH", &opts.Refresh},
	} {
		if v := os.Getenv(setting.name); v != "" {
			n, err := strconv.Atoi(v)
			if err != nil {
				return opts, fmt.Errorf("invalid %s: %w", setting.name, err)
			}
			*setting.dest = n
		}
	}
	var err error
	opts.LayerPrefill, err = parseLayerBudgets(os.Getenv("YUUKA_IRA_LAYER_BUDGETS"))
	if err != nil {
		return opts, err
	}
	opts.LayerDecode, err = parseLayerBudgets(os.Getenv("YUUKA_IRA_LAYER_DECODE_BUDGETS"))
	if err != nil {
		return opts, err
	}
	return opts, nil
}

// enableIRAAdapter loads only the experimental sidecar; it does not alter
// or requantize the underlying GGUF weights.
func enableIRAAdapter(s *Session, dir string) error {
	if s.iraPrefill == nil || s.iraAdapters != nil || s.position != 0 || len(s.prefillPlans) != 0 {
		return fmt.Errorf("IRA adapter requires fresh IRA session")
	}
	var meta struct {
		Format string
		Rank   int
		Files  map[string]struct {
			Bytes  int
			SHA256 string
		}
	}
	data, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, &meta); err != nil {
		return err
	}
	if (meta.Format != "yuuka-ira-adapter-v1" && meta.Format != "yuuka-ssa-adapter-v1") || meta.Rank != 8 {
		return fmt.Errorf("invalid IRA adapter format")
	}
	s.iraAdapters = make(map[string]iraAdapter)
	for layer := range s.iraPrefill {
		for _, kind := range []string{"unit", "raw"} {
			name := fmt.Sprintf("%03d-%s.f32", layer, kind)
			x, err := os.ReadFile(filepath.Join(dir, name))
			if err != nil {
				return err
			}
			f, ok := meta.Files[name]
			if !ok || len(x) != 2*2*64*256*4 || f.Bytes != len(x) || fmt.Sprintf("%x", sha256.Sum256(x)) != f.SHA256 {
				return fmt.Errorf("invalid codebook %s", name)
			}
		}
		for _, spec := range []struct {
			name    string
			in, out int
		}{{"q", 2048, 8192}, {"k", 2048, 512}, {"v", 2048, 512}, {"o", 4096, 2048}} {
			var a iraAdapter
			key := fmt.Sprintf("%d-%s", layer, spec.name)
			for i, n := range []int{8 * spec.in * 4, 8 * spec.out * 4} {
				name := fmt.Sprintf("%03d-%s-%s.f32", layer, spec.name, []string{"a", "b"}[i])
				x, err := os.ReadFile(filepath.Join(dir, name))
				if err != nil {
					return err
				}
				f, ok := meta.Files[name]
				if !ok || len(x) != n || f.Bytes != n || fmt.Sprintf("%x", sha256.Sum256(x)) != f.SHA256 {
					return fmt.Errorf("invalid adapter %s", name)
				}
				b, err := s.model.device.Alloc(uint64(n))
				if err != nil {
					return err
				}
				if i == 0 {
					a.a = b
				} else {
					a.b = b
				}
				s.iraAdapters[key] = a
				if err := s.model.device.Upload(b, x); err != nil {
					return err
				}
			}
		}
	}
	s.iraLoRAHidden, err = s.model.device.Alloc(uint64(s.model.prefillRows) * 8 * 4)
	if err != nil {
		return err
	}
	s.iraLoRAOut, err = s.model.device.Alloc(uint64(s.model.prefillRows) * 8192 * 4)
	return err
}

func distribution(a, b []float32) (float64, float64) {
	peakA, peakB := -math.MaxFloat64, -math.MaxFloat64
	for i := range a {
		peakA = math.Max(peakA, float64(a[i]))
		peakB = math.Max(peakB, float64(b[i]))
	}
	var sumA, sumB float64
	for i := range a {
		sumA += math.Exp(float64(a[i]) - peakA)
		sumB += math.Exp(float64(b[i]) - peakB)
	}
	logA, logB := peakA+math.Log(sumA), peakB+math.Log(sumB)
	var kl float64
	for i := range a {
		x := float64(a[i]) - logA
		y := float64(b[i]) - logB
		kl += math.Exp(x) * (x - y)
	}
	return kl, logB
}

func TestGPURealIRAPrefill(t *testing.T) {
	path, prompt, books := os.Getenv("YUUKA_TRACE_MODEL"), os.Getenv("YUUKA_TRACE_PROMPT"), os.Getenv("YUUKA_IRA_BOOKS")
	if path == "" || prompt == "" || books == "" {
		t.Skip("set model, prompt and IRA books")
	}
	n := 8192
	if v := os.Getenv("YUUKA_TRACE_TOKENS"); v != "" {
		var err error
		n, err = strconv.Atoi(v)
		if err != nil || n < 512 {
			t.Fatal("need at least 512 tokens")
		}
	}
	decode := 0
	if v := os.Getenv("YUUKA_IRA_DECODE_TOKENS"); v != "" {
		var err error
		decode, err = strconv.Atoi(v)
		if err != nil || decode < 0 || decode > 1024 {
			t.Fatal("invalid decode count")
		}
	}
	data, err := os.ReadFile(prompt)
	if err != nil {
		t.Fatal(err)
	}
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	model, err := qwen35.Load(r)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(r)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode(string(data))
	if err != nil || len(ids) < n+decode+1 {
		t.Fatalf("insufficient prompt: %d %v", len(ids), err)
	}
	run := func(sparse bool, adapter string) ([][]float32, [][]float32, time.Duration, time.Duration) {
		rt, err := NewWithKVType(r, model, (n+decode+31)/32*32, tensor.F16)
		if err != nil {
			t.Fatal(err)
		}
		defer rt.Close()
		if err := rt.SetPrefillChunk(512); err != nil {
			t.Fatal(err)
		}
		if sparse {
			selectedBooks := books
			if adapter != "" {
				selectedBooks = adapter
			}
			opts, err := iraTestOptions(selectedBooks)
			if err != nil {
				t.Fatal(err)
			}
			if adapter == "" && os.Getenv("YUUKA_IRA_NO_REUSE") == "" {
				if os.Getenv("YUUKA_IRA_VALIDATE_FAILURE") == "1" {
					// Fail after allocating the first full-attention layer,
					// then activate the valid configuration on the same runtime.
					partial := t.TempDir()
					for _, name := range []string{"003-unit.f32", "003-raw.f32"} {
						data, err := os.ReadFile(filepath.Join(opts.Books, name))
						if err != nil {
							t.Fatal(err)
						}
						if err := os.WriteFile(filepath.Join(partial, name), data, 0600); err != nil {
							t.Fatal(err)
						}
					}
					bad := opts
					bad.Books = partial
					old := rt.session.plan
					if err := rt.EnableIRA(bad); err == nil || rt.session.iraPrefill != nil || rt.session.plan != old {
						t.Fatal("failed IRA activation modified the dense runtime")
					}
					t.Log("partial IRA activation rollback passed")
				}
				if err := rt.EnableIRA(opts); err != nil {
					t.Fatal(err)
				}
				if err := rt.SetPrefillChunk(256); err == nil {
					t.Fatal("changed IRA chunk after activation")
				}
			} else {
				if err := rt.session.allocateIRA(opts); err != nil {
					t.Fatal(err)
				}
				if adapter != "" {
					if err := enableIRAAdapter(rt.session, adapter); err != nil {
						t.Fatal(err)
					}
				}
				plan, err := rt.model.buildDecodePlan(rt.session, false)
				if err != nil {
					t.Fatal(err)
				}
				_ = rt.session.plan.Close()
				rt.session.plan = plan
				rt.session.iraDecodeTile = -1
				if os.Getenv("YUUKA_IRA_NO_REUSE") == "" {
					reuse, err := rt.model.buildDecodePlanIRA(rt.session, false, true)
					if err != nil {
						t.Fatal(err)
					}
					rt.session.iraReusePlan = reuse
				}
				rt.session.graphEnabled = false
			}
		} else {
			// Disable query cropping for equal full-layer work.
			rt.session.attentionTrace = map[int]attentionTraceBuffers{}
		}
		var logits [][]float32
		start := time.Now()
		for i := 0; i < n; i += 512 {
			out, err := rt.session.Prefill(ids[i:min(i+512, n)], true)
			if err != nil {
				t.Fatal(err)
			}
			logits = append(logits, append([]float32(nil), out...))
		}
		elapsed := time.Since(start)
		t.Logf("sparse=%t tokens=%d elapsed=%s tok/s=%.3f", sparse, n, elapsed, float64(n)/elapsed.Seconds())
		var generated [][]float32
		start = time.Now()
		for i := 0; i < decode; i++ {
			out, err := rt.session.Decode(ids[n+i])
			if err != nil {
				t.Fatal(err)
			}
			generated = append(generated, append([]float32(nil), out...))
		}
		dtime := time.Since(start)
		if decode > 0 {
			t.Logf("sparse=%t decode=%d tok/s=%.3f", sparse, decode, float64(decode)/dtime.Seconds())
		}
		return logits, generated, elapsed, dtime
	}
	a, ad, da, dda := run(false, "")
	b, bd, db, ddb := run(true, os.Getenv("YUUKA_IRA_ADAPTER"))
	var kl, ceA, ceB float64
	agree := 0
	for i := range a {
		k, zB := distribution(a[i], b[i])
		_, zA := distribution(a[i], a[i])
		if math.IsNaN(k) || math.IsInf(k, 0) {
			t.Fatal("nonfinite output")
		}
		target := ids[min((i+1)*512, n)]
		kl += k
		ceA += zA - float64(a[i][target])
		ceB += zB - float64(b[i][target])
		if argmax(a[i]) == argmax(b[i]) {
			agree++
		}
	}
	count := float64(len(a))
	t.Logf("IRA_RESULT tokens=%d speedup=%.4f KL=%.6f dense_ce=%.6f sparse_ce=%.6f top1=%.6f samples=%d", n, da.Seconds()/db.Seconds(), kl/count, ceA/count, ceB/count, float64(agree)/count, len(a))
	if decode > 0 {
		var kl float64
		agree := 0
		for i := range ad {
			k, _ := distribution(ad[i], bd[i])
			if math.IsNaN(k) || math.IsInf(k, 0) {
				t.Fatal("nonfinite decode output")
			}
			kl += k
			if argmax(ad[i]) == argmax(bd[i]) {
				agree++
			}
		}
		t.Logf("IRA_DECODE tokens=%d speedup=%.4f KL=%.6f top1=%.6f", decode, dda.Seconds()/ddb.Seconds(), kl/float64(decode), float64(agree)/float64(decode))
	}

}

// TestIRAAdapterFP32 validates both low-rank matrix products and residual
// accumulation against an independent CPU calculation.
func TestIRAAdapterFP32(t *testing.T) {
	device, err := hip.Open(0)
	if err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	t.Cleanup(func() { _ = device.Close() })
	stream, err := device.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	event, err := device.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer event.Close()
	const rows, nIn, nOut, rank = 17, 64, 128, 8
	vec := func(n int, seed float64) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(math.Sin(float64(i)*.13+seed) * .1)
		}
		return x
	}
	alloc := func(x []float32) *hip.Buffer {
		b, err := device.Alloc(uint64(len(x)) * 4)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = b.Close() })
		if err := device.UploadFloats(b, x); err != nil {
			t.Fatal(err)
		}
		return b
	}
	a, b, x, y := vec(rank*nIn, .1), vec(nOut*rank, .2), vec(rows*nIn, .3), vec(rows*nOut, .4)
	s := Session{iraAdapters: map[string]iraAdapter{"0-q": {a: alloc(a), b: alloc(b)}}, iraLoRAHidden: alloc(make([]float32, rows*rank)), iraLoRAOut: alloc(make([]float32, rows*nOut))}
	input, output := alloc(x), alloc(y)
	plan, err := device.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	if err := s.addIRAAdapter(plan, 0, "q", input, output, nIn, nOut, rows); err != nil {
		t.Fatal(err)
	}
	if err := plan.Execute(stream, 0, 0, true, event); err != nil {
		t.Fatal(err)
	}
	if err := event.Wait(); err != nil {
		t.Fatal(err)
	}
	actual := make([]float32, len(y))
	if err := device.DownloadFloats(actual, output); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < rows; i++ {
		for j := 0; j < nOut; j++ {
			expected := float64(y[i*nOut+j])
			for r := 0; r < rank; r++ {
				var h float64
				for k := 0; k < nIn; k++ {
					h += float64(a[r*nIn+k]) * float64(x[i*nIn+k])
				}
				expected += h * float64(b[j*rank+r])
			}
			if math.Abs(expected-float64(actual[i*nOut+j])) > 2e-5 {
				t.Fatalf("adapter mismatch row %d col %d: %g vs %g", i, j, actual[i*nOut+j], expected)
			}
		}
	}
}
