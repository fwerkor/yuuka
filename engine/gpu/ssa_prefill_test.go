//go:build hip && linux

package gpu

import (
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

// enableSSAPrefill is test-only: fresh aligned sessions, no decode, restore
// or scheduler use. Each dense layer owns its own index and book buffers.
func enableSSAPrefill(s *Session, dir string) error {
	cfg := s.model.config
	if s.position != 0 || len(s.prefillPlans) != 0 || s.ssaPrefill != nil || s.capacity%32 != 0 || s.model.prefillRows%32 != 0 ||
		cfg.HeadCount != 16 || cfg.KVHeadCount != 2 || cfg.HeadDim != 256 || s.model.kvType != tensor.F16 || s.capacity > 262144 {
		return fmt.Errorf("incompatible SSA diagnostic geometry")
	}
	blocks := uint64(s.capacity / 32)
	lists := uint64(s.model.prefillRows / 16 * 4)
	entries := uint64(256)
	sizes := [8]uint64{entries * 256 * 4, entries * 256 * 4, 2 * blocks * 256 * 4, 4 * blocks * 4, entries * blocks * 4, entries * 4, lists * 64 * 4, lists * 4}
	s.ssaPrefill = make(map[int][8]*hip.Buffer)
	for layer := 0; layer < cfg.BlockCount; layer++ {
		if cfg.IsRecurrent(layer) {
			continue
		}
		var scratch [8]*hip.Buffer
		for i, n := range sizes {
			b, err := s.model.device.Alloc(n)
			if err != nil {
				return err
			}
			scratch[i] = b
			s.ssaPrefill[layer] = scratch
			if i < 2 {
				name := []string{"unit", "raw"}[i]
				data, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("%03d-%s.f32", layer, name)))
				if err != nil {
					return err
				}
				if uint64(len(data)) != n {
					return fmt.Errorf("invalid %s codebook length", name)
				}
				if err := s.model.device.Upload(b, data); err != nil {
					return err
				}
			}
		}
	}
	return nil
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

func TestGPURealSSAPrefill(t *testing.T) {
	path, prompt, books := os.Getenv("YUUKA_TRACE_MODEL"), os.Getenv("YUUKA_TRACE_PROMPT"), os.Getenv("YUUKA_SSA_BOOKS")
	if path == "" || prompt == "" || books == "" {
		t.Skip("set model, prompt and SSA books")
	}
	n := 8192
	if v := os.Getenv("YUUKA_TRACE_TOKENS"); v != "" {
		var err error
		n, err = strconv.Atoi(v)
		if err != nil || n < 512 || n%512 != 0 {
			t.Fatal("need multiple of 512 tokens")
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
	if err != nil || len(ids) < n+1 {
		t.Fatalf("insufficient prompt: %d %v", len(ids), err)
	}
	run := func(sparse bool) ([][]float32, time.Duration) {
		rt, err := NewWithKVType(r, model, n, tensor.F16)
		if err != nil {
			t.Fatal(err)
		}
		defer rt.Close()
		if err := rt.SetPrefillChunk(512); err != nil {
			t.Fatal(err)
		}
		if sparse {
			if err := enableSSAPrefill(rt.session, books); err != nil {
				t.Fatal(err)
			}
		} else {
			// Disable query cropping for equal full-layer work.
			rt.session.attentionTrace = map[int]attentionTraceBuffers{}
		}
		var logits [][]float32
		start := time.Now()
		for i := 0; i < n; i += 512 {
			out, err := rt.session.Prefill(ids[i:i+512], true)
			if err != nil {
				t.Fatal(err)
			}
			logits = append(logits, append([]float32(nil), out...))
		}
		elapsed := time.Since(start)
		t.Logf("sparse=%t tokens=%d elapsed=%s tok/s=%.3f", sparse, n, elapsed, float64(n)/elapsed.Seconds())
		return logits, elapsed
	}
	a, da := run(false)
	b, db := run(true)
	var kl, ceA, ceB float64
	agree := 0
	for i := range a {
		k, zB := distribution(a[i], b[i])
		_, zA := distribution(a[i], a[i])
		if math.IsNaN(k) || math.IsInf(k, 0) {
			t.Fatal("nonfinite output")
		}
		target := ids[(i+1)*512]
		kl += k
		ceA += zA - float64(a[i][target])
		ceB += zB - float64(b[i][target])
		if argmax(a[i]) == argmax(b[i]) {
			agree++
		}
	}
	count := float64(len(a))
	t.Logf("SSA_RESULT tokens=%d speedup=%.4f KL=%.6f dense_ce=%.6f sparse_ce=%.6f top1=%.6f samples=%d", n, da.Seconds()/db.Seconds(), kl/count, ceA/count, ceB/count, float64(agree)/count, len(a))
}
