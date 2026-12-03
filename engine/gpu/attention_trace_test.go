//go:build hip && linux

package gpu

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// TestGPUExportAttentionTrace exports one query row and all new K/V rows per
// chunk at each dense layer. The capture is diagnostic, before KV conversion.
func TestGPUExportAttentionTrace(t *testing.T) {
	path, out, prompt := os.Getenv("YUUKA_TRACE_MODEL"), os.Getenv("YUUKA_TRACE_DIR"), os.Getenv("YUUKA_TRACE_PROMPT")
	if path == "" || out == "" || prompt == "" {
		t.Skip("set YUUKA_TRACE_MODEL, YUUKA_TRACE_DIR and YUUKA_TRACE_PROMPT")
	}
	text, err := os.ReadFile(prompt)
	if err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	model, err := qwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode(string(text))
	if err != nil {
		t.Fatal(err)
	}
	limit := 8192
	if v := os.Getenv("YUUKA_TRACE_TOKENS"); v != "" {
		limit, err = strconv.Atoi(v)
		if err != nil || limit < 1 {
			t.Fatal("invalid YUUKA_TRACE_TOKENS")
		}
	}
	if len(ids) < limit {
		t.Fatalf("prompt has %d tokens, need %d", len(ids), limit)
	}
	ids = ids[:limit]
	const chunk = 512
	rt, err := NewWithKVType(reader, model, limit, tensor.F16)
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()
	captureAttentionTrace(t, rt, ids, out, chunk)
}

func captureAttentionTrace(t *testing.T, rt *Runtime, ids []int32, out string, chunk int) {
	t.Helper()
	limit := len(ids)
	if err := rt.SetPrefillChunk(chunk); err != nil {
		t.Fatal(err)
	}
	s := rt.session
	cfg := rt.model.config
	if s.position != 0 || len(s.prefillPlans) != 0 || s.attentionTrace != nil {
		t.Fatal("trace requires a fresh session")
	}
	var err error
	qWidth, kvWidth := 2*cfg.HeadCount*cfg.HeadDim, cfg.KVHeadCount*cfg.HeadDim
	s.attentionTrace = make(map[int]attentionTraceBuffers)
	layers := []int{}
	for i := 0; i < cfg.BlockCount; i++ {
		if cfg.IsRecurrent(i) {
			continue
		}
		layers = append(layers, i)
		b := attentionTraceBuffers{}
		b.q, err = rt.model.device.Alloc(uint64(qWidth) * 4)
		s.attentionTrace[i] = b
		if err != nil {
			t.Fatal(err)
		}
		b.k, err = rt.model.device.Alloc(uint64(chunk*kvWidth) * 4)
		s.attentionTrace[i] = b
		if err != nil {
			t.Fatal(err)
		}
		b.v, err = rt.model.device.Alloc(uint64(chunk*kvWidth) * 4)
		s.attentionTrace[i] = b
		if err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Mkdir(out, 0700); err != nil {
		t.Fatal(err)
	}
	meta := map[string]any{"tokens": limit, "chunk": chunk, "head_dim": cfg.HeadDim, "heads": cfg.HeadCount, "kv_heads": cfg.KVHeadCount, "layers": layers, "dtype": "float32-le", "q_stride": 2 * cfg.HeadDim, "kv_stage": "pre-quantization"}
	for start := 0; start < limit; start += chunk {
		end := min(start+chunk, limit)
		rows := end - start
		if _, err := s.Prefill(ids[start:end], false); err != nil {
			t.Fatal(err)
		}
		for _, i := range layers {
			b := s.attentionTrace[i]
			for _, item := range []struct {
				name       string
				bufferSize int
				read       func([]byte) error
			}{
				{"q", qWidth, func(dst []byte) error { return rt.model.device.Download(dst, b.q) }},
				{"k", rows * kvWidth, func(dst []byte) error { return rt.model.device.Download(dst, b.k) }},
				{"v", rows * kvWidth, func(dst []byte) error { return rt.model.device.Download(dst, b.v) }},
			} {
				data := make([]byte, item.bufferSize*4)
				if err := item.read(data); err != nil {
					t.Fatal(err)
				}
				name := filepath.Join(out, fmt.Sprintf("%03d-%08d-%s.f32", i, start, item.name))
				if err := os.WriteFile(name, data, 0600); err != nil {
					t.Fatal(err)
				}
			}
		}
		t.Logf("captured %d/%d tokens", end, limit)
	}
	file, err := os.Create(filepath.Join(out, "tokens.i32"))
	if err != nil {
		t.Fatal(err)
	}
	if err := binary.Write(file, binary.LittleEndian, ids); err != nil {
		file.Close()
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	data, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(out, "meta.json"), data, 0600); err != nil {
		t.Fatal(err)
	}
}

// TestTinyGPUAttentionTrace verifies the actual capture path and checks that
// running the diagnostic plans leaves the next decode result unchanged.
func TestTinyGPUAttentionTrace(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	if err := fixture.WriteTinyQwen35(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	model, err := qwen35.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode("Hello")
	if err != nil || len(ids) == 0 {
		t.Fatalf("tokenize: %v", err)
	}
	ids = append(append(append([]int32{}, ids...), ids...), ids...)
	const chunk = 2
	run := func(trace bool) []float32 {
		rt, err := NewWithKVType(reader, model, len(ids)+1, tensor.F16)
		if err != nil {
			t.Fatal(err)
		}
		defer rt.Close()
		if trace {
			out := filepath.Join(t.TempDir(), "trace")
			captureAttentionTrace(t, rt, ids, out, chunk)
			cfg := model.Config
			for layer := 0; layer < cfg.BlockCount; layer++ {
				if cfg.IsRecurrent(layer) {
					continue
				}
				for start := 0; start < len(ids); start += chunk {
					rows := min(chunk, len(ids)-start)
					for _, entry := range []struct {
						name string
						size int
					}{{"q", 2 * cfg.HeadCount * cfg.HeadDim}, {"k", rows * cfg.KVHeadCount * cfg.HeadDim}, {"v", rows * cfg.KVHeadCount * cfg.HeadDim}} {
						data, err := os.ReadFile(filepath.Join(out, fmt.Sprintf("%03d-%08d-%s.f32", layer, start, entry.name)))
						if err != nil || len(data) != entry.size*4 {
							t.Fatalf("capture %s: %d bytes, err=%v", entry.name, len(data), err)
						}
						nonzero := false
						for i := 0; i < len(data); i += 4 {
							v := math.Float32frombits(binary.LittleEndian.Uint32(data[i:]))
							if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
								t.Fatal("nonfinite capture")
							}
							nonzero = nonzero || v != 0
						}
						if !nonzero {
							t.Fatalf("all-zero %s capture", entry.name)
						}
					}
				}
			}
		} else {
			if err := rt.SetPrefillChunk(chunk); err != nil {
				t.Fatal(err)
			}
			if _, err := rt.session.Prefill(ids, false); err != nil {
				t.Fatal(err)
			}
		}
		logits, err := rt.session.Decode(ids[0])
		if err != nil {
			t.Fatal(err)
		}
		return append([]float32(nil), logits...)
	}
	base, trace := run(false), run(true)
	if diff := maxDiff(base, trace); diff > 1e-5 {
		t.Fatalf("capture changed decode logits: %g", diff)
	}
}
