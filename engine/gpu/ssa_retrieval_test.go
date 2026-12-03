//go:build hip && linux

package gpu

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// TestGPURealSSARetrieval is a deliberately small, deterministic exact-answer
// diagnostic, not a RULER benchmark. It scores dense and sparse greedy outputs
// independently on an identical prompt with one record in unrelated text.
// The three independent prompts also exercise session Reset between runs.
func TestGPURealSSARetrieval(t *testing.T) {
	path, prompt, books := os.Getenv("YUUKA_TRACE_MODEL"), os.Getenv("YUUKA_TRACE_PROMPT"), os.Getenv("YUUKA_SSA_BOOKS")
	if path == "" || prompt == "" || books == "" {
		t.Skip("set model, independent filler text and SSA books")
	}
	n := 8192
	if v := os.Getenv("YUUKA_TRACE_TOKENS"); v != "" {
		var err error
		n, err = strconv.Atoi(v)
		if err != nil || n < 1024 || n > 131072 {
			t.Fatal("invalid retrieval length")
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
	filler, err := tok.Encode(string(data))
	if err != nil || len(filler) < n+8192 {
		t.Fatalf("insufficient filler: %d %v", len(filler), err)
	}

	type example struct {
		ids    []int32
		answer string
		depth  int
	}
	var examples []example
	for i, depth := range []int{10, 50, 90} {
		// Distinct answer per example and disjoint starting offsets.
		answer := []string{"483917", "726405", "519283"}[i]
		offset := i * 4096
		body := filler[offset : offset+n-128]
		split := len(body) * depth / 100
		left, err := tok.Decode(body[:split])
		if err != nil {
			t.Fatal(err)
		}
		right, err := tok.Decode(body[split:])
		if err != nil {
			t.Fatal(err)
		}
		user := fmt.Sprintf("Read the archive below. Only one line is an access record.\n<archive>\n%s\nACCESS RECORD: the access code for project ORCHID is %s.\n%s\n</archive>\nWhat is the exact six-digit access code for project ORCHID? Reply with only the six digits.", left, answer, right)
		rendered, err := tok.RenderPrompt("Answer the question using the supplied archive.", user, tokenizer.ChatOptions{AddGenerationPrompt: true, EnableThinking: false})
		if err != nil {
			t.Fatal(err)
		}
		ids, err := tok.EncodePrompt(rendered)
		if err != nil {
			t.Fatal(err)
		}
		examples = append(examples, example{ids, answer, depth})
	}
	capacity := 0
	for _, e := range examples {
		capacity = max(capacity, len(e.ids)+16)
	}
	capacity = (capacity + 31) / 32 * 32
	for _, sparse := range []bool{false, true} {
		func() {
			rt, err := NewWithKVType(r, model, capacity, tensor.F16)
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
				plan, err := rt.model.buildDecodePlan(rt.session, false)
				if err != nil {
					t.Fatal(err)
				}
				_ = rt.session.plan.Close()
				rt.session.plan = plan
				rt.session.ssaDecodeTile = -1
				reuse, err := rt.model.buildDecodePlanSSA(rt.session, false, true)
				if err != nil {
					t.Fatal(err)
				}
				rt.session.ssaReusePlan = reuse
				rt.session.graphEnabled = false
			}
			correct := 0
			for _, e := range examples {
				if err := rt.session.Reset(); err != nil {
					t.Fatal(err)
				}
				start := time.Now()
				logits, err := rt.session.Prefill(e.ids, true)
				if err != nil {
					t.Fatal(err)
				}
				elapsed := time.Since(start)
				var generated []int32
				for i := 0; i < 16; i++ {
					id := argmax(logits)
					if id == tok.EOSToken() {
						break
					}
					piece, err := tok.DecodeToken(id)
					if err != nil {
						t.Fatal(err)
					}
					if piece == "<|im_end|>" || piece == "<|endoftext|>" {
						break
					}
					generated = append(generated, id)
					logits, err = rt.session.Decode(id)
					if err != nil {
						t.Fatal(err)
					}
				}
				out, err := tok.Decode(generated)
				if err != nil {
					t.Fatal(err)
				}
				ok := strings.TrimSpace(out) == e.answer
				if ok {
					correct++
				}
				t.Logf("SSA_RETRIEVAL sparse=%t tokens=%d depth=%d expected=%q output=%q correct=%t prefill=%s", sparse, len(e.ids), e.depth, e.answer, out, ok, elapsed)
			}
			t.Logf("SSA_RETRIEVAL_TOTAL sparse=%t correct=%d cases=%d budget=%d wide=%t", sparse, correct, len(examples), rt.session.ssaBudget, rt.session.ssaWide)
		}()
	}
}
