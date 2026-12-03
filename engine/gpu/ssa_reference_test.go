//go:build hip && linux

package gpu

import (
	"encoding/binary"
	"os"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func TestSSAExportReferenceTokens(t *testing.T) {
	path, prompt, out := os.Getenv("YUUKA_TRACE_MODEL"), os.Getenv("YUUKA_TRACE_PROMPT"), os.Getenv("YUUKA_SSA_IDS")
	if path == "" || prompt == "" || out == "" {
		t.Skip("set model, prompt and token output")
	}
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	tok, err := tokenizer.NewFromGGUF(r)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(prompt)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode(string(data))
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(out)
	if err != nil {
		t.Fatal(err)
	}
	if err := binary.Write(f, binary.LittleEndian, ids); err != nil {
		_ = f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	t.Logf("exported %d exact token IDs", len(ids))
}
