//go:build hip && linux

package gpu

import (
	"testing"

	"github.com/yuuka-ai/yuuka/model/qwen35"
)

func TestSSAOptions(t *testing.T) {
	cfg := &qwen35.Config{Architecture: qwen35.MoEArchitecture, HeadCount: 16, KVHeadCount: 2, HeadDim: 256, ValueDim: 256, HiddenSize: 2048, BlockCount: 40, FullAttentionInterval: 4}
	pp := map[int]int{3: 4096, 7: 1024}
	opts, err := normalizeSSAOptions(cfg, SSAOptions{Books: "test", PrefillBudget: 2048, LayerPrefill: pp})
	if err != nil {
		t.Fatal(err)
	}
	pp[3] = 1024
	s := Session{ssaBudget: opts.PrefillBudget, ssaDecodeBudget: opts.DecodeBudget, ssaLayerPrefill: opts.LayerPrefill}
	if s.ssaLayerBudget(3, false) != 4096 || s.ssaLayerBudget(7, false) != 1024 || s.ssaLayerBudget(11, false) != 2048 || s.ssaLayerBudget(3, true) != 2048 || opts.Refresh != 16 {
		t.Fatal("layer budgets or defaults not preserved")
	}
	for _, bad := range []SSAOptions{
		{},
		{Books: "test", PrefillBudget: 123},
		{Books: "test", DecodeBudget: 123},
		{Books: "test", Refresh: 3},
		{Books: "test", LayerPrefill: map[int]int{0: 1024}},
		{Books: "test", LayerDecode: map[int]int{43: 2048}},
	} {
		if _, err := normalizeSSAOptions(cfg, bad); err == nil {
			t.Fatalf("accepted invalid options %+v", bad)
		}
	}
	parsed, err := parseLayerBudgets("3:4096,39:1024")
	if err != nil || parsed[3] != 4096 || parsed[39] != 1024 {
		t.Fatalf("invalid parse: %v %v", parsed, err)
	}
	for _, bad := range []string{"3:1024,3:2048", "-1:1024", "3", "3:9", "3:1024,"} {
		if _, err := parseLayerBudgets(bad); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
}
