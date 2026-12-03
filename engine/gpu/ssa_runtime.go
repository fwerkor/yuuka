//go:build hip && linux

package gpu

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
)

// SSAOptions enables experimental bounded sparse attention on one Runtime.
// Layer overrides use zero-based transformer layer indices. A zero default
// budget selects 1024; a zero decode budget inherits the prefill budget.
// Refresh defaults to 16. Codebooks must come from a compatible model.
type SSAOptions struct {
	Books                       string
	PrefillBudget, DecodeBudget int
	Refresh                     int
	Wide, Balanced              bool
	LayerPrefill, LayerDecode   map[int]int
}

func validSSABudget(n int) bool { return n == 1024 || n == 2048 || n == 4096 }

func parseLayerBudgets(value string) (map[int]int, error) {
	if value == "" {
		return nil, nil
	}
	result := make(map[int]int)
	for _, entry := range strings.Split(value, ",") {
		l, b, ok := strings.Cut(entry, ":")
		layer, e1 := strconv.Atoi(l)
		budget, e2 := strconv.Atoi(b)
		if !ok || e1 != nil || e2 != nil || layer < 0 || !validSSABudget(budget) {
			return nil, fmt.Errorf("invalid SSA layer budget %q", entry)
		}
		if _, duplicate := result[layer]; duplicate {
			return nil, fmt.Errorf("duplicate SSA layer %d", layer)
		}
		result[layer] = budget
	}
	return result, nil
}

func normalizeSSAOptions(cfg *qwen35.Config, opts SSAOptions) (SSAOptions, error) {
	if opts.PrefillBudget == 0 {
		opts.PrefillBudget = 1024
	}
	if opts.DecodeBudget == 0 {
		opts.DecodeBudget = opts.PrefillBudget
	}
	if opts.Refresh == 0 {
		opts.Refresh = 16
	}
	if opts.Books == "" || !validSSABudget(opts.PrefillBudget) || !validSSABudget(opts.DecodeBudget) || opts.Refresh < 1 || opts.Refresh > 16 || 16%opts.Refresh != 0 {
		return opts, fmt.Errorf("invalid SSA options")
	}
	if cfg == nil || cfg.Architecture != qwen35.MoEArchitecture || cfg.HeadCount != 16 || cfg.KVHeadCount != 2 || cfg.HeadDim != 256 || cfg.ValueDim != 256 || cfg.HiddenSize != 2048 || cfg.BlockCount != 40 || cfg.FullAttentionInterval != 4 {
		return opts, fmt.Errorf("SSA requires Qwen3.6 35B geometry")
	}
	// Copy caller maps so already compiled plans cannot be invalidated by
	// mutation of the input options.
	clone := func(m map[int]int) (map[int]int, error) {
		out := make(map[int]int, len(m))
		for layer, b := range m {
			if layer < 0 || layer >= cfg.BlockCount || cfg.IsRecurrent(layer) || !validSSABudget(b) {
				return nil, fmt.Errorf("invalid SSA budget %d for layer %d", b, layer)
			}
			out[layer] = b
		}
		return out, nil
	}
	var err error
	opts.LayerPrefill, err = clone(opts.LayerPrefill)
	if err != nil {
		return opts, err
	}
	opts.LayerDecode, err = clone(opts.LayerDecode)
	return opts, err
}

func (s *Session) ssaLayerBudget(layer int, decode bool) int {
	if decode {
		if b, ok := s.ssaLayerDecode[layer]; ok {
			return b
		}
		return s.ssaDecodeBudget
	}
	if b, ok := s.ssaLayerPrefill[layer]; ok {
		return b
	}
	return s.ssaBudget
}

// allocateSSA allocates layer-private state transactionally. Only after all
// files have been read and validated does it install the session state.
func (s *Session) allocateSSA(input SSAOptions) error {
	if s == nil || s.closed || s.position != 0 || len(s.prefillPlans) != 0 || s.ssaPrefill != nil || s.capacity%32 != 0 || s.capacity > 262144 || s.model.kvType != tensor.F16 {
		return fmt.Errorf("SSA requires a fresh F16 session with 32-aligned capacity")
	}
	opts, err := normalizeSSAOptions(s.model.config, input)
	if err != nil {
		return err
	}
	cfg := s.model.config
	blocks := uint64(s.capacity / 32)
	lists := uint64((s.model.prefillRows + 15) / 16 * 4)
	const entries uint64 = 256
	buffers := make(map[int][9]*hip.Buffer)
	ok := false
	defer func() {
		if !ok {
			closeSSABuffers(buffers)
		}
	}()
	for layer := 0; layer < cfg.BlockCount; layer++ {
		if cfg.IsRecurrent(layer) {
			continue
		}
		pp, tg := opts.PrefillBudget, opts.DecodeBudget
		if b, ok := opts.LayerPrefill[layer]; ok {
			pp = b
		}
		if b, ok := opts.LayerDecode[layer]; ok {
			tg = b
		}
		budget := uint64(max(pp, tg))
		sizes := [9]uint64{entries * 256 * 4, entries * 256 * 4, 2 * blocks * 256 * 4, 4 * blocks * 4, entries * blocks * 4, entries * 4, lists * (budget / 16) * 4, lists * 4, 16 * (budget / 128) * 258 * 4}
		var scratch [9]*hip.Buffer
		for i, n := range sizes {
			var data []byte
			if i < 2 {
				name := []string{"unit", "raw"}[i]
				path := filepath.Join(opts.Books, fmt.Sprintf("%03d-%s.f32", layer, name))
				data, err = os.ReadFile(path)
				if err != nil {
					return err
				}
				if uint64(len(data)) != n {
					return fmt.Errorf("invalid SSA codebook %s length", path)
				}
				for j := 0; j < len(data); j += 4 {
					bits := binary.LittleEndian.Uint32(data[j : j+4])
					if bits&0x7f800000 == 0x7f800000 {
						return fmt.Errorf("nonfinite SSA codebook %s", path)
					}
				}
			}
			b, err := s.model.device.Alloc(n)
			if err != nil {
				return err
			}
			scratch[i] = b
			buffers[layer] = scratch
			if data != nil {
				if err := s.model.device.Upload(b, data); err != nil {
					return err
				}
			}
		}
	}
	s.ssaPrefill = buffers
	s.ssaBudget, s.ssaDecodeBudget, s.ssaRefresh = opts.PrefillBudget, opts.DecodeBudget, opts.Refresh
	s.ssaWide, s.ssaBalanced = opts.Wide, opts.Balanced
	s.ssaLayerPrefill, s.ssaLayerDecode = opts.LayerPrefill, opts.LayerDecode
	ok = true
	return nil
}

func closeSSABuffers(buffers map[int][9]*hip.Buffer) {
	for _, scratch := range buffers {
		for _, b := range scratch {
			if b != nil {
				_ = b.Close()
			}
		}
	}
}

// EnableSSA enables sparse attention for a fresh single-request runtime.
// Set the prefill chunk before calling this method. It does not enable
// scheduler sessions, graphs, snapshot/restore or speculative decoding.
// Failure leaves the original dense runtime usable.
func (r *Runtime) EnableSSA(opts SSAOptions) error {
	if r == nil || r.closed {
		return fmt.Errorf("runtime is closed")
	}
	s := r.session
	if s.graph != nil || s.decodeSteps != 0 {
		return fmt.Errorf("SSA requires an unused runtime")
	}
	if err := s.allocateSSA(opts); err != nil {
		return err
	}
	plan, err := r.model.buildDecodePlan(s, false)
	if err != nil {
		closeSSABuffers(s.ssaPrefill)
		s.ssaPrefill = nil
		return err
	}
	reuse, err := r.model.buildDecodePlanSSA(s, false, true)
	if err != nil {
		_ = plan.Close()
		closeSSABuffers(s.ssaPrefill)
		s.ssaPrefill = nil
		return err
	}
	_ = s.plan.Close()
	s.plan, s.ssaReusePlan = plan, reuse
	s.ssaDecodeTile = -1
	s.graphEnabled = false
	return nil
}
