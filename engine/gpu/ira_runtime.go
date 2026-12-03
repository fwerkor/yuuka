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

// IRAOptions enables experimental bounded sparse attention on one Runtime.
// Layer overrides use zero-based transformer layer indices. A zero default
// budget selects 1024; a zero decode budget inherits the prefill budget.
// Refresh defaults to 16. Codebooks must come from a compatible model.
type IRAOptions struct {
	Books                       string
	PrefillBudget, DecodeBudget int
	Refresh                     int
	Wide, Balanced              bool
	LayerPrefill, LayerDecode   map[int]int
}

func validIRABudget(n int) bool { return n == 1024 || n == 2048 || n == 4096 }

func parseLayerBudgets(value string) (map[int]int, error) {
	if value == "" {
		return nil, nil
	}
	result := make(map[int]int)
	for _, entry := range strings.Split(value, ",") {
		l, b, ok := strings.Cut(entry, ":")
		layer, e1 := strconv.Atoi(l)
		budget, e2 := strconv.Atoi(b)
		if !ok || e1 != nil || e2 != nil || layer < 0 || !validIRABudget(budget) {
			return nil, fmt.Errorf("invalid IRA layer budget %q", entry)
		}
		if _, duplicate := result[layer]; duplicate {
			return nil, fmt.Errorf("duplicate IRA layer %d", layer)
		}
		result[layer] = budget
	}
	return result, nil
}

func normalizeIRAOptions(cfg *qwen35.Config, opts IRAOptions) (IRAOptions, error) {
	if opts.PrefillBudget == 0 {
		opts.PrefillBudget = 1024
	}
	if opts.DecodeBudget == 0 {
		opts.DecodeBudget = opts.PrefillBudget
	}
	if opts.Refresh == 0 {
		opts.Refresh = 16
	}
	if opts.Books == "" || !validIRABudget(opts.PrefillBudget) || !validIRABudget(opts.DecodeBudget) || opts.Refresh < 1 || opts.Refresh > 16 || 16%opts.Refresh != 0 {
		return opts, fmt.Errorf("invalid IRA options")
	}
	if cfg == nil || cfg.Architecture != qwen35.MoEArchitecture || cfg.HeadCount != 16 || cfg.KVHeadCount != 2 || cfg.HeadDim != 256 || cfg.ValueDim != 256 || cfg.HiddenSize != 2048 || cfg.BlockCount != 40 || cfg.FullAttentionInterval != 4 {
		return opts, fmt.Errorf("IRA requires Qwen3.6 35B geometry")
	}
	// Copy caller maps so already compiled plans cannot be invalidated by
	// mutation of the input options.
	clone := func(m map[int]int) (map[int]int, error) {
		out := make(map[int]int, len(m))
		for layer, b := range m {
			if layer < 0 || layer >= cfg.BlockCount || cfg.IsRecurrent(layer) || !validIRABudget(b) {
				return nil, fmt.Errorf("invalid IRA budget %d for layer %d", b, layer)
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

func (s *Session) iraLayerBudget(layer int, decode bool) int {
	if decode {
		if b, ok := s.iraLayerDecode[layer]; ok {
			return b
		}
		return s.iraDecodeBudget
	}
	if b, ok := s.iraLayerPrefill[layer]; ok {
		return b
	}
	return s.iraBudget
}

// allocateIRA allocates layer-private state transactionally. Only after all
// files have been read and validated does it install the session state.
func (s *Session) allocateIRA(input IRAOptions) error {
	if s == nil || s.closed || s.position != 0 || len(s.prefillPlans) != 0 || s.iraPrefill != nil || s.capacity%32 != 0 || s.capacity > 262144 || s.model.kvType != tensor.F16 {
		return fmt.Errorf("IRA requires a fresh F16 session with 32-aligned capacity")
	}
	opts, err := normalizeIRAOptions(s.model.config, input)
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
			closeIRABuffers(buffers)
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
					return fmt.Errorf("invalid IRA codebook %s length", path)
				}
				for j := 0; j < len(data); j += 4 {
					bits := binary.LittleEndian.Uint32(data[j : j+4])
					if bits&0x7f800000 == 0x7f800000 {
						return fmt.Errorf("nonfinite IRA codebook %s", path)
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
	s.iraPrefill = buffers
	s.iraBudget, s.iraDecodeBudget, s.iraRefresh = opts.PrefillBudget, opts.DecodeBudget, opts.Refresh
	s.iraWide, s.iraBalanced = opts.Wide, opts.Balanced
	s.iraLayerPrefill, s.iraLayerDecode = opts.LayerPrefill, opts.LayerDecode
	ok = true
	return nil
}

func closeIRABuffers(buffers map[int][9]*hip.Buffer) {
	for _, scratch := range buffers {
		for _, b := range scratch {
			if b != nil {
				_ = b.Close()
			}
		}
	}
}

// EnableIRA enables sparse attention for a fresh single-request runtime.
// Set the prefill chunk before calling this method. It does not enable
// scheduler sessions, graphs, snapshot/restore or speculative decoding.
// Failure leaves the original dense runtime usable.
func (r *Runtime) EnableIRA(opts IRAOptions) error {
	if r == nil || r.closed {
		return fmt.Errorf("runtime is closed")
	}
	s := r.session
	if s.graph != nil || s.decodeSteps != 0 {
		return fmt.Errorf("IRA requires an unused runtime")
	}
	if err := s.allocateIRA(opts); err != nil {
		return err
	}
	plan, err := r.model.buildDecodePlan(s, false)
	if err != nil {
		closeIRABuffers(s.iraPrefill)
		s.iraPrefill = nil
		return err
	}
	reuse, err := r.model.buildDecodePlanIRA(s, false, true)
	if err != nil {
		_ = plan.Close()
		closeIRABuffers(s.iraPrefill)
		s.iraPrefill = nil
		return err
	}
	_ = s.plan.Close()
	s.plan, s.iraReusePlan = plan, reuse
	s.iraDecodeTile = -1
	s.graphEnabled = false
	return nil
}
