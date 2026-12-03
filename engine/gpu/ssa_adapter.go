//go:build hip && linux

package gpu

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

// ssaAdapter holds rank-8 FP32 matrices. B already includes the LoRA scale.
type ssaAdapter struct{ a, b *hip.Buffer }

func (s *Session) addSSAAdapter(plan *hip.Plan, layer int, name string, input, output *hip.Buffer, nIn, nOut, rows int64) error {
	adapter, ok := s.ssaAdapters[fmt.Sprintf("%d-%s", layer, name)]
	if !ok {
		return nil
	}
	const rank int64 = 8
	if err := plan.AddGemm(adapter.a, input, s.ssaLoRAHidden, nIn, rank, rows, tensor.F32); err != nil {
		return err
	}
	if err := plan.AddGemm(adapter.b, s.ssaLoRAHidden, s.ssaLoRAOut, rank, nOut, rows, tensor.F32); err != nil {
		return err
	}
	return plan.Add(output, s.ssaLoRAOut, rows*nOut)
}
