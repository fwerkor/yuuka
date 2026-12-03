//go:build hip && linux

package gpu

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

// iraAdapter holds rank-8 FP32 matrices. B already includes the LoRA scale.
type iraAdapter struct{ a, b *hip.Buffer }

func (s *Session) addIRAAdapter(plan *hip.Plan, layer int, name string, input, output *hip.Buffer, nIn, nOut, rows int64) error {
	adapter, ok := s.iraAdapters[fmt.Sprintf("%d-%s", layer, name)]
	if !ok {
		return nil
	}
	const rank int64 = 8
	if err := plan.AddGemm(adapter.a, input, s.iraLoRAHidden, nIn, rank, rows, tensor.F32); err != nil {
		return err
	}
	if err := plan.AddGemm(adapter.b, s.iraLoRAHidden, s.iraLoRAOut, rank, nOut, rows, tensor.F32); err != nil {
		return err
	}
	return plan.Add(output, s.iraLoRAOut, rows*nOut)
}
