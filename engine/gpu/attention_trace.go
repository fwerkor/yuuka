//go:build hip && linux

package gpu

import "github.com/yuuka-ai/yuuka/backend/hip"

// attentionTraceBuffers holds one chunk of diagnostic post-RoPE activations.
// Only the opt-in trace test allocates these buffers before building a plan.
// The session owns them; production plans never populate the map.
type attentionTraceBuffers struct {
	q, k, v *hip.Buffer
}
