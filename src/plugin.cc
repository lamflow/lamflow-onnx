#include <lmflow/plugin.hpp>

#include "onnx_detect.hpp"
#include "onnx_draw_boxes.hpp"
#include "onnx_infer.hpp"
#include "onnx_json_sink.hpp"
#include "onnx_segment.hpp"

namespace lmflow_onnx {
LMFLOW_REGISTER_KERNEL(OnnxDetect);
LMFLOW_REGISTER_KERNEL(OnnxDrawBoxes);
LMFLOW_REGISTER_KERNEL(OnnxInfer);
LMFLOW_REGISTER_KERNEL(OnnxJsonSink);
LMFLOW_REGISTER_KERNEL(OnnxSegment);
}  // namespace lmflow_onnx

#ifdef LMFLOW_DEFINE_KERNEL_PLUGIN_COMPAT_EX
LMFLOW_DEFINE_KERNEL_PLUGIN_COMPAT_EX("0.5.1", 0ULL, nullptr)
#else
LMFLOW_DEFINE_KERNEL_PLUGIN()
#endif
