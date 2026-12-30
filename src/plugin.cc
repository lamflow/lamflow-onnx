#include <lamflow/plugin.hpp>

#include "onnx_detect.hpp"
#include "onnx_draw_boxes.hpp"
#include "onnx_infer.hpp"
#include "onnx_json_sink.hpp"
#include "onnx_segment.hpp"

namespace lamflow_onnx {
LAMFLOW_REGISTER_KERNEL(OnnxDetect);
LAMFLOW_REGISTER_KERNEL(OnnxDrawBoxes);
LAMFLOW_REGISTER_KERNEL(OnnxInfer);
LAMFLOW_REGISTER_KERNEL(OnnxJsonSink);
LAMFLOW_REGISTER_KERNEL(OnnxSegment);
}  // namespace lamflow_onnx

#ifdef LAMFLOW_DEFINE_KERNEL_PLUGIN_COMPAT_EX
LAMFLOW_DEFINE_KERNEL_PLUGIN_COMPAT_EX("0.12.0", 0ULL, nullptr)
#else
LAMFLOW_DEFINE_KERNEL_PLUGIN()
#endif
