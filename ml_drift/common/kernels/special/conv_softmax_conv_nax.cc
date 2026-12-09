// Copyright 2026 The ML Drift Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift/common/kernels/special/conv_softmax_conv_nax.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/kernel_info.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/tuning_type.h"
#include "ml_drift/common/task/weights_conversion.h"
#include "ml_drift/common/task/weights_layout.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {
namespace {

struct CodeGenContext {
  const ConvSoftmaxConvNax::KernelParams& params;
  const TensorDescriptor& src_desc;
  const TensorDescriptor& dst_desc;

  bool has_batch;
  bool linear_src;
  bool src_slices_aligned;
  bool k0_split_aligned;
  bool n1_split_aligned;
  bool single_aq_reg;
  bool use_double_buf_cs;
  bool need_interm_tail_mask;
  bool use_f16_exp2;
  bool use_f16_max;
  bool use_prescale_q;
  int eff_softmax_blocks;

  int sg_m;
  int sg_interm;
  int sg_k0;
  int sg_n1;
  int num_rows;

  int num_k0_steps;
  int num_n1_steps;
  int k0_steps_per_sg;
  int n1_steps_per_sg;
  int tg_q_slots_per_step;
  int tg_q_bytes;
  int single_tg_cs_bytes;

  int k0_frag_stride;    // uint4s per (interm_step, k0_step)
  int n1_frag_stride;    // uint4s per (interm_step, n1_step)
  int b0_interm_stride;  // uint4s per interm_step
  int b1_interm_stride;  // uint4s per interm_step

  int num_cs_elems;
  int num_co_elems;

  absl::string_view acc_type;
  absl::string_view acc_zero;
};

CodeGenContext MakeCodeGenContext(
    const ConvSoftmaxConvNax::KernelParams& params,
    const TensorDescriptor& src_desc, const TensorDescriptor& dst_desc,
    int src_ch, int interm_ch, int dst_ch) {
  const int sg_m = params.sg_m();
  const int sg_interm = params.sg_interm();
  const int sg_k0 = params.sg_k0();
  const int sg_n1 = params.sg_n1();
  const int num_k0_steps = DivideRoundUp(src_ch, sg_k0);
  const int num_n1_steps = DivideRoundUp(dst_ch, sg_n1);
  const int k0_steps_per_sg = DivideRoundUp(num_k0_steps, params.d_split);
  const int n1_steps_per_sg = DivideRoundUp(num_n1_steps, params.d_split);
  const bool k0_split_aligned = (num_k0_steps % params.d_split) == 0;
  const bool n1_split_aligned = (num_n1_steps % params.d_split) == 0;
  const int k0_frag_stride = params.k0_tiles * params.interm_tiles * 32;
  const int n1_frag_stride = params.interm_tiles * params.n1_tiles * 32;
  const int src_slices = DivideRoundUp(src_ch, 4);
  const int eff_softmax_blocks = params.softmax ? params.softmax_blocks : 1;
  const int num_cs_elems = params.m_tiles * params.interm_tiles * 8;
  const int tg_q_slots_per_step = params.m_tiles * params.k0_tiles;
  const int tg_q_bytes = params.stage_q_in_tg
                             ? (params.wg_m * params.d_split * k0_steps_per_sg *
                                tg_q_slots_per_step * 32 * 16)
                             : 0;
  const int acc_bytes = params.f32_accum ? 4 : 2;
  const int single_tg_cs_bytes =
      params.d_split > 1
          ? (params.wg_m * params.d_split * num_cs_elems * 32 * acc_bytes)
          : 0;
  const bool use_double_buf_cs = params.d_split > 1 &&
                                 params.double_buffer_d_split &&
                                 (tg_q_bytes + 2 * single_tg_cs_bytes <= 32768);

  return CodeGenContext{
      .params = params,
      .src_desc = src_desc,
      .dst_desc = dst_desc,
      .has_batch = src_desc.HasAxis(Axis::kBatch),
      .linear_src = src_desc.IsLinear(),
      .src_slices_aligned =
          ((src_slices % (params.k0_tiles * 4)) == 0) && k0_split_aligned,
      .k0_split_aligned = k0_split_aligned,
      .n1_split_aligned = n1_split_aligned,
      .single_aq_reg = params.stream_q || params.stage_q_in_tg,
      .use_double_buf_cs = use_double_buf_cs,
      .need_interm_tail_mask = params.softmax && ((interm_ch % sg_interm) != 0),
      .use_f16_exp2 = params.softmax && params.f16_softmax,
      .use_f16_max = params.softmax && params.f16_softmax && !params.f32_accum,
      .use_prescale_q =
          params.softmax && params.prescale_q_log2 && !params.stream_q,
      .eff_softmax_blocks = eff_softmax_blocks,
      .sg_m = sg_m,
      .sg_interm = sg_interm,
      .sg_k0 = sg_k0,
      .sg_n1 = sg_n1,
      .num_rows = params.m_tiles * 2,
      .num_k0_steps = num_k0_steps,
      .num_n1_steps = num_n1_steps,
      .k0_steps_per_sg = k0_steps_per_sg,
      .n1_steps_per_sg = n1_steps_per_sg,
      .tg_q_slots_per_step = tg_q_slots_per_step,
      .tg_q_bytes = tg_q_bytes,
      .single_tg_cs_bytes = single_tg_cs_bytes,
      .k0_frag_stride = k0_frag_stride,
      .n1_frag_stride = n1_frag_stride,
      .b0_interm_stride = num_k0_steps * k0_frag_stride,
      .b1_interm_stride = num_n1_steps * n1_frag_stride,
      .num_cs_elems = num_cs_elems,
      .num_co_elems = params.m_tiles * params.n1_tiles * 8,
      .acc_type = params.f32_accum ? "float" : "half",
      .acc_zero = params.f32_accum ? "0.0f" : "half(0.0h)",
  };
}

std::string EmitSpatialCoords(bool has_batch, absl::string_view tensor_name,
                              absl::string_view prefix,
                              absl::string_view linear_m,
                              absl::string_view indent) {
  if (has_batch) {
    return absl::Substitute(
        "$0const int $1_b = $2 % args.$3.Batch();\n"
        "$0const int $1_x = $2 / args.$3.Batch();\n",
        indent, prefix, linear_m, tensor_name);
  }
  return absl::Substitute("$0const int $1_x = $2;\n", indent, prefix, linear_m);
}

std::string FormatCoordArgs(bool has_batch, absl::string_view prefix,
                            absl::string_view slice_expr) {
  if (has_batch) {
    return absl::StrCat(prefix, "_x, head_id, ", slice_expr, ", ", prefix,
                        "_b");
  }
  return absl::StrCat(prefix, "_x, head_id, ", slice_expr);
}

// Emits loading a single `k0` step `ks` of Q into cooperative tensor `a_var`
// (or into `tg_q` when `to_tg` is true).
void EmitLoadQStep(const CodeGenContext& ctx, int ks, absl::string_view a_var,
                   bool to_tg, absl::string_view indent, std::string* code) {
  const int step_slice_offset = ks * ctx.params.k0_tiles * 4;
  for (int kt = 0; kt < ctx.params.k0_tiles; ++kt) {
    const int kt_slice_off = step_slice_offset + kt * 4;
    std::string slice_expr;
    if (ctx.params.d_split > 1) {
      slice_expr = kt_slice_off == 0
                       ? "k0_slice_base + slice_sub_id"
                       : absl::Substitute("k0_slice_base + $0 + slice_sub_id",
                                          kt_slice_off);
    } else {
      slice_expr = kt_slice_off == 0
                       ? "int(slice_sub_id)"
                       : absl::Substitute("$0 + slice_sub_id", kt_slice_off);
    }
    const std::string s_var = absl::StrCat("qs_", ks, "_", kt);
    absl::SubstituteAndAppend(code, "$0const int $1 = $2;\n", indent, s_var,
                              slice_expr);
    if (!ctx.src_slices_aligned) {
      absl::SubstituteAndAppend(code, "$0const bool $1_in = $1 < src_slices;\n",
                                indent, s_var);
    }
    for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
      const int r0 = mt * 2 + 0;
      const int r1 = mt * 2 + 1;
      auto read_row = [&](int r) -> std::string {
        std::string raw_read;
        if (ctx.linear_src) {
          raw_read = absl::Substitute(
              "args.src_tensor.Read(a_base_$0 + $1 * a_s1)", r, s_var);
        } else {
          raw_read = absl::Substitute(
              "args.src_tensor.Read($0)",
              FormatCoordArgs(ctx.has_batch, absl::StrCat("r", r), s_var));
        }
        std::string val = ctx.src_slices_aligned
                              ? raw_read
                              : absl::Substitute("($0_in ? $1 : half4(0.0h))",
                                                 s_var, raw_read);
        if (ctx.use_prescale_q) {
          val = absl::Substitute("half4(float4($0) * 1.44269504f)", val);
        }
        return val;
      };
      if (to_tg) {
        const int slot =
            ks * ctx.tg_q_slots_per_step + mt * ctx.params.k0_tiles + kt;
        absl::SubstituteAndAppend(
            code,
            "$0tg_q[sg_id][$1][lane] = uint4(as_type<uint2>($2), "
            "as_type<uint2>($3));\n",
            indent, slot, read_row(r0), read_row(r1));
      } else {
        const int off = (mt * ctx.params.k0_tiles + kt) * 8;
        absl::SubstituteAndAppend(code, "$0RegsToMatrix($1, $2, $3, $4);\n",
                                  indent, a_var, off, read_row(r0),
                                  read_row(r1));
      }
    }
  }
}

void EmitSrcSetupAndResidentQ(const CodeGenContext& ctx, std::string* code) {
  if (ctx.linear_src) {
    absl::StrAppend(code,
                    "  const int a_s1 = args.src_tensor.SliceStride();\n");
    for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
      for (int sub = 0; sub < 2; ++sub) {
        const int r = mt * 2 + sub;
        const int row_offset = mt * 16 + sub * 8;
        absl::SubstituteAndAppend(
            code,
            R"(  int a_base_$0;
  {
    const int cm = min(m_base + $1, total_m - 1);
$2    a_base_$0 = args.src_tensor.GetAddress($3);
  }
)",
            r, row_offset,
            EmitSpatialCoords(ctx.has_batch, "src_tensor", "r", "cm", "    "),
            FormatCoordArgs(ctx.has_batch, "r", "0"));
      }
    }
  } else {
    for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
      for (int sub = 0; sub < 2; ++sub) {
        const int r = mt * 2 + sub;
        const int row_offset = mt * 16 + sub * 8;
        const std::string pfx = absl::StrCat("r", r);
        absl::SubstituteAndAppend(
            code, "  const int cm_$0 = min(m_base + $1, total_m - 1);\n$2", r,
            row_offset,
            EmitSpatialCoords(ctx.has_batch, "src_tensor", pfx,
                              absl::StrCat("cm_", r), "  "));
      }
    }
  }

  if (ctx.params.d_split > 1) {
    absl::SubstituteAndAppend(code, "  const int k0_slice_base = d_id * $0;\n",
                              ctx.k0_steps_per_sg * ctx.params.k0_tiles * 4);
  }

  if (ctx.params.stage_q_in_tg) {
    for (int ks = 0; ks < ctx.k0_steps_per_sg; ++ks) {
      EmitLoadQStep(ctx, ks, "", /*to_tg=*/true, "  ", code);
    }
  } else if (!ctx.params.stream_q) {
    for (int ks = 0; ks < ctx.k0_steps_per_sg; ++ks) {
      EmitLoadQStep(ctx, ks, absl::StrCat("a_q_", ks), /*to_tg=*/false, "  ",
                    code);
    }
  }
}

void EmitDSplitReduceCs(const CodeGenContext& ctx, absl::string_view cs_var,
                        absl::string_view indent, std::string* code) {
  if (ctx.params.d_split == 1) return;
  const std::string tg_base =
      ctx.use_double_buf_cs ? "tg_cs[cs_buf][sg_m_id]" : "tg_cs[sg_m_id]";
  const absl::string_view vec_type = ctx.params.f32_accum ? "float4" : "half4";
  const int num_vecs = ctx.num_cs_elems / 4;
  // When single-buffered, place the reuse barrier before storing to `tg_cs`
  // rather than after reading peers so Softmax, MatMul 1, and the next
  // MatMul 0 overlap across simdgroups without waiting on slower readers.
  if (!ctx.use_double_buf_cs) {
    absl::SubstituteAndAppend(
        code, "$0threadgroup_barrier(mem_flags::mem_threadgroup);\n", indent);
  }
  absl::SubstituteAndAppend(
      code,
      "$0#pragma clang loop unroll(full)\n"
      "$0for (int i = 0; i < $1; ++i) {\n"
      "$0  $2[d_id][i * 32 + lane] = $3($4[4 * i + 0], $4[4 * i + 1], "
      "$4[4 * i + 2], $4[4 * i + 3]);\n"
      "$0}\n"
      "$0threadgroup_barrier(mem_flags::mem_threadgroup);\n",
      indent, num_vecs, tg_base, vec_type, cs_var);
  // Pairwise XOR reduction trees skip re-reading each simdgroup's own slot
  // from threadgroup memory while grouping identical commutative pairs across
  // all `d_id` values so every cooperating simdgroup obtains bit-identical
  // `c_s` scores (and thus identical softmax statistics).
  if (ctx.params.d_split == 2) {
    absl::SubstituteAndAppend(code,
                              "$0{\n"
                              "$0  const int p1 = d_id ^ 1;\n"
                              "$0  #pragma clang loop unroll(full)\n"
                              "$0  for (int i = 0; i < $1; ++i) {\n"
                              "$0    $2 pv = $3[p1][i * 32 + lane];\n"
                              "$0    $4[4 * i + 0] += pv.x;\n"
                              "$0    $4[4 * i + 1] += pv.y;\n"
                              "$0    $4[4 * i + 2] += pv.z;\n"
                              "$0    $4[4 * i + 3] += pv.w;\n"
                              "$0  }\n"
                              "$0}\n",
                              indent, num_vecs, vec_type, tg_base, cs_var);
  } else if (ctx.params.d_split == 4) {
    absl::SubstituteAndAppend(
        code,
        "$0{\n"
        "$0  const int p1 = d_id ^ 1;\n"
        "$0  const int p2 = d_id ^ 2;\n"
        "$0  const int p3 = d_id ^ 3;\n"
        "$0  #pragma clang loop unroll(full)\n"
        "$0  for (int i = 0; i < $1; ++i) {\n"
        "$0    $2 self_v = $2($4[4 * i + 0], $4[4 * i + 1], $4[4 * i + 2], "
        "$4[4 * i + 3]);\n"
        "$0    $2 pair0 = self_v + $3[p1][i * 32 + lane];\n"
        "$0    $2 pair1 = $3[p2][i * 32 + lane] + $3[p3][i * 32 + lane];\n"
        "$0    $2 acc = pair0 + pair1;\n"
        "$0    $4[4 * i + 0] = acc.x;\n"
        "$0    $4[4 * i + 1] = acc.y;\n"
        "$0    $4[4 * i + 2] = acc.z;\n"
        "$0    $4[4 * i + 3] = acc.w;\n"
        "$0  }\n"
        "$0}\n",
        indent, num_vecs, vec_type, tg_base, cs_var);
  } else {
    absl::SubstituteAndAppend(
        code,
        "$0{\n"
        "$0  const int p1 = d_id ^ 1;\n"
        "$0  const int p2 = d_id ^ 2;\n"
        "$0  const int p3 = d_id ^ 3;\n"
        "$0  const int p4 = d_id ^ 4;\n"
        "$0  const int p5 = d_id ^ 5;\n"
        "$0  const int p6 = d_id ^ 6;\n"
        "$0  const int p7 = d_id ^ 7;\n"
        "$0  #pragma clang loop unroll(full)\n"
        "$0  for (int i = 0; i < $1; ++i) {\n"
        "$0    $2 self_v = $2($4[4 * i + 0], $4[4 * i + 1], $4[4 * i + 2], "
        "$4[4 * i + 3]);\n"
        "$0    $2 q0 = (self_v + $3[p1][i * 32 + lane]) +\n"
        "$0            ($3[p2][i * 32 + lane] + $3[p3][i * 32 + lane]);\n"
        "$0    $2 q1 = ($3[p4][i * 32 + lane] + $3[p5][i * 32 + lane]) +\n"
        "$0            ($3[p6][i * 32 + lane] + $3[p7][i * 32 + lane]);\n"
        "$0    $2 acc = q0 + q1;\n"
        "$0    $4[4 * i + 0] = acc.x;\n"
        "$0    $4[4 * i + 1] = acc.y;\n"
        "$0    $4[4 * i + 2] = acc.z;\n"
        "$0    $4[4 * i + 3] = acc.w;\n"
        "$0  }\n"
        "$0}\n",
        indent, num_vecs, vec_type, tg_base, cs_var);
  }
  if (ctx.use_double_buf_cs) {
    absl::SubstituteAndAppend(code, "$0cs_buf ^= 1;\n", indent);
  }
}

void EmitMatMul0Block(const CodeGenContext& ctx, absl::string_view cs_var,
                      absl::string_view indent, std::string* code) {
  if (!ctx.k0_split_aligned) {
    absl::SubstituteAndAppend(
        code,
        "$0if (d_id * $1 >= $2) {\n"
        "$0  #pragma clang loop unroll(full)\n"
        "$0  for (uint16_t i = 0; i < $3; ++i) $4[i] = $5;\n"
        "$0}\n",
        indent, ctx.k0_steps_per_sg, ctx.num_k0_steps, ctx.num_cs_elems, cs_var,
        ctx.acc_zero);
  }
  const std::string inner_indent = absl::StrCat(indent, "  ");
  for (int ks = 0; ks < ctx.k0_steps_per_sg; ++ks) {
    if (!ctx.k0_split_aligned) {
      absl::SubstituteAndAppend(code, "$0if (d_id * $1 + $2 < $3) {\n", indent,
                                ctx.k0_steps_per_sg, ks, ctx.num_k0_steps);
    } else {
      absl::SubstituteAndAppend(code, "$0{\n", indent);
    }
    if (ctx.params.stage_q_in_tg) {
      for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
        for (int kt = 0; kt < ctx.params.k0_tiles; ++kt) {
          const int local_slot = mt * ctx.params.k0_tiles + kt;
          const int slot = ks * ctx.tg_q_slots_per_step + local_slot;
          absl::SubstituteAndAppend(code,
                                    "$0uint4 qv_$1 = tg_q[sg_id][$2][lane];\n",
                                    inner_indent, local_slot, slot);
        }
      }
      for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
        for (int kt = 0; kt < ctx.params.k0_tiles; ++kt) {
          const int local_slot = mt * ctx.params.k0_tiles + kt;
          absl::SubstituteAndAppend(
              code,
              "$0RegsToMatrix(a_q, $1, as_type<half4>(qv_$2.xy), "
              "as_type<half4>(qv_$2.zw));\n",
              inner_indent, local_slot * 8, local_slot);
        }
      }
    } else if (ctx.params.stream_q) {
      EmitLoadQStep(ctx, ks, "a_q", /*to_tg=*/false, inner_indent, code);
    }
    const int b0_step_off = ks * ctx.k0_frag_stride;
    for (int kt = 0; kt < ctx.params.k0_tiles; ++kt) {
      for (int nt = 0; nt < ctx.params.interm_tiles; ++nt) {
        const int idx = kt * ctx.params.interm_tiles + nt;
        absl::SubstituteAndAppend(code, "$0uint4 b0_$1 = b0_ptr[$2];\n",
                                  inner_indent, idx, b0_step_off + idx * 32);
      }
    }
    for (int kt = 0; kt < ctx.params.k0_tiles; ++kt) {
      for (int nt = 0; nt < ctx.params.interm_tiles; ++nt) {
        const int idx = kt * ctx.params.interm_tiles + nt;
        absl::SubstituteAndAppend(
            code,
            "$0RegsToMatrix(b0, $1, as_type<half4>(b0_$2.xy), "
            "as_type<half4>(b0_$2.zw));\n",
            inner_indent, idx * 8, idx);
      }
    }
    const std::string a_var =
        ctx.single_aq_reg ? "a_q" : absl::StrCat("a_q_", ks);
    const absl::string_view op_var = ks == 0 ? "op0_first" : "op0_acc";
    absl::SubstituteAndAppend(code, "$0$1.run($2, b0, $3);\n$4}\n",
                              inner_indent, op_var, a_var, cs_var, indent);
  }
  absl::SubstituteAndAppend(code, "$0b0_ptr += $1;\n", indent,
                            ctx.b0_interm_stride);
  if (ctx.params.d_split > 1) {
    EmitDSplitReduceCs(ctx, cs_var, indent, code);
  }
}

void EmitMatMul1Block(const CodeGenContext& ctx, absl::string_view ap_var,
                      absl::string_view indent, std::string* code) {
  const std::string inner_indent = absl::StrCat(indent, "  ");
  for (int ns = 0; ns < ctx.n1_steps_per_sg; ++ns) {
    if (!ctx.n1_split_aligned) {
      absl::SubstituteAndAppend(code, "$0if (d_id * $1 + $2 < $3) {\n", indent,
                                ctx.n1_steps_per_sg, ns, ctx.num_n1_steps);
    } else {
      absl::SubstituteAndAppend(code, "$0{\n", indent);
    }
    const int b1_step_off = ns * ctx.n1_frag_stride;
    for (int kt1 = 0; kt1 < ctx.params.interm_tiles; ++kt1) {
      for (int nt1 = 0; nt1 < ctx.params.n1_tiles; ++nt1) {
        const int idx = kt1 * ctx.params.n1_tiles + nt1;
        absl::SubstituteAndAppend(code, "$0uint4 b1_$1 = b1_ptr[$2];\n",
                                  inner_indent, idx, b1_step_off + idx * 32);
      }
    }
    for (int kt1 = 0; kt1 < ctx.params.interm_tiles; ++kt1) {
      for (int nt1 = 0; nt1 < ctx.params.n1_tiles; ++nt1) {
        const int idx = kt1 * ctx.params.n1_tiles + nt1;
        absl::SubstituteAndAppend(
            code,
            "$0RegsToMatrix(b1, $1, as_type<half4>(b1_$2.xy), "
            "as_type<half4>(b1_$2.zw));\n",
            inner_indent, idx * 8, idx);
      }
    }
    absl::SubstituteAndAppend(code, "$0op1.run($1, b1, c_out_$2);\n$3}\n",
                              inner_indent, ap_var, ns, indent);
  }
  absl::SubstituteAndAppend(code, "$0b1_ptr += $1;\n", indent,
                            ctx.b1_interm_stride);
}

void EmitSoftmaxAndPackPBlocks(const CodeGenContext& ctx, int num_blocks,
                               absl::string_view interm_step_expr,
                               absl::string_view indent, std::string* code) {
  if (!ctx.params.softmax) {
    for (int blk = 0; blk < num_blocks; ++blk) {
      const std::string cs_var = absl::StrCat("c_s_", blk);
      const std::string ap_var = absl::StrCat("a_p_", blk);
      for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
        for (int nt = 0; nt < ctx.params.interm_tiles; ++nt) {
          const int c_tile = (mt * ctx.params.interm_tiles + nt) * 8;
          absl::SubstituteAndAppend(code,
                                    R"($0{
$0  half4 pm0 = half4(half($1[$2]), half($1[$3]), half($1[$4]), half($1[$5]));
$0  half4 po0 = simd_shuffle_xor(pm0, 8);
$0  half4 pd0 = (slice_sub_id & 2)
$0      ? half4(po0.z, pm0.z, po0.w, pm0.w)
$0      : half4(pm0.x, po0.x, pm0.y, po0.y);
$0  half4 pm1 = half4(half($1[$6]), half($1[$7]), half($1[$8]), half($1[$9]));
$0  half4 po1 = simd_shuffle_xor(pm1, 8);
$0  half4 pd1 = (slice_sub_id & 2)
$0      ? half4(po1.z, pm1.z, po1.w, pm1.w)
$0      : half4(pm1.x, po1.x, pm1.y, po1.y);
)",
                                    indent, cs_var, c_tile + 0, c_tile + 1,
                                    c_tile + 2, c_tile + 3, c_tile + 4,
                                    c_tile + 5, c_tile + 6, c_tile + 7);
          absl::SubstituteAndAppend(
              code, "$0  RegsToMatrix($1, $2, pd0, pd1);\n$0}\n", indent,
              ap_var, c_tile);
        }
      }
    }
    return;
  }

  // Tail mask on `interm_ch` when `interm_ch % sg_interm != 0`.
  if (ctx.need_interm_tail_mask) {
    const absl::string_view mask_val =
        ctx.params.f32_accum ? "-1e30f" : "half(-65000.0h)";
    for (int blk = 0; blk < num_blocks; ++blk) {
      const std::string cs_var = absl::StrCat("c_s_", blk);
      absl::SubstituteAndAppend(
          code,
          "$0{\n"
          "$0  const int interm_base = (($1) + $2) * $3;\n"
          "$0  if (interm_base + $3 > args.interm_ch) {\n",
          indent, interm_step_expr, blk, ctx.sg_interm);
      for (int nt = 0; nt < ctx.params.interm_tiles; ++nt) {
        for (int j = 0; j < 4; ++j) {
          const int col_off = nt * 16 + 2 * j;
          absl::SubstituteAndAppend(code,
                                    "$0    if (interm_base + col_lane_off + $1 "
                                    ">= args.interm_ch) {\n",
                                    indent, col_off);
          for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
            const int c_tile = (mt * ctx.params.interm_tiles + nt) * 8;
            absl::SubstituteAndAppend(code,
                                      "$0      $1[$2] = $4;\n"
                                      "$0      $1[$3] = $4;\n",
                                      indent, cs_var, c_tile + j,
                                      c_tile + 4 + j, mask_val);
          }
          absl::SubstituteAndAppend(code, "$0    }\n", indent);
        }
      }
      absl::SubstituteAndAppend(code, "$0  }\n$0}\n", indent);
    }
  }

  const absl::string_view max_t = ctx.use_f16_max ? "half" : "float";
  const absl::string_view max_t4 = ctx.use_f16_max ? "half4" : "float4";
  const absl::string_view p_t4 = ctx.use_f16_exp2 ? "half4" : "float4";

  for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
    for (int sub = 0; sub < 2; ++sub) {
      const int r = mt * 2 + sub;
      absl::SubstituteAndAppend(code, "$0{  // softmax row $1\n", indent, r);

      // Load all blocks for row `r` and compute combined local max.
      const int total_vecs = num_blocks * ctx.params.interm_tiles;
      for (int blk = 0; blk < num_blocks; ++blk) {
        const std::string cs_var = absl::StrCat("c_s_", blk);
        for (int nt = 0; nt < ctx.params.interm_tiles; ++nt) {
          const int vid = blk * ctx.params.interm_tiles + nt;
          const int c_base = (mt * ctx.params.interm_tiles + nt) * 8 + sub * 4;
          absl::SubstituteAndAppend(
              code,
              "$0  $1 s$2 = $1($3($4[$5]), $3($4[$6]), $3($4[$7]), "
              "$3($4[$8]));\n",
              indent, max_t4, vid, max_t, cs_var, c_base + 0, c_base + 1,
              c_base + 2, c_base + 3);
        }
      }
      if (total_vecs == 1) {
        absl::SubstituteAndAppend(
            code, "$0  $1 tile_max = max(max(s0.x, s0.y), max(s0.z, s0.w));\n",
            indent, max_t);
      } else {
        absl::SubstituteAndAppend(code, "$0  $1 mv = max(s0, s1);\n", indent,
                                  max_t4);
        for (int vid = 2; vid < total_vecs; ++vid) {
          absl::SubstituteAndAppend(code, "$0  mv = max(mv, s$1);\n", indent,
                                    vid);
        }
        absl::SubstituteAndAppend(
            code, "$0  $1 tile_max = max(max(mv.x, mv.y), max(mv.z, mv.w));\n",
            indent, max_t);
      }

      // 4-lane XOR max reduction across lanes sharing `fm`.
      absl::SubstituteAndAppend(
          code,
          "$0  tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));\n"
          "$0  tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));\n"
          "$0  const $1 old_max = row_max_$2;\n"
          "$0  const $1 new_max = max(old_max, tile_max);\n",
          indent, max_t, r);
      if (ctx.use_prescale_q) {
        absl::SubstituteAndAppend(
            code,
            "$0  const $1 scale = exp2(old_max - new_max);\n"
            "$0  row_max_$2 = new_max;\n",
            indent, max_t, r);
      } else if (ctx.use_f16_max) {
        // Compute `(old_max - new_max) * log2(e)` in float and clamp at -64 so
        // step-0 `half(-65000.0h)` cannot overflow `half` to `-inf` before fast
        // `exp2(half)`.
        absl::SubstituteAndAppend(
            code,
            "$0  const half scale = exp2(half(max((float(old_max) - "
            "float(new_max)) * 1.44269504f, -64.0f)));\n"
            "$0  row_max_$1 = new_max;\n",
            indent, r);
      } else {
        absl::SubstituteAndAppend(
            code,
            "$0  const float scale = exp2((old_max - new_max) * 1.44269504f);\n"
            "$0  row_max_$1 = new_max;\n"
            "$0  const float neg_max_log2 = -new_max * 1.44269504f;\n",
            indent, r);
      }

      // Compute `exp2` probabilities for all blocks.
      for (int vid = 0; vid < total_vecs; ++vid) {
        std::string arg_expr;
        if (ctx.use_prescale_q) {
          arg_expr = absl::Substitute("s$0 - new_max", vid);
        } else if (ctx.use_f16_max) {
          // Compute `(s - new_max) * log2(e)` in float and clamp at -64 so
          // masked `half(-65000.0h)` scores and `-new_max * log2(e)` never
          // overflow `half` to `±inf` or produce `NaN` in fast `exp2(half4)`.
          arg_expr = absl::Substitute(
              "half4(max((float4(s$0) - float(new_max)) * 1.44269504f, "
              "float4(-64.0f)))",
              vid);
        } else {
          arg_expr = absl::Substitute(
              "fma(s$0, float4(1.44269504f), float4(neg_max_log2))", vid);
        }
        if (ctx.use_f16_exp2 && !ctx.use_f16_max) {
          // Converting FP32 score delta to FP16 before fast `exp2(half4)`:
          // clamp below -64 so masked `-1e30f` stays finite in `half` and
          // evaluates to exact `0.0h` under fast math.
          if (ctx.need_interm_tail_mask) {
            arg_expr =
                absl::Substitute("half4(max($0, float4(-64.0f)))", arg_expr);
          } else {
            arg_expr = absl::Substitute("half4($0)", arg_expr);
          }
        }
        absl::SubstituteAndAppend(code, "$0  $1 p$2 = exp2($3);\n", indent,
                                  p_t4, vid, arg_expr);
      }

      // Sum probabilities in `p_t4`, then reduce across 4 lanes in `float`.
      if (total_vecs == 1) {
        absl::SubstituteAndAppend(
            code,
            "$0  float tile_sum = float((p0.x + p0.y) + (p0.z + p0.w));\n",
            indent);
      } else {
        absl::SubstituteAndAppend(code, "$0  $1 ps = p0 + p1;\n", indent, p_t4);
        for (int vid = 2; vid < total_vecs; ++vid) {
          absl::SubstituteAndAppend(code, "$0  ps += p$1;\n", indent, vid);
        }
        absl::SubstituteAndAppend(
            code,
            "$0  float tile_sum = float((ps.x + ps.y) + (ps.z + ps.w));\n",
            indent);
      }
      absl::SubstituteAndAppend(
          code,
          "$0  tile_sum += simd_shuffle_xor(tile_sum, 1);\n"
          "$0  tile_sum += simd_shuffle_xor(tile_sum, 8);\n"
          "$0  row_sum_$1 = fma(row_sum_$1, float(scale), tile_sum);\n",
          indent, r);

      // Rescale `c_out` accumulators once for all `num_blocks` blocks.
      const std::string scale_acc_decl =
          ctx.params.f32_accum ? "const float scale_acc = float(scale);"
                               : "const half scale_acc = half(scale);";
      if (ctx.params.skip_rescale_if_unchanged) {
        absl::SubstituteAndAppend(
            code, "$0  if (simd_any(new_max > old_max)) {\n$0    $1\n", indent,
            scale_acc_decl);
      } else {
        absl::SubstituteAndAppend(code, "$0  $1\n", indent, scale_acc_decl);
      }
      const std::string rs_indent = ctx.params.skip_rescale_if_unchanged
                                        ? absl::StrCat(indent, "    ")
                                        : absl::StrCat(indent, "  ");
      for (int ns = 0; ns < ctx.n1_steps_per_sg; ++ns) {
        for (int nt1 = 0; nt1 < ctx.params.n1_tiles; ++nt1) {
          const int o_base = (mt * ctx.params.n1_tiles + nt1) * 8 + sub * 4;
          absl::SubstituteAndAppend(
              code,
              "$0c_out_$1[$2] *= scale_acc; c_out_$1[$3] *= scale_acc; "
              "c_out_$1[$4] *= scale_acc; c_out_$1[$5] *= scale_acc;\n",
              rs_indent, ns, o_base + 0, o_base + 1, o_base + 2, o_base + 3);
        }
      }
      if (ctx.params.skip_rescale_if_unchanged) {
        absl::SubstituteAndAppend(code, "$0  }\n", indent);
      }

      // 1-shuffle de-interleave `p` into `a_p_<blk>`.
      for (int blk = 0; blk < num_blocks; ++blk) {
        const std::string ap_var = absl::StrCat("a_p_", blk);
        for (int nt = 0; nt < ctx.params.interm_tiles; ++nt) {
          const int vid = blk * ctx.params.interm_tiles + nt;
          const int a_off = (mt * ctx.params.interm_tiles + nt) * 8 + sub * 4;
          const std::string pm_expr = ctx.use_f16_exp2
                                          ? absl::StrCat("p", vid)
                                          : absl::StrCat("half4(p", vid, ")");
          absl::SubstituteAndAppend(
              code,
              "$0  half4 pm$1 = $2;\n"
              "$0  half4 po$1 = simd_shuffle_xor(pm$1, 8);\n"
              "$0  half4 pd$1 = (slice_sub_id & 2)\n"
              "$0      ? half4(po$1.z, pm$1.z, po$1.w, pm$1.w)\n"
              "$0      : half4(pm$1.x, po$1.x, pm$1.y, po$1.y);\n"
              "$0  $3[$4] = pd$1.x; $3[$5] = pd$1.y; $3[$6] = pd$1.z; "
              "$3[$7] = pd$1.w;\n",
              indent, vid, pm_expr, ap_var, a_off + 0, a_off + 1, a_off + 2,
              a_off + 3);
        }
      }
      absl::SubstituteAndAppend(code, "$0}\n", indent);
    }
  }
}

std::string EmitIntermStepBody(const CodeGenContext& ctx, int num_blocks,
                               absl::string_view interm_step_expr,
                               absl::string_view indent) {
  std::string body;
  for (int blk = 0; blk < num_blocks; ++blk) {
    EmitMatMul0Block(ctx, absl::StrCat("c_s_", blk), indent, &body);
  }
  EmitSoftmaxAndPackPBlocks(ctx, num_blocks, interm_step_expr, indent, &body);
  for (int blk = 0; blk < num_blocks; ++blk) {
    EmitMatMul1Block(ctx, absl::StrCat("a_p_", blk), indent, &body);
  }
  return body;
}

void EmitEpilogue(const CodeGenContext& ctx, std::string* code) {
  if (ctx.params.d_split > 1) {
    absl::SubstituteAndAppend(code, "  const int n1_slice_base = d_id * $0;\n",
                              ctx.n1_steps_per_sg * ctx.params.n1_tiles * 4);
  }
  for (int ns = 0; ns < ctx.n1_steps_per_sg; ++ns) {
    for (int nt1 = 0; nt1 < ctx.params.n1_tiles; ++nt1) {
      const int slice_off = (ns * ctx.params.n1_tiles + nt1) * 4;
      if (ctx.params.d_split > 1) {
        absl::SubstituteAndAppend(
            code,
            "  const int dst_s_$0_$1 = n1_slice_base + $2 + "
            "out_slice_sub_id;\n",
            ns, nt1, slice_off);
      } else {
        absl::SubstituteAndAppend(
            code, "  const int dst_s_$0_$1 = $2 + out_slice_sub_id;\n", ns, nt1,
            slice_off);
      }
    }
  }

  for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
    for (int sub = 0; sub < 2; ++sub) {
      const int r = mt * 2 + sub;
      const int row_offset = mt * 16 + sub * 8;
      absl::SubstituteAndAppend(
          code,
          R"(  {
    const int m_r = m_base + $0;
    if (m_r < total_m) {
$1)",
          row_offset,
          EmitSpatialCoords(ctx.has_batch, "dst_tensor", "d", "m_r", "      "));
      if (ctx.params.softmax) {
        absl::SubstituteAndAppend(
            code, "      const float inv_sum = 1.0f / row_sum_$0;\n", r);
      }
      for (int ns = 0; ns < ctx.n1_steps_per_sg; ++ns) {
        for (int nt1 = 0; nt1 < ctx.params.n1_tiles; ++nt1) {
          const int c_base = (mt * ctx.params.n1_tiles + nt1) * 8 + sub * 4;
          std::string mine_expr;
          if (ctx.params.softmax) {
            mine_expr = absl::Substitute(
                "half4(float4(float(c_out_$0[$1]), float(c_out_$0[$2]), "
                "float(c_out_$0[$3]), float(c_out_$0[$4])) * inv_sum)",
                ns, c_base + 0, c_base + 1, c_base + 2, c_base + 3);
          } else {
            mine_expr = absl::Substitute(
                "half4(half(c_out_$0[$1]), half(c_out_$0[$2]), "
                "half(c_out_$0[$3]), half(c_out_$0[$4]))",
                ns, c_base + 0, c_base + 1, c_base + 2, c_base + 3);
          }
          // Run `simd_shuffle_xor` before the per-slice `dst_s < dst_slices`
          // guard so partner lanes `(lane, lane ^ 8)` are both active on
          // unaligned `dst_ch` boundaries.
          absl::SubstituteAndAppend(
              code,
              R"(      {
        half4 mine = $0;
        half4 other = simd_shuffle_xor(mine, 8);
        if (dst_s_$1_$2 < dst_slices) {
          half4 res = (slice_sub_id & 2)
              ? half4(other.z, mine.z, other.w, mine.w)
              : half4(mine.x, other.x, mine.y, other.y);
          args.dst_tensor.Write(res, $3);
        }
      }
)",
              mine_expr, ns, nt1,
              FormatCoordArgs(ctx.has_batch, "d",
                              absl::StrCat("dst_s_", ns, "_", nt1)));
        }
      }
      absl::StrAppend(code, "    }\n  }\n");
    }
  }
}

std::string GenerateCode(const ConvSoftmaxConvNax::KernelParams& params,
                         const TensorDescriptor& src_desc,
                         const TensorDescriptor& dst_desc, int src_ch,
                         int interm_ch, int dst_ch) {
  ABSL_CHECK(src_desc.GetDataType() == DataType::kFloat16);
  ABSL_CHECK(dst_desc.GetDataType() == DataType::kFloat16);
  ABSL_CHECK(!src_desc.HasAxis(Axis::kDepth));
  ABSL_CHECK(!dst_desc.HasAxis(Axis::kDepth));
  ABSL_CHECK_EQ(src_desc.HasAxis(Axis::kBatch), dst_desc.HasAxis(Axis::kBatch));
  ABSL_CHECK_GT(src_ch, 0);
  ABSL_CHECK_LE(src_ch, ConvSoftmaxConvNax::kMaxHeadDim);
  ABSL_CHECK_GT(dst_ch, 0);
  ABSL_CHECK_LE(dst_ch, ConvSoftmaxConvNax::kMaxHeadDim);
  ABSL_CHECK_GT(interm_ch, 0);
  ABSL_CHECK(params.m_tiles == 1 || params.m_tiles == 2);
  ABSL_CHECK(params.interm_tiles == 1 || params.interm_tiles == 2);
  ABSL_CHECK(params.k0_tiles == 1 || params.k0_tiles == 2);
  ABSL_CHECK(params.n1_tiles == 1 || params.n1_tiles == 2);
  ABSL_CHECK(params.m_tiles == 2 || params.interm_tiles == 2 ||
             params.k0_tiles == 2)
      << "Public MPP API requires at least one of (M, N, K) == 32 for MatMul 0";
  ABSL_CHECK(params.m_tiles == 2 || params.n1_tiles == 2 ||
             params.interm_tiles == 2)
      << "Public MPP API requires at least one of (M, N, K) == 32 for MatMul 1";
  ABSL_CHECK(params.d_split == 1 || params.d_split == 2 ||
             params.d_split == 4 || params.d_split == 8);
  ABSL_CHECK(!(params.stream_q && params.stage_q_in_tg))
      << "stream_q and stage_q_in_tg are mutually exclusive";
  ABSL_CHECK(params.softmax_blocks == 1 || params.softmax_blocks == 2);
  if (params.d_split > 1) {
    ABSL_CHECK_EQ(params.softmax_blocks, 1)
        << "softmax_blocks > 1 is only supported with d_split == 1";
  }
  ABSL_CHECK_GE(params.wg_m, 1);
  ABSL_CHECK_LE(32 * params.wg_m * params.d_split, 1024);
  ABSL_CHECK_GE(params.barrier_interm, 0);

  const int3& order = params.work_group_launch_order;
  bool seen[3] = {false, false, false};
  for (int i = 0; i < 3; ++i) {
    ABSL_CHECK_GE(order[i], 0);
    ABSL_CHECK_LT(order[i], 3);
    ABSL_CHECK(!seen[order[i]])
        << "work_group_launch_order must be a permutation of {0, 1, 2}";
    seen[order[i]] = true;
  }
  int3 launch_remap;
  launch_remap[order.x] = 0;
  launch_remap[order.y] = 1;
  launch_remap[order.z] = 2;

  const CodeGenContext ctx =
      MakeCodeGenContext(params, src_desc, dst_desc, src_ch, interm_ch, dst_ch);
  if (params.barrier_interm > 0) {
    ABSL_CHECK_EQ(
        params.barrier_interm % (ctx.sg_interm * ctx.eff_softmax_blocks), 0);
  }
  const int total_tg_bytes =
      ctx.tg_q_bytes + (ctx.use_double_buf_cs ? 2 : 1) * ctx.single_tg_cs_bytes;
  ABSL_CHECK_LE(total_tg_bytes, 32768)
      << "Threadgroup memory exceeds 32 KB limit: " << total_tg_bytes;

  const absl::string_view total_m_expr =
      ctx.has_batch ? "args.dst_tensor.Width() * args.dst_tensor.Batch()"
                    : "args.dst_tensor.Width()";
  const std::string wm_decl =
      params.d_split > 1
          ? absl::Substitute("  constexpr int wm = $0;\n", params.wg_m)
          : "  const int wm = ucl::GetGroupSize<0>() >> 5;\n";
  const int d_split_shift = (params.d_split == 8)   ? 3
                            : (params.d_split == 4) ? 2
                            : (params.d_split == 2) ? 1
                                                    : 0;
  const std::string sg_split_decl =
      params.d_split > 1 ? absl::Substitute(
                               "  const int sg_m_id = sg_id >> $0;\n"
                               "  const int d_id = sg_id & $1;\n",
                               d_split_shift, params.d_split - 1)
                         : "  const int sg_m_id = sg_id;\n";
  const std::string sg_early_exit =
      (params.d_split == 1 && params.barrier_interm == 0)
          ? "  if (m0 >= total_m) return;\n"
          : "";

  std::string code;
  absl::SubstituteAndAppend(
      &code,
      R"(#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
template <typename T, typename Vec4>
inline void RegsToMatrix(thread T& mat, int off, Vec4 p0, Vec4 p1) {
  mat[off + 0] = p0.x;
  mat[off + 1] = p0.y;
  mat[off + 2] = p0.z;
  mat[off + 3] = p0.w;
  mat[off + 4] = p1.x;
  mat[off + 5] = p1.y;
  mat[off + 6] = p1.z;
  mat[off + 7] = p1.w;
}
MAIN_FUNCTION($$0) {
  const int tid_m = ucl::GetGroupId<$5>();
  const int head_id = ucl::GetGroupId<$6>();
$0  const int bm = wm * $1;
  const int total_m = $2;
  const int src_slices = args.src_tensor.Slices();
  const int dst_slices = args.dst_tensor.Slices();
  if (tid_m * bm >= total_m) return;
  const int sg_id = ucl::GetSubGroupId();
$3  const int m0 = tid_m * bm + sg_m_id * $1;
$4  const int lane = ucl::GetSubGroupLocalId();
  const short quad_id = lane >> 2;
  const short fm = ((quad_id & 4) | ((lane >> 1) & 3));
  const short slice_sub_id = ((quad_id & 2) | (lane & 1));
  const short out_slice_sub_id = ((slice_sub_id & 1) << 1) | (slice_sub_id >> 1);
  const int m_base = m0 + fm;
)",
      wm_decl, ctx.sg_m, total_m_expr, sg_split_decl, sg_early_exit,
      launch_remap[0], launch_remap[2]);

  if (ctx.need_interm_tail_mask) {
    absl::StrAppend(&code,
                    "  const int col_lane_off = ((slice_sub_id & 1) << 3) | "
                    "(slice_sub_id >> 1);\n");
  }

  if (params.stage_q_in_tg) {
    absl::SubstituteAndAppend(&code, "  threadgroup uint4 tg_q[$0][$1][32];\n",
                              params.wg_m * params.d_split,
                              ctx.k0_steps_per_sg * ctx.tg_q_slots_per_step);
  }
  if (params.d_split > 1) {
    const absl::string_view tg_cs_type = params.f32_accum ? "float4" : "half4";
    const int tg_cs_vecs = ctx.num_cs_elems / 4;
    if (ctx.use_double_buf_cs) {
      absl::SubstituteAndAppend(&code,
                                "  threadgroup $0 tg_cs[2][$1][$2][$3];\n"
                                "  int cs_buf = 0;\n",
                                tg_cs_type, params.wg_m, params.d_split,
                                tg_cs_vecs * 32);
    } else {
      absl::SubstituteAndAppend(&code, "  threadgroup $0 tg_cs[$1][$2][$3];\n",
                                tg_cs_type, params.wg_m, params.d_split,
                                tg_cs_vecs * 32);
    }
  }

  // Weight pointers (`weights_0` and `weights_1`, `kCustomGroups` uint4).
  const std::string b0_d_off =
      params.d_split > 1
          ? absl::Substitute(" + size_t(d_id) * $0",
                             ctx.k0_steps_per_sg * ctx.k0_frag_stride)
          : "";
  const std::string b1_d_off =
      params.d_split > 1
          ? absl::Substitute(" + size_t(d_id) * $0",
                             ctx.n1_steps_per_sg * ctx.n1_frag_stride)
          : "";
  absl::SubstituteAndAppend(
      &code,
      R"(  const size_t b0_head_stride = size_t(args.num_interm_steps) * $0;
  const size_t b1_head_stride = size_t(args.num_interm_steps) * $1;
  const int b0_lane_off = (((fm >> 1) * 4 + slice_sub_id) * 2 + (fm & 1));
  const int b1_lane_off = (((fm >> 1) * 4 + out_slice_sub_id) * 2 + (fm & 1));
  const device uint4* b0_ptr =
      reinterpret_cast<const device uint4*>(args.weights_0.GetPtr()) +
      size_t(head_id) * b0_head_stride$2 + b0_lane_off;
  const device uint4* b1_ptr =
      reinterpret_cast<const device uint4*>(args.weights_1.GetPtr()) +
      size_t(head_id) * b1_head_stride$3 + b1_lane_off;
)",
      ctx.b0_interm_stride, ctx.b1_interm_stride, b0_d_off, b1_d_off);

  // MPP descriptors and cooperative tensors.
  absl::SubstituteAndAppend(
      &code,
      R"(  constexpr auto desc0_first = mpp::tensor_ops::matmul2d_descriptor(
      $0, $1, $2, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<desc0_first, metal::execution_simdgroup> op0_first;
)",
      ctx.sg_m, ctx.sg_interm, ctx.sg_k0);
  if (ctx.k0_steps_per_sg > 1) {
    absl::SubstituteAndAppend(
        &code,
        R"(  constexpr auto desc0_acc = mpp::tensor_ops::matmul2d_descriptor(
      $0, $1, $2, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc0_acc, metal::execution_simdgroup> op0_acc;
)",
        ctx.sg_m, ctx.sg_interm, ctx.sg_k0);
  }
  absl::SubstituteAndAppend(
      &code,
      R"(  constexpr auto desc1 = mpp::tensor_ops::matmul2d_descriptor(
      $0, $1, $2, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc1, metal::execution_simdgroup> op1;
)",
      ctx.sg_m, ctx.sg_n1, ctx.sg_interm);

  if (ctx.single_aq_reg) {
    absl::SubstituteAndAppend(
        &code,
        "  auto a_q = op0_first.get_left_input_cooperative_tensor<half, half, "
        "$0>();\n",
        ctx.acc_type);
  } else {
    for (int ks = 0; ks < ctx.k0_steps_per_sg; ++ks) {
      absl::SubstituteAndAppend(
          &code,
          "  auto a_q_$0 = op0_first.get_left_input_cooperative_tensor<half, "
          "half, $1>();\n",
          ks, ctx.acc_type);
    }
  }
  const absl::string_view a_q_ref = ctx.single_aq_reg ? "a_q" : "a_q_0";
  absl::SubstituteAndAppend(
      &code,
      "  auto b0 = op0_first.get_right_input_cooperative_tensor<half, half, "
      "$0>();\n",
      ctx.acc_type);
  for (int blk = 0; blk < ctx.eff_softmax_blocks; ++blk) {
    absl::SubstituteAndAppend(
        &code,
        R"(  auto c_s_$0 = op0_first.get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype($1)>,
      metal::remove_addrspace_t<decltype(b0)>, $2>();
)",
        blk, a_q_ref, ctx.acc_type);
  }
  for (int blk = 0; blk < ctx.eff_softmax_blocks; ++blk) {
    absl::SubstituteAndAppend(
        &code,
        "  auto a_p_$0 = op1.get_left_input_cooperative_tensor<half, half, "
        "$1>();\n",
        blk, ctx.acc_type);
  }
  absl::SubstituteAndAppend(
      &code,
      "  auto b1 = op1.get_right_input_cooperative_tensor<half, half, $0>();\n",
      ctx.acc_type);

  for (int ns = 0; ns < ctx.n1_steps_per_sg; ++ns) {
    absl::SubstituteAndAppend(
        &code,
        R"(  auto c_out_$0 = op1.get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_p_0)>,
      metal::remove_addrspace_t<decltype(b1)>, $1>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < $2; ++i) c_out_$0[i] = $3;
)",
        ns, ctx.acc_type, ctx.num_co_elems, ctx.acc_zero);
  }

  EmitSrcSetupAndResidentQ(ctx, &code);

  if (params.softmax) {
    const absl::string_view max_type = ctx.use_f16_max ? "half" : "float";
    const absl::string_view max_init =
        ctx.use_f16_max ? "half(-65000.0h)" : "-1e30f";
    for (int r = 0; r < ctx.num_rows; ++r) {
      absl::SubstituteAndAppend(&code,
                                "  $0 row_max_$1 = $2;\n"
                                "  float row_sum_$1 = 0.0f;\n",
                                max_type, r, max_init);
    }
  }

  // Hot `interm` loop.
  const int blk_stride = ctx.eff_softmax_blocks;
  const std::string unroll_pragma =
      params.unroll_interm > 1
          ? absl::Substitute("#pragma clang loop unroll_count($0)",
                             params.unroll_interm)
          : "#pragma clang loop unroll(disable)";
  const std::string main_end_expr = blk_stride == 2
                                        ? "(args.num_interm_steps & ~1)"
                                        : "args.num_interm_steps";
  if (params.barrier_interm > 0) {
    const int barrier_steps = params.barrier_interm / ctx.sg_interm;
    const std::string step_body =
        EmitIntermStepBody(ctx, blk_stride, "io + ii", "      ");
    absl::SubstituteAndAppend(&code,
                              R"(  const int main_interm_steps = $0;
  #pragma clang loop unroll(disable)
  for (int io = 0; io < main_interm_steps; io += $1) {
    threadgroup_barrier(mem_flags::mem_none);
    const int ii_end = min($1, main_interm_steps - io);
    $2
    for (int ii = 0; ii < ii_end; ii += $3) {
$4    }
  }
)",
                              main_end_expr, barrier_steps, unroll_pragma,
                              blk_stride, step_body);
  } else {
    const std::string step_body =
        EmitIntermStepBody(ctx, blk_stride, "is", "    ");
    absl::SubstituteAndAppend(&code,
                              R"(  const int main_interm_steps = $0;
  $1
  for (int is = 0; is < main_interm_steps; is += $2) {
$3  }
)",
                              main_end_expr, unroll_pragma, blk_stride,
                              step_body);
  }
  if (blk_stride == 2) {
    const std::string tail_body =
        EmitIntermStepBody(ctx, 1, "main_interm_steps", "    ");
    absl::SubstituteAndAppend(&code,
                              R"(  if (args.num_interm_steps & 1) {
$0  }
)",
                              tail_body);
  }

  EmitEpilogue(ctx, &code);
  absl::StrAppend(&code, "}\n");
  return code;
}

BufferDescriptor UploadWeightsToBuffer(
    const Tensor<OHWI, DataType::kFloat32>& weights,
    const WeightsDescription& weights_desc) {
  const int elements_count =
      GetTotalElementsCountForLayout(weights_desc, weights.shape);
  BufferDescriptor buffer_desc;
  buffer_desc.element_type = DataType::kUint32;
  buffer_desc.element_size = 4;
  buffer_desc.memory_type = MemoryType::kGlobal;
  buffer_desc.size = elements_count * SizeOf(weights_desc.type);
  buffer_desc.data.resize(buffer_desc.size);
  RearrangeWeights(weights, weights_desc, absl::MakeSpan(buffer_desc.data));
  return buffer_desc;
}

}  // namespace

int3 ConvSoftmaxConvNax::GetGridSize() const {
  const int total_m = dst_[0]->Width() * dst_[0]->Batch();
  const int sg_tiles_m = DivideRoundUp(total_m, kernel_params_.sg_m());
  return int3(sg_tiles_m * 32, kernel_params_.d_split, dst_[0]->Height());
}

std::vector<int3> ConvSoftmaxConvNax::GetPossibleKernelWorkGroups(
    TuningType tuning_type, const GpuInfo& gpu_info,
    const KernelInfo& kernel_info) const {
  if (kernel_params_.d_split > 1) {
    if (work_group_size_.x * work_group_size_.y >
        kernel_info.max_work_group_size) {
      return {};
    }
    return {work_group_size_};
  }
  int wm = kernel_params_.wg_m;
  if (!dst_.empty()) {
    const int total_m = dst_[0]->Width() * dst_[0]->Batch();
    const int sg_tiles_m =
        std::max(1, DivideRoundUp(total_m, kernel_params_.sg_m()));
    wm = std::min(wm, sg_tiles_m);
  }
  while (wm > 1 && 32 * wm > kernel_info.max_work_group_size) {
    wm /= 2;
  }
  return {int3(32 * wm, 1, 1)};
}

std::vector<WeightsDescription> ConvSoftmaxConvNax::GetWeightsDescriptions()
    const {
  return GetWeightsDescsForConvSoftmaxConvNax(kernel_params_);
}

ConvSoftmaxConvNax::KernelParams PickConvSoftmaxConvNaxParams(
    const GpuInfo& gpu_info, int src_ch, int interm_ch, int dst_ch,
    bool softmax, bool f32_accum) {
  ConvSoftmaxConvNax::KernelParams params;
  params.softmax = softmax;
  params.f32_accum = f32_accum;
  // `m_tiles = 1` (16 Q rows/simdgroup) halves persistent Q+O register usage,
  // avoiding spills across all head_dim <= 128 and increasing occupancy.
  params.m_tiles = 1;
  params.interm_tiles = 2;
  // Use 32-wide K0/N1 tiles whenever the padded 16-channel block count is even
  // (0% extra padding vs 16-wide); use 16-wide when odd (e.g. D=40, 48, 80,
  // 112) to avoid wasting an entire 16-channel tile.
  params.k0_tiles = (DivideRoundUp(src_ch, 16) % 2 == 0) ? 2 : 1;
  params.n1_tiles = (DivideRoundUp(dst_ch, 16) % 2 == 0) ? 2 : 1;
  params.d_split = 1;
  params.stream_q = false;
  params.softmax_blocks = 1;
  params.f16_softmax = softmax;
  params.prescale_q_log2 = softmax;

  // Higher-CU / Mac GPUs (M-series, >= 10 CUs) strongly prefer `wg_m = 4`
  // (higher TG parallelism across wide CU counts and smaller barrier sync
  // domain) with head-first launch order `(2, 0, 1)` (avoiding cross-CU
  // hot-slice contention; +2-22% on 40-core M5 Max and +5-29% on 12-core M6
  // across D=64/128, S=2048/4096).
  //
  // Mobile A-series GPUs (6-7 CUs, smaller SLC) prefer `(0, 1, 2)` so all CUs
  // share one head's K/V in SLC, with `wg_m = 8` + `barrier_interm = 512` for
  // long sequences (`interm_ch >= 2048`, +1.0-2.1 TFLOP/s on Apple A20 Pro and
  // +13-37% on Apple A19 Pro) and `wg_m = 4` without barriers for shorter
  // sequences.
  // Note: On Apple A19 Pro, lowering the `barrier_interm = 512` threshold to
  // `interm_ch >= 1024` (while keeping `wg_m = 4` at 1024) gave a +12.8%
  // stability win on `S=1024, D=64` (FP32 accum) and +4.7% on `S=1024, D=128`
  // (FP16 accum), with a slight (~3%) regression on `S=1024, D=128` (FP32
  // accum). Revisit if `interm_ch == 1024` becomes a priority shape.
  const bool is_wide_gpu =
      gpu_info.apple_info.IsMSeries() || gpu_info.GetComputeUnitsCount() >= 10;
  const int max_head_dim = std::max(src_ch, dst_ch);
  if (max_head_dim > 256) {
    // Head dims 257..512 split D across 4 simdgroups (`<= 128` ch/sg fits in
    // registers without spilling for both FP16 and FP32 accum). Cap `tg_cs` at
    // 16 KB/TG for Dynamic Caching occupancy:
    // - Standard (`wg_m = 2`, 8 sgs/TG): double-buffered `half4` (16 KB) for
    //   FP16 and single-buffered `float4` (16 KB) with hoisted reuse barrier
    //   for FP32 (+40-53% over `d_split = 8` on Apple A19/A20 Pro).
    // - Base M-series (`<= 16` CUs, narrower DRAM bus & SLC, e.g., M5/M6) on
    //   long-sequence FP16 (`interm_ch >= 2048`): `wg_m = 4` with
    //   single-buffered `half4` (16 KB) halves K/V DRAM traffic (+14-25% on
    //   12-core M6), whereas wide-bus M-series (M5 Max) and mobile GPUs prefer
    //   `wg_m = 2`.
    // - Enabling `skip_rescale_if_unchanged` saves 64-element `c_out` rescales
    //   (+7.0% on M5 Max, +7.1% on M6, +2.8-3.3% on A20 Pro for FP32 `D=512`).
    const bool use_wg4_narrow_m_series =
        is_wide_gpu && gpu_info.GetComputeUnitsCount() <= 16 && !f32_accum &&
        interm_ch >= 2048;
    params.d_split = 4;
    params.wg_m = use_wg4_narrow_m_series ? 4 : 2;
    params.double_buffer_d_split = !f32_accum && !use_wg4_narrow_m_series;
    params.skip_rescale_if_unchanged = softmax;
    params.barrier_interm = 0;
    if (is_wide_gpu) {
      params.work_group_launch_order = int3(2, 0, 1);
    }
  } else if (max_head_dim > 128) {
    // Head dims 129..256 split D across 2 simdgroups (`<= 128` ch/sg) for both
    // FP16 and FP32 accum, capping `tg_cs` at <= 16 KB/TG (double-buffered for
    // FP16, single-buffered for FP32). Enabling `skip_rescale_if_unchanged`
    // avoids redundant 64-element `c_out` rescales (+2-6% on Apple A19 Pro).
    params.d_split = 2;
    params.wg_m = is_wide_gpu ? 2 : ((!f32_accum || interm_ch >= 4096) ? 4 : 2);
    params.double_buffer_d_split = !f32_accum;
    params.skip_rescale_if_unchanged = softmax;
    params.barrier_interm = 0;
    if (is_wide_gpu) {
      params.work_group_launch_order = int3(2, 0, 1);
    }
  } else if (is_wide_gpu) {
    params.wg_m = 4;
    params.barrier_interm = (interm_ch >= 2048) ? 512 : 0;
    params.work_group_launch_order = int3(2, 0, 1);
  } else if (interm_ch >= 2048) {
    params.wg_m = 8;
    params.barrier_interm = 512;
  } else {
    params.wg_m = 4;
    params.barrier_interm = 0;
  }
  return params;
}

std::vector<WeightsDescription> GetWeightsDescsForConvSoftmaxConvNax(
    const ConvSoftmaxConvNax::KernelParams& kernel_params) {
  std::vector<WeightsDescription> result(2);
  {
    WeightsDescription& desc = result[0];
    desc.type = DataType::kFloat16;
    desc.layout = WeightsLayout::kCustomGroups;
    desc.group_sizes = {
        {Axis::kInputChannels, 4},
        {Axis::kOutputChannels, 4},
        {Axis::kInputChannels, 4},
        {Axis::kOutputChannels, 4},
        {Axis::kOutputChannels, kernel_params.interm_tiles},
        {Axis::kInputChannels, kernel_params.k0_tiles},
        {Axis::kInputChannels, 0},
        {Axis::kOutputChannels, 0},
        {Axis::kWidth, 0},
        {Axis::kHeight, 0},
    };
  }
  {
    WeightsDescription& desc = result[1];
    desc.type = DataType::kFloat16;
    desc.layout = WeightsLayout::kCustomGroups;
    desc.group_sizes = {
        {Axis::kInputChannels, 4},
        {Axis::kOutputChannels, 4},
        {Axis::kInputChannels, 4},
        {Axis::kOutputChannels, 4},
        {Axis::kOutputChannels, kernel_params.n1_tiles},
        {Axis::kInputChannels, kernel_params.interm_tiles},
        {Axis::kOutputChannels, 0},
        {Axis::kInputChannels, 0},
        {Axis::kWidth, 0},
        {Axis::kHeight, 0},
    };
  }
  return result;
}

std::vector<WeightsDescription> GetWeightsDescsForConvSoftmaxConvNax(
    const GpuInfo& gpu_info, int src_ch, int interm_ch, int dst_ch,
    bool softmax, bool f32_accum) {
  return GetWeightsDescsForConvSoftmaxConvNax(PickConvSoftmaxConvNaxParams(
      gpu_info, src_ch, interm_ch, dst_ch, softmax, f32_accum));
}

bool IsConvSoftmaxConvNaxSupported(const GpuInfo& gpu_info,
                                   const OperationDef& definition,
                                   CalculationsPrecision precision, int src_ch,
                                   int interm_ch, int dst_ch) {
  if (!gpu_info.SupportsAppleWaveMatrix16x16x16() ||
      gpu_info.metal_info.has_bugs_with_mpp) {
    return false;
  }
  if (precision != CalculationsPrecision::kF16 &&
      precision != CalculationsPrecision::kF32F16) {
    return false;
  }
  if (definition.src_tensors.empty() || definition.dst_tensors.empty()) {
    return false;
  }
  const TensorDescriptor& src_desc = definition.src_tensors[0];
  const TensorDescriptor& dst_desc = definition.dst_tensors[0];
  return src_desc.GetDataType() == DataType::kFloat16 &&
         dst_desc.GetDataType() == DataType::kFloat16 &&
         !src_desc.HasAxis(Axis::kDepth) && !dst_desc.HasAxis(Axis::kDepth) &&
         src_desc.HasAxis(Axis::kBatch) == dst_desc.HasAxis(Axis::kBatch) &&
         src_ch > 0 && src_ch <= ConvSoftmaxConvNax::kMaxHeadDim &&
         dst_ch > 0 && dst_ch <= ConvSoftmaxConvNax::kMaxHeadDim &&
         interm_ch > 0;
}

ConvSoftmaxConvNax CreateConvSoftmaxConvNax(
    const GpuInfo& gpu_info, const OperationDef& definition,
    const ConvSoftmaxConvNax::WeightsDesc& weights_desc, bool softmax,
    bool f32_accum) {
  int src_ch, interm_ch, dst_ch;
  if (weights_desc.constant) {
    ABSL_CHECK(weights_desc.weights0 != nullptr);
    ABSL_CHECK(weights_desc.weights1 != nullptr);
    src_ch = weights_desc.weights0->shape.i;
    interm_ch = weights_desc.weights0->shape.o;
    dst_ch = weights_desc.weights1->shape.o;
  } else {
    src_ch = weights_desc.src_ch;
    interm_ch = weights_desc.interm_ch;
    dst_ch = weights_desc.dst_ch;
  }
  const ConvSoftmaxConvNax::KernelParams params = PickConvSoftmaxConvNaxParams(
      gpu_info, src_ch, interm_ch, dst_ch, softmax, f32_accum);
  return CreateConvSoftmaxConvNax(gpu_info, definition, weights_desc, params);
}

ConvSoftmaxConvNax CreateConvSoftmaxConvNax(
    const GpuInfo& gpu_info, const OperationDef& definition,
    const ConvSoftmaxConvNax::WeightsDesc& weights_desc,
    const ConvSoftmaxConvNax::KernelParams& kernel_params) {
  int src_ch, interm_ch, dst_ch;
  if (weights_desc.constant) {
    ABSL_CHECK(weights_desc.weights0 != nullptr);
    ABSL_CHECK(weights_desc.weights1 != nullptr);
    src_ch = weights_desc.weights0->shape.i;
    interm_ch = weights_desc.weights0->shape.o;
    dst_ch = weights_desc.weights1->shape.o;
    ABSL_CHECK_EQ(weights_desc.weights1->shape.i, interm_ch);
  } else {
    src_ch = weights_desc.src_ch;
    interm_ch = weights_desc.interm_ch;
    dst_ch = weights_desc.dst_ch;
  }

  ConvSoftmaxConvNax result(kernel_params);
  result.args_.AddInt("interm_ch", interm_ch);
  result.args_.AddInt("num_interm_steps",
                      DivideRoundUp(interm_ch, kernel_params.sg_interm()));

  result.work_group_size_ =
      int3(32 * kernel_params.wg_m, kernel_params.d_split, 1);
  result.work_group_launch_order_ = kernel_params.work_group_launch_order;

  result.AddSrcTensor("src_tensor", definition.src_tensors[0]);
  if (weights_desc.constant) {
    const std::vector<WeightsDescription> descs =
        GetWeightsDescsForConvSoftmaxConvNax(kernel_params);
    result.args_.AddObject(
        "weights_0", std::make_unique<BufferDescriptor>(UploadWeightsToBuffer(
                         *weights_desc.weights0, descs[0])));
    result.args_.AddObject(
        "weights_1", std::make_unique<BufferDescriptor>(UploadWeightsToBuffer(
                         *weights_desc.weights1, descs[1])));
  } else {
    BufferDescriptor buffer_desc;
    buffer_desc.element_type = DataType::kUint32;
    buffer_desc.element_size = 4;
    buffer_desc.memory_type = MemoryType::kGlobal;
    result.AddSrcBuffer("weights_0", buffer_desc);
    result.AddSrcBuffer("weights_1", buffer_desc);
  }
  result.AddDstTensor("dst_tensor", definition.dst_tensors[0]);

  result.code_ =
      GenerateCode(kernel_params, definition.src_tensors[0],
                   definition.dst_tensors[0], src_ch, interm_ch, dst_ch);
  return result;
}

}  // namespace ml_drift
