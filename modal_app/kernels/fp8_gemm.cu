// FP8 (e4m3) x FP8 -> BF16 GEMM with a chosen tile shape, for sm_120.
// D[m,n] = alpha * A[m,k] * B[n,k]^T. vLLM's kernels are tuned for larger M;
// the Cosmos3 DiT runs M = 390-400, where 128x128 tiles leave most SMs idle.
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

#ifndef TILE_M
#define TILE_M 64
#endif
#ifndef TILE_N
#define TILE_N 128
#endif
#ifndef TILE_K
#define TILE_K 128
#endif
#ifndef CLUSTER_M
#define CLUSTER_M 1
#endif
#ifndef CLUSTER_N
#define CLUSTER_N 1
#endif

using ElementAB = cutlass::float_e4m3_t;
using ElementD = cutlass::bfloat16_t;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;
using TileShape = Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>;
using ClusterShape = Shape<Int<CLUSTER_M>, Int<CLUSTER_N>, _1>;
using Arch = cutlass::arch::Sm120;
using Op = cutlass::arch::OpClassTensorOp;

// 64-row tiles need ping-pong (two warp groups on alternate tiles); cooperative needs >= 128.
using Schedule = std::conditional_t<(TILE_M < 128), cutlass::gemm::KernelTmaWarpSpecializedPingpong,
                                    cutlass::gemm::collective::KernelScheduleAuto>;

using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Op, TileShape, ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, ElementD, LayoutD, 8, ElementD, LayoutD, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Op, ElementAB, LayoutA, 16, ElementAB, LayoutB, 16, float, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
    Schedule>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

// Returns 0 on success, a CUTLASS status otherwise.
extern "C" int fp8_gemm(void* d, const void* a, const void* b, int m, int n, int k, float alpha, void* stream) {
  auto shape = make_shape(m, n, k, 1);
  using StrideA = typename Kernel::StrideA;
  using StrideB = typename Kernel::StrideB;
  using StrideC = typename Kernel::StrideC;
  using StrideD = typename Kernel::StrideD;
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {reinterpret_cast<const ElementAB*>(a), cutlass::make_cute_packed_stride(StrideA{}, make_shape(m, k, 1)),
       reinterpret_cast<const ElementAB*>(b), cutlass::make_cute_packed_stride(StrideB{}, make_shape(n, k, 1))},
      {{alpha, 0.0f},
       nullptr, cutlass::make_cute_packed_stride(StrideC{}, make_shape(m, n, 1)),
       reinterpret_cast<ElementD*>(d), cutlass::make_cute_packed_stride(StrideD{}, make_shape(m, n, 1))}};
  Gemm gemm;
  if (gemm.get_workspace_size(args) != 0) return 100;
  auto s = gemm.can_implement(args);
  if (s != cutlass::Status::kSuccess) return 200 + static_cast<int>(s);
  s = gemm.initialize(args, nullptr, static_cast<cudaStream_t>(stream));
  if (s != cutlass::Status::kSuccess) return 300 + static_cast<int>(s);
  return static_cast<int>(gemm.run(static_cast<cudaStream_t>(stream)));
}

// Same product cut into `splits` slices along K, run as one batch so short GEMMs
// fill every SM. d is [splits, m, n]; the caller sums over the first dimension.
extern "C" int fp8_gemm_ksplit(void* d, const void* a, const void* b, int m, int n, int k, int splits, float alpha, void* stream) {
  if (splits < 1 || k % splits || (k / splits) % 16) return 101;
  const int ks = k / splits;
  using StrideA = typename Kernel::StrideA;
  using StrideB = typename Kernel::StrideB;
  using StrideC = typename Kernel::StrideC;
  using StrideD = typename Kernel::StrideD;
  StrideA sa = cutlass::make_cute_packed_stride(StrideA{}, make_shape(m, k, splits));
  StrideB sb = cutlass::make_cute_packed_stride(StrideB{}, make_shape(n, k, splits));
  get<2>(sa) = ks;  // slices sit side by side inside each row
  get<2>(sb) = ks;
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kBatched,
      {m, n, ks, splits},
      {reinterpret_cast<const ElementAB*>(a), sa, reinterpret_cast<const ElementAB*>(b), sb},
      {{alpha, 0.0f},
       nullptr, cutlass::make_cute_packed_stride(StrideC{}, make_shape(m, n, splits)),
       reinterpret_cast<ElementD*>(d), cutlass::make_cute_packed_stride(StrideD{}, make_shape(m, n, splits))}};
  Gemm gemm;
  auto s = gemm.can_implement(args);
  if (s != cutlass::Status::kSuccess) return 200 + static_cast<int>(s);
  s = gemm.initialize(args, nullptr, static_cast<cudaStream_t>(stream));
  if (s != cutlass::Status::kSuccess) return 300 + static_cast<int>(s);
  return static_cast<int>(gemm.run(static_cast<cudaStream_t>(stream)));
}
