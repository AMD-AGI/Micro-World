// Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
// Minimal hipBLASLt solution-pinned GEMM for nn.Linear: y[M,N] = act(x[M,K] @ W[N,K]^T + b[N]).
// Solutions (algo index + split-K) are chosen offline and frozen; at runtime a call
// only does setProblem/initialize/run (host-side arg packing, no syncs, no allocations),
// so it is HIP-graph capturable.
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

#define HBL_CHECK(x)                                                              \
  do {                                                                            \
    hipblasStatus_t _s = (x);                                                     \
    TORCH_CHECK(_s == HIPBLAS_STATUS_SUCCESS, "hipblaslt error ", int(_s), " at ", \
                __FILE__, ":", __LINE__);                                         \
  } while (0)

namespace {
hipblasLtHandle_t g_handle = nullptr;
float g_alpha = 1.0f, g_beta = 0.0f;

hipblasLtHandle_t handle() {
  if (!g_handle) HBL_CHECK(hipblasLtCreate(&g_handle));
  return g_handle;
}

struct Plan {
  std::unique_ptr<hipblaslt_ext::Gemm> gemm;
  hipblasLtMatmulAlgo_t algo;
  hipblaslt_ext::GemmTuning tuning;
  size_t ws = 0;
};
// key: (algo_index, splitk, m, n, k, gelu)
using Key = std::tuple<int, int, int64_t, int64_t, int64_t, bool, bool>;
std::map<Key, std::unique_ptr<Plan>> g_plans;

std::unique_ptr<hipblaslt_ext::Gemm> make_gemm(bool wt) {
  return std::make_unique<hipblaslt_ext::Gemm>(handle(), wt ? HIPBLAS_OP_N : HIPBLAS_OP_T,
                                               HIPBLAS_OP_N, HIP_R_16BF,
                                               HIP_R_16BF, HIP_R_16BF, HIP_R_16BF,
                                               HIPBLAS_COMPUTE_32F);
}

void set_problem(hipblaslt_ext::Gemm& g, const at::Tensor& x, const at::Tensor& w,
                 const c10::optional<at::Tensor>& bias, at::Tensor& out, bool gelu, bool wt) {
  const int64_t M = x.size(0), K = x.size(1), N = wt ? w.size(1) : w.size(0);
  hipblaslt_ext::GemmEpilogue ep;
  if (bias.has_value()) {
    ep.setMode(gelu ? HIPBLASLT_EPILOGUE_GELU_BIAS : HIPBLASLT_EPILOGUE_BIAS);
    ep.setBiasDataType(HIP_R_16BF);
  } else {
    ep.setMode(gelu ? HIPBLASLT_EPILOGUE_GELU : HIPBLASLT_EPILOGUE_DEFAULT);
  }
  hipblaslt_ext::GemmInputs in;
  in.setA(w.data_ptr());
  in.setB(x.data_ptr());
  in.setC(out.data_ptr());
  in.setD(out.data_ptr());
  in.setAlpha(&g_alpha);
  in.setBeta(&g_beta);
  if (bias.has_value()) in.setBias(bias->data_ptr());
  // column-major view: D[N,M] = W^T(op T on [K,N]) * x(op N on [K,M])
  HBL_CHECK(g.setProblem(N, M, K, 1, ep, in));
}

void check_args(const at::Tensor& x, const at::Tensor& w, const c10::optional<at::Tensor>& bias,
                const at::Tensor& out, bool wt) {
  const int64_t N = wt ? w.size(1) : w.size(0), K = wt ? w.size(0) : w.size(1);
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && out.dim() == 2);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 &&
              out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous());
  TORCH_CHECK(x.size(1) == K && out.size(0) == x.size(0) && out.size(1) == N);
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == at::kBFloat16 && bias->is_contiguous() &&
                bias->numel() == N);
  }
}
}  // namespace

// Enumerate every solution x split-K for this problem and time it. Returns rows of
// (algo_index, splitk, us, workspace_bytes, kernel_name).
std::vector<std::tuple<int, int, double, int64_t, std::string>> sweep(
    at::Tensor x, at::Tensor w, c10::optional<at::Tensor> bias, at::Tensor out, bool gelu,
    std::vector<int64_t> splitks, at::Tensor workspace, int64_t iters, bool wt) {
  check_args(x, w, bias, out, wt);
  std::vector<hipblasLtMatmulHeuristicResult_t> all;
  HBL_CHECK(hipblaslt_ext::getAllAlgos(handle(), hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                       wt ? HIPBLAS_OP_N : HIPBLAS_OP_T, HIPBLAS_OP_N,
                                       HIP_R_16BF, HIP_R_16BF,
                                       HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F, all));
  auto stream = c10::hip::getCurrentHIPStream().stream();
  std::vector<std::tuple<int, int, double, int64_t, std::string>> rows;
  hipEvent_t e0, e1;
  hipEventCreate(&e0);
  hipEventCreate(&e1);
  auto g = make_gemm(wt);
  set_problem(*g, x, w, bias, out, gelu, wt);
  const size_t ws_cap = workspace.numel() * workspace.element_size();
  for (auto& r : all) {
    for (auto sk : splitks) {
      hipblaslt_ext::GemmTuning t;
      t.setSplitK((uint16_t)sk);
      size_t ws = ws_cap;  // in: max workspace allowed, out: workspace required
      if (g->isAlgoSupported(r.algo, t, ws) != HIPBLAS_STATUS_SUCCESS) continue;
      if (ws > ws_cap) continue;
      if (g->initialize(r.algo, t, workspace.data_ptr(), false, stream) != HIPBLAS_STATUS_SUCCESS)
        continue;
      for (int i = 0; i < 3; ++i) g->run(stream);
      hipEventRecord(e0, stream);
      for (int i = 0; i < iters; ++i) g->run(stream);
      hipEventRecord(e1, stream);
      hipEventSynchronize(e1);
      float ms = 0.f;
      hipEventElapsedTime(&ms, e0, e1);
      rows.emplace_back(hipblaslt_ext::getIndexFromAlgo(r.algo), (int)sk, ms * 1000.0 / iters,
                        (int64_t)ws, hipblaslt_ext::getKernelNameFromAlgo(handle(), r.algo));
    }
  }
  hipEventDestroy(e0);
  hipEventDestroy(e1);
  return rows;
}

// Resolve (algo_index, splitk) for this shape once. Returns required workspace bytes,
// or -1 when the index does not resolve / is not supported (caller falls back).
int64_t prepare(at::Tensor x, at::Tensor w, c10::optional<at::Tensor> bias, at::Tensor out,
                bool gelu, int64_t algo_index, int64_t splitk, int64_t max_ws, bool wt) {
  check_args(x, w, bias, out, wt);
  Key key{(int)algo_index, (int)splitk, x.size(0), out.size(1), x.size(1), gelu, wt};
  auto it = g_plans.find(key);
  if (it != g_plans.end()) return (int64_t)it->second->ws;
  std::vector<int> idx{(int)algo_index};
  std::vector<hipblasLtMatmulHeuristicResult_t> res;
  if (hipblaslt_ext::getAlgosFromIndex(handle(), idx, res) != HIPBLAS_STATUS_SUCCESS || res.empty())
    return -1;
  auto p = std::make_unique<Plan>();
  p->gemm = make_gemm(wt);
  p->algo = res[0].algo;
  p->tuning.setSplitK((uint16_t)splitk);
  set_problem(*p->gemm, x, w, bias, out, gelu, wt);
  size_t ws = (size_t)max_ws;  // in: max workspace allowed, out: workspace required
  if (p->gemm->isAlgoSupported(p->algo, p->tuning, ws) != HIPBLAS_STATUS_SUCCESS) return -1;
  p->ws = ws;
  g_plans.emplace(key, std::move(p));
  return (int64_t)ws;
}

// Run a prepared plan on the current stream. No allocation, no sync: capturable.
void run(at::Tensor x, at::Tensor w, c10::optional<at::Tensor> bias, at::Tensor out, bool gelu,
         int64_t algo_index, int64_t splitk, at::Tensor workspace, bool wt) {
  Key key{(int)algo_index, (int)splitk, x.size(0), out.size(1), x.size(1), gelu, wt};
  auto it = g_plans.find(key);
  TORCH_CHECK(it != g_plans.end(), "mw_hipblaslt: plan not prepared");
  Plan& p = *it->second;
  TORCH_CHECK((size_t)(workspace.numel() * workspace.element_size()) >= p.ws);
  auto stream = c10::hip::getCurrentHIPStream().stream();
  set_problem(*p.gemm, x, w, bias, out, gelu, wt);
  HBL_CHECK(p.gemm->initialize(p.algo, p.tuning, workspace.data_ptr(), false, stream));
  HBL_CHECK(p.gemm->run(stream));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sweep", &sweep);
  m.def("prepare", &prepare);
  m.def("run", &run);
}
