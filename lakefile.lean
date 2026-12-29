import Lake
open Lake DSL
open System (FilePath)

package «lean-infer» where
  version := v!"0.1.0"
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

require «lean-sys» from git
  "https://github.com/Th0rgal/lean-sys.git" @ "077775ba387f1eeb2976cb8763b4633b8d5ce313"

require «lean-native» from git
  "https://github.com/Th0rgal/lean-native.git" @ "6a5159a4c3d9dae8f3fe15fe5afdb06c58863f23"

/-- Clean inference compiler & host runtime core (IR, declarative model plugins,
    static SRAM/DMA/VA-bank/O_DIRECT planner, specs, and TCB linter).
    Links zero proof modules and zero vendor-specific accelerator bloat by default. -/
@[default_target]
lean_lib «LeanInfer» where
  roots := #[`LeanInfer]
  globs := #[
    .one `LeanInfer,
    .one `LeanInfer.Spec,
    .submodules `LeanInfer.Contracts,
    .submodules `LeanInfer.IR,
    .submodules `LeanInfer.Targets,
    .submodules `LeanInfer.Planner,
    .submodules `LeanInfer.Pack,
    .submodules `LeanInfer.Models,
    .submodules `LeanInfer.Lint,
    .submodules `LeanInfer.Driver
  ]

/-- Opt-in Qualcomm Hexagon CDSP (v79 / v81) freestanding `LLVMAst` backend (`lake build LeanInferHexagon`). -/
lean_lib «LeanInferHexagon» where
  roots := #[`LeanInferHexagon]
  globs := #[.one `LeanInferHexagon, .submodules `LeanInfer.Hexagon]

/-- Opt-in ARM64 / host CPU executable reference backend & differential oracle (`lake build LeanInferCpu`). -/
lean_lib «LeanInferCpu» where
  roots := #[`LeanInferCpu]
  globs := #[.one `LeanInferCpu, .submodules `LeanInfer.Cpu]

/-- Opt-in Apple Metal 3.0 / Vulkan compute inference backend plugin hook (`lake build LeanInferMetal`). -/
lean_lib «LeanInferMetal» where
  roots := #[`LeanInferMetal]
  globs := #[.one `LeanInferMetal, .submodules `LeanInfer.Metal]

/-- Opt-in Apple ANE Linux `/dev/accel/accel*` backend plugin (`lake build LeanInferAne`). -/
lean_lib «LeanInferAne» where
  roots := #[`LeanInferAne]
  globs := #[.one `LeanInferAne, .submodules `LeanInfer.Ane]

/-- Opt-in NVIDIA CUDA PTX 8.0 inference backend plugin hook (`lake build LeanInferCuda`). -/
lean_lib «LeanInferCuda» where
  roots := #[`LeanInferCuda]
  globs := #[.one `LeanInferCuda, .submodules `LeanInfer.Cuda]

/-- Opt-in formal soundness proofs, two-sided mutants, and `#verify_lean_infer_axioms_all` gate (`lake build LeanInferProofs`). -/
lean_lib «LeanInferProofs» where
  roots := #[`LeanInferProofs]
  globs := #[.one `LeanInferProofs, .submodules `LeanInfer.Proofs]

/-- Opt-in whole-tree axiom audit: one root per executable closure (each `lean_exe` root defines
    `main`, so they cannot share one file) plus the backend libraries (`lake build LeanInferAudit`). -/
lean_lib «LeanInferAudit» where
  roots := #[`LeanInfer.Audit.Driver, `LeanInfer.Audit.Cpu, `LeanInfer.Audit.Hexagon, `LeanInfer.Audit.Packer,
    `LeanInfer.Audit.Host, `LeanInfer.Audit.Serve]
  globs := #[.submodules `LeanInfer.Audit]

/-- Opt-in Wave 2 offline packer (`BF16 + Hessian → .linfer`) with `safetensors` / importance-matrix
    readers, Hessian-aware group-64 quantization, and a memory-bounded container emitter
    (`lake build LeanInferPacker`). -/
lean_lib «LeanInferPacker» where
  roots := #[`LeanInfer.Packer]
  globs := #[.submodules `LeanInfer.Packer]

/-- Trusted host `O_DIRECT` shim (`c/linfer_host_shim.c`, locked in `TRUSTED.md`). -/
target linfer_host_shim_o pkg : FilePath := do
  let oFile := pkg.buildDir / "c" / "linfer_host_shim.o"
  let srcJob ← inputTextFile <| pkg.dir / "c" / "linfer_host_shim.c"
  let header ← inputTextFile <| pkg.dir / "c" / "linfer_bridge.h"
  let bCore ← inputTextFile <| pkg.dir / "c" / "linfer_backend.h"
  let bCpu ← inputTextFile <| pkg.dir / "c" / "linfer_backend_cpu.h"
  let bCdsp ← inputTextFile <| pkg.dir / "c" / "linfer_backend_cdsp.h"
  let bCuda ← inputTextFile <| pkg.dir / "c" / "linfer_backend_cuda.h"
  let bAmx ← inputTextFile <| pkg.dir / "c" / "linfer_backend_amx.h"
  let bAne ← inputTextFile <| pkg.dir / "c" / "linfer_backend_ane.h"
  let bGpu ← inputTextFile <| pkg.dir / "c" / "linfer_backend_gpu.h"
  let leanIncludeDir ← getLeanIncludeDir
  let src := ((((((srcJob.zipWith (fun src _ => src) header)
    |>.zipWith (fun src _ => src) bCore)
    |>.zipWith (fun src _ => src) bCpu)
    |>.zipWith (fun src _ => src) bCdsp)
    |>.zipWith (fun src _ => src) bCuda)
    |>.zipWith (fun src _ => src) bAmx)
    |>.zipWith (fun src _ => src) bAne
    |>.zipWith (fun src _ => src) bGpu
  let mut src := src
  let mut flags := #["-O3", "-pthread", "-fPIC", "-Wall", "-Wextra", "-Werror"]
  if (get_config? linferCuda) == some "1" then
    let gen := pkg.buildDir / "cuda"
    for file in #[pkg.dir / "cuda" / "driver.h", pkg.dir / "cuda" / "dispatch.h", pkg.dir / "cuda" / "moe.h", pkg.dir / "cuda" / "resident.h", pkg.dir / "cuda" / "share.h",
        pkg.dir / "cuda" / "mistral5_format.h", pkg.dir / "cuda" / "mistral5_cuda.h",
        gen / "linfer_resident_ptx.h", gen / "linfer_sm121a_ptx.h", gen / "linfer_mistral5_ptx.h", gen / "linfer_cuda_ptx.h"] do
      src := src.zipWith (fun src _ => src) (← inputTextFile file)
    flags := flags ++ #["-DLINFER_ENABLE_CUDA", "-I", gen.toString]
  if (get_config? linferVulkan) == some "1" then
    let gen := pkg.buildDir / "vulkan"
    for file in #[pkg.dir / "vulkan" / "guard.h", pkg.dir / "vulkan" / "pager.h", pkg.dir / "vulkan" / "resident.h", gen / "linfer_resident_spv.h"] do
      src := src.zipWith (fun src _ => src) (← inputTextFile file)
    flags := flags ++ #["-DLINFER_ENABLE_VULKAN", "-I", gen.toString]
  buildO oFile src #["-I", leanIncludeDir.toString] flags "cc"

extern_lib liblinfer_host_shim pkg := do
  let o ← linfer_host_shim_o.fetch
  buildStaticLib (pkg.staticLibDir / nameToStaticLib "linfer_host_shim") #[o]

/-- Opt-in host runtime: `O_DIRECT` Engram row reader and async prefetcher (`lake build LeanInferHost`). -/
lean_lib «LeanInferHost» where
  roots := #[`LeanInferHost]
  globs := #[.one `LeanInferHost, .submodules `LeanInfer.Host]
  moreLinkArgs := #["-ldl", "-pthread"]

@[default_target]
lean_exe «linfer» where
  root := `LeanInfer.Driver.Main
  supportInterpreter := false

lean_exe «linfer-hexagon-emit» where
  root := `LeanInfer.Hexagon.EmitCli
  supportInterpreter := false

lean_exe «linfer-cpu-test» where
  root := `LeanInfer.Cpu.CpuTestCli
  supportInterpreter := false

/-- Host runtime self-test: `O_DIRECT` page reads and Engram prefetch on a synthetic shard. -/
lean_exe «linfer-host-test» where
  root := `LeanInfer.Host.HostTestCli
  supportInterpreter := false
  moreLinkArgs := #["-ldl", "-pthread"]

/-- OpenAI-compatible HTTP server (`127.0.0.1:8090`). -/
lean_exe «linfer-serve» where
  root := `LeanInfer.Host.ServeCli
  supportInterpreter := false
  moreLinkArgs := #["-ldl", "-pthread"]

/-- Opt-in Wave 2 offline packer CLI (`linfer-pack selftest | pack | inspect | verify`). -/
lean_exe «linfer-pack» where
  root := `LeanInfer.Packer.PackCli
  supportInterpreter := false
