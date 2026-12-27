import LeanInfer.Targets.TargetProfile

namespace LeanInfer.Cuda

def profile : LeanInfer.Targets.TargetProfile :=
  LeanInfer.Targets.TargetProfile.nvidiaCudaPtx8

def gb10Profile : LeanInfer.Targets.TargetProfile :=
  LeanInfer.Targets.TargetProfile.gb10BlackwellSm121a

end LeanInfer.Cuda
