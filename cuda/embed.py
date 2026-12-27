"""Generate linfer_cuda_ptx.h, linfer_resident_ptx.h, and linfer_sm121a_ptx.h from the checked-in kernels at build time."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# source, SHA-256, C array, GPU target flags, entry points that must exist, optional PTX target rewrite
MODULES = [
    ("projection.cu", "f4496ed1ae4f2147ba242ac7fbdaa17db757f47cfab3f07541b2489c3961b311", "linfer_cuda_ptx",
     ["--cuda-gpu-arch=sm_75", "-ffp-contract=off"], [b"linfer_projection", b"linfer_grouped_projection"], None),
    ("resident.cu", "318267e5028a0b8a4e8935f1b20db9323d99f6b0d45c296ed25d13170ebbfd6c", "linfer_resident_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"_Z6k_gemmILi4ELi1EEv4Jobs", b"_Z7k_hpickPKfPKiiPi", b"_Z5k_hupILi4EEvPKfS1_3MatiPfS3_P2QAS5_", b"_Z8k_repackILi7EEvPh",
      b"_Z9k_gemm_tcILi32EEv4Jobs", b"_Z13k_expertw_tc7PKhmiifPKiPK2QAiPf", b"k_df_select_walk", b"k_inject_vis"], None),
    ("sm121a.cu", "e1c3b590a81a8d81ed346ab0142c258df2b626943bf9a0474e4bde042c06b040", "linfer_sm121a_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"k_quant_fp4", b"k_gemm_omma32", b"k_expertw_omma"], (b"9.0", b"sm_121a")),
    ("vit.cu", "afe7a5fd7a5ecfadb12d58c5f3c5c93e5d4c5b5de5e3ae32a54826d81244d8f8", "linfer_vit_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"k_vit_patch_pos", b"k_vit_ln_bf16", b"k_vit_gemm_bf16", b"k_vit_rope2d", b"k_vit_flash_attn_bf16"], None),
    ("cohere_asr.cu", "f5ce5439ca85d28347dd158cd857d4f3bc417b94e2f23fc0f2d90b8f0257069d", "linfer_cohere_asr_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"k_cas_rmsnorm", b"k_cas_fwht64", b"k_cas_gemm_nvfp4", b"k_cas_gemm_bf16", b"k_cas_gemv_nvfp4",
      b"k_cas_flash_attn_bf16", b"k_cas_dec_self_attn_2", b"k_cas_dec_cross_attn_1", b"k_cas_wb_proj"], (b"9.0", b"sm_121a")),
]


def embed(directory):
    directory.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, digest, array, flags, entries, ptx_target in MODULES:
        source = Path(__file__).with_name(name).read_bytes()
        if sha256(source).hexdigest() != digest:
            raise ValueError(f"unrecognized {name}")
        # Compile exactly the bytes checked above. No runtime PTX path.
        # Even -nocudainc -nocudalib lets Clang diagnose an unrelated host SDK.
        with tempfile.TemporaryDirectory() as empty:
            argv = [os.getenv("CUDA_CLANG", "clang++"), "-x", "cuda", "--cuda-device-only",
                    f"--cuda-path={empty}", "-nocudainc", "-nocudalib", *flags,
                    "-Wall", "-Wextra", "-Werror", "-O3", "-S", "-", "-o", "-"]
            ptx = subprocess.check_output(argv, input=source)
        if ptx_target is not None:
            ver, arch = ptx_target
            ptx = ptx.replace(b".version 8.0", b".version " + ver, 1).replace(b".target sm_90", b".target " + arch, 1)
        if any(b".entry " + e + b"(" not in ptx for e in entries) or b"\0" in ptx:
            raise ValueError(f"unexpected PTX output for {name}")
        with (directory / f"{array}.h").open("x", encoding="ascii") as output:
            output.write(f"static const unsigned char {array}[] = {{\n")
            for i in range(0, len(ptx), 32):
                output.write(",".join(map(str, ptx[i:i+32])) + ",\n")
            output.write("0};\n")
        digests[name] = sha256(ptx).hexdigest()
    return digests


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 cuda/embed.py NEW_INCLUDE_DIR")
    for name, digest in embed(Path(sys.argv[1])).items():
        print(f"{name} ptx_sha256={digest}")
