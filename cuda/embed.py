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
    ("sm121a.cu", "034fcb396ac4547ac679fd16f92fb6b6d90480eade8cee58860d8518b44fa466", "linfer_sm121a_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"k_quant_fp4", b"k_swiglu_fp4", b"k_gemm_omma32", b"k_expertw_omma"], (b"9.0", b"sm_121a")),
    ("vit.cu", "31d7ff4e4f4dfdadbf5c3af586fb05dec52a3f446d9fd4199ba4100866864ffa", "linfer_vit_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"k_vit_patch_pos", b"k_vit_ln_bf16", b"k_vit_gemm_bf16", b"k_vit_rope2d", b"k_vit_flash_attn_bf16", b"k_vit_flash_attn_tc64"], None),
    ("cohere_asr.cu", "f5ce5439ca85d28347dd158cd857d4f3bc417b94e2f23fc0f2d90b8f0257069d", "linfer_cohere_asr_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"k_cas_rmsnorm", b"k_cas_fwht64", b"k_cas_gemm_nvfp4", b"k_cas_gemm_bf16", b"k_cas_gemv_nvfp4",
      b"k_cas_flash_attn_bf16", b"k_cas_dec_self_attn_2", b"k_cas_dec_cross_attn_1", b"k_cas_wb_proj"], (b"9.0", b"sm_121a")),
    ("qwen35_ocr.cu", "b532b1d9e4b7c5aea38f09a279def1f08bd62bcaa839664494a93bd29e47f50c", "linfer_qwen35_ocr_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"k_ocr_repack_nvfp4", b"k_ocr_embed", b"k_ocr_rmsnorm_p1_fwht64", b"k_ocr_gemm_omma64",
      b"k_ocr_gemm_omma8_s4",
      b"k_ocr_gemm_dp4a_1", b"k_ocr_gemm_dp4a_8_1", b"k_ocr_gemm_dp4a_2", b"k_ocr_gemm_dp4a_4",
      b"k_ocr_gdn_step", b"k_ocr_gdn_restore_snap", b"k_ocr_gdn_conv_prefill", b"k_ocr_gdn_rec_prefill",
      b"k_ocr_gdn_norm_prefill", b"k_ocr_sa_flash_prefill",
      b"k_ocr_sa_decode_m", b"k_ocr_lora_down", b"k_ocr_lora_up", b"k_ocr_vit_apply_lora",
      b"k_ocr_mtp_concat_norm_fwht64", b"k_ocr_mtp_top2_part", b"k_ocr_mtp_pick", b"k_ocr_argmax_pick",
      b"k_ocr_tree_compact"], (b"9.0", b"sm_121a")),
    ("qwen3_tei.cu", "321db72a59d14972b9879fbdac7982ab69f039e9bcc67720ad9d328fc31b0e46", "linfer_qwen3_tei_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"k_tei_repack_nvfp4", b"k_tei_rmsnorm_fwht64", b"k_tei_fwht64", b"k_tei_swiglu_fwht64",
      b"k_tei_gemm_omma64", b"k_tei_gemm_dp4a_4", b"k_tei_qk_norm_rope", b"k_tei_varlen_causal_attn",
      b"k_tei_pool_head"], (b"9.0", b"sm_121a")),
    ("mistral5_cuda.cu", "11969cca39cf92c6cfbcc94fc3cd32ae677820b26a46c690904d2546cbbbd56a", "linfer_mistral5_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"k_m5_embed_streams", b"k_m5_wide_write_read", b"k_m5_rmsnorm_q", b"k_m5_moe_norm", b"k_m5_layernorm_q",
      b"k_m5_mtp_concat_norm_q", b"k_m5_clamped_relu2_q", b"k_m5_gemv_mxfp8", b"k_m5_gemm_mxfp8_tc",
      b"k_m5_gemv_mxfp4", b"k_m5_gemm_mxfp4_m8", b"k_m5_gemm_mxfp4_m8_small", b"k_m5_gemm_mxfp4_m16", b"k_m5_gemm_mxfp4_tc", b"k_m5_gemm_bf16_tc", b"k_m5_gemm_bf16_few",
      b"k_m5_linear_bf16", b"k_m5_gdp_conv", b"k_m5_gdp_conv_prefill", b"k_m5_gdp_conv_state",
      b"k_m5_gdp_recurrence", b"k_m5_gdp_prep_prefill", b"k_m5_gdp_rec_prefill", b"k_m5_gdp_gate_q",
      b"k_m5_dsa_cache_write",
      b"k_m5_dsa_scores", b"k_m5_dsa_topk", b"k_m5_dsa_mqa", b"k_m5_dsa_mqa_batch", b"k_m5_moe_route_quant",
      b"k_m5_moe_build_dispatch", b"k_m5_moe_w1_tc", b"k_m5_moe_w1_prefill_tc", b"k_m5_moe_w2_sparse", b"k_m5_moe_w2_tc", b"k_m5_moe_w2_wide",
      b"k_m5_q2_screen", b"k_m5_q2_screen_wide", b"k_m5_q2_candidates", b"k_m5_rescore_argmax", b"k_m5_rescore_pick", b"k_m5_argmax_full",
      b"k_m5_mtp_shortlist_part", b"k_m5_mtp_shortlist_pick", b"k_m5_vit_rope2d", b"k_m5_vit_attn",
      b"k_m5_vit_swiglu", b"k_m5_vit_merge2x2", b"k_m5_vit_gelu"], (b"9.0", b"sm_121a")),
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
