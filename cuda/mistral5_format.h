// Binary layout contract for Mistral 5 Nano (.lmn5, magic "LMN5" = 0x354E4D4C, version 1).
// Shared between scripts/pack_mistral5_nano.py, cuda/mistral5_cuda.h, and cuda/mistral5_cuda.cu.
#ifndef LINFER_CUDA_MISTRAL5_FORMAT_H
#define LINFER_CUDA_MISTRAL5_FORMAT_H

#include <stdint.h>

#define LMN5_MAGIC        0x354E4D4Cu
#define LMN5_VERSION      1u
#define LMN5_VOCAB        262144
#define LMN5_HIDDEN       3072
#define LMN5_NUM_BLOCKS   40
#define LMN5_NUM_STREAMS  3
#define LMN5_EXPERTS      512
#define LMN5_TOPK         10
#define LMN5_LATENT       768
#define LMN5_EXP_INTERM   4096
#define LMN5_DENSE_INTERM 12288
#define LMN5_SHORTLIST    40704
#define LMN5_VIT_LAYERS   30
#define LMN5_VIT_HIDDEN   2048
#define LMN5_VIT_INTERM   6144
#define LMN5_VIT_HEADS    16
#define LMN5_VIT_PATCH    14

enum {
    LMN5_MIXER_GDP = 0,
    LMN5_MIXER_DSA = 1,
};

enum {
    LMN5_FFN_NONE       = 0,
    LMN5_FFN_DENSE      = 1,
    LMN5_FFN_LATENT_MOE = 2,
};

#define LMN5_KIND_MASK  0xFFFFu
#define LMN5_FLAG_MXFP4 0x10000u

typedef struct {
    uint32_t mixer_kind;        // 0 = GDP, 1 = DSA
    uint32_t ffn_kind;          // 0 = NONE, 1 = DENSE_RELU2, 2 = LATENT_MOE
    uint64_t attn_read_logit;   // F32[3]
    uint64_t attn_write_logit;  // F32[3]
    uint64_t attn_ret_logit;    // F32[3]
    uint64_t attn_norm;         // F32[3072]
    uint64_t mix_qkv_w;         // GDP: E4M3[18432, 3072]; DSA: E4M3[4608, 3072]
    uint64_t mix_qkv_s;         // GDP: UE8M0[18432, 96];  DSA: UE8M0[4608, 96]
    uint64_t mix_wo_w;          // GDP: E4M3[3072, 1536];  DSA: E4M3[3072, 4096]
    uint64_t mix_wo_s;          // GDP: UE8M0[3072, 48];   DSA: UE8M0[3072, 128]
    uint64_t gdp_decay_beta;    // BF16[96, 3072] ([w_decay(24) | w_beta(72)])
    uint64_t gdp_conv1d;        // BF16[16896, 4] ([q(3072) | k(9216) | v(4608)])
    uint64_t gdp_a_log;         // F32[24]
    uint64_t gdp_dt_bias;       // F32[24]
    uint64_t gdp_o_norm;        // F32[1536]
    uint64_t dsa_q_norm_w;      // F32[3072]
    uint64_t dsa_q_norm_b;      // F32[3072]
    uint64_t dsa_wqb_w;         // E4M3[512, 3072]
    uint64_t dsa_wqb_s;         // UE8M0[512, 96]
    uint64_t dsa_wkw_bf16;      // BF16[132, 3072] ([wk(128) | weights_proj(4)])
    uint64_t dsa_k_norm_w;      // F32[128]
    uint64_t dsa_k_norm_b;      // F32[128]
    uint64_t ffn_read_logit;    // F32[3]
    uint64_t ffn_write_logit;   // F32[3]
    uint64_t ffn_ret_logit;     // F32[3]
    uint64_t ffn_norm;          // F32[3072]
    uint64_t ffn_w1_w;          // DENSE: E4M3[12288, 3072]; MOE shared: E4M3[4096, 3072]
    uint64_t ffn_w1_s;          // DENSE: UE8M0[12288, 96];  MOE shared: UE8M0[4096, 96]
    uint64_t ffn_w2_w;          // DENSE: E4M3[3072, 12288]; MOE shared: E4M3[3072, 4096]
    uint64_t ffn_w2_s;          // DENSE: UE8M0[3072, 384];  MOE shared: UE8M0[3072, 128]
    uint64_t moe_sc_read_logit; // F32[3]
    uint64_t moe_sc_norm;       // F32[3072]
    uint64_t moe_gate_bf16;     // BF16[512, 3072]
    uint64_t moe_router_biases; // F32[512]
    uint64_t moe_down_bf16;     // BF16[768, 3072]
    uint64_t moe_lat_norm;      // F32[768]
    uint64_t moe_up_bf16;       // BF16[3072, 768]
    uint64_t moe_exp_w1_w;      // U8[512, 4096, 384]  (packed E2M1 row-major)
    uint64_t moe_exp_w1_s;      // U8[512, 4096, 24]   (UE8M0 row-major)
    uint64_t moe_exp_w2_w;      // U8[512, 2048, 768]  (packed E2M1 kpair-major [2048, 768])
    uint64_t moe_exp_w2_s;      // U8[512, 128, 768]   (UE8M0 kb-major [128, 768])
} Lmn5BlockOffsets;

typedef struct {
    uint64_t norm_e;            // F32[3072]
    uint64_t norm_h;            // F32[3072]
    uint64_t linear_w;          // E4M3[3072, 6144]
    uint64_t linear_s;          // UE8M0[3072, 192]
    uint64_t final_norm;        // F32[3072]
    Lmn5BlockOffsets blk;       // Single-stream DSA + LatentMoE block
} Lmn5MtpOffsets;

typedef struct {
    uint64_t attn_norm;         // F32[2048]
    uint64_t wqkv_bf16;         // BF16[6144, 2048] ([wq | wk | wv])
    uint64_t wo_bf16;           // BF16[2048, 2048]
    uint64_t ffn_norm;          // F32[2048]
    uint64_t w13_bf16;          // BF16[12288, 2048] ([w1 | w3])
    uint64_t w2_bf16;           // BF16[2048, 6144]
} Lmn5VitLayerOffsets;

typedef struct {
    uint64_t patch_conv_bf16;   // BF16[2048, 588] (3 * 14 * 14)
    uint64_t ln_pre;            // F32[2048]
    Lmn5VitLayerOffsets layers[LMN5_VIT_LAYERS];
    uint64_t pre_mm_norm;       // F32[2048]
    uint64_t merger_bf16;       // BF16[2048, 8192]
    uint64_t w_in_bf16;         // BF16[3072, 2048]
    uint64_t w_out_bf16;        // BF16[3072, 3072]
} Lmn5VitOffsets;

typedef struct {
    uint32_t magic;             // LMN5_MAGIC (0x354E4D4C)
    uint32_t version;           // LMN5_VERSION (1)
    uint32_t vocab_size;        // 262144
    uint32_t hidden_dim;        // 3072
    uint32_t num_blocks;        // 40
    uint32_t num_streams;       // 3
    uint32_t num_experts;       // 512
    uint32_t top_k_experts;     // 10
    uint32_t latent_dim;        // 768
    uint32_t expert_interm;     // 4096
    uint32_t dense_interm;      // 12288
    uint32_t shortlist_size;    // 40704
    uint32_t has_mtp;           // 1
    uint32_t has_vit;           // 1
    uint32_t vit_layers;        // 30
    uint32_t header_crc32;      // CRC32 over bytes [64 .. 4095] + [0 .. 59]
    uint64_t total_bytes;
    uint64_t off_refusal_dirs;  // F32[40, 2, 3072] (reversible unit orthogonal vectors: 0=post-attn, 1=post-ffn)
    uint64_t off_shortlist_ids; // I32[40704]
    uint64_t off_tok_emb_bf16;  // BF16[262144, 3072]
    uint64_t off_readout_logit; // F32[3]
    uint64_t off_final_norm;    // F32[3072]
    uint64_t off_lm_head_w;     // E4M3[262144, 3072]
    uint64_t off_lm_head_s;     // UE8M0[262144, 96]
    uint64_t off_q2_codes;      // U32[16384 * 48 * 64] (screen.cu MMA layout, 201,326,592 B)
    uint64_t off_q2_scales;     // U32[16384 * 48 * 16] (half2 (step, offset), 50,331,648 B)
    uint64_t off_blocks_meta;   // Lmn5BlockOffsets[40]
    uint64_t off_mtp_meta;      // Lmn5MtpOffsets[1]
    uint64_t off_vit_meta;      // Lmn5VitOffsets[1]
    uint64_t off_data_start;    // First 4096-aligned bulk tensor byte offset
} Lmn5Header;

_Static_assert(sizeof(Lmn5BlockOffsets) == 320, "Lmn5BlockOffsets size mismatch");
_Static_assert(sizeof(Lmn5MtpOffsets) == 360, "Lmn5MtpOffsets size mismatch");
_Static_assert(sizeof(Lmn5VitLayerOffsets) == 48, "Lmn5VitLayerOffsets size mismatch");
_Static_assert(sizeof(Lmn5VitOffsets) == 1488, "Lmn5VitOffsets size mismatch");
_Static_assert(sizeof(Lmn5Header) == 176, "Lmn5Header size mismatch");

#endif
