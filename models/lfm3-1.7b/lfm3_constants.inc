; ============================================================================
; lfm3_constants.inc — LFM3-1.7B-Looped (.lfm3bin v1) + Shared Vulkan 1.3 ABI
; Pure x86-64 NASM assembly (zero C, zero libc — libvulkan.so.1 via PLT)
; ============================================================================

%include "vk_constants.inc"

; --- .lfm3bin v1 Header Offsets (256 bytes) ---
%define LFM3_MAGIC                          0x334D464C  ; "LFM3"
%define LFM3_VERSION                        1
%define LFM3_HEADER_BYTES                   256

%define LHDR_MAGIC                          0           ; uint32
%define LHDR_VERSION                        4           ; uint32
%define LHDR_DIM                            8           ; uint32
%define LHDR_HIDDEN_DIM                     12          ; uint32
%define LHDR_N_LAYERS                       16          ; uint32
%define LHDR_N_HEADS                        20          ; uint32
%define LHDR_N_KV_HEADS                     24          ; uint32
%define LHDR_HEAD_DIM                       28          ; uint32
%define LHDR_VOCAB_SIZE                     32          ; uint32
%define LHDR_MAX_SEQ_LEN                    36          ; uint32
%define LHDR_CONV_KERNEL                    40          ; uint32
%define LHDR_SLIDING_WINDOW                 44          ; uint32
%define LHDR_RMS_EPS                        48          ; float32
%define LHDR_ROPE_THETA_FULL                52          ; float32
%define LHDR_ROPE_THETA_SWA                 56          ; float32
%define LHDR_PARTIAL_ROT_FULL               60          ; float32
%define LHDR_BOS_ID                         64          ; uint32
%define LHDR_EOS_1                          68          ; uint32
%define LHDR_EOS_2                          72          ; uint32
%define LHDR_HT_MASK                        76          ; uint32
%define LHDR_OFF_TOKENIZER                  80          ; uint64
%define LHDR_OFF_EMBED                      88          ; uint64
%define LHDR_OFF_FINAL_NORM                 96          ; uint64
%define LHDR_OFF_LAYER_TABLE                104         ; uint64
%define LHDR_FILE_SIZE                      112         ; uint64
%define LHDR_N_CONV_LAYERS                  120         ; uint32
%define LHDR_N_SWA_LAYERS                   124         ; uint32
%define LHDR_N_FULL_LAYERS                  128         ; uint32

; --- LayerDesc (64 bytes per layer at off_layer_table + l * 64) ---
%define LDESC_SIZE                          64
%define LDESC_TYPE                          0           ; 0=conv, 1=swa, 2=full
%define LDESC_CACHE_SLOT                    4           ; index into conv/swa/full cache
%define LDESC_W_OP_NORM                     8           ; uint32 word off in weights_buf
%define LDESC_W_POST_OP_NORM                12          ; uint32 word off in weights_buf
%define LDESC_W_FFN_NORM                    16          ; uint32 word off in weights_buf
%define LDESC_W_POST_FFN_NORM               20          ; uint32 word off in weights_buf
%define LDESC_W_OP_A                        24          ; conv.in_proj / attn.qkvg_proj
%define LDESC_W_OP_B                        28          ; conv.weight  / attn.q_norm
%define LDESC_W_OP_C                        32          ; conv.out_proj / attn.k_norm
%define LDESC_W_OP_D                        36          ; unused(conv) / attn.o_proj
%define LDESC_W_FFN_GATE_UP                 40          ; fused gate+up Q4
%define LDESC_W_FFN_DOWN                    44          ; down Q4

%define LFM3_LAYER_CONV                     0
%define LFM3_LAYER_SWA                      1
%define LFM3_LAYER_FULL                     2

; --- LFM3 Special Token IDs & Defaults ---
%define LFM3_TOK_BOS                        124894      ; <|startoftext|>
%define LFM3_TOK_IM_START                   124899      ; <|im_start|>
%define LFM3_TOK_IM_END                     124900      ; <|im_end|>
%define LFM3_DEFAULT_CTX                    262144      ; 256K resident VRAM context
%define LFM3_KV_Q8_WORDS_PER_HD             34          ; 128 int8 (32w) + 4 fp16 scales (2w)
%define LFM3_MAX_PROMPT_TOKS                65536
%define LFM3_MAX_GEN_TOKS                   8192
%define LFM3_XFER_BUF_BYTES                 4194304     ; 4 MiB persistent host DMA buffer

; --- Engine Configuration & 16 Compute Pipeline Indices ---
%define LFM3_PUSH_CONST_SIZE                64
%define LFM3_NUM_PIPELINES                  12
%define LFM3_NUM_BINDINGS                   4
LFM3_GQA_MAX_SPLITS                 equ 32
LFM3_BATCH_MAX                      equ 64

%define LPIPE_EMBED_Q4                      0           ; shared vk_embed_q4.spv (single & batch)
%define LPIPE_RMSNORM                       1           ; shared vk_rmsnorm.spv (single & batch)
%define LPIPE_Q4_GEMV                       2           ; shared vk_q4_gemm_b1.spv
%define LPIPE_SHORT_CONV                    3           ; lfm3_short_conv_batch.spv (single & batch)
%define LPIPE_QK_ROPE_KVQ8                  4           ; lfm3_qk_norm_rope_kvq8_batch.spv (single & batch)
%define LPIPE_GQA_ATTN_Q8                   5
%define LPIPE_SWIGLU                        6           ; shared vk_swiglu.spv (single & batch)
%define LPIPE_ARGMAX                        7           ; shared vk_argmax_raw.spv
%define LPIPE_GQA_SPLITK                    8
%define LPIPE_GQA_REDUCE                    9
%define LPIPE_Q4_GEMM_BATCH                 10          ; shared vk_q4_gemm_b8.spv
%define LPIPE_GQA_ATTN_BATCH                11

; --- Push Constant Layouts (64 bytes = 16 dwords) ---
; shared vk_embed_q4.spv (LocalSize 64,1,1; 24B PC)
%define PC_EMB_W_WORD_OFF                   0
%define PC_EMB_TOK_IDS_OFF                  4
%define PC_EMB_DST_OFF                      8
%define PC_EMB_DIM                          12
%define PC_EMB_BATCH                        16
%define PC_EMB_SCALE                        20

; shared vk_rmsnorm.spv (LocalSize 256,1,1; 40B PC)
%define PC_RMS_SRC_OFF                      0
%define PC_RMS_DST_OFF                      4
%define PC_RMS_W_WORD_OFF                   8
%define PC_RMS_DIM                          12
%define PC_RMS_BATCH                        16
%define PC_RMS_ADD_RESIDUAL                 20          ; mode: 0=write, 1=add_residual
%define PC_RMS_EPS                          24

; shared vk_q4_gemm_b1.spv / vk_q4_gemm_b8.spv (32B PC)
%define PC_GEMM_W_OFF                       0
%define PC_GEMM_X_OFF                       4
%define PC_GEMM_Y_OFF                       8
%define PC_GEMM_N                           12
%define PC_GEMM_K                           16
%define PC_GEMM_BATCH                       20
%define PC_GEMM_X_STRIDE                    24
%define PC_GEMM_Y_STRIDE                    28

; lfm3_short_conv.spv (LocalSize 64,1,1)
%define PC_CONV_BCX_OFF                     0
%define PC_CONV_STATE_OFF                   4
%define PC_CONV_W_WORD_OFF                  8
%define PC_CONV_OUT_OFF                     12
%define PC_CONV_DIM                         16
%define PC_CONV_KERNEL                      20

; lfm3_qk_norm_rope_kvq8.spv (LocalSize 64,1,1)
%define PC_QK_Q_OFF                         0
%define PC_QK_K_OFF                         4
%define PC_QK_V_OFF                         8
%define PC_QK_W_Q_NORM                      12
%define PC_QK_W_K_NORM                      16
%define PC_QK_INV_FREQ_OFF                  20
%define PC_QK_K_CACHE_W_OFF                 24
%define PC_QK_V_CACHE_W_OFF                 28
%define PC_QK_N_HEADS                       32
%define PC_QK_HEAD_DIM                      36
%define PC_QK_POS                           40
%define PC_QK_CACHE_LEN                     44
%define PC_QK_EPS                           48
%define PC_QK_IS_SWA                        52

; lfm3_gqa_attn_q8.spv (LocalSize 64,4,1 -> 1 WG per Q head)
%define PC_ATT_Q_OFF                        0
%define PC_ATT_K_CACHE_W_OFF                4
%define PC_ATT_V_CACHE_W_OFF                8
%define PC_ATT_OUT_OFF                      12
%define PC_ATT_GATE_OFF                     16
%define PC_ATT_HEAD_DIM                     20
%define PC_ATT_CACHE_LEN                    24
%define PC_ATT_POS                          28
%define PC_ATT_GQA_RATIO                    32
%define PC_ATT_SCALE                        36
%define PC_ATT_IS_SWA                       40

; shared vk_swiglu.spv (LocalSize 64,1,1, vec4 -> 16B PC)
%define PC_SWI_GATE_OFF                     0
%define PC_SWI_UP_OFF                       4
%define PC_SWI_HIDDEN_DIM                   8
%define PC_SWI_STRIDE                       12

; shared vk_argmax_raw.spv (LocalSize 256,1,1 -> 12B PC)
%define PC_ARG_LOGITS_OFF                   0
%define PC_ARG_VOCAB_SIZE                   4
%define PC_ARG_BATCH                        8

; lfm3_gqa_attn_splitk.spv (LocalSize 64,4,1 -> dispatch(n_kv_heads, n_splits, 1))
%define PC_SPLK_Q_OFF                       0
%define PC_SPLK_K_CACHE_W_OFF               4
%define PC_SPLK_V_CACHE_W_OFF               8
%define PC_SPLK_SCRATCH_OFF                 12
%define PC_SPLK_HEAD_DIM                    16
%define PC_SPLK_CACHE_LEN                   20
%define PC_SPLK_POS                         24
%define PC_SPLK_GQA_RATIO                   28
%define PC_SPLK_SCALE                       32
%define PC_SPLK_IS_SWA                      36
%define PC_SPLK_N_SPLITS                    40

; lfm3_gqa_reduce.spv (LocalSize 64,1,1 -> dispatch(n_heads, 1, 1))
%define PC_RED_SCRATCH_OFF                  0
%define PC_RED_OUT_OFF                      4
%define PC_RED_GATE_OFF                     8
%define PC_RED_N_SPLITS                     12
%define PC_RED_HEAD_DIM                     16

; Batched prefill push-constant extensions (for LFM3-specific batch shaders)
%define PC_BCONV_B                          20
%define PC_BCONV_BCX_STRIDE                 24
%define PC_BCONV_OUT_STRIDE                 28
%define PC_BQK_Q_STRIDE                     56
%define PC_BQK_KV_STRIDE                    60
%define PC_BATT_Q_STRIDE                    44
%define PC_BATT_GATE_STRIDE                 48
%define PC_BATT_OUT_STRIDE                  52

; --- Persistent LFM3 Engine State Struct (g_lfm3 in .bss) ---
; Embedded shared VkCtx at offset 0 (0..607 = VKCTX_SIZE)
LFM3_VKCTX                          equ 0

; LFM3-specific Vulkan handles (starting at VKCTX_SIZE = 608)
%define LFM3_ST_CMD_BUF                     608         ; VkCommandBuffer (8B)
%define LFM3_ST_DESC_LAYOUT                 616         ; VkDescriptorSetLayout (8B)
%define LFM3_ST_DESC_POOL                   624         ; VkDescriptorPool (8B)
%define LFM3_ST_DESC_SET                    632         ; VkDescriptorSet (8B)
%define LFM3_ST_PIPE_LAYOUT                 640         ; VkPipelineLayout (8B)
%define LFM3_ST_PIPELINES                   648         ; VkPipeline[16] (128B -> 648..775)

; 4 GPU Storage Buffers + tok_stage_buf + xfer_buf + DeviceMemory + mapped ptrs
%define LFM3_ST_WEIGHTS_BUF                 776
%define LFM3_ST_WEIGHTS_MEM                 784
%define LFM3_ST_ARENA_BUF                   792
%define LFM3_ST_ARENA_MEM                   800
%define LFM3_ST_READBACK_BUF                808
%define LFM3_ST_READBACK_MEM                816
%define LFM3_ST_READBACK_MAP                824
%define LFM3_ST_KV_BUF                      832
%define LFM3_ST_KV_MEM                      840
%define LFM3_ST_TOK_STAGE_BUF               848
%define LFM3_ST_TOK_STAGE_MEM               856
%define LFM3_ST_TOK_STAGE_MAP               864
%define LFM3_ST_XFER_BUF                    872         ; VkBuffer (4 MiB host-visible DMA)
%define LFM3_ST_XFER_MEM                    880         ; VkDeviceMemory
%define LFM3_ST_XFER_MAP                    888         ; void * persistently mapped

; Buffer sizes in bytes (64-bit)
%define LFM3_ST_WEIGHTS_SIZE                896
%define LFM3_ST_ARENA_SIZE                  904
%define LFM3_ST_READBACK_SIZE               912
%define LFM3_ST_KV_SIZE                     920

; Model metadata & host pointers beyond g_ctx
%define LFM3_ST_LAYER_TBL_PTR               928         ; const LayerDesc* in mmap
%define LFM3_ST_CONV_KERNEL                 936         ; uint64
%define LFM3_ST_SLIDING_WIN                 944         ; uint64
%define LFM3_ST_N_CONV_LAYERS               952         ; uint64
%define LFM3_ST_N_SWA_LAYERS                960         ; uint64
%define LFM3_ST_N_FULL_LAYERS               968         ; uint64
%define LFM3_ST_BOS_ID                      976         ; uint64
%define LFM3_ST_ROPE_THETA_FULL             984         ; float32
%define LFM3_ST_ROPE_THETA_SWA              988         ; float32
%define LFM3_ST_PARTIAL_ROT_FULL            992         ; float32
%define LFM3_ST_ATT_SCALE                   996         ; float32
%define LFM3_ST_GQA_RATIO                   1000        ; uint32
%define LFM3_ST_FINAL_NORM_W                1004        ; uint32 word off in weights_buf
%define LFM3_ST_Q4_DIM_STRIDE_W             1008        ; uint32 Q4 row stride words for K=dim
%define LFM3_ST_Q4_QDIM_STRIDE_W            1012        ; uint32 Q4 row stride words for K=q_dim
%define LFM3_ST_Q4_HID_STRIDE_W             1016        ; uint32 Q4 row stride words for K=hidden_dim

; Arena float offsets (byte_off >> 2, uint32 each)
%define LFM3_ST_OFF_X                       1020
%define LFM3_ST_OFF_XB                      1024
%define LFM3_ST_OFF_OP_OUT                  1028
%define LFM3_ST_OFF_Q                       1032
%define LFM3_ST_OFF_K                       1036
%define LFM3_ST_OFF_V                       1040
%define LFM3_ST_OFF_ATTN_GATE               1044
%define LFM3_ST_OFF_BCX                     1048
%define LFM3_ST_OFF_ATT_OUT                 1052
%define LFM3_ST_OFF_GATE                    1056
%define LFM3_ST_OFF_UP                      1060
%define LFM3_ST_OFF_LOGITS                  1064
%define LFM3_ST_OFF_INV_FULL                1068
%define LFM3_ST_OFF_INV_SWA                 1072
%define LFM3_ST_OFF_CONV_STATE              1076
%define LFM3_ST_OFF_SPLIT_SCRATCH           1080
%define LFM3_ST_OFF_BATCH_TOK_IDS           1084
%define LFM3_ST_OFF_BATCH_X                 1088
%define LFM3_ST_OFF_BATCH_XB                1092
%define LFM3_ST_OFF_BATCH_OP_OUT            1096
%define LFM3_ST_OFF_BATCH_QKVG              1100
%define LFM3_ST_OFF_BATCH_BCX               1104
%define LFM3_ST_OFF_BATCH_ATT_OUT           1108
%define LFM3_ST_OFF_BATCH_GATE_UP           1112
%define LFM3_ST_OFF_CONV_CKPT0              1116        ; uint32 float offset in arena_buf
%define LFM3_ST_OFF_CONV_CKPT1              1120        ; uint32 float offset in arena_buf
%define LFM3_ST_CONV_SLOT_FLOATS            1124        ; uint32 dim * (conv_kernel - 1)

; KV-cache word strides & checkpoint offsets (in uint32 words of kv_buf)
%define LFM3_ST_FULL_KV_LAYER_W             1128        ; uint32: 2 * n_kv_heads * max_seq * 34
%define LFM3_ST_SWA_KV_BASE_W               1132        ; uint32: n_full_layers * FULL_KV_LAYER_W
%define LFM3_ST_SWA_KV_LAYER_W              1136        ; uint32: 2 * n_kv_heads * sliding_win * 34
%define LFM3_ST_SWA_CKPT0_W                 1140        ; uint32 word offset in kv_buf
%define LFM3_ST_SWA_CKPT1_W                 1144        ; uint32 word offset in kv_buf
; 4B padding at 1148..1151 for 8B alignment
%define LFM3_ST_CONV_STATE_BYTES            1152        ; uint64 total conv_state bytes
%define LFM3_ST_SWA_KV_BYTES                1160        ; uint64 total swa_kv bytes
%define LFM3_ST_TOTAL_SIZE                  1168        ; 16B aligned
