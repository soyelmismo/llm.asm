; ============================================================================
; g4_constants.inc — Gemma 4 E4B (.g4bin v1) Model & Engine State Offsets
; Pure x86-64 NASM assembly (zero C, zero libc — shared/vk_constants.inc)
; ============================================================================

%include "vk_constants.inc"
%include "vk_dispatch.inc"

; --- .g4bin v1 Header Offsets (256 bytes, struct "<16I5fI14Q") ---
%define G4_MAGIC                            0x344D4547  ; "GEM4"
%define G4_VERSION                          1
%define G4_HEADER_BYTES                     256

%define G4H_MAGIC                           0           ; uint32
%define G4H_VERSION                         4           ; uint32
%define G4H_N_LAYERS                        8           ; uint32 (42)
%define G4H_DIM                             12          ; uint32 (2560)
%define G4H_HIDDEN_DIM                      16          ; uint32 (10240)
%define G4H_N_HEADS                         20          ; uint32 (8)
%define G4H_N_KV_HEADS                      24          ; uint32 (2)
%define G4H_HEAD_DIM_FULL                   28          ; uint32 (512)
%define G4H_HEAD_DIM_SWA                    32          ; uint32 (256)
%define G4H_SLIDING_WIN                     36          ; uint32 (512)
%define G4H_N_SWA_UNIQ                      40          ; uint32 (20)
%define G4H_N_FULL_UNIQ                     44          ; uint32 (4)
%define G4H_PLE_DIM                         48          ; uint32 (256)
%define G4H_VOCAB_SIZE                      52          ; uint32 (262144)
%define G4H_BOS_ID                          56          ; uint32 (2)
%define G4H_EOS_ID                          60          ; uint32 (1)
%define G4H_RMS_EPS                         64          ; float32 (1e-6)
%define G4H_ROPE_BASE_FULL                  68          ; float32 (1e6)
%define G4H_ROPE_BASE_SWA                   72          ; float32 (1e4)
%define G4H_SOFTCAP                         76          ; float32 (30.0)
%define G4H_SQRT_DIM                        80          ; float32 (50.596443)
%define G4H_HT_MASK                         84          ; uint32 (1048575)
%define G4H_OFF_TOK                         88          ; uint64
%define G4H_OFF_GPU_BASE                    96          ; uint64
%define G4H_GPU_WEIGHTS_BYTES               104         ; uint64
%define G4H_OFF_PLE_HOST                    112         ; uint64
%define G4H_PLE_HOST_BYTES                  120         ; uint64
%define G4H_W_EMB                           128         ; uint64 (word off)
%define G4H_W_PLE_PROJ                      136         ; uint64 (word off)
%define G4H_W_OUT_NORM                      144         ; uint64 (word off)
%define G4H_W_PLE_NORM                      152         ; uint64 (word off)
%define G4H_W_INV_SWA                       160         ; uint64 (word off)
%define G4H_W_INV_FULL                      168         ; uint64 (word off)
%define G4H_TOTAL_FILE_BYTES                176         ; uint64

; --- LayerDesc (96 bytes per layer at offset 256 + l * 96) ---
%define G4L_SIZE                            96
%define G4L_FLAGS                           0           ; bit0=is_swa, bit1=is_shared
%define G4L_CSLOT                           4           ; 0..19 (SWA) or 0..3 (FULL)
%define G4L_SCALE                           8           ; float32 layer_output_scale
%define G4L_W_ATTN_NORM                     12          ; uint32 word off
%define G4L_W_Q_NORM                        16          ; uint32 word off
%define G4L_W_K_NORM                        20          ; uint32 word off
%define G4L_W_POST_ATTN_NORM                24          ; uint32 word off
%define G4L_W_FFN_NORM                      28          ; uint32 word off
%define G4L_W_POST_FFW_NORM                 32          ; uint32 word off
%define G4L_W_PLE_POST_NORM                 36          ; uint32 word off
%define G4L_W_QKV                           40          ; uint32 word off
%define G4L_W_O                             44          ; uint32 word off
%define G4L_W_GATE_UP                       48          ; uint32 word off
%define G4L_W_DOWN                          52          ; uint32 word off
%define G4L_W_INP_GATE                      56          ; uint32 word off
%define G4L_W_PLE_PROJ                      60          ; uint32 word off
%define G4L_HEAD_DIM                        64          ; uint32 (256 or 512)
%define G4L_SLIDING_WIN                     68          ; uint32 (512 or 0)

%define G4_FLAG_IS_SWA                      1
%define G4_FLAG_IS_SHARED                   2

; --- Engine Dimensions & Batch Limits ---
%define G4_MAX_BATCH                        8
%define G4_DEFAULT_TOTAL_CTX                32768
%define G4_PLE_TOTAL_DIM                    10752       ; 42 * 256
%define G4_PLE_ROW_Q4_BYTES                 6048        ; 10752/2 + (10752/32)*2 = 5376 + 672
%define G4_PLE_ROW_F32_BYTES                43008       ; 10752 * 4
%define G4_XFER_BUF_BYTES                   1048576     ; 1 MiB persistent host staging buffer

; --- Arena Layout (float32 indices into arena_buf, binding 1) ---
%define ARENA_TOK_IDS                       0           ; 8 u32
%define ARENA_POS_IDS                       16          ; 8 u32
%define ARENA_SEQ_IDS                       32          ; 8 u32
%define ARENA_H                             64          ; 8 * 2560 = 20480
%define ARENA_XN                            20544       ; 8 * 2560 = 20480
%define ARENA_QKV                           41024       ; 8 * 6144 = 49152
%define ARENA_ATT_OUT                       90176       ; 8 * 4096 = 32768
%define ARENA_GATE_UP                       122944      ; 8 * 20480 = 163840
%define ARENA_FFN_ACT                       286784      ; 8 * 10240 = 81920
%define ARENA_MOD_PLE                       368704      ; 8 * 10752 = 86016
%define ARENA_TOK_PLE                       454720      ; 8 * 10752 = 86016 (stores B*1512 u32 Q4_0)
%define ARENA_PLE                           540736      ; 8 * 10752 = 86016
%define ARENA_PLE_G                         626752      ; 8 * 256 = 2048
%define ARENA_LOGITS                        628864      ; 8 * 262144 = 2097152
%define ARENA_TOTAL_FLOATS                  2726016     ; 10,904,064 bytes (10.4 MiB)
%define ARENA_TOTAL_BYTES                   10904064

; --- 17 Compute Pipelines ---
%define G4_PUSH_CONST_SIZE                  64
%define G4_NUM_PIPELINES                    17
%define G4_NUM_BINDINGS                     4

%define G4P_RMSNORM                         ENG_PIPE_RMSNORM        ; 0
%define G4P_Q4_GEMM                         ENG_PIPE_Q4_GEMM_B1     ; 1
%define G4P_Q4_GEMM_B4                      ENG_PIPE_Q4_GEMM_B4     ; 2
%define G4P_Q4_GEMM_B8                      ENG_PIPE_Q4_GEMM_B8     ; 3
%define G4P_LMHEAD_B1                       ENG_PIPE_LMHEAD_B1      ; 4
%define G4P_LMHEAD_B4                       ENG_PIPE_LMHEAD_B4      ; 5
%define G4P_LMHEAD_B8                       ENG_PIPE_LMHEAD_B8      ; 6
%define G4P_ARGMAX                          ENG_PIPE_ARGMAX_PAIRS   ; 7
%define G4P_EMBED_Q4                        8
%define G4P_PLE_COMBINE                     9
%define G4P_QK_ROPE_KV                      10
%define G4P_GQA_SPLITK_256                  11
%define G4P_GQA_SPLITK_512                  12
%define G4P_GQA_REDUCE                      13
%define G4P_GEGLU                           14
%define G4P_FFN_GEGLU_B1                    15
%define G4P_PLE_GEGLU_B1                    16

; --- Engine State Struct (g_g4, embedded VkCtx at offset 0, total 1072 bytes) ---
G4S_VKCTX                                   equ 0       ; VkCtx (VKCTX_SIZE = 608 bytes: 0..607)
G4S_MMAP_BASE                               equ 608     ; uint64
G4S_MMAP_SIZE                               equ 616     ; uint64
G4S_LAYER_DESCS                             equ 624     ; uint64 (ptr to 42*96B)
G4S_GPU_SRC_PTR                             equ 632     ; uint64 (mmap + off_gpu)
G4S_GPU_BYTES                               equ 640     ; uint64
G4S_PLE_HOST_PTR                            equ 648     ; uint64 (mmap + off_ple)
G4S_PLE_HOST_BYTES                          equ 656     ; uint64
G4S_N_SLOTS                                 equ 664     ; uint64 (1, 4, or 8)
G4S_TOTAL_CTX                               equ 672     ; uint64 (e.g. 32768)
G4S_CAP_FULL                                equ 680     ; uint64 (total_ctx / n_slots)
G4S_SWA_SEQ_STRIDE_W                        equ 688     ; uint64 (2*2*520*68 = 141440)
G4S_FULL_SEQ_STRIDE_W                       equ 696     ; uint64 (2*2*cap_full*136)
G4S_FULL_KV_BASE_W                          equ 704     ; uint64 (20 * n_slots * swa_seq_stride_w)
G4S_KV_TOTAL_BYTES                          equ 712     ; uint64
G4S_VRAM_TOTAL_BYTES                        equ 720     ; uint64
; Gemma 4 Vulkan resources (device/queue/pool/fence live in G4S_VKCTX)
G4S_DSL                                     equ 728     ; VkDescriptorSetLayout
G4S_DPOOL                                   equ 736     ; VkDescriptorPool
G4S_DSET                                    equ 744     ; VkDescriptorSet
G4S_PLAYOUT                                 equ 752     ; VkPipelineLayout
G4S_WEIGHTS_BUF                             equ 760     ; VkBuffer
G4S_WEIGHTS_MEM                             equ 768     ; VkDeviceMemory
G4S_ARENA_BUF                               equ 776     ; VkBuffer
G4S_ARENA_MEM                               equ 784     ; VkDeviceMemory
G4S_READBACK_BUF                            equ 792     ; VkBuffer
G4S_READBACK_MEM                            equ 800     ; VkDeviceMemory
G4S_READBACK_PTR                            equ 808     ; void*
G4S_KV_BUF                                  equ 816     ; VkBuffer
G4S_KV_MEM                                  equ 824     ; VkDeviceMemory
G4S_XFER_BUF                                equ 832     ; VkBuffer
G4S_XFER_MEM                                equ 840     ; VkDeviceMemory
G4S_XFER_PTR                                equ 848     ; void*
G4S_CMD_PREFILL                             equ 856     ; VkCommandBuffer (prefill)
G4S_CMD_DEC_B1                              equ 864     ; VkCommandBuffer (decode B=1)
G4S_CMD_DEC_B4                              equ 872     ; VkCommandBuffer (decode B=2..4)
G4S_CMD_DEC_B8                              equ 880     ; VkCommandBuffer (decode B=5..8)
G4S_REC_BATCH_PRE                           equ 888     ; uint32 (0 = unrecorded)
G4S_REC_BATCH_DEC_B1                        equ 892     ; uint32 (0 = unrecorded)
G4S_REC_BATCH_DEC_B4                        equ 896     ; uint32 (0 = unrecorded)
G4S_REC_BATCH_DEC_B8                        equ 900     ; uint32 (0 = unrecorded)
G4S_PIPELINES                               equ 904     ; 22 * 8 = 176 bytes (904..1079)
; Model header cached values
G4S_W_EMB                                   equ 1080    ; uint64
G4S_W_PLE_PROJ                              equ 1088    ; uint64
G4S_W_OUT_NORM                              equ 1096    ; uint64
G4S_W_PLE_NORM                              equ 1104    ; uint64
G4S_W_INV_SWA                               equ 1112    ; uint64
G4S_W_INV_FULL                              equ 1120    ; uint64
G4S_RMS_EPS                                 equ 1128    ; uint32 (f32 bits)
G4S_SQRT_DIM                                equ 1132    ; uint32 (f32 bits)
G4S_INV_SQRT_DIM                            equ 1136    ; uint32 (f32 bits)
G4S_BOS_ID                                  equ 1140    ; uint32
G4S_EOS_ID                                  equ 1144    ; uint32
G4S_N_LAYERS                                equ 1148    ; uint32
G4S_STRUCT_SIZE                             equ 1168    ; 16B aligned
