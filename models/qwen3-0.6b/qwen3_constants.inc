; ============================================================================
; vulkan_constants.inc — Qwen3 Vulkan 1.3 Engine Push-Constant Schemas & State
; Pure x86-64 NASM assembly (shared Vulkan ABI/VkCtx via shared/vk_constants.inc)
; ============================================================================

%include "vk_constants.inc"

; ============================================================================
; Engine Configuration, Pipeline Indices & Push-Constant Layouts (64B)
; ============================================================================
%define VK_PUSH_CONST_SIZE                  64
%define VK_NUM_PIPELINES                    7

; Pipeline table indices
%define VK_PIPE_DEQUANT                     0
%define VK_PIPE_RMSNORM                     1
%define VK_PIPE_Q8_GEMV                     2
%define VK_PIPE_QK_ROPE_KV                  3
%define VK_PIPE_GQA_ATTN                    4
%define VK_PIPE_SWIGLU                      5
%define VK_PIPE_ARGMAX                      6

; Push constants: dequant_embed.spv (LocalSize 64,1,1)
%define PC_DEQ_TOKEN_ID                     0
%define PC_DEQ_DIM                          4
%define PC_DEQ_ROW_STRIDE_W                 8
%define PC_DEQ_FP16_SCALES                  12
%define PC_DEQ_DST_OFF                      16
%define PC_DEQ_W_WORD_OFF                   20

; Push constants: shared vk_rmsnorm.spv (LocalSize 256,1,1; 40B PC)
%define PC_RMS_SRC_OFF                      0
%define PC_RMS_DST_OFF                      4
%define PC_RMS_W_WORD_OFF                   8
%define PC_RMS_DIM                          12
%define PC_RMS_BATCH                        16
%define PC_RMS_MODE                         20
%define PC_RMS_EPS                          24

; Push constants: q8_gemv.spv (LocalSize 64,4,1 -> 4 rows/workgroup)
%define PC_GEMV_W_WORD_OFF                  0
%define PC_GEMV_X_OFF                       4
%define PC_GEMV_Y_OFF                       8
%define PC_GEMV_K                           12
%define PC_GEMV_M                           16
%define PC_GEMV_ROW_STRIDE_W                20
%define PC_GEMV_FP16_SCALES                 24
%define PC_GEMV_ADD_RESIDUAL                28

; Push constants: qk_norm_rope_kv.spv (LocalSize 64,1,1)
%define PC_QK_Q_OFF                         0
%define PC_QK_K_OFF                         4
%define PC_QK_V_OFF                         8
%define PC_QK_Q_NORM_W                      12
%define PC_QK_K_NORM_W                      16
%define PC_QK_INV_FREQ_OFF                  20
%define PC_QK_K_CACHE_OFF                   24
%define PC_QK_V_CACHE_OFF                   28
%define PC_QK_N_HEADS                       32
%define PC_QK_HEAD_DIM                      36
%define PC_QK_POS                           40
%define PC_QK_MAX_SEQ                       44
%define PC_QK_EPS                           48

; Push constants: gqa_attn.spv (LocalSize 64,1,1)
%define PC_ATT_Q_OFF                        0
%define PC_ATT_K_CACHE_OFF                  4
%define PC_ATT_V_CACHE_OFF                  8
%define PC_ATT_OUT_OFF                      12
%define PC_ATT_HEAD_DIM                     16
%define PC_ATT_MAX_SEQ                      20
%define PC_ATT_POS                          24
%define PC_ATT_GQA_RATIO                    28
%define PC_ATT_SCALE                        32

; Push constants: vk_swiglu.spv (16B)
%define PC_SWI_GATE_OFF                     0
%define PC_SWI_UP_OFF                       4
%define PC_SWI_HIDDEN_DIM                   8
%define PC_SWI_STRIDE                       12

; Push constants: vk_argmax_raw.spv (ARGMAX_PAIRS=0, 12B)
%define PC_ARG_LOGITS_OFF                   0
%define PC_ARG_VOCAB_SIZE                   4
%define PC_ARG_BATCH                        8

; ============================================================================
; Persistent Engine State Struct (g_vk in .bss)
; Embeds shared VkCtx (608B) at offset 0.
; ============================================================================
VK_CTX                                      equ 0               ; VkCtx (0..607)

VK_ST_CMD_BUF                               equ (VKCTX_SIZE + 0)    ; VkCommandBuffer (8B)
VK_ST_DESC_LAYOUT                           equ (VKCTX_SIZE + 8)    ; VkDescriptorSetLayout (8B)
VK_ST_DESC_POOL                             equ (VKCTX_SIZE + 16)   ; VkDescriptorPool (8B)
VK_ST_DESC_SET                              equ (VKCTX_SIZE + 24)   ; VkDescriptorSet (8B)
VK_ST_PIPE_LAYOUT                           equ (VKCTX_SIZE + 32)   ; VkPipelineLayout (8B)
VK_ST_PIPELINES                             equ (VKCTX_SIZE + 40)   ; VkPipeline[7] (56B -> +40..+95)
VK_ST_WEIGHTS_BUF                           equ (VKCTX_SIZE + 96)   ; VkBuffer (8B)
VK_ST_WEIGHTS_MEM                           equ (VKCTX_SIZE + 104)  ; VkDeviceMemory (8B)
VK_ST_ARENA_BUF                             equ (VKCTX_SIZE + 112)  ; VkBuffer (8B)
VK_ST_ARENA_MEM                             equ (VKCTX_SIZE + 120)  ; VkDeviceMemory (8B)
VK_ST_READBACK_BUF                          equ (VKCTX_SIZE + 128)  ; VkBuffer (8B)
VK_ST_READBACK_MEM                          equ (VKCTX_SIZE + 136)  ; VkDeviceMemory (8B)
VK_ST_READBACK_MAP                          equ (VKCTX_SIZE + 144)  ; void* mapped host ptr (8B)
VK_ST_WEIGHTS_SIZE                          equ (VKCTX_SIZE + 152)  ; uint64 bytes (8B)
VK_ST_ARENA_SIZE                            equ (VKCTX_SIZE + 160)  ; uint64 bytes (8B)
VK_ST_READBACK_SIZE                         equ (VKCTX_SIZE + 168)  ; uint64 bytes (8B)

; Precomputed arena float offsets (byte_off >> 2, uint32 each)
VK_ST_OFF_X                                 equ (VKCTX_SIZE + 176)
VK_ST_OFF_XB                                equ (VKCTX_SIZE + 180)
VK_ST_OFF_Q                                 equ (VKCTX_SIZE + 184)
VK_ST_OFF_K                                 equ (VKCTX_SIZE + 188)
VK_ST_OFF_V                                 equ (VKCTX_SIZE + 192)
VK_ST_OFF_ATT_OUT                           equ (VKCTX_SIZE + 196)
VK_ST_OFF_GATE                              equ (VKCTX_SIZE + 200)
VK_ST_OFF_UP                                equ (VKCTX_SIZE + 204)
VK_ST_OFF_LOGITS                            equ (VKCTX_SIZE + 208)
VK_ST_OFF_INV_FREQ                          equ (VKCTX_SIZE + 212)
VK_ST_OFF_K_CACHE                           equ (VKCTX_SIZE + 216)
VK_ST_OFF_V_CACHE                           equ (VKCTX_SIZE + 220)

; Cached scalars & strides (uint32 / float32)
VK_ST_ATT_SCALE                             equ (VKCTX_SIZE + 224)  ; float32 1/sqrt(head_dim)
VK_ST_GQA_RATIO                             equ (VKCTX_SIZE + 228)  ; uint32 n_heads / n_kv_heads
VK_ST_DIM_STRIDE_W                          equ (VKCTX_SIZE + 232)  ; uint32 (dim + (dim >> scale_shift)) >> 2
VK_ST_Q_STRIDE_W                            equ (VKCTX_SIZE + 236)  ; uint32 (q_dim + (q_dim >> scale_shift)) >> 2
VK_ST_HID_STRIDE_W                          equ (VKCTX_SIZE + 240)  ; uint32 (hidden_dim + (hidden_dim >> scale_shift)) >> 2
VK_ST_LAYER_KV_STRIDE                       equ (VKCTX_SIZE + 244)  ; uint32 kv_dim * max_seq (floats per layer)
VK_ST_FINAL_NORM_W                          equ (VKCTX_SIZE + 248)  ; uint32 (final_norm_ptr - emb_ptr) >> 2

VK_STATE_SIZE                               equ 864                 ; 608 + 252 = 860 -> aligned to 16B
