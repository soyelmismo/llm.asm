; ============================================================================
; qw4_graph.asm — Qwen4-35B-A3B (.qw4bin v1) Pure x86-64 NASM AVX1 + Vulkan 1.3
;   - 40 layers: 30 GDN (linear_attention) + 10 Full-Attn (QSA every 4th layer)
;   - Layer 1 PLE n-gram streaming lookup (hf/ple_ngram.bin pread64 + index mmap)
;   - 4-stream Hyper-Connections (attn_hc, mlp_hc, final_mixer)
;   - 256-expert top-8 MoE (Q2_0) + Shared Expert (Q4_0) + switchable stock/fast router
;   - STRATA TinyLFU VRAM cache (1,345+ slots pre-warmed from split.ram_mask)
;   - c=4 x 64K KV cache (Q2_0 default = 720 MiB, optional Q4_0 = 1.41 GiB)
;   - Zero C, zero libc, 100% AVX1-safe, only libvulkan.so.1
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "vk_constants.inc"
%include "vk_dispatch.inc"
%include "strata_cache.inc"
%include "cpu_common.inc"
%include "qw4_constants.inc"

; --- Local Graph Constants ---
%define QW4_DEFAULT_MAX_SEQ         4096
%define QW4_CPU_THREADS             4
%define QW4_PREFILL_SCRATCH_SLOTS   32          ; 32 * 884,736 B = 27.0 MiB (< 32 MiB staging)
%define QW4_MIN_STRATA_SLOTS        1345        ; guarantees all 1,345 ram_mask experts fit
%define QW4_VRAM_BUDGET_BYTES       3919157657  ; 3.65 GiB (100% resident in RX 470 4 GiB GDDR5)

; Readback buffer layout (16 MiB HOST_VISIBLE | HOST_COHERENT | HOST_CACHED)
%define QW4_RB_META_IDS_B           0           ; 1536 * 4 = 6144 B (TOK/POS/SEQ)
%define QW4_RB_ROUTER_B             8192        ; 512 * 16 * 4 = 32768 B
%define QW4_RB_HIT_LIST_B           65536       ; 4096 * 16 = 65536 B
%define QW4_RB_ARGMAX_B             131072      ; 64 B
%define QW4_RB_TOK_HITS_B           135168      ; 512 * 9 * 4 = 18432 B
%define QW4_RB_X_IO_B               262144      ; 512 * 2048 * 4 = 4194304 B
%define QW4_RB_CPU_OUT_B            4456448     ; 4 * 2048 * 4 = 32768 B
%define QW4_RB_LOGITS_B             4718592     ; 4 * 248320 * 4 = 3973120 B
%define QW4_RB_TOTAL_BYTES          16777216    ; 16.00 MiB

; Pipeline indices (0..7 shared with eng_vk_dispatch_*, 8..16 local, 21 = B32)
%define P_RMSNORM                   ENG_PIPE_RMSNORM
%define P_Q4_GEMM_B1                ENG_PIPE_Q4_GEMM_B1
%define P_Q4_GEMM_B4                ENG_PIPE_Q4_GEMM_B4
%define P_Q4_GEMM_B8                ENG_PIPE_Q4_GEMM_B8
%define P_LMHEAD_B1                 ENG_PIPE_LMHEAD_B1
%define P_LMHEAD_B4                 ENG_PIPE_LMHEAD_B4
%define P_LMHEAD_B8                 ENG_PIPE_LMHEAD_B8
%define P_ARGMAX_PAIRS              ENG_PIPE_ARGMAX_PAIRS
%define P_SWIGLU_PACKED             8
%define P_VEC_ADD                   9
%define P_F32_GEMV                  10
%define P_GATED_RESIDUAL            11
%define P_DELTANET                  12
%define P_PLE_GATE                  13
%define P_QSA_ATTN                  14
%define P_MOE_ROUTER                15
%define P_MOE_Q2_0                  16
%define P_COUNT                     17

; --- QW4State struct offsets (starts with embedded VkCtx) ---
%define QW4S_VKCTX                  0
%define QW4S_CMD_MAIN               (VKCTX_SIZE +   0)
%define QW4S_CMD_MOE                (VKCTX_SIZE +   8)
%define QW4S_CMD_POST               (VKCTX_SIZE +  16)
%define QW4S_CMD_AUX                (VKCTX_SIZE +  24)
%define QW4S_WEIGHTS_BUF            (VKCTX_SIZE +  32)
%define QW4S_WEIGHTS_MEM            (VKCTX_SIZE +  40)
%define QW4S_ARENA_BUF              (VKCTX_SIZE +  48)
%define QW4S_ARENA_MEM              (VKCTX_SIZE +  56)
%define QW4S_READBACK_BUF           (VKCTX_SIZE +  64)
%define QW4S_READBACK_MEM           (VKCTX_SIZE +  72)
%define QW4S_READBACK_PTR           (VKCTX_SIZE +  80)
%define QW4S_KV_BUF                 (VKCTX_SIZE +  88)
%define QW4S_KV_MEM                 (VKCTX_SIZE +  96)
%define QW4S_EXP_CACHE_BUF          (VKCTX_SIZE + 104)
%define QW4S_EXP_CACHE_MEM          (VKCTX_SIZE + 112)
%define QW4S_STATE_BUF              (VKCTX_SIZE + 120)
%define QW4S_STATE_MEM              (VKCTX_SIZE + 128)
%define QW4S_STAGING_BUF            (VKCTX_SIZE + 136)
%define QW4S_STAGING_MEM            (VKCTX_SIZE + 144)
%define QW4S_STAGING_PTR            (VKCTX_SIZE + 152)
%define QW4S_DSL                    (VKCTX_SIZE + 160)
%define QW4S_DPOOL                  (VKCTX_SIZE + 168)
%define QW4S_DSET                   (VKCTX_SIZE + 176)
%define QW4S_PLAYOUT                (VKCTX_SIZE + 184)
%define QW4S_PIPELINES              (VKCTX_SIZE + 192)  ; 24 * 8 = 192 B (ends +384)
%define QW4S_MMAP_BASE              (VKCTX_SIZE + 384)
%define QW4S_MMAP_SIZE              (VKCTX_SIZE + 392)
%define QW4S_LAYER_DESCS            (VKCTX_SIZE + 400)
%define QW4S_GPU_SRC_PTR            (VKCTX_SIZE + 408)
%define QW4S_GPU_BYTES              (VKCTX_SIZE + 416)
%define QW4S_EMB_HOST_PTR           (VKCTX_SIZE + 424)
%define QW4S_EXP_HOST_PTR           (VKCTX_SIZE + 432)
%define QW4S_RAM_MASK_PTR           (VKCTX_SIZE + 440)
%define QW4S_PLE_META_PTR           (VKCTX_SIZE + 448)
%define QW4S_PLE_META_BYTES         (VKCTX_SIZE + 456)
%define QW4S_PLE_BIN_FD             (VKCTX_SIZE + 464)  ; int64 (-1 if closed)
%define QW4S_PLE_IDX_MMAP           (VKCTX_SIZE + 472)  ; void* (0 if unmapped)
%define QW4S_PLE_IDX_SIZE           (VKCTX_SIZE + 480)
%define QW4S_PLE_ENABLED            (VKCTX_SIZE + 488)  ; uint64 (0 or 1)
%define QW4S_N_SLOTS                (VKCTX_SIZE + 496)
%define QW4S_CAP_PER_SLOT           (VKCTX_SIZE + 504)
%define QW4S_KV_MODE                (VKCTX_SIZE + 512)
%define QW4S_KV_TOK_STRIDE_W        (VKCTX_SIZE + 520)
%define QW4S_KV_SEQ_STRIDE_W        (VKCTX_SIZE + 528)
%define QW4S_KV_LAYER_STRIDE_W      (VKCTX_SIZE + 536)
%define QW4S_KV_TOTAL_BYTES         (VKCTX_SIZE + 544)
%define QW4S_STATE_GDN_REC_OFF_F    (VKCTX_SIZE + 552)  ; float offset in state_buf
%define QW4S_STATE_GDN_CONV_OFF_F   (VKCTX_SIZE + 560)
%define QW4S_STATE_PLE_CONV_OFF_F   (VKCTX_SIZE + 568)
%define QW4S_STATE_QSA_IDX_OFF_F    (VKCTX_SIZE + 576)
%define QW4S_QSA_IDX_SLOT_W         (VKCTX_SIZE + 584)  ; 512 + (cap/4)*64
%define QW4S_QSA_IDX_LAYER_W        (VKCTX_SIZE + 592)  ; n_slots * qsa_idx_slot_w
%define QW4S_STATE_TOTAL_BYTES      (VKCTX_SIZE + 600)
%define QW4S_STRATA_SLOTS           (VKCTX_SIZE + 608)
%define QW4S_STRATA_BYTES           (VKCTX_SIZE + 616)
%define QW4S_W_FINAL_HC_NORM        (VKCTX_SIZE + 624)  ; u32
%define QW4S_W_FINAL_HC_DOWN        (VKCTX_SIZE + 628)  ; u32
%define QW4S_W_FINAL_HC_UP          (VKCTX_SIZE + 632)  ; u32
%define QW4S_W_LM_HEAD              (VKCTX_SIZE + 636)  ; u32
%define QW4S_W_PLE_KEY_PROJ         (VKCTX_SIZE + 640)  ; u32
%define QW4S_W_PLE_VAL_PROJ         (VKCTX_SIZE + 644)  ; u32
%define QW4S_W_PLE_NORM_KEY         (VKCTX_SIZE + 648)  ; u32
%define QW4S_W_PLE_NORM_QUERY       (VKCTX_SIZE + 652)  ; u32
%define QW4S_W_PLE_NORM_CONV        (VKCTX_SIZE + 656)  ; u32
%define QW4S_W_PLE_CONV1D           (VKCTX_SIZE + 660)  ; u32
%define QW4S_RMS_EPS                (VKCTX_SIZE + 664)  ; f32 bits
%define QW4S_ROPE_THETA             (VKCTX_SIZE + 668)  ; f32 bits
%define QW4S_EOS_ID                 (VKCTX_SIZE + 672)  ; u32
%define QW4S_HDR_FLAGS              (VKCTX_SIZE + 676)  ; u32
%define QW4S_PLE_LUT_PTRS           (VKCTX_SIZE + 680)  ; 12 * 8 = 96 B (ends +776)
%define QW4S_PREV_CTX               (VKCTX_SIZE + 776)  ; 4 * 2 * 4 = 32 B (ends +808)
%define QW4S_LAYER_SUB_IDX          (VKCTX_SIZE + 808)  ; 40 * 4 = 160 B (ends +968)
%define QW4S_STRUCT_SIZE            (VKCTX_SIZE + 1024)

; --- External Engine Symbols ---
extern vkDeviceWaitIdle
extern vkCmdFillBuffer
extern vkEndCommandBuffer
extern vkrt_init
extern vkrt_free
extern vkrt_create_buffer
extern vkrt_create_mapped_buffer
extern vkrt_create_cached_mapped_buffer
extern vkrt_destroy_buffer
extern vkrt_alloc_cmd_bufs
extern vkrt_submit_wait
extern vkrt_upload_chunked
extern vkrt_barrier
extern vkrt_barrier_compute
extern vkrt_setup_compute_pipelines
extern vkrt_create_pipelines
extern vkrt_destroy_pipelines
extern vkrt_destroy_compute_resources

extern eng_vk_disp_bind
extern eng_vk_cmd_begin
extern eng_vk_cmd_copy
extern eng_vk_submit_async
extern eng_vk_wait_fence
extern eng_vk_dispatch
extern eng_vk_dispatch_3d
extern eng_vk_dispatch_3d_nobarrier
extern eng_vk_dispatch_3d_nobarrier
extern eng_vk_dispatch_q4_gemm
extern eng_vk_dispatch_lmhead_argmax
extern eng_vk_kv_xfer
extern eng_vk_kv_copy_slot

extern eng_strata_init
extern eng_strata_reset
extern eng_strata_lookup
extern eng_strata_prewarm_slot
extern eng_strata_classify_batch
extern eng_strata_stage_promos_batch
extern eng_strata_flush_promos
extern eng_prof_t0
extern eng_prof_pre_moe_ns
extern eng_prof_cpu_miss_ns
extern eng_prof_gpu_wait_ns
extern eng_prof_promo_dma_ns
extern eng_prof_lm_head_ns
extern eng_prof_other_ns

extern eng_cpu_pool_init
extern eng_cpu_pool_free
extern eng_cpu_moe_set_ops
extern eng_cpu_moe_run_misses
extern eng_moe_ops_q2_qw4
extern eng_cpu_q4_embed_lookup
extern eng_fp16_to_f32

extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_munmap
extern sys_pread64
extern sys_clock_ns

extern opt_router_mode
extern opt_model

extern eng_spv_vk_rmsnorm
extern eng_spv_vk_rmsnorm_size
extern eng_spv_vk_swiglu_packed
extern eng_spv_vk_swiglu_packed_size
extern eng_spv_vk_vec_add
extern eng_spv_vk_vec_add_size
extern eng_spv_vk_q4_gemm_b1
extern eng_spv_vk_q4_gemm_b1_size
extern eng_spv_vk_q4_gemm_b4
extern eng_spv_vk_q4_gemm_b4_size
extern eng_spv_vk_q4_gemm_b8
extern eng_spv_vk_q4_gemm_b8_size
extern eng_spv_vk_q4_gemm_b32
extern eng_spv_vk_q4_gemm_b32_size
extern eng_spv_vk_lmhead_argmax_b1
extern eng_spv_vk_lmhead_argmax_b1_size
extern eng_spv_vk_lmhead_argmax_b4
extern eng_spv_vk_lmhead_argmax_b4_size
extern eng_spv_vk_lmhead_argmax_b8
extern eng_spv_vk_lmhead_argmax_b8_size
extern eng_spv_vk_argmax_pairs
extern eng_spv_vk_argmax_pairs_size

global qw4_vk_init
global qw4_vk_free
global qw4_vk_reset_kv
global qw4_vk_reset_slot
global qw4_vk_fill_kv_sat
global qw4_vk_kv_page_bytes
global qw4_vk_export_kv
global qw4_vk_import_kv
global qw4_vk_copy_kv_slot
global qw4_vk_prefill_chunk
global qw4_vk_forward_batch
global qw4_vk_step_batch

section .text

; ============================================================================
; int64 qw4_vk_init(const void *mmap_base [rdi], uint64 mmap_size [rsi],
;                   uint64 max_seq_per_slot [rdx], uint64 n_slots [rcx],
;                   uint64 kv_mode [r8])
; ============================================================================
qw4_vk_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                     ; 8 + 48 + 72 = 128 -> 16B aligned

    mov     r12, rdi                    ; mmap_base
    mov     r13, rsi                    ; mmap_size
    mov     r14, rdx                    ; max_seq_per_slot
    mov     r15, rcx                    ; n_slots
    xor     ebp, ebp
    test    r8, r8
    setnz   bpl                         ; kv_mode (0=Q4_0, 1=Q2_0)

    ; Validate header
    test    r12, r12
    jz      .err_args
    cmp     r13, QW4_OFF_TOKENIZER_ALIGN
    jb      .err_args
    cmp     dword [r12 + QW4_HDR_MAGIC], QW4_MAGIC
    jne     .err_args
    cmp     dword [r12 + QW4_HDR_VERSION], QW4_VERSION
    jne     .err_args

    ; Sanitize max_seq & n_slots
    test    r14, r14
    jnz     .seq_ok
    mov     r14, QW4_DEFAULT_MAX_SEQ
.seq_ok:
    cmp     r14, QW4_MAX_CTX
    jbe     .seq_cap
    mov     r14, QW4_MAX_CTX
.seq_cap:
    test    r15, r15
    jnz     .bs_ok
    mov     r15, 1
.bs_ok:
    cmp     r15, QW4_MAX_SLOTS
    jbe     .bs_cap
    mov     r15, QW4_MAX_SLOTS
.bs_cap:

    ; Zero g_qw4 state
    lea     rbx, [g_qw4]
    ZERO_MEM rbx, QW4S_STRUCT_SIZE
    mov     qword [rbx + QW4S_PLE_BIN_FD], -1

    ; Store host pointers & header fields
    mov     [rbx + QW4S_MMAP_BASE], r12
    mov     [rbx + QW4S_MMAP_SIZE], r13

    mov     rax, [r12 + QW4_HDR_OFF_LAYER_TABLE]
    add     rax, r12
    mov     [rbx + QW4S_LAYER_DESCS], rax

    mov     rax, [r12 + QW4_HDR_OFF_WEIGHTS_GPU]
    add     rax, r12
    mov     [rbx + QW4S_GPU_SRC_PTR], rax
    mov     rax, [r12 + QW4_HDR_WEIGHTS_GPU_BYTES]
    mov     [rbx + QW4S_GPU_BYTES], rax

    mov     rax, [r12 + QW4_HDR_OFF_TOKEN_EMBD]
    add     rax, r12
    mov     [rbx + QW4S_EMB_HOST_PTR], rax

    mov     rax, [r12 + QW4_HDR_OFF_MOE_EXPERTS]
    add     rax, r12
    mov     [rbx + QW4S_EXP_HOST_PTR], rax

    mov     rax, [r12 + QW4_HDR_OFF_RAM_MASK]
    add     rax, r12
    mov     [rbx + QW4S_RAM_MASK_PTR], rax

    mov     rax, [r12 + QW4_HDR_OFF_PLE_NGRAM_META]
    add     rax, r12
    mov     [rbx + QW4S_PLE_META_PTR], rax
    mov     rax, [r12 + QW4_HDR_PLE_NGRAM_META_BYTES]
    mov     [rbx + QW4S_PLE_META_BYTES], rax

    mov     [rbx + QW4S_N_SLOTS], r15
    mov     [rbx + QW4S_CAP_PER_SLOT], r14
    mov     [rbx + QW4S_KV_MODE], rbp

    ; Copy global weight word offsets & hyperparams
    mov     eax, [r12 + QW4_HDR_W_FINAL_HC_NORM]
    mov     [rbx + QW4S_W_FINAL_HC_NORM], eax
    mov     eax, [r12 + QW4_HDR_W_FINAL_HC_DOWN]
    mov     [rbx + QW4S_W_FINAL_HC_DOWN], eax
    mov     eax, [r12 + QW4_HDR_W_FINAL_HC_UP]
    mov     [rbx + QW4S_W_FINAL_HC_UP], eax
    mov     eax, [r12 + QW4_HDR_W_LM_HEAD]
    mov     [rbx + QW4S_W_LM_HEAD], eax
    mov     eax, [r12 + QW4_HDR_W_PLE_KEY_PROJ]
    mov     [rbx + QW4S_W_PLE_KEY_PROJ], eax
    mov     eax, [r12 + QW4_HDR_W_PLE_VAL_PROJ]
    mov     [rbx + QW4S_W_PLE_VAL_PROJ], eax
    mov     eax, [r12 + QW4_HDR_W_PLE_NORM_KEY]
    mov     [rbx + QW4S_W_PLE_NORM_KEY], eax
    mov     eax, [r12 + QW4_HDR_W_PLE_NORM_QUERY]
    mov     [rbx + QW4S_W_PLE_NORM_QUERY], eax
    mov     eax, [r12 + QW4_HDR_W_PLE_NORM_CONV]
    mov     [rbx + QW4S_W_PLE_NORM_CONV], eax
    mov     eax, [r12 + QW4_HDR_W_PLE_CONV1D]
    mov     [rbx + QW4S_W_PLE_CONV1D], eax
    mov     eax, [r12 + QW4_HDR_RMS_EPS]
    mov     [rbx + QW4S_RMS_EPS], eax
    mov     eax, [r12 + QW4_HDR_ROPE_THETA]
    mov     [rbx + QW4S_ROPE_THETA], eax
    mov     eax, [r12 + QW4_HDR_EOS_ID]
    test    eax, eax
    jnz     .eos_ok
    mov     eax, QW4_EOS_ID
.eos_ok:
    mov     [rbx + QW4S_EOS_ID], eax
    mov     eax, [r12 + QW4_HDR_FLAGS]
    mov     [rbx + QW4S_HDR_FLAGS], eax

    ; Build layer_sub_idx[0..39] (0..29 for GDN, 0..9 for Full-Attn)
    mov     rsi, [rbx + QW4S_LAYER_DESCS]
    xor     ecx, ecx                    ; l = 0..39
    xor     edx, edx                    ; gdn_idx
    xor     r8d, r8d                    ; full_idx
.sub_lp:
    cmp     ecx, QW4_N_LAYERS
    jae     .sub_done
    imul    rax, rcx, QW4_LD_SIZE
    test    dword [rsi + rax + QW4_LD_FLAGS], QW4_LFLAG_IS_FULL
    jnz     .sub_full
    mov     [rbx + QW4S_LAYER_SUB_IDX + rcx * 4], edx
    inc     edx
    jmp     .sub_next
.sub_full:
    mov     [rbx + QW4S_LAYER_SUB_IDX + rcx * 4], r8d
    inc     r8d
.sub_next:
    inc     ecx
    jmp     .sub_lp
.sub_done:

    ; KV Cache geometry (10 full-attn layers):
    ;   kv_tok_stride_w   = kv_mode ? 72 (Q2_0) : 144 (Q4_0)
    ;   kv_seq_stride_w   = cap_per_slot * kv_tok_stride_w
    ;   kv_layer_stride_w = n_slots * kv_seq_stride_w
    ;   kv_total_bytes    = 10 * kv_layer_stride_w * 4
    mov     eax, QW4_KV_Q4_TOK_W
    mov     ecx, QW4_KV_Q2_TOK_W
    test    ebp, ebp
    cmovnz  eax, ecx
    mov     [rbx + QW4S_KV_TOK_STRIDE_W], rax
    imul    rax, r14
    mov     [rbx + QW4S_KV_SEQ_STRIDE_W], rax
    imul    rax, r15
    mov     [rbx + QW4S_KV_LAYER_STRIDE_W], rax
    imul    rax, QW4_N_FULL_LAYERS * 4
    mov     [rbx + QW4S_KV_TOTAL_BYTES], rax

    ; State buffer layout (binding 5, float/u32 indices):
    ;   1. gdn_rec  : 30 * n_slots * 524288 floats
    ;   2. gdn_conv : 30 * n_slots * 24576 floats
    ;   3. ple_conv :  1 * n_slots * 73728 floats
    ;   4. qsa_idx  : 10 * n_slots * (512 + (cap_per_slot / 4) * 64) u32 words
    mov     qword [rbx + QW4S_STATE_GDN_REC_OFF_F], 0
    mov     rax, QW4_N_GDN_LAYERS * QW4_GDN_REC_FLOATS
    imul    rax, r15
    mov     [rbx + QW4S_STATE_GDN_CONV_OFF_F], rax

    mov     rcx, QW4_N_GDN_LAYERS * QW4_GDN_CONV_STATE_FLOATS
    imul    rcx, r15
    add     rax, rcx
    mov     [rbx + QW4S_STATE_PLE_CONV_OFF_F], rax

    mov     rcx, QW4_PLE_CONV_STATE_FLOATS
    imul    rcx, r15
    add     rax, rcx
    mov     [rbx + QW4S_STATE_QSA_IDX_OFF_F], rax

    ; qsa_idx_slot_w = 512 + ((cap_per_slot + 3) >> 2) * 64
    lea     rcx, [r14 + 3]
    shr     rcx, 2
    shl     rcx, 6
    add     rcx, 512
    mov     [rbx + QW4S_QSA_IDX_SLOT_W], rcx
    imul    rcx, r15                    ; qsa_idx_layer_w
    mov     [rbx + QW4S_QSA_IDX_LAYER_W], rcx
    imul    rcx, QW4_N_FULL_LAYERS
    add     rax, rcx
    shl     rax, 2                      ; total state_buf bytes
    mov     [rbx + QW4S_STATE_TOTAL_BYTES], rax

    ; STRATA VRAM slot budget:
    ;   total_slots = clamp((7.0 GiB - (weights + kv + state + arena)) / 884736,
    ;                       1345 + 32, 3072)
    mov     rcx, [rbx + QW4S_GPU_BYTES]
    add     rcx, QW4_ARENA_TOTAL_BYTES
    add     rcx, [rbx + QW4S_KV_TOTAL_BYTES]
    add     rcx, [rbx + QW4S_STATE_TOTAL_BYTES]
    mov     rax, QW4_VRAM_BUDGET_BYTES
    sub     rax, rcx
    jc      .strata_min
    xor     edx, edx
    mov     rcx, QW4_EXP_STRIDE_B
    div     rcx
    cmp     rax, QW4_MAX_STRATA_SLOTS
    jbe     .strata_chk_min
    mov     rax, QW4_MAX_STRATA_SLOTS
.strata_chk_min:
    cmp     rax, QW4_MIN_STRATA_SLOTS + QW4_PREFILL_SCRATCH_SLOTS
    jae     .strata_ok
.strata_min:
    mov     rax, QW4_MIN_STRATA_SLOTS + QW4_PREFILL_SCRATCH_SLOTS
.strata_ok:
    mov     rcx, rax
    sub     rcx, QW4_PREFILL_SCRATCH_SLOTS
    mov     [rbx + QW4S_STRATA_SLOTS], rcx
    imul    rax, QW4_EXP_STRIDE_B
    mov     [rbx + QW4S_STRATA_BYTES], rax

    ; 1. Initialize Vulkan 1.3 runtime
    mov     rdi, rbx
    call    vkrt_init
    test    rax, rax
    js      .fail

    ; 2. Allocate 4 command buffers
    mov     rdi, rbx
    mov     esi, 4
    lea     rdx, [rbx + QW4S_CMD_MAIN]
    call    vkrt_alloc_cmd_bufs
    test    rax, rax
    js      .fail

    ; 3a. Binding 0: weights_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, [rbx + QW4S_GPU_BYTES]
    mov     edx, VK_BUF_USAGE_WEIGHTS
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + QW4S_WEIGHTS_BUF]
    lea     r9, [rbx + QW4S_WEIGHTS_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3b. Binding 1: arena_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, QW4_ARENA_TOTAL_BYTES
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + QW4S_ARENA_BUF]
    lea     r9, [rbx + QW4S_ARENA_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3c. Binding 2: readback_buf (16 MiB HOST_CACHED)
    mov     rdi, rbx
    mov     rsi, QW4_RB_TOTAL_BYTES
    mov     edx, VK_BUF_USAGE_ARENA
    lea     rcx, [rbx + QW4S_READBACK_BUF]
    call    vkrt_create_cached_mapped_buffer
    test    rax, rax
    js      .fail

    ; 3d. Binding 3: kv_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, [rbx + QW4S_KV_TOTAL_BYTES]
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + QW4S_KV_BUF]
    lea     r9, [rbx + QW4S_KV_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3e. Binding 4: expert_cache_buf (DEVICE_LOCAL, STRATA Q2_0 + 32 scratch)
    mov     rdi, rbx
    mov     rsi, [rbx + QW4S_STRATA_BYTES]
    mov     edx, VK_BUF_USAGE_WEIGHTS
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + QW4S_EXP_CACHE_BUF]
    lea     r9, [rbx + QW4S_EXP_CACHE_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3f. Binding 5: state_buf (DEVICE_LOCAL, GDN rec + GDN conv + PLE conv + QSA idx)
    mov     rdi, rbx
    mov     rsi, [rbx + QW4S_STATE_TOTAL_BYTES]
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + QW4S_STATE_BUF]
    lea     r9, [rbx + QW4S_STATE_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3g. Persistent 32 MiB staging_buf (HOST_VISIBLE | HOST_COHERENT WC)
    mov     rdi, rbx
    mov     rsi, QW4_STAGING_BYTES
    mov     edx, VK_BUF_USAGE_XFER
    lea     rcx, [rbx + QW4S_STAGING_BUF]
    lea     r8,  [rbx + QW4S_STAGING_MEM]
    lea     r9,  [rbx + QW4S_STAGING_PTR]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .fail

    ; 4. Upload dense weights_gpu in <= 64 MiB chunks
    mov     rdi, rbx
    mov     rsi, [rbx + QW4S_CMD_MAIN]
    mov     rdx, [rbx + QW4S_WEIGHTS_BUF]
    xor     ecx, ecx
    mov     r8,  [rbx + QW4S_GPU_SRC_PTR]
    mov     r9,  [rbx + QW4S_GPU_BYTES]
    call    vkrt_upload_chunked
    test    rax, rax
    js      .fail

    ; 5. Setup 6-binding descriptor set + pipeline layout + P_COUNT primary pipelines
    mov     rax, [rbx + QW4S_WEIGHTS_BUF]
    mov     [rsp + 0], rax
    mov     rax, [rbx + QW4S_ARENA_BUF]
    mov     [rsp + 8], rax
    mov     rax, [rbx + QW4S_READBACK_BUF]
    mov     [rsp + 16], rax
    mov     rax, [rbx + QW4S_KV_BUF]
    mov     [rsp + 24], rax
    mov     rax, [rbx + QW4S_EXP_CACHE_BUF]
    mov     [rsp + 32], rax
    mov     rax, [rbx + QW4S_STATE_BUF]
    mov     [rsp + 40], rax

    mov     rdx, rsp
    sub     rsp, 16
    mov     dword [rsp + 0], P_COUNT
    lea     rax, [rbx + QW4S_PIPELINES]
    mov     [rsp + 8], rax
    mov     rdi, rbx
    lea     rsi, [rbx + QW4S_DSL]
    mov     ecx, QW4_NUM_BINDINGS
    mov     r8d, QW4_PUSH_CONST_SIZE
    lea     r9,  [qw4_spv_table]
    call    vkrt_setup_compute_pipelines
    add     rsp, 16
    test    rax, rax
    js      .fail

    ; 5b. Register extended ENG_PIPE_Q4_GEMM_B32 (slot 21)
    mov     rdi, rbx
    mov     rsi, [rbx + QW4S_PLAYOUT]
    lea     rdx, [qw4_spv_b32_entry]
    mov     ecx, 1
    lea     r8,  [rbx + QW4S_PIPELINES + ENG_PIPE_Q4_GEMM_B32 * 8]
    call    vkrt_create_pipelines
    test    rax, rax
    js      .fail

    ; 5c. Bind shared engine/vk dispatch context
    mov     rdi, rbx
    mov     rsi, [rbx + QW4S_PLAYOUT]
    lea     rdx, [rbx + QW4S_DSET]
    lea     rcx, [rbx + QW4S_PIPELINES]
    call    eng_vk_disp_bind

    ; 6. Initialize STRATA TinyLFU cache (10,240 experts)
    sub     rsp, 64
    mov     qword [rsp + ESC_TOTAL_EXPERTS], QW4_TOTAL_EXPERTS
    mov     rax, [rbx + QW4S_STRATA_SLOTS]
    mov     [rsp + ESC_N_SLOTS], rax
    mov     qword [rsp + ESC_EXPERT_BYTES], QW4_EXP_STRIDE_B
    mov     rax, [rbx + QW4S_STAGING_BUF]
    mov     [rsp + ESC_STAGING_BUF], rax
    mov     rax, [rbx + QW4S_STAGING_PTR]
    mov     [rsp + ESC_STAGING_PTR], rax
    mov     rax, [rbx + QW4S_EXP_CACHE_BUF]
    mov     [rsp + ESC_EXP_CACHE_BUF], rax
    mov     rax, [rbx + QW4S_EXP_HOST_PTR]
    mov     [rsp + ESC_EXP_HOST_PTR], rax
    mov     rdi, rsp
    call    eng_strata_init
    add     rsp, 64

    ; 7. Pre-warm STRATA VRAM cache with all hot experts marked in split.ram_mask
    call    qw4_prewarm_ram_mask
    test    rax, rax
    js      .fail

    ; 8. Open optional PLE n-gram files (<dir>/hf/ple_ngram.bin & ple_ngram_index.bin)
    call    qw4_ple_open

    ; 9. Zero KV cache, state_buf, and prev_ctx
    call    qw4_vk_reset_kv
    test    rax, rax
    js      .fail

    ; 10. Configure Q2_0 SwiGLU MoE ops and 4-thread CPU pool
    lea     rdi, [eng_moe_ops_q2_qw4]
    call    eng_cpu_moe_set_ops
    mov     edi, QW4_CPU_THREADS
    call    eng_cpu_pool_init
    test    rax, rax
    js      .fail

    xor     eax, eax
    jmp     .done

.err_args:
    mov     rax, -2
    jmp     .done
.fail:
    call    qw4_vk_free
    mov     rax, -1
.done:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: int64 qw4_prewarm_ram_mask(void)
; Pre-loads all experts where ram_mask[flat_idx] != 0 into STRATA VRAM via DMA
; in waves of up to 36 experts (36 * 884,736 B = 31.85 MiB < 32 MiB staging).
; ============================================================================
qw4_prewarm_ram_mask:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 8 + 48 + 24 = 80 -> 16B aligned

    lea     rbx, [g_qw4]
    test    dword [rbx + QW4S_HDR_FLAGS], QW4_HFLAG_HAS_RAM_MASK
    jz      .ok

    mov     r12, [rbx + QW4S_RAM_MASK_PTR]
    xor     r13d, r13d                  ; flat_idx = 0..10239
    xor     r14d, r14d                  ; wave_cnt = 0..35
    mov     r15, [rbx + QW4S_CMD_MAIN]

.scan_lp:
    cmp     r13d, QW4_TOTAL_EXPERTS
    jae     .flush_tail
    cmp     byte [r12 + r13], 0
    je      .next_exp

    ; Assign STRATA slot
    mov     edi, r13d
    call    eng_strata_prewarm_slot
    test    eax, eax
    js      .flush_tail                 ; VRAM cache full
    mov     ebp, eax                    ; dst_slot

    ; Begin command buffer on first expert of wave
    test    r14d, r14d
    jnz     .cmd_ready
    mov     rdi, r15
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .err
.cmd_ready:
    ; Copy expert from host mmap -> staging_ptr + wave_cnt * 884736
    mov     rax, r14
    imul    rax, QW4_EXP_STRIDE_B
    mov     [rsp + 0], rax              ; staging_off
    mov     rdi, [rbx + QW4S_STAGING_PTR]
    add     rdi, rax
    mov     rax, r13
    imul    rax, QW4_EXP_STRIDE_B
    mov     rsi, [rbx + QW4S_EXP_HOST_PTR]
    add     rsi, rax
    mov     rcx, QW4_EXP_STRIDE_B >> 3
    rep     movsq

    ; Enqueue DMA copy staging -> expert_cache_buf + dst_slot * 884736
    mov     r8, rbp
    imul    r8, QW4_EXP_STRIDE_B
    mov     rdi, r15
    mov     rsi, [rbx + QW4S_STAGING_BUF]
    mov     rdx, [rsp + 0]
    mov     rcx, [rbx + QW4S_EXP_CACHE_BUF]
    mov     r9,  QW4_EXP_STRIDE_B
    call    eng_vk_cmd_copy

    inc     r14d
    cmp     r14d, 36
    jb      .next_exp

    ; Submit wave
    mov     rdi, rbx
    mov     rsi, r15
    call    qw4_end_submit_wait
    test    rax, rax
    js      .err
    xor     r14d, r14d

.next_exp:
    inc     r13d
    jmp     .scan_lp

.flush_tail:
    test    r14d, r14d
    jz      .ok
    mov     rdi, rbx
    mov     rsi, r15
    call    qw4_end_submit_wait
    test    rax, rax
    js      .err
.ok:
    xor     eax, eax
    jmp     .done
.err:
    mov     rax, -1
.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: void qw4_ple_open(void)
; Opens <dir>/hf/ple_ngram.bin and mmaps <dir>/hf/ple_ngram_index.bin if present.
; Silently leaves QW4S_PLE_ENABLED = 0 if files or metadata are absent.
; ============================================================================
qw4_ple_open:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 168                    ; stat buf (144B) + align (8+32+168=208)

    lea     rbx, [g_qw4]
    mov     qword [rbx + QW4S_PLE_ENABLED], 0

    test    dword [rbx + QW4S_HDR_FLAGS], QW4_HFLAG_HAS_PLE_META
    jz      .done
    cmp     qword [rbx + QW4S_PLE_META_BYTES], 64
    jb      .done
    mov     r12, [rbx + QW4S_PLE_META_PTR]
    cmp     dword [r12 + QW4_PLEM_MAGIC], QW4_PLE_META_MAGIC
    jne     .done

    ; Derive directory prefix from [opt_model]
    mov     rsi, [opt_model]
    test    rsi, rsi
    jz      .done
    xor     ecx, ecx                    ; len
    mov     r8, -1                      ; last_slash
.scan_slash:
    movzx   eax, byte [rsi + rcx]
    test    al, al
    jz      .slash_done
    cmp     al, '/'
    jne     .sc_next
    mov     r8, rcx
.sc_next:
    inc     rcx
    cmp     rcx, 900
    jb      .scan_slash
.slash_done:
    ; Copy dir prefix into g_ple_path_buf
    lea     rdi, [g_ple_path_buf]
    test    r8, r8
    js      .no_slash
    mov     rcx, r8
    inc     rcx                         ; include trailing '/'
    rep     movsb
    jmp     .got_dir
.no_slash:
    mov     byte [rdi], '.'
    mov     byte [rdi + 1], '/'
    add     rdi, 2
.got_dir:
    mov     r13, rdi                    ; r13 = append point after dir/

    ; 1. Open <dir>/hf/ple_ngram.bin
    lea     rsi, [str_ple_bin_rel]
.cp_bin:
    lodsb
    stosb
    test    al, al
    jnz     .cp_bin

    lea     rdi, [g_ple_path_buf]
    call    sys_openat_ro
    test    rax, rax
    js      .done                       ; missing file -> skip cleanly
    mov     [rbx + QW4S_PLE_BIN_FD], rax

    ; 2. Open & mmap <dir>/hf/ple_ngram_index.bin
    mov     rdi, r13
    lea     rsi, [str_ple_idx_rel]
.cp_idx:
    lodsb
    stosb
    test    al, al
    jnz     .cp_idx

    lea     rdi, [g_ple_path_buf]
    call    sys_openat_ro
    test    rax, rax
    js      .close_bin_fail
    mov     rbp, rax                    ; idx_fd

    mov     edi, ebp
    mov     rsi, rsp                    ; struct stat
    call    sys_fstat
    test    rax, rax
    js      .close_idx_fail
    mov     rax, [rsp + 48]             ; st_size (offset 48 on Linux x86-64)
    test    rax, rax
    jz      .close_idx_fail
    mov     [rbx + QW4S_PLE_IDX_SIZE], rax

    mov     rdi, rax
    mov     esi, ebp
    call    sys_mmap_file
    cmp     rax, -4096
    ja      .close_idx_fail
    mov     [rbx + QW4S_PLE_IDX_MMAP], rax

    mov     edi, ebp
    call    sys_close

    ; 3. Pre-resolve LUT pointers [0..11] from ple_ngram_meta
    mov     ecx, [r12 + QW4_PLEM_N_LUTS]
    mov     eax, [r12 + QW4_PLEM_OFF_LUT_TABLE]
    lea     rsi, [r12 + rax]
    xor     edx, edx
.lut_lp:
    cmp     edx, ecx
    jae     .lut_done
    mov     eax, [rsi + 0]              ; fmt_id
    cmp     eax, 12
    jae     .lut_next
    mov     r8d, [rsi + 8]              ; off_f32 (rel to ple_meta_ptr)
    lea     r9, [r12 + r8]
    mov     [rbx + QW4S_PLE_LUT_PTRS + rax * 8], r9
.lut_next:
    add     rsi, QW4_PLEM_LUT_DESC_STRIDE
    inc     edx
    jmp     .lut_lp
.lut_done:
    mov     qword [rbx + QW4S_PLE_ENABLED], 1
    jmp     .done

.close_idx_fail:
    mov     edi, ebp
    call    sys_close
.close_bin_fail:
    mov     edi, [rbx + QW4S_PLE_BIN_FD]
    call    sys_close
    mov     qword [rbx + QW4S_PLE_BIN_FD], -1
.done:
    add     rsp, 168
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void qw4_vk_free(void)
; ============================================================================
qw4_vk_free:
    push    rbx
    push    r12
    sub     rsp, 8

    call    eng_cpu_pool_free

    lea     rbx, [g_qw4]
    ; Close PLE files if open
    mov     rax, [rbx + QW4S_PLE_IDX_MMAP]
    test    rax, rax
    jz      .no_ple_idx
    mov     rdi, rax
    mov     rsi, [rbx + QW4S_PLE_IDX_SIZE]
    call    sys_munmap
    mov     qword [rbx + QW4S_PLE_IDX_MMAP], 0
.no_ple_idx:
    mov     rax, [rbx + QW4S_PLE_BIN_FD]
    test    rax, rax
    js      .no_ple_bin
    mov     edi, eax
    call    sys_close
    mov     qword [rbx + QW4S_PLE_BIN_FD], -1
.no_ple_bin:

    mov     r12, [rbx + VKCTX_DEVICE]
    test    r12, r12
    jz      .free_rt
    mov     rdi, r12
    call    vkDeviceWaitIdle

    ; Destroy extended B32 pipeline (slot 21), then primary pipelines + compute resources
    mov     rdi, rbx
    lea     rsi, [rbx + QW4S_PIPELINES + ENG_PIPE_Q4_GEMM_B32 * 8]
    mov     edx, 1
    call    vkrt_destroy_pipelines

    mov     rdi, rbx
    lea     rsi, [rbx + QW4S_PIPELINES]
    mov     edx, P_COUNT
    lea     rcx, [rbx + QW4S_DSL]
    call    vkrt_destroy_compute_resources

    ; Destroy buffers (4th arg rcx = map** or NULL)
    mov     rdi, rbx
    lea     rsi, [rbx + QW4S_STAGING_BUF]
    lea     rdx, [rbx + QW4S_STAGING_MEM]
    lea     rcx, [rbx + QW4S_STAGING_PTR]
    call    vkrt_destroy_buffer
    mov     rdi, rbx
    lea     rsi, [rbx + QW4S_STATE_BUF]
    lea     rdx, [rbx + QW4S_STATE_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer
    mov     rdi, rbx
    lea     rsi, [rbx + QW4S_EXP_CACHE_BUF]
    lea     rdx, [rbx + QW4S_EXP_CACHE_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer
    mov     rdi, rbx
    lea     rsi, [rbx + QW4S_KV_BUF]
    lea     rdx, [rbx + QW4S_KV_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer
    mov     rdi, rbx
    lea     rsi, [rbx + QW4S_READBACK_BUF]
    lea     rdx, [rbx + QW4S_READBACK_MEM]
    lea     rcx, [rbx + QW4S_READBACK_PTR]
    call    vkrt_destroy_buffer
    mov     rdi, rbx
    lea     rsi, [rbx + QW4S_ARENA_BUF]
    lea     rdx, [rbx + QW4S_ARENA_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer
    mov     rdi, rbx
    lea     rsi, [rbx + QW4S_WEIGHTS_BUF]
    lea     rdx, [rbx + QW4S_WEIGHTS_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

.free_rt:
    mov     rdi, rbx
    call    vkrt_free

    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 qw4_vk_reset_kv(void)
; Zeroes kv_buf, state_buf, and resets prev_ctx[0..3] = [eos, eos].
; ============================================================================
qw4_vk_reset_kv:
    push    rbx
    push    r12
    sub     rsp, 8

    lea     rbx, [g_qw4]
    ; Reset prev_ctx for all 4 slots
    mov     eax, [rbx + QW4S_EOS_ID]
    xor     ecx, ecx
.rst_ctx:
    mov     [rbx + QW4S_PREV_CTX + rcx * 4], eax
    inc     ecx
    cmp     ecx, QW4_MAX_SLOTS * 2
    jb      .rst_ctx

    mov     r12, [rbx + QW4S_CMD_AUX]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    ; vkCmdFillBuffer(cmd, kv_buf, 0, kv_total_bytes, 0)
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_KV_BUF]
    xor     edx, edx
    mov     rcx, [rbx + QW4S_KV_TOTAL_BYTES]
    xor     r8d, r8d
    call    vkCmdFillBuffer

    ; vkCmdFillBuffer(cmd, state_buf, 0, state_total_bytes, 0)
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_STATE_BUF]
    xor     edx, edx
    mov     rcx, [rbx + QW4S_STATE_TOTAL_BYTES]
    xor     r8d, r8d
    call    vkCmdFillBuffer

    mov     rdi, rbx
    mov     rsi, r12
    call    qw4_end_submit_wait
    test    rax, rax
    js      .fail

    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; void qw4_vk_reset_slot(uint32 seq_id [edi])
; Zeroes per-slot GDN rec, GDN conv, PLE conv, QSA indexer state, and prev_ctx.
; ============================================================================
qw4_vk_reset_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16                     ; 8 + 40 + 16 = 64 -> 16B aligned

    lea     rbx, [g_qw4]
    mov     ebp, edi                    ; seq_id (zero-extended)
    cmp     rbp, [rbx + QW4S_N_SLOTS]
    jae     .done

    ; Reset prev_ctx[seq_id] = [eos, eos]
    mov     eax, [rbx + QW4S_EOS_ID]
    mov     [rbx + QW4S_PREV_CTX + rbp * 8 + 0], eax
    mov     [rbx + QW4S_PREV_CTX + rbp * 8 + 4], eax

    mov     r12, [rbx + QW4S_CMD_AUX]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .done

    mov     r14, [rbx + QW4S_STATE_BUF]

    ; 1. Zero GDN rec & GDN conv for 30 GDN layers
    xor     r13d, r13d                  ; g = 0..29
.gdn_lp:
    cmp     r13d, QW4_N_GDN_LAYERS
    jae     .gdn_done

    ; rec offset = (g * n_slots + seq_id) * 524288 * 4
    mov     rax, r13
    imul    rax, [rbx + QW4S_N_SLOTS]
    add     rax, rbp
    imul    rax, QW4_GDN_REC_FLOATS * 4
    mov     rdx, [rbx + QW4S_STATE_GDN_REC_OFF_F]
    shl     rdx, 2
    add     rdx, rax
    mov     rdi, r12
    mov     rsi, r14
    mov     rcx, QW4_GDN_REC_FLOATS * 4
    xor     r8d, r8d
    call    vkCmdFillBuffer

    ; conv offset = (g * n_slots + seq_id) * 24576 * 4
    mov     rax, r13
    imul    rax, [rbx + QW4S_N_SLOTS]
    add     rax, rbp
    imul    rax, QW4_GDN_CONV_STATE_FLOATS * 4
    mov     rdx, [rbx + QW4S_STATE_GDN_CONV_OFF_F]
    shl     rdx, 2
    add     rdx, rax
    mov     rdi, r12
    mov     rsi, r14
    mov     rcx, QW4_GDN_CONV_STATE_FLOATS * 4
    xor     r8d, r8d
    call    vkCmdFillBuffer

    inc     r13d
    jmp     .gdn_lp
.gdn_done:

    ; 2. Zero PLE conv for slot
    mov     rax, rbp
    imul    rax, QW4_PLE_CONV_STATE_FLOATS * 4
    mov     rdx, [rbx + QW4S_STATE_PLE_CONV_OFF_F]
    shl     rdx, 2
    add     rdx, rax
    mov     rdi, r12
    mov     rsi, r14
    mov     rcx, QW4_PLE_CONV_STATE_FLOATS * 4
    xor     r8d, r8d
    call    vkCmdFillBuffer

    ; 3. Zero QSA idx ring (first 512 floats = 2048 B) for 10 full layers
    xor     r13d, r13d
.qsa_lp:
    cmp     r13d, QW4_N_FULL_LAYERS
    jae     .qsa_done
    mov     rax, r13
    imul    rax, [rbx + QW4S_QSA_IDX_LAYER_W]
    mov     rcx, rbp
    imul    rcx, [rbx + QW4S_QSA_IDX_SLOT_W]
    add     rax, rcx
    add     rax, [rbx + QW4S_STATE_QSA_IDX_OFF_F]
    shl     rax, 2
    mov     rdi, r12
    mov     rsi, r14
    mov     rdx, rax
    mov     rcx, [rbx + QW4S_QSA_IDX_SLOT_W]
    shl     rcx, 2
    xor     r8d, r8d
    call    vkCmdFillBuffer
    inc     r13d
    jmp     .qsa_lp
.qsa_done:

    mov     rdi, rbx
    mov     rsi, r12
    call    qw4_end_submit_wait
.done:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 qw4_vk_fill_kv_sat(uint64 sat_pos [rdi], uint64 conc [rsi])
; Benchmark helper: resets KV/state cleanly (returns 0).
; ============================================================================
qw4_vk_fill_kv_sat:
    jmp     qw4_vk_reset_kv

; ============================================================================
; uint64 qw4_vk_kv_page_bytes(uint32 n_toks [edi])
; Returns total bytes for n_toks across 10 full-attn KV layers PLUS per-slot
; recurrent state snapshot (GDN rec + GDN conv + PLE conv + QSA idx + prev_ctx).
; ============================================================================
qw4_vk_kv_page_bytes:
    mov     eax, edi                    ; n_toks (u64)
    lea     rcx, [g_qw4]
    imul    rax, [rcx + QW4S_KV_TOK_STRIDE_W]
    imul    rax, QW4_N_FULL_LAYERS * 4  ; 10-layer KV bytes
    ; Add fixed per-slot state snapshot:
    ;   30*524288*4 + 30*24576*4 + 73728*4 + 10*(512 + ((n_toks+3)>>2)*64)*4 + 8
    mov     rdx, (QW4_N_GDN_LAYERS * (QW4_GDN_REC_FLOATS + QW4_GDN_CONV_STATE_FLOATS) + QW4_PLE_CONV_STATE_FLOATS) * 4 + 8
    add     rax, rdx
    mov     edx, edi
    add     edx, 3
    shr     edx, 2
    shl     rdx, 6                      ; n_groups * 64 words
    add     rdx, 512                    ; + ring 512 words
    imul    rdx, QW4_N_FULL_LAYERS * 4
    add     rax, rdx
    ret

; ============================================================================
; int64 qw4_vk_export_kv(uint32 seq_id [edi], uint32 pos_start [esi],
;                        uint32 n_toks [edx], void *dst_ram [rcx])
; int64 qw4_vk_import_kv(uint32 seq_id [edi], uint32 pos_start [esi],
;                        uint32 n_toks [edx], const void *src_ram [rcx])
; Transfers 10-layer KV cache + per-slot GDN rec, GDN conv, PLE conv, QSA idx,
; and prev_ctx[seq_id][2].
; ============================================================================
qw4_vk_export_kv:
    xor     r8d, r8d                    ; is_import = 0
    jmp     _qw4_vk_xfer_kv

qw4_vk_import_kv:
    mov     r8d, 1                      ; is_import = 1

_qw4_vk_xfer_kv:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, EKV_STRUCT_SIZE + 40   ; 8 + 48 + 120 = 176 -> 16B aligned

    test    edx, edx
    jz      .ok
    test    rcx, rcx
    jz      .err_args

    lea     rbx, [g_qw4]
    mov     r12d, edi                   ; seq_id
    cmp     r12, [rbx + QW4S_N_SLOTS]
    jae     .err_args
    mov     r13d, esi                   ; pos_start
    mov     r14d, edx                   ; n_toks
    lea     rax, [r13 + r14]
    cmp     rax, [rbx + QW4S_CAP_PER_SLOT]
    ja      .err_args
    mov     r15, rcx                    ; ram_ptr
    mov     ebp, r8d                    ; is_import

    ; 1. Transfer 10-layer KV cache via shared eng_vk_kv_xfer
    lea     rax, [rbx + QW4S_VKCTX]
    mov     [rsp + EKV_VKRT_PTR], rax
    mov     rax, [rbx + QW4S_KV_BUF]
    mov     [rsp + EKV_KV_BUF], rax
    test    ebp, ebp
    jnz     .use_stg
    mov     rax, [rbx + QW4S_READBACK_BUF]
    mov     [rsp + EKV_XFER_BUF], rax
    mov     rax, [rbx + QW4S_READBACK_PTR]
    mov     [rsp + EKV_XFER_PTR], rax
    mov     qword [rsp + EKV_XFER_CAP], QW4_RB_TOTAL_BYTES
    jmp     .xfer_set
.use_stg:
    mov     rax, [rbx + QW4S_STAGING_BUF]
    mov     [rsp + EKV_XFER_BUF], rax
    mov     rax, [rbx + QW4S_STAGING_PTR]
    mov     [rsp + EKV_XFER_PTR], rax
    mov     qword [rsp + EKV_XFER_CAP], QW4_STAGING_BYTES
.xfer_set:
    mov     rax, [rbx + QW4S_CMD_AUX]
    mov     [rsp + EKV_CMD_BUF], rax
    mov     dword [rsp + EKV_N_LAYERS], QW4_N_FULL_LAYERS
    mov     rax, [rbx + QW4S_KV_TOK_STRIDE_W]
    shl     rax, 2
    mov     [rsp + EKV_TOK_STRIDE_B], eax
    mov     rax, [rbx + QW4S_KV_SEQ_STRIDE_W]
    shl     rax, 2
    mov     [rsp + EKV_SEQ_STRIDE_B], rax
    mov     rax, [rbx + QW4S_KV_LAYER_STRIDE_W]
    shl     rax, 2
    mov     [rsp + EKV_LAYER_STRIDE_B], rax
    mov     qword [rsp + EKV_BASE_OFF_B], 0

    mov     rdi, rsp
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    mov     r8,  r15
    mov     r9d, ebp
    call    eng_vk_kv_xfer
    test    rax, rax
    js      .done

    ; Advance ram_ptr past 10-layer KV bytes
    mov     rax, r14
    imul    rax, [rbx + QW4S_KV_TOK_STRIDE_W]
    imul    rax, QW4_N_FULL_LAYERS * 4
    add     r15, rax

    ; 2. Transfer prev_ctx[seq_id][2] (8 bytes)
    test    ebp, ebp
    jnz     .imp_ctx
    mov     rax, [rbx + QW4S_PREV_CTX + r12 * 8]
    mov     [r15], rax
    jmp     .ctx_done
.imp_ctx:
    mov     rax, [r15]
    mov     [rbx + QW4S_PREV_CTX + r12 * 8], rax
.ctx_done:
    add     r15, 8

    ; 3. Transfer GDN rec (30 layers x 2 MiB), GDN conv (30 layers x 96 KiB),
    ;    PLE conv (288 KiB), and QSA idx (10 layers x (2048 + n_groups*256) B)
    ;    using staging/readback buffer (16 MiB chunks) via helper _qw4_xfer_state_slice
    xor     r13d, r13d                  ; layer loop index
.gdn_rec_lp:
    cmp     r13d, QW4_N_GDN_LAYERS
    jae     .gdn_rec_done
    mov     rax, r13
    imul    rax, [rbx + QW4S_N_SLOTS]
    add     rax, r12
    imul    rax, QW4_GDN_REC_FLOATS * 4
    mov     rdi, [rbx + QW4S_STATE_GDN_REC_OFF_F]
    shl     rdi, 2
    add     rdi, rax
    mov     rsi, QW4_GDN_REC_FLOATS * 4
    mov     rdx, r15
    mov     ecx, ebp
    call    _qw4_xfer_state_slice
    test    rax, rax
    js      .done
    add     r15, QW4_GDN_REC_FLOATS * 4
    inc     r13d
    jmp     .gdn_rec_lp
.gdn_rec_done:

    xor     r13d, r13d
.gdn_conv_lp:
    cmp     r13d, QW4_N_GDN_LAYERS
    jae     .gdn_conv_done
    mov     rax, r13
    imul    rax, [rbx + QW4S_N_SLOTS]
    add     rax, r12
    imul    rax, QW4_GDN_CONV_STATE_FLOATS * 4
    mov     rdi, [rbx + QW4S_STATE_GDN_CONV_OFF_F]
    shl     rdi, 2
    add     rdi, rax
    mov     rsi, QW4_GDN_CONV_STATE_FLOATS * 4
    mov     rdx, r15
    mov     ecx, ebp
    call    _qw4_xfer_state_slice
    test    rax, rax
    js      .done
    add     r15, QW4_GDN_CONV_STATE_FLOATS * 4
    inc     r13d
    jmp     .gdn_conv_lp
.gdn_conv_done:

    ; PLE conv (288 KiB)
    mov     rax, r12
    imul    rax, QW4_PLE_CONV_STATE_FLOATS * 4
    mov     rdi, [rbx + QW4S_STATE_PLE_CONV_OFF_F]
    shl     rdi, 2
    add     rdi, rax
    mov     rsi, QW4_PLE_CONV_STATE_FLOATS * 4
    mov     rdx, r15
    mov     ecx, ebp
    call    _qw4_xfer_state_slice
    test    rax, rax
    js      .done
    add     r15, QW4_PLE_CONV_STATE_FLOATS * 4

    ; QSA idx (10 layers, (512 + ((n_toks+3)>>2)*64)*4 bytes each)
    lea     rax, [r14 + 3]
    shr     rax, 2
    shl     rax, 6
    add     rax, 512
    shl     rax, 2
    mov     [rsp + EKV_STRUCT_SIZE], rax ; qsa_slice_bytes
    xor     r13d, r13d
.qsa_lp:
    cmp     r13d, QW4_N_FULL_LAYERS
    jae     .ok
    mov     rax, r13
    imul    rax, [rbx + QW4S_QSA_IDX_LAYER_W]
    mov     rcx, r12
    imul    rcx, [rbx + QW4S_QSA_IDX_SLOT_W]
    add     rax, rcx
    add     rax, [rbx + QW4S_STATE_QSA_IDX_OFF_F]
    shl     rax, 2
    mov     rdi, rax
    mov     rsi, [rsp + EKV_STRUCT_SIZE]
    mov     rdx, r15
    mov     ecx, ebp
    call    _qw4_xfer_state_slice
    test    rax, rax
    js      .done
    add     r15, [rsp + EKV_STRUCT_SIZE]
    inc     r13d
    jmp     .qsa_lp

.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
.done:
    add     rsp, EKV_STRUCT_SIZE + 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: int64 _qw4_xfer_state_slice(uint64 state_byte_off [rdi], uint64 nbytes [rsi],
;                                       void *ram_ptr [rdx], uint32 is_import [ecx])
; Transfers <= 16 MiB between state_buf and RAM via readback_buf (export) or staging_buf (import).
_qw4_xfer_state_slice:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16                     ; 8 + 40 + 16 = 64 -> 16B aligned

    lea     rbx, [g_qw4]
    mov     r12, rdi                    ; state_byte_off
    mov     r13, rsi                    ; nbytes
    mov     r14, rdx                    ; ram_ptr
    mov     r15d, ecx                   ; is_import

    test    r15d, r15d
    jnz     .do_import

    ; Export: state_buf -> readback_buf -> ram_ptr
    mov     rdi, [rbx + QW4S_CMD_AUX]
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .err
    mov     rdi, [rbx + QW4S_CMD_AUX]
    mov     rsi, [rbx + QW4S_STATE_BUF]
    mov     rdx, r12
    mov     rcx, [rbx + QW4S_READBACK_BUF]
    xor     r8d, r8d
    mov     r9,  r13
    call    eng_vk_cmd_copy
    mov     rdi, rbx
    mov     rsi, [rbx + QW4S_CMD_AUX]
    call    qw4_end_submit_wait
    test    rax, rax
    js      .err

    mov     rdi, r14
    mov     rsi, [rbx + QW4S_READBACK_PTR]
    mov     rcx, r13
    shr     rcx, 3
    rep     movsq
    xor     eax, eax
    jmp     .done

.do_import:
    ; Import: ram_ptr -> staging_buf -> state_buf
    mov     rdi, [rbx + QW4S_STAGING_PTR]
    mov     rsi, r14
    mov     rcx, r13
    shr     rcx, 3
    rep     movsq

    mov     rdi, [rbx + QW4S_CMD_AUX]
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .err
    mov     rdi, [rbx + QW4S_CMD_AUX]
    mov     rsi, [rbx + QW4S_STAGING_BUF]
    xor     edx, edx
    mov     rcx, [rbx + QW4S_STATE_BUF]
    mov     r8,  r12
    mov     r9,  r13
    call    eng_vk_cmd_copy
    mov     rdi, rbx
    mov     rsi, [rbx + QW4S_CMD_AUX]
    call    qw4_end_submit_wait
    test    rax, rax
    js      .err
    xor     eax, eax
    jmp     .done

.err:
    mov     rax, -1
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 qw4_vk_copy_kv_slot(uint32 dst_seq [edi], uint32 src_seq [esi],
;                           uint32 n_toks [edx])
; Copies 10-layer KV cache + GDN rec/conv + PLE conv + QSA idx + prev_ctx.
; ============================================================================
qw4_vk_copy_kv_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, EKV_STRUCT_SIZE + 24   ; 8 + 48 + 104 = 160 -> 16B aligned

    lea     rbx, [g_qw4]
    mov     r12d, edi                   ; dst_seq
    cmp     r12, [rbx + QW4S_N_SLOTS]
    jae     .err_args
    mov     r13d, esi                   ; src_seq
    cmp     r13, [rbx + QW4S_N_SLOTS]
    jae     .err_args
    mov     r14d, edx                   ; n_toks
    cmp     r14, [rbx + QW4S_CAP_PER_SLOT]
    ja      .err_args

    test    r14d, r14d
    jz      .ok
    cmp     r12d, r13d
    je      .ok

    ; 1. Copy 10-layer KV cache via shared eng_vk_kv_copy_slot
    lea     rax, [rbx + QW4S_VKCTX]
    mov     [rsp + EKV_VKRT_PTR], rax
    mov     rax, [rbx + QW4S_KV_BUF]
    mov     [rsp + EKV_KV_BUF], rax
    mov     qword [rsp + EKV_XFER_BUF], 0
    mov     qword [rsp + EKV_XFER_PTR], 0
    mov     qword [rsp + EKV_XFER_CAP], 0
    mov     rax, [rbx + QW4S_CMD_AUX]
    mov     [rsp + EKV_CMD_BUF], rax
    mov     dword [rsp + EKV_N_LAYERS], QW4_N_FULL_LAYERS
    mov     rax, [rbx + QW4S_KV_TOK_STRIDE_W]
    shl     rax, 2
    mov     [rsp + EKV_TOK_STRIDE_B], eax
    mov     rax, [rbx + QW4S_KV_SEQ_STRIDE_W]
    shl     rax, 2
    mov     [rsp + EKV_SEQ_STRIDE_B], rax
    mov     rax, [rbx + QW4S_KV_LAYER_STRIDE_W]
    shl     rax, 2
    mov     [rsp + EKV_LAYER_STRIDE_B], rax
    mov     qword [rsp + EKV_BASE_OFF_B], 0

    mov     rdi, rsp
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    call    eng_vk_kv_copy_slot
    test    rax, rax
    js      .done

    ; 2. Copy prev_ctx[dst] = prev_ctx[src]
    mov     rax, [rbx + QW4S_PREV_CTX + r13 * 8]
    mov     [rbx + QW4S_PREV_CTX + r12 * 8], rax

    ; 3. VRAM->VRAM copy GDN rec/conv, PLE conv, QSA idx in 1 cmd buffer
    mov     r15, [rbx + QW4S_CMD_AUX]
    mov     rdi, r15
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .err

    xor     ebp, ebp
.cp_gdn_lp:
    cmp     ebp, QW4_N_GDN_LAYERS
    jae     .cp_gdn_done
    mov     rax, rbp
    imul    rax, [rbx + QW4S_N_SLOTS]
    lea     rdx, [rax + r13]            ; src slot
    lea     r8,  [rax + r12]            ; dst slot
    imul    rdx, QW4_GDN_REC_FLOATS * 4
    imul    r8,  QW4_GDN_REC_FLOATS * 4
    mov     rcx, [rbx + QW4S_STATE_GDN_REC_OFF_F]
    shl     rcx, 2
    add     rdx, rcx
    add     r8,  rcx
    mov     rdi, r15
    mov     rsi, [rbx + QW4S_STATE_BUF]
    mov     rcx, rsi
    mov     r9,  QW4_GDN_REC_FLOATS * 4
    call    eng_vk_cmd_copy

    mov     rax, rbp
    imul    rax, [rbx + QW4S_N_SLOTS]
    lea     rdx, [rax + r13]
    lea     r8,  [rax + r12]
    imul    rdx, QW4_GDN_CONV_STATE_FLOATS * 4
    imul    r8,  QW4_GDN_CONV_STATE_FLOATS * 4
    mov     rcx, [rbx + QW4S_STATE_GDN_CONV_OFF_F]
    shl     rcx, 2
    add     rdx, rcx
    add     r8,  rcx
    mov     rdi, r15
    mov     rsi, [rbx + QW4S_STATE_BUF]
    mov     rcx, rsi
    mov     r9,  QW4_GDN_CONV_STATE_FLOATS * 4
    call    eng_vk_cmd_copy
    inc     ebp
    jmp     .cp_gdn_lp
.cp_gdn_done:

    ; PLE conv
    mov     rdx, r13
    mov     r8,  r12
    imul    rdx, QW4_PLE_CONV_STATE_FLOATS * 4
    imul    r8,  QW4_PLE_CONV_STATE_FLOATS * 4
    mov     rcx, [rbx + QW4S_STATE_PLE_CONV_OFF_F]
    shl     rcx, 2
    add     rdx, rcx
    add     r8,  rcx
    mov     rdi, r15
    mov     rsi, [rbx + QW4S_STATE_BUF]
    mov     rcx, rsi
    mov     r9,  QW4_PLE_CONV_STATE_FLOATS * 4
    call    eng_vk_cmd_copy

    ; QSA idx (10 layers)
    lea     rax, [r14 + 3]
    shr     rax, 2
    shl     rax, 6
    add     rax, 512
    shl     rax, 2
    mov     [rsp + EKV_STRUCT_SIZE], rax ; copy_bytes
    xor     ebp, ebp
.cp_qsa_lp:
    cmp     ebp, QW4_N_FULL_LAYERS
    jae     .cp_qsa_done
    mov     rax, rbp
    imul    rax, [rbx + QW4S_QSA_IDX_LAYER_W]
    add     rax, [rbx + QW4S_STATE_QSA_IDX_OFF_F]
    mov     rdx, r13
    imul    rdx, [rbx + QW4S_QSA_IDX_SLOT_W]
    add     rdx, rax
    shl     rdx, 2
    mov     r8,  r12
    imul    r8,  [rbx + QW4S_QSA_IDX_SLOT_W]
    add     r8,  rax
    shl     r8,  2
    mov     rdi, r15
    mov     rsi, [rbx + QW4S_STATE_BUF]
    mov     rcx, rsi
    mov     r9,  [rsp + EKV_STRUCT_SIZE]
    call    eng_vk_cmd_copy
    inc     ebp
    jmp     .cp_qsa_lp
.cp_qsa_done:

    mov     rdi, rbx
    mov     rsi, r15
    call    qw4_end_submit_wait
    test    rax, rax
    js      .err
.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
    jmp     .done
.err:
    mov     rax, -1
.done:
    add     rsp, EKV_STRUCT_SIZE + 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: void qw4_ple_lookup_batch(const uint32 *tok_ids [rdi],
;                                     const uint32 *seq_ids [rsi],
;                                     uint32 B [edx], float *dst_f32 [rcx])
; Computes 16-head n-gram hashes (ng=2,3) using per-slot prev_ctx[slot][2],
; looks up buckets in ple_ngram_index.bin, preads 16 rows from ple_ngram.bin,
; decodes rtr1..4 / lm4..8 / fp16 / mean / zero + FWHT-128 + s_in (+ mean),
; and writes [B, 2048] FP32 into dst_f32.
; ============================================================================
qw4_ple_lookup_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame (344 B; 8 + 48 + 344 = 400 -> 16B aligned):
    ;   [rsp +   0 .. 271] : row_raw_buf (272 B, covers max fp16 256 B + 16 B pad)
    ;   [rsp + 272]        : tok_ids
    ;   [rsp + 280]        : seq_ids
    ;   [rsp + 288]        : dst_f32
    ;   [rsp + 296]        : B (u32)
    ;   [rsp + 300]        : cur_b (u32)
    ;   [rsp + 304]        : mixed2 (u64)
    ;   [rsp + 312]        : mixed3 (u64)
    ;   [rsp + 320]        : cur_h (u32)
    ;   [rsp + 324]        : cur_bucket (u32)
    ;   [rsp + 328]        : cur_out_ptr (u64)
    sub     rsp, 344

    mov     [rsp + 272], rdi
    mov     [rsp + 280], rsi
    mov     [rsp + 288], rcx
    mov     [rsp + 296], edx
    mov     dword [rsp + 300], 0

    lea     rbx, [g_qw4]
    mov     r12, [rbx + QW4S_PLE_META_PTR]

.tok_lp:
    mov     eax, [rsp + 300]
    cmp     eax, [rsp + 296]
    jae     .done

    ; t0 = tok_ids[b], slot = seq_ids ? seq_ids[b] : b
    mov     rcx, [rsp + 272]
    mov     r8d, [rcx + rax * 4]        ; t0 (zero-extended)
    mov     rcx, [rsp + 280]
    mov     edx, eax
    test    rcx, rcx
    jz      .got_slot
    mov     edx, [rcx + rax * 4]
.got_slot:
    ; Load t1 = prev_ctx[slot][0], t2 = prev_ctx[slot][1]; shift history
    mov     r9d,  [rbx + QW4S_PREV_CTX + rdx * 8 + 0] ; t1
    mov     r10d, [rbx + QW4S_PREV_CTX + rdx * 8 + 4] ; t2
    mov     [rbx + QW4S_PREV_CTX + rdx * 8 + 4], r9d
    mov     [rbx + QW4S_PREV_CTX + rdx * 8 + 0], r8d

    ; Hash parameters: mult[3] at off_hash_params + 0
    mov     eax, [r12 + QW4_PLEM_OFF_HASH_PARAMS]
    lea     rsi, [r12 + rax]            ; mult[3], vsizes[16] (+24), offsets[16] (+152)
    imul    r8,  [rsi + 0]              ; t0 * mult[0]
    imul    r9,  [rsi + 8]              ; t1 * mult[1]
    imul    r10, [rsi + 16]             ; t2 * mult[2]
    xor     r8, r9                      ; mixed2
    mov     [rsp + 304], r8
    xor     r8, r10                     ; mixed3
    mov     [rsp + 312], r8

    mov     dword [rsp + 320], 0        ; h = 0..15
.head_lp:
    mov     ecx, [rsp + 320]
    cmp     ecx, QW4_PLE_TOTAL_HEADS
    jae     .next_tok

    ; Compute out_ptr = dst_f32 + (b * 2048 + h * 128) * 4
    mov     eax, [rsp + 300]
    shl     rax, 11                     ; b * 2048
    mov     edx, ecx
    shl     rdx, 7                      ; h * 128
    add     rax, rdx
    shl     rax, 2
    add     rax, [rsp + 288]
    mov     [rsp + 328], rax            ; cur_out_ptr

    ; Compute row_id = (mixed % vsizes[h]) + offsets[h]
    mov     eax, [r12 + QW4_PLEM_OFF_HASH_PARAMS]
    lea     rsi, [r12 + rax]
    mov     rax, [rsp + 304]            ; mixed2
    cmp     ecx, 8
    jb      .use_m2
    mov     rax, [rsp + 312]            ; mixed3
.use_m2:
    mov     r8, [rsi + 24 + rcx * 8]    ; vsize (positive int64)
    cqo
    idiv    r8                          ; rdx = signed remainder
    test    rdx, rdx
    jns     .mod_ok
    add     rdx, r8                     ; Euclidean modulo in [0, vsize)
.mod_ok:
    add     rdx, [rsi + 152 + rcx * 8]  ; rdx = row_id
    mov     r13, rdx                    ; r13 = row_id

    ; Lookup bucket & local_row in ple_ngram_index.bin
    mov     r14, [rbx + QW4S_PLE_IDX_MMAP]
    movzx   ebp, byte [r14 + r13]       ; ebp = bucket
    mov     [rsp + 324], ebp

    ; blk = row_id >> 12; local_row = pref[blk * n_buckets + bucket]
    mov     rax, r13
    shr     rax, 12                     ; blk
    mov     ecx, [r12 + QW4_PLEM_N_BUCKETS]
    imul    rax, rcx
    add     rax, rbp
    mov     rcx, [r12 + QW4_PLEM_NUM_ROWS]
    lea     rsi, [r14 + rcx]            ; pref table base (u32)
    mov     r15d, [rsi + rax * 4]       ; local_row = pref[blk, bucket]

    ; Count occurrences of bucket in [blk*4096 .. row_id-1]
    mov     rax, r13
    and     rax, ~4095                  ; blk_start
    lea     rsi, [r14 + rax]
    mov     rcx, r13
    sub     rcx, rax                    ; rem = row_id & 4095
    test    rcx, rcx
    jz      .cnt_done
.cnt_lp:
    movzx   eax, byte [rsi]
    cmp     eax, ebp
    sete    al
    movzx   eax, al
    add     r15d, eax
    inc     rsi
    dec     rcx
    jnz     .cnt_lp
.cnt_done:

    ; Bucket descriptor at off_buckets + bucket * 32
    mov     eax, [r12 + QW4_PLEM_OFF_BUCKETS]
    mov     ecx, ebp
    shl     rcx, 5                      ; bucket * 32
    lea     r14, [r12 + rax]
    add     r14, rcx                    ; r14 = bdesc
    mov     r13d, [r14 + 24]            ; fmt_id (0..11)

    ; fmt_id == 11 ("zero"): zero 128 floats
    cmp     r13d, 11
    jne     .not_zero
    mov     rdi, [rsp + 328]
    xor     eax, eax
    mov     ecx, 128
    rep     stosd
    jmp     .next_head
.not_zero:
    ; fmt_id == 10 ("mean"): copy mean[bucket][0..127]
    cmp     r13d, 10
    jne     .do_pread
    mov     eax, [r12 + QW4_PLEM_OFF_BUCKET_MEAN]
    lea     rsi, [r12 + rax]
    mov     eax, ebp
    shl     rax, 9                      ; bucket * 512 B
    add     rsi, rax
    mov     rdi, [rsp + 328]
    mov     ecx, 128
    rep     movsd
    jmp     .next_head

.do_pread:
    ; pread64(ple_bin_fd, row_raw_buf, row_bytes, byte_off + local_row * row_bytes)
    mov     edx, [r14 + 20]             ; row_bytes
    mov     rax, r15                    ; local_row (u64)
    imul    rax, rdx
    add     rax, [r14 + 0]              ; file_off = byte_off + local_row * row_bytes
    mov     edi, [rbx + QW4S_PLE_BIN_FD]
    mov     rsi, rsp                    ; row_raw_buf
    mov     rcx, rax
    call    sys_pread64
    cmp     rax, rdx                    ; reject error (<0) or short read (<row_bytes)
    jl      .zero_fallback

    ; fmt_id == 9 ("fp16"): direct 128 fp16 -> f32
    cmp     r13d, 9
    jne     .decode_quant
    mov     rdi, [rsp + 328]
    xor     r8d, r8d
.fp16_lp:
    cmp     r8d, 128
    jae     .next_head
    movzx   eax, word [rsp + r8 * 2]
    call    eng_fp16_to_f32
    vmovss  [rdi + r8 * 4], xmm0
    inc     r8d
    jmp     .fp16_lp

.decode_quant:
    ; Scale is fp16 at row_raw_buf + row_bytes - 2; zero-pad 8 bytes after codes
    mov     edx, [r14 + 20]             ; row_bytes
    sub     edx, 2                      ; code_bytes
    movzx   eax, word [rsp + rdx]
    mov     qword [rsp + rdx], 0        ; zero-pad tail BEFORE eng_fp16_to_f32 clobbers edx
    call    eng_fp16_to_f32
    vmovss  xmm8, xmm0, xmm0            ; xmm8 = scale

    ; r15 = lut_f32 pointer for fmt_id
    mov     r15, [rbx + QW4S_PLE_LUT_PTRS + r13 * 8]
    test    r15, r15
    jz      .zero_fallback
    mov     rdi, [rsp + 328]            ; out_ptr

    cmp     r13d, 4
    jb      .dec_rtr
    cmp     r13d, 4
    je      .dec_lm4
    cmp     r13d, 5
    je      .dec_lm5
    cmp     r13d, 6
    je      .dec_lm6
    cmp     r13d, 7
    je      .dec_lm8

.zero_fallback:
    mov     rdi, [rsp + 328]
    xor     eax, eax
    mov     ecx, 128
    rep     stosd
    jmp     .next_head

.dec_rtr:
    ; rtr1..rtr4: k = fmt_id + 1; bp = (127 - i) * k; state = (pair >> off) & 4095
    lea     r8d, [r13d + 1]             ; k = 1..4
    xor     r9d, r9d                    ; i = 0..127
.rtr_lp:
    cmp     r9d, 128
    jae     .do_fwht
    mov     eax, 127
    sub     eax, r9d
    imul    eax, r8d                    ; bp
    mov     ecx, eax
    and     ecx, 31                     ; off
    shr     eax, 5                      ; wi
    mov     edx, [rsp + rax * 4]
    mov     r10d, [rsp + rax * 4 + 4]
    shl     r10, 32
    or      rdx, r10                    ; pair (u64)
    shr     rdx, cl
    and     edx, 4095                   ; state (0..4095)
    vmovss  xmm0, [r15 + rdx * 4]
    vmulss  xmm0, xmm0, xmm8
    vmovss  [rdi + r9 * 4], xmm0
    inc     r9d
    jmp     .rtr_lp

.dec_lm4:
    xor     r9d, r9d                    ; j = 0..63
.lm4_lp:
    cmp     r9d, 64
    jae     .do_fwht
    movzx   eax, byte [rsp + r9]
    mov     edx, eax
    and     eax, 15
    shr     edx, 4
    vmovss  xmm0, [r15 + rax * 4]
    vmulss  xmm0, xmm0, xmm8
    vmovss  [rdi + r9 * 8 + 0], xmm0
    vmovss  xmm0, [r15 + rdx * 4]
    vmulss  xmm0, xmm0, xmm8
    vmovss  [rdi + r9 * 8 + 4], xmm0
    inc     r9d
    jmp     .lm4_lp

.dec_lm5:
    xor     r9d, r9d                    ; i = 0..127
.lm5_lp:
    cmp     r9d, 128
    jae     .do_fwht
    lea     eax, [r9d + r9d * 4]        ; i * 5
    mov     ecx, eax
    and     ecx, 31
    shr     eax, 5
    mov     edx, [rsp + rax * 4]
    mov     r10d, [rsp + rax * 4 + 4]
    shl     r10, 32
    or      rdx, r10
    shr     rdx, cl
    and     edx, 31
    vmovss  xmm0, [r15 + rdx * 4]
    vmulss  xmm0, xmm0, xmm8
    vmovss  [rdi + r9 * 4], xmm0
    inc     r9d
    jmp     .lm5_lp

.dec_lm6:
    xor     r9d, r9d                    ; g = 0..31 (3 bytes -> 4 codes)
.lm6_lp:
    cmp     r9d, 32
    jae     .do_fwht
    lea     eax, [r9d + r9d * 2]        ; g * 3
    movzx   edx, byte [rsp + rax]
    movzx   ecx, byte [rsp + rax + 1]
    shl     ecx, 8
    or      edx, ecx
    movzx   ecx, byte [rsp + rax + 2]
    shl     ecx, 16
    or      edx, ecx                    ; 24-bit word
    mov     rax, r9
    shl     rax, 4                      ; g * 16 bytes (4 floats)
    mov     ecx, edx
    and     ecx, 63
    vmovss  xmm0, [r15 + rcx * 4]
    vmulss  xmm0, xmm0, xmm8
    vmovss  [rdi + rax + 0], xmm0
    mov     ecx, edx
    shr     ecx, 6
    and     ecx, 63
    vmovss  xmm0, [r15 + rcx * 4]
    vmulss  xmm0, xmm0, xmm8
    vmovss  [rdi + rax + 4], xmm0
    mov     ecx, edx
    shr     ecx, 12
    and     ecx, 63
    vmovss  xmm0, [r15 + rcx * 4]
    vmulss  xmm0, xmm0, xmm8
    vmovss  [rdi + rax + 8], xmm0
    shr     edx, 18
    and     edx, 63
    vmovss  xmm0, [r15 + rdx * 4]
    vmulss  xmm0, xmm0, xmm8
    vmovss  [rdi + rax + 12], xmm0
    inc     r9d
    jmp     .lm6_lp

.dec_lm8:
    xor     r9d, r9d
.lm8_lp:
    cmp     r9d, 128
    jae     .do_fwht
    movzx   eax, byte [rsp + r9]
    vmovss  xmm0, [r15 + rax * 4]
    vmulss  xmm0, xmm0, xmm8
    vmovss  [rdi + r9 * 4], xmm0
    inc     r9d
    jmp     .lm8_lp

.do_fwht:
    ; In-place normalized FWHT-128 on out_ptr (rdi)
    mov     r8d, 1                      ; h = 1, 2, 4, 8, 16, 32, 64
.fwht_stage:
    cmp     r8d, 128
    jae     .fwht_scale
    xor     r9d, r9d                    ; i = 0; i < 128; i += 2*h
.fwht_blk:
    cmp     r9d, 128
    jae     .fwht_next_h
    xor     r10d, r10d                  ; j = 0..h-1
.fwht_bfly:
    cmp     r10d, r8d
    jae     .fwht_next_blk
    lea     eax, [r9d + r10d]
    lea     edx, [eax + r8d]
    vmovss  xmm0, [rdi + rax * 4]
    vmovss  xmm1, [rdi + rdx * 4]
    vaddss  xmm2, xmm0, xmm1
    vsubss  xmm3, xmm0, xmm1
    vmovss  [rdi + rax * 4], xmm2
    vmovss  [rdi + rdx * 4], xmm3
    inc     r10d
    jmp     .fwht_bfly
.fwht_next_blk:
    lea     r9d, [r9d + r8d * 2]
    jmp     .fwht_blk
.fwht_next_h:
    shl     r8d, 1
    jmp     .fwht_stage

.fwht_scale:
    ; Multiply by (1/sqrt(128)) * s_in[bucket] (+ mean[bucket] if has_mean)
    vbroadcastss ymm4, [rel f_inv_sqrt_128]
    mov     eax, [r12 + QW4_PLEM_OFF_BUCKET_S_IN]
    lea     rsi, [r12 + rax]
    mov     eax, [rsp + 324]            ; bucket
    shl     rax, 9                      ; bucket * 512 B
    add     rsi, rax                    ; s_in_ptr
    xor     ecx, ecx
.sin_lp:
    cmp     ecx, 512
    jae     .chk_mean
    vmovups ymm0, [rdi + rcx]
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm0, ymm0, [rsi + rcx]
    vmovups [rdi + rcx], ymm0
    add     rcx, 32
    jmp     .sin_lp

.chk_mean:
    cmp     dword [r14 + 28], 0         ; has_mean
    je      .next_head
    mov     eax, [r12 + QW4_PLEM_OFF_BUCKET_MEAN]
    lea     rsi, [r12 + rax]
    mov     eax, [rsp + 324]
    shl     rax, 9
    add     rsi, rax
    xor     ecx, ecx
.mean_lp:
    cmp     ecx, 512
    jae     .next_head
    vmovups ymm0, [rdi + rcx]
    vaddps  ymm0, ymm0, [rsi + rcx]
    vmovups [rdi + rcx], ymm0
    add     rcx, 32
    jmp     .mean_lp

.next_head:
    inc     dword [rsp + 320]
    jmp     .head_lp

.next_tok:
    inc     dword [rsp + 300]
    jmp     .tok_lp

.done:
    vzeroupper
    add     rsp, 344
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: qw4_dispatch_f32_gemv(cmd [rdi], w_off [esi], x_off [edx], y_off [ecx],
;                                 N [r8d], K [r9d], B [rsp+8], x_stride [rsp+16], y_stride [rsp+24])
; Dispatches ik2_f32_gemv (vk_f32_gemv.comp): grid = (N, B, 1).
; ============================================================================
qw4_dispatch_f32_gemv:
    mov     eax, [rsp + 8]              ; B
    mov     r10d, [rsp + 16]            ; x_stride
    mov     r11d, [rsp + 24]            ; y_stride
    sub     rsp, 40                     ; 8 + 40 = 48 -> 16B aligned
    mov     [rsp + 0], esi              ; w_off
    mov     [rsp + 4], edx              ; x_off
    mov     [rsp + 8], ecx              ; y_off
    mov     [rsp + 12], r8d             ; N
    mov     [rsp + 16], r9d             ; K
    mov     [rsp + 20], eax             ; batch = B
    mov     [rsp + 24], r10d            ; x_stride
    mov     [rsp + 28], r11d            ; y_stride

    mov     esi, P_F32_GEMV
    mov     rdx, rsp
    mov     ecx, 32
    ; r8d already = N (gx)
    mov     r9d, eax                    ; gy = B
    call    eng_vk_dispatch
    add     rsp, 40
    ret

qw4_dispatch_f32_gemv_nobarrier:
    mov     eax, [rsp + 8]              ; B
    mov     r10d, [rsp + 16]            ; x_stride
    mov     r11d, [rsp + 24]            ; y_stride
    sub     rsp, 40                     ; 8 + 40 = 48 -> 16B aligned
    mov     [rsp + 0], esi              ; w_off
    mov     [rsp + 4], edx              ; x_off
    mov     [rsp + 8], ecx              ; y_off
    mov     [rsp + 12], r8d             ; N
    mov     [rsp + 16], r9d             ; K
    mov     [rsp + 20], eax             ; batch = B
    mov     [rsp + 24], r10d            ; x_stride
    mov     [rsp + 28], r11d            ; y_stride

    mov     esi, P_F32_GEMV
    mov     rdx, rsp
    mov     ecx, 32
    mov     r9d, eax                    ; gy = B
    sub     rsp, 16
    mov     dword [rsp + 0], 1          ; gz = 1
    call    eng_vk_dispatch_3d_nobarrier
    add     rsp, 56
    ret

; ============================================================================
; Internal: qw4_dispatch_q4_gemm_strided(cmd [rdi], w_off [esi], x_off [edx], y_off [ecx],
;                                        N [r8d], K [r9d], B [rsp+8], y_stride [rsp+16])
; Dispatches vk_q4_gemm (B1/B4/B8/B32) with explicit y_stride (for K/V [B, 1024]).
; ============================================================================
qw4_dispatch_q4_gemm_strided:
    mov     eax, [rsp + 8]              ; B | optional ENG_Q4_FLAG_NO_BARRIER
    mov     r10d, [rsp + 16]            ; y_stride
    sub     rsp, 40                     ; 8 + 40 = 48 -> 16B aligned
    mov     [rsp + 32], eax             ; save raw B_and_flags
    and     eax, 0x3FFFFFFF             ; B
    mov     [rsp + 0], esi              ; w_off
    mov     [rsp + 4], edx              ; x_off
    mov     [rsp + 8], ecx              ; y_off
    mov     [rsp + 12], r8d             ; N
    mov     [rsp + 16], r9d             ; K
    mov     [rsp + 20], eax             ; batch = B
    mov     [rsp + 24], r9d             ; x_stride = K
    mov     [rsp + 28], r10d            ; y_stride

    cmp     eax, 1
    jbe     .use_b1
    cmp     eax, 4
    jbe     .use_b4
    cmp     eax, 16
    jbe     .use_b8

    mov     esi, ENG_PIPE_Q4_GEMM_B32
    lea     r8d, [r8d + 63]
    shr     r8d, 6                      ; gx = (N + 63) >> 6
    lea     r10d, [eax + 31]
    shr     r10d, 5                     ; gz = (B + 31) >> 5
    jmp     .go
.use_b8:
    mov     esi, P_Q4_GEMM_B8
    lea     r8d, [r8d + 31]
    shr     r8d, 5
    lea     r10d, [eax + 7]
    shr     r10d, 3
    jmp     .go
.use_b4:
    mov     esi, P_Q4_GEMM_B4
    lea     r8d, [r8d + 31]
    shr     r8d, 5
    mov     r10d, 1
    jmp     .go
.use_b1:
    mov     esi, P_Q4_GEMM_B1
    lea     r8d, [r8d + 15]
    shr     r8d, 4
    mov     r10d, 1
.go:
    mov     rdx, rsp
    mov     ecx, 32
    mov     r9d, 1                      ; gy = 1
    test    dword [rsp + 32], ENG_Q4_FLAG_NO_BARRIER
    sub     rsp, 16
    mov     [rsp + 0], r10d             ; gz
    jnz     .go_nb
    call    eng_vk_dispatch_3d
    add     rsp, 56
    ret
.go_nb:
    call    eng_vk_dispatch_3d_nobarrier
    add     rsp, 56
    ret

; ============================================================================
; Internal: qw4_dispatch_hc_pre_mix(cmd [rdi], w_norm [esi], w_down [edx],
;                                   w_up [ecx], w_inj [r8d], B [r9d],
;                                   is_f32_down_up [rsp+8])
; Runs Hyper-Connection pre-mix:
;   HC_PRE (H_STATE -> H_NORM) -> down (H_NORM -> HC_MIX_H) ->
;   HC_SILU_DIV4 (HC_MIX_H in-place) -> up (HC_MIX_H -> HC_UP) ->
;   HC_MIX (HC_UP + H_NORM -> BLOCK_IN)
;   + if w_inj != 0xFFFFFFFF: F32_GEMV(w_inj, H_NORM -> HC_INJ [B, 4])
; ============================================================================
qw4_dispatch_hc_pre_mix:
    mov     r10d, [rsp + 8]             ; is_f32_down_up
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                     ; 8 + 48 + 72 = 128 -> 16B aligned
    ; [rsp +  0..47] : PC buffer (48 B)
    ; [rsp + 48]     : w_norm (u32)
    ; [rsp + 52]     : w_down (u32)
    ; [rsp + 56]     : w_up (u32)
    ; [rsp + 60]     : w_inj (u32)
    ; [rsp + 64]     : is_f32 (u32)

    mov     r12, rdi                    ; cmd
    mov     [rsp + 48], esi
    mov     [rsp + 52], edx
    mov     [rsp + 56], ecx
    mov     [rsp + 60], r8d
    mov     r13d, r9d                   ; B
    mov     [rsp + 64], r10d
    lea     rbx, [g_qw4]

    ; 1. HC_PRE (mode=0): H_STATE -> H_NORM, dispatch (B, 4, 1)
    mov     dword [rsp +  0], QW4_ARENA_H_STATE
    mov     dword [rsp +  4], 0
    mov     dword [rsp +  8], QW4_ARENA_H_NORM
    mov     eax, [rsp + 48]
    mov     [rsp + 12], eax             ; w_norm
    mov     [rsp + 16], r13d            ; batch
    mov     dword [rsp + 20], QW4_DIM   ; 2048
    mov     dword [rsp + 24], QW4_HC_COUNT ; 4
    mov     dword [rsp + 28], 0         ; mode = HC_PRE
    mov     dword [rsp + 32], 0
    mov     eax, [rbx + QW4S_RMS_EPS]
    mov     [rsp + 36], eax
    mov     dword [rsp + 40], 0
    mov     dword [rsp + 44], 0
    mov     rdi, r12
    mov     esi, P_GATED_RESIDUAL
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, r13d
    mov     r9d, QW4_HC_COUNT
    call    eng_vk_dispatch

    ; 1b. Optional block_inject: F32_GEMV([4, 8192] * H_NORM -> HC_INJ [B, 4]), NO BARRIER (parallel with down!)
    mov     esi, [rsp + 60]
    cmp     esi, 0xFFFFFFFF
    je      .skip_inj_early
    sub     rsp, 32
    mov     [rsp + 0], r13d
    mov     dword [rsp + 8], QW4_HC_DIM
    mov     dword [rsp + 16], QW4_HC_COUNT
    mov     rdi, r12
    mov     edx, QW4_ARENA_H_NORM
    mov     ecx, QW4_ARENA_HC_INJ
    mov     r8d, QW4_HC_COUNT           ; N = 4
    mov     r9d, QW4_HC_DIM             ; K = 8192
    call    qw4_dispatch_f32_gemv_nobarrier
    add     rsp, 32
.skip_inj_early:

    ; 2. down: [256, 8192] * H_NORM -> HC_MIX_H
    cmp     dword [rsp + 64], 0
    jne     .down_f32
    sub     rsp, 16
    mov     [rsp + 0], r13d             ; B
    mov     rdi, r12
    mov     esi, [rsp + 16 + 52]        ; w_down
    mov     edx, QW4_ARENA_H_NORM
    mov     ecx, QW4_ARENA_HC_MIX_H
    mov     r8d, QW4_HC_LOWRANK         ; 256
    mov     r9d, QW4_HC_DIM             ; 8192
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16
    jmp     .after_down
.down_f32:
    sub     rsp, 32
    mov     [rsp + 0], r13d             ; B
    mov     dword [rsp + 8], QW4_HC_DIM ; x_stride = 8192
    mov     dword [rsp + 16], QW4_HC_LOWRANK ; y_stride = 256
    mov     rdi, r12
    mov     esi, [rsp + 32 + 52]        ; w_down
    mov     edx, QW4_ARENA_H_NORM
    mov     ecx, QW4_ARENA_HC_MIX_H
    mov     r8d, QW4_HC_LOWRANK
    mov     r9d, QW4_HC_DIM
    call    qw4_dispatch_f32_gemv
    add     rsp, 32
.after_down:

    ; 3. HC_SILU_DIV4 (mode=1): HC_MIX_H in-place, dispatch (B, 1, 1)
    mov     dword [rsp +  0], QW4_ARENA_HC_MIX_H
    mov     dword [rsp +  4], 0
    mov     dword [rsp +  8], QW4_ARENA_HC_MIX_H
    mov     dword [rsp + 12], 0
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], QW4_HC_LOWRANK
    mov     dword [rsp + 24], QW4_HC_COUNT
    mov     dword [rsp + 28], 1         ; mode = HC_SILU_DIV4
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     dword [rsp + 40], 0         ; default 0.25
    mov     dword [rsp + 44], 0
    mov     rdi, r12
    mov     esi, P_GATED_RESIDUAL
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, r13d
    mov     r9d, 1
    call    eng_vk_dispatch

    ; 4. up: [8192, 256] * HC_MIX_H -> HC_UP
    cmp     dword [rsp + 64], 0
    jne     .up_f32
    sub     rsp, 16
    mov     [rsp + 0], r13d
    mov     rdi, r12
    mov     esi, [rsp + 16 + 56]        ; w_up
    mov     edx, QW4_ARENA_HC_MIX_H
    mov     ecx, QW4_ARENA_HC_UP
    mov     r8d, QW4_HC_DIM             ; 8192
    mov     r9d, QW4_HC_LOWRANK         ; 256
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16
    jmp     .after_up
.up_f32:
    sub     rsp, 32
    mov     [rsp + 0], r13d
    mov     dword [rsp + 8], QW4_HC_LOWRANK
    mov     dword [rsp + 16], QW4_HC_DIM
    mov     rdi, r12
    mov     esi, [rsp + 32 + 56]        ; w_up
    mov     edx, QW4_ARENA_HC_MIX_H
    mov     ecx, QW4_ARENA_HC_UP
    mov     r8d, QW4_HC_DIM
    mov     r9d, QW4_HC_LOWRANK
    call    qw4_dispatch_f32_gemv
    add     rsp, 32
.after_up:

    ; 5. HC_MIX (mode=2): HC_UP + H_NORM -> BLOCK_IN, dispatch (B, 1, 1)
    mov     dword [rsp +  0], QW4_ARENA_HC_UP
    mov     dword [rsp +  4], QW4_ARENA_H_NORM
    mov     dword [rsp +  8], QW4_ARENA_BLOCK_IN
    mov     dword [rsp + 12], 0
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], QW4_DIM
    mov     dword [rsp + 24], QW4_HC_COUNT
    mov     dword [rsp + 28], 2         ; mode = HC_MIX
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     dword [rsp + 40], 0
    mov     dword [rsp + 44], 0
    mov     rdi, r12
    mov     esi, P_GATED_RESIDUAL
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, r13d
    mov     r9d, 1
    call    eng_vk_dispatch

.done:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: int64 qw4_run_layer(uint32 layer [edi], uint32 B [esi],
;                               uint32 max_pos [edx], uint32 is_single_slot [ecx],
;                               uint32 skip_moe [r8d])
; Executes 1 full transformer layer (0..39):
;   - Layer 1 PLE (if enabled)
;   - attn_hc + GDN / Full-Attn (QSA) + HC_COMBINE
;   - mlp_hc + Shared Expert + Router + MoE (decode hybrid / prefill GPU waves) + HC_COMBINE
; ============================================================================
qw4_run_layer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame (184 B; 8 + 48 + 184 = 240 -> 16B aligned):
    ;   [rsp +   0 ..  63] : PC scratch (64 B)
    ;   [rsp +  64 .. 127] : EngStrataClassifyParams (64 B)
    ;   [rsp + 128 .. 143] : out_counts3 (12 B + 4 B pad)
    ;   [rsp + 144]        : layer (u32)
    ;   [rsp + 148]        : B (u32)
    ;   [rsp + 152]        : max_pos (u32)
    ;   [rsp + 156]        : is_single_slot (u32)
    ;   [rsp + 160]        : skip_moe (u32)
    ;   [rsp + 164]        : wave_had_prior (u32)
    ;   [rsp + 168]        : n_unique_miss (u32)
    ;   [rsp + 172]        : cur_unique_idx (u32)
    sub     rsp, 184

    mov     [rsp + 144], edi            ; layer
    mov     [rsp + 148], esi            ; B
    mov     [rsp + 152], edx            ; max_pos
    mov     [rsp + 156], ecx            ; is_single_slot
    mov     [rsp + 160], r8d            ; skip_moe

    lea     rbx, [g_qw4]
    mov     eax, edi
    imul    rax, QW4_LD_SIZE
    mov     r14, [rbx + QW4S_LAYER_DESCS]
    add     r14, rax                    ; r14 = LayerDesc*
    mov     r12, [rbx + QW4S_CMD_MAIN]
    mov     r13d, esi                   ; r13d = B

    ; Layer 1 PLE uses staging_buf: flush any open cmd_main (which may hold L0 promo DMAs)
    cmp     dword [rsp + 144], QW4_PLE_LAYER_IDX
    jne     .chk_cmd_open
    cmp     qword [rbx + QW4S_PLE_ENABLED], 0
    je      .chk_cmd_open
    cmp     dword [g_cmd_main_open], 0
    je      .chk_cmd_open
    mov     rdi, rbx
    mov     rsi, r12
    call    qw4_end_submit_wait
    mov     dword [g_cmd_main_open], 0
    test    rax, rax
    js      .fail
.chk_cmd_open:
    cmp     dword [g_cmd_main_open], 0
    jne     .cmd_already_open
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail
    mov     dword [g_cmd_main_open], 1
.cmd_already_open:
    call    sys_clock_ns
    mov     [eng_prof_t0], rax

    ; ------------------------------------------------------------------------
    ; 0. Layer 0: upload META_IDS + token_embd -> HC_INIT_STREAMS
    ; ------------------------------------------------------------------------
    cmp     dword [rsp + 144], 0
    jne     .chk_ple

    ; Copy META_IDS (6144 B) -> arena_buf + 0
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_READBACK_BUF]
    mov     edx, QW4_RB_META_IDS_B
    mov     rcx, [rbx + QW4S_ARENA_BUF]
    xor     r8d, r8d
    mov     r9d, 1536 * 4
    call    eng_vk_cmd_copy

    ; Copy token_embd [B, 2048] from readback_buf + QW4_RB_X_IO_B -> arena_buf + BLOCK_IN
    mov     r9d, r13d
    shl     r9, 13                      ; B * 2048 * 4
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_READBACK_BUF]
    mov     edx, QW4_RB_X_IO_B
    mov     rcx, [rbx + QW4S_ARENA_BUF]
    mov     r8,  QW4_ARENA_BLOCK_IN * 4
    call    eng_vk_cmd_copy

    mov     rdi, r12
    call    qw4_barrier_xfer_to_compute

    ; HC_INIT_STREAMS (mode=4): BLOCK_IN [B, 2048] -> H_STATE [B, 4, 2048]
    mov     dword [rsp +  0], QW4_ARENA_BLOCK_IN
    mov     dword [rsp +  4], 0
    mov     dword [rsp +  8], QW4_ARENA_H_STATE
    mov     dword [rsp + 12], 0
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], QW4_DIM
    mov     dword [rsp + 24], QW4_HC_COUNT
    mov     dword [rsp + 28], 4         ; HC_INIT_STREAMS
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     dword [rsp + 40], 0
    mov     dword [rsp + 44], 0
    mov     rdi, r12
    mov     esi, P_GATED_RESIDUAL
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, r13d
    mov     r9d, 1
    call    eng_vk_dispatch

.chk_ple:
    ; ------------------------------------------------------------------------
    ; 1. Layer 1 PLE n-gram gating + dilated Conv1D (if ple_ngram.bin present)
    ; ------------------------------------------------------------------------
    cmp     dword [rsp + 144], QW4_PLE_LAYER_IDX
    jne     .attn_hc
    cmp     qword [rbx + QW4S_PLE_ENABLED], 0
    je      .attn_hc

    ; Upload g_ple_emb_buf [B, 2048] -> staging_buf -> arena_buf + QW4_ARENA_PLE_EMB
    mov     r9d, r13d
    shl     r9, 13                      ; B * 8192 bytes
    mov     rdi, [rbx + QW4S_STAGING_PTR]
    lea     rsi, [g_ple_emb_buf]
    mov     rcx, r9
    shr     rcx, 3
    rep     movsq

    mov     rdi, r12
    mov     rsi, [rbx + QW4S_STAGING_BUF]
    xor     edx, edx
    mov     rcx, [rbx + QW4S_ARENA_BUF]
    mov     r8,  QW4_ARENA_PLE_EMB * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    qw4_barrier_xfer_to_compute

    ; ple.key_proj: Q4_0 [8192, 2048] * PLE_EMB -> PLE_KEY (NO_BARRIER, parallel with value_proj)
    sub     rsp, 16
    mov     eax, r13d
    or      eax, ENG_Q4_FLAG_NO_BARRIER
    mov     [rsp + 0], eax
    mov     rdi, r12
    mov     esi, [rbx + QW4S_W_PLE_KEY_PROJ]
    mov     edx, QW4_ARENA_PLE_EMB
    mov     ecx, QW4_ARENA_PLE_KEY
    mov     r8d, QW4_HC_DIM             ; 8192
    mov     r9d, QW4_DIM                ; 2048
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; ple.value_proj: Q4_0 [2048, 2048] * PLE_EMB -> PLE_VAL
    sub     rsp, 16
    mov     [rsp + 0], r13d
    mov     rdi, r12
    mov     esi, [rbx + QW4S_W_PLE_VAL_PROJ]
    mov     edx, QW4_ARENA_PLE_EMB
    mov     ecx, QW4_ARENA_PLE_VAL
    mov     r8d, QW4_DIM                ; 2048
    mov     r9d, QW4_DIM                ; 2048
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; PLE_GATE (mode=0): gv -> PLE_GV, gv_norm -> H_NORM, dispatch (B, 4, 1)
    mov     dword [rsp +  0], QW4_ARENA_H_STATE
    mov     dword [rsp +  4], QW4_ARENA_PLE_KEY
    mov     dword [rsp +  8], QW4_ARENA_PLE_VAL
    mov     dword [rsp + 12], QW4_ARENA_PLE_GV
    mov     dword [rsp + 16], QW4_ARENA_H_NORM
    mov     dword [rsp + 20], QW4_ARENA_SEQ_IDS
    mov     eax, [rbx + QW4S_STATE_PLE_CONV_OFF_F]
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], QW4_PLE_CONV_STATE_FLOATS
    mov     eax, [rbx + QW4S_W_PLE_NORM_KEY]
    mov     [rsp + 32], eax
    mov     eax, [rbx + QW4S_W_PLE_NORM_QUERY]
    mov     [rsp + 36], eax
    mov     eax, [rbx + QW4S_W_PLE_NORM_CONV]
    mov     [rsp + 40], eax
    mov     [rsp + 44], r13d            ; batch
    mov     dword [rsp + 48], QW4_DIM   ; 2048
    mov     dword [rsp + 52], QW4_HC_COUNT ; 4
    mov     dword [rsp + 56], 0         ; mode = PLE_GATE
    mov     eax, [rbx + QW4S_RMS_EPS]
    mov     [rsp + 60], eax
    mov     rdi, r12
    mov     esi, P_PLE_GATE
    mov     rdx, rsp
    mov     ecx, 64
    mov     r8d, r13d
    mov     r9d, QW4_HC_COUNT
    call    eng_vk_dispatch

    ; PLE_DILATED_CONV (mode=1): updates H_STATE += gv + silu(conv), dispatch (32, 1, 1)
    mov     eax, [rbx + QW4S_W_PLE_CONV1D]
    mov     [rsp + 32], eax             ; w_norm_key_off = w_conv [8192, 4]
    mov     dword [rsp + 48], QW4_HC_DIM ; C = 8192
    mov     dword [rsp + 56], 1         ; mode = PLE_DILATED_CONV
    mov     rdi, r12
    mov     esi, P_PLE_GATE
    mov     rdx, rsp
    mov     ecx, 64
    mov     r8d, QW4_HC_DIM / 256       ; 32
    mov     r9d, 1
    call    eng_vk_dispatch

.attn_hc:
    ; ------------------------------------------------------------------------
    ; 2. attn_hyper_connection pre-mix (H_STATE -> BLOCK_IN + HC_INJ)
    ; ------------------------------------------------------------------------
    sub     rsp, 16
    mov     dword [rsp + 0], 0          ; Q4_0 down/up
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_ATTN_HC_NORM]
    mov     edx, [r14 + QW4_LD_W_ATTN_HC_DOWN]
    mov     ecx, [r14 + QW4_LD_W_ATTN_HC_UP]
    mov     r8d, [r14 + QW4_LD_W_ATTN_HC_INJ]
    mov     r9d, r13d
    call    qw4_dispatch_hc_pre_mix
    add     rsp, 16

    ; ------------------------------------------------------------------------
    ; 3. Attention block: GDN (30 layers) or Full-Attn QSA (10 layers)
    ; ------------------------------------------------------------------------
    test    dword [r14 + QW4_LD_FLAGS], QW4_LFLAG_IS_FULL
    jnz     .do_full_attn

    ; --- 3A. GatedDeltaNet (linear_attention) ---
    ; Parallel projections from BLOCK_IN: qkv, z, a (NO_BARRIER) + b (WITH barrier)
    sub     rsp, 16
    mov     eax, r13d
    or      eax, ENG_Q4_FLAG_NO_BARRIER
    mov     [rsp + 0], eax
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_GDN_QKV]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_QKV_OR_Q
    mov     r8d, QW4_GDN_QKV_DIM        ; 8192
    mov     r9d, QW4_DIM                ; 2048
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    sub     rsp, 16
    mov     eax, r13d
    or      eax, ENG_Q4_FLAG_NO_BARRIER
    mov     [rsp + 0], eax
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_GDN_Z]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_Z_OR_ATT
    mov     r8d, QW4_GDN_VAL_DIM        ; 4096
    mov     r9d, QW4_DIM                ; 2048
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    sub     rsp, 32
    mov     [rsp + 0], r13d
    mov     dword [rsp + 8], QW4_DIM
    mov     dword [rsp + 16], 64
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_GDN_A]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_KV_AB_TMP
    mov     r8d, QW4_GDN_HV             ; 32
    mov     r9d, QW4_DIM
    call    qw4_dispatch_f32_gemv_nobarrier
    add     rsp, 32

    ; in_proj_b: F32 [32, 2048] -> KV_AB_TMP + 32 (y_stride=64)
    sub     rsp, 32
    mov     [rsp + 0], r13d
    mov     dword [rsp + 8], QW4_DIM
    mov     dword [rsp + 16], 64
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_GDN_B]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_KV_AB_TMP + 32
    mov     r8d, QW4_GDN_HV
    mov     r9d, QW4_DIM
    call    qw4_dispatch_f32_gemv
    add     rsp, 32

    ; Compute GDN layer sub-index g = layer_sub_idx[layer] (0..29)
    mov     eax, [rsp + 144]
    mov     ebp, [rbx + QW4S_LAYER_SUB_IDX + rax * 4] ; g

    ; GDN_CONV_SILU (mode=0): QKV_OR_Q in-place, dispatch (64, 1, 1)
    mov     rax, rbp
    imul    rax, [rbx + QW4S_N_SLOTS]
    imul    rax, QW4_GDN_CONV_STATE_FLOATS
    add     rax, [rbx + QW4S_STATE_GDN_CONV_OFF_F]
    mov     dword [rsp +  0], QW4_ARENA_QKV_OR_Q
    mov     dword [rsp +  4], QW4_ARENA_Z_OR_ATT
    mov     dword [rsp +  8], QW4_ARENA_KV_AB_TMP
    mov     dword [rsp + 12], QW4_ARENA_QKV_OR_Q
    mov     dword [rsp + 16], QW4_ARENA_SEQ_IDS
    mov     [rsp + 20], eax             ; state_off (conv)
    mov     dword [rsp + 24], QW4_GDN_CONV_STATE_FLOATS
    mov     eax, [r14 + QW4_LD_W_GDN_CONV1D]
    mov     [rsp + 28], eax
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     dword [rsp + 40], 64
    mov     dword [rsp + 44], 32
    mov     [rsp + 48], r13d            ; batch = B
    mov     dword [rsp + 52], QW4_GDN_QKV_DIM ; C = 8192
    mov     dword [rsp + 56], 0         ; mode = GDN_CONV_SILU
    mov     eax, [rbx + QW4S_RMS_EPS]
    mov     [rsp + 60], eax
    mov     rdi, r12
    mov     esi, P_DELTANET
    mov     rdx, rsp
    mov     ecx, 64
    mov     r8d, QW4_GDN_QKV_DIM / 128  ; 64
    mov     r9d, 1
    call    eng_vk_dispatch

    ; GDN_STEP (mode=1): writes [B, 4096] -> Z_OR_ATT (reads z before writing out_j!)
    ; Wait: Z_OR_ATT is read at end of token t and overwritten with out_j at same index -> safe in-place!
    mov     rax, rbp
    imul    rax, [rbx + QW4S_N_SLOTS]
    imul    rax, QW4_GDN_REC_FLOATS
    add     rax, [rbx + QW4S_STATE_GDN_REC_OFF_F]
    mov     dword [rsp + 12], QW4_ARENA_Z_OR_ATT
    mov     [rsp + 20], eax             ; state_off (rec)
    mov     dword [rsp + 24], QW4_GDN_REC_FLOATS
    mov     eax, [r14 + QW4_LD_W_GDN_ALOG]
    mov     [rsp + 28], eax
    mov     eax, [r14 + QW4_LD_W_GDN_DT_BIAS]
    mov     [rsp + 32], eax
    mov     eax, [r14 + QW4_LD_W_GDN_NORM]
    mov     [rsp + 36], eax
    ; Single-slot prefill: items=1, n_tokens=B; multi-slot decode: items=B, n_tokens=1
    cmp     dword [rsp + 156], 0
    je      .gdn_multi_slot
    mov     dword [rsp + 48], 1         ; items = 1
    mov     [rsp + 52], r13d            ; n_tokens = B
    mov     r9d, 1                      ; gy = 1
    jmp     .gdn_disp
.gdn_multi_slot:
    mov     [rsp + 48], r13d            ; items = B
    mov     dword [rsp + 52], 1         ; n_tokens = 1
    mov     r9d, r13d                   ; gy = B
.gdn_disp:
    mov     dword [rsp + 56], 1         ; mode = GDN_STEP
    mov     rdi, r12
    mov     esi, P_DELTANET
    mov     rdx, rsp
    mov     ecx, 64
    mov     r8d, QW4_GDN_HV             ; 32 heads
    call    eng_vk_dispatch

    ; out_proj: Q4_0 [2048, 4096] * Z_OR_ATT -> BLOCK_OUT
    sub     rsp, 16
    mov     [rsp + 0], r13d
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_GDN_OUT]
    mov     edx, QW4_ARENA_Z_OR_ATT
    mov     ecx, QW4_ARENA_BLOCK_OUT
    mov     r8d, QW4_DIM                ; 2048
    mov     r9d, QW4_GDN_VAL_DIM        ; 4096
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16
    jmp     .attn_combine

.do_full_attn:
    ; --- 3B. Full Attention (QSA, 16Q/2KV hd=256 + Indexer) ---
    ; Parallel projections from BLOCK_IN: q, k, v (NO_BARRIER) + index_qk (WITH barrier)
    sub     rsp, 16
    mov     eax, r13d
    or      eax, ENG_Q4_FLAG_NO_BARRIER
    mov     [rsp + 0], eax
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_FULL_Q]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_QKV_OR_Q
    mov     r8d, QW4_FULL_Q_GATE_DIM    ; 8192
    mov     r9d, QW4_DIM                ; 2048
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    sub     rsp, 16
    mov     eax, r13d
    or      eax, ENG_Q4_FLAG_NO_BARRIER
    mov     [rsp + 0], eax
    mov     dword [rsp + 8], 1024
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_FULL_K]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_KV_AB_TMP
    mov     r8d, QW4_FULL_KV_DIM        ; 512
    mov     r9d, QW4_DIM
    call    qw4_dispatch_q4_gemm_strided
    add     rsp, 16

    sub     rsp, 16
    mov     eax, r13d
    or      eax, ENG_Q4_FLAG_NO_BARRIER
    mov     [rsp + 0], eax
    mov     dword [rsp + 8], 1024
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_FULL_V]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_KV_AB_TMP + 512
    mov     r8d, QW4_FULL_KV_DIM        ; 512
    mov     r9d, QW4_DIM
    call    qw4_dispatch_q4_gemm_strided
    add     rsp, 16

    ; index_qk_proj: F32 [640, 2048] -> Z_OR_ATT (y_stride = 640)
    sub     rsp, 32
    mov     [rsp + 0], r13d
    mov     dword [rsp + 8], QW4_DIM
    mov     dword [rsp + 16], QW4_IDX_QK_DIM
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_IDX_QK]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_Z_OR_ATT
    mov     r8d, QW4_IDX_QK_DIM         ; 640
    mov     r9d, QW4_DIM
    call    qw4_dispatch_f32_gemv
    add     rsp, 32

    ; Full-attn layer sub-index f = layer_sub_idx[layer] (0..9)
    mov     eax, [rsp + 144]
    mov     ebp, [rbx + QW4S_LAYER_SUB_IDX + rax * 4]

    ; Common QSA push constants
    mov     dword [rsp +  0], QW4_ARENA_QKV_OR_Q
    mov     dword [rsp +  4], QW4_ARENA_KV_AB_TMP ; kv_in_off (mode 0)
    mov     dword [rsp +  8], QW4_ARENA_Z_OR_ATT  ; idx_qk_off
    mov     dword [rsp + 12], QW4_ARENA_KV_AB_TMP ; topk_off (mode 1, 2)
    mov     dword [rsp + 16], QW4_ARENA_POS_IDS
    mov     dword [rsp + 20], QW4_ARENA_SEQ_IDS
    mov     rax, rbp
    imul    rax, [rbx + QW4S_KV_LAYER_STRIDE_W]
    mov     [rsp + 24], eax             ; kv_layer_off
    mov     eax, [rbx + QW4S_KV_SEQ_STRIDE_W]
    mov     [rsp + 28], eax             ; kv_seq_stride_w
    mov     rax, rbp
    imul    rax, [rbx + QW4S_QSA_IDX_LAYER_W]
    add     rax, [rbx + QW4S_STATE_QSA_IDX_OFF_F]
    mov     [rsp + 32], eax             ; idx_state_off
    mov     eax, [rbx + QW4S_QSA_IDX_SLOT_W]
    mov     [rsp + 36], eax             ; idx_slot_stride
    mov     eax, [r14 + QW4_LD_W_FULL_QNORM]
    mov     [rsp + 40], eax
    mov     eax, [r14 + QW4_LD_W_FULL_KNORM]
    mov     [rsp + 44], eax
    mov     eax, [r14 + QW4_LD_W_IDX_QNORM]
    mov     [rsp + 48], eax
    mov     eax, [r14 + QW4_LD_W_IDX_KNORM]
    mov     [rsp + 52], eax
    mov     eax, [rbx + QW4S_ROPE_THETA]
    mov     [rsp + 60], eax

    ; packed_cfg base = (kv_mode << 2) | (B << 4) | (512 << 16)
    mov     eax, [rbx + QW4S_KV_MODE]
    shl     eax, 2
    mov     ecx, r13d
    shl     ecx, 4
    or      eax, ecx
    or      eax, (512 << 16)
    mov     ebp, eax                    ; ebp = packed_cfg base (mode=0)

    ; QSA_ROPE_KV (mode=0): dispatch (25, B, 1)
    mov     [rsp + 56], ebp
    mov     rdi, r12
    mov     esi, P_QSA_ATTN
    mov     rdx, rsp
    mov     ecx, 64
    mov     r8d, 25
    mov     r9d, r13d
    call    eng_vk_dispatch

    ; If max_pos + 1 > 2048 -> QSA_INDEX_TOPK (mode=1): dispatch (1, B, 1)
    cmp     dword [rsp + 152], QW4_IDX_BUDGET
    jb      .qsa_attn_go
    lea     eax, [ebp + 1]
    mov     [rsp + 56], eax
    mov     rdi, r12
    mov     esi, P_QSA_ATTN
    mov     rdx, rsp
    mov     ecx, 64
    mov     r8d, 1
    mov     r9d, r13d
    call    eng_vk_dispatch

.qsa_attn_go:
    ; QSA_ATTN (mode=2): writes [B, 4096] -> Z_OR_ATT, dispatch (16, B, 1)
    mov     dword [rsp + 4], QW4_ARENA_Z_OR_ATT ; out_off in kv_in_off
    lea     eax, [ebp + 2]
    mov     [rsp + 56], eax
    mov     rdi, r12
    mov     esi, P_QSA_ATTN
    mov     rdx, rsp
    mov     ecx, 64
    mov     r8d, QW4_FULL_HQ            ; 16
    mov     r9d, r13d
    call    eng_vk_dispatch

    ; o_proj: Q4_0 [2048, 4096] * Z_OR_ATT -> BLOCK_OUT
    sub     rsp, 16
    mov     [rsp + 0], r13d
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_FULL_O]
    mov     edx, QW4_ARENA_Z_OR_ATT
    mov     ecx, QW4_ARENA_BLOCK_OUT
    mov     r8d, QW4_DIM
    mov     r9d, QW4_FULL_Q_DIM         ; 4096
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

.attn_combine:
    ; ------------------------------------------------------------------------
    ; 4. HC_COMBINE (mode=3): H_STATE += 2*sigmoid(HC_INJ*0.25) * BLOCK_OUT
    ; ------------------------------------------------------------------------
    mov     dword [rsp +  0], QW4_ARENA_BLOCK_OUT
    mov     dword [rsp +  4], QW4_ARENA_HC_INJ
    mov     dword [rsp +  8], QW4_ARENA_H_STATE
    mov     dword [rsp + 12], 0
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], QW4_DIM
    mov     dword [rsp + 24], QW4_HC_COUNT
    mov     dword [rsp + 28], 3         ; HC_COMBINE
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     dword [rsp + 40], 0
    mov     dword [rsp + 44], 0
    mov     rdi, r12
    mov     esi, P_GATED_RESIDUAL
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, r13d
    mov     r9d, 1
    call    eng_vk_dispatch

    ; If skip_moe != 0 (layer 39 when no logits needed), submit cmd_main and return!
    cmp     dword [rsp + 160], 0
    je      .do_moe
    mov     rdi, rbx
    mov     rsi, r12
    call    qw4_end_submit_wait
    mov     dword [g_cmd_main_open], 0
    test    rax, rax
    js      .fail
    xor     eax, eax
    jmp     .done

.do_moe:
    ; ------------------------------------------------------------------------
    ; 5. mlp_hyper_connection pre-mix (H_STATE -> BLOCK_IN + HC_INJ)
    ; ------------------------------------------------------------------------
    sub     rsp, 16
    mov     dword [rsp + 0], 0
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_MLP_HC_NORM]
    mov     edx, [r14 + QW4_LD_W_MLP_HC_DOWN]
    mov     ecx, [r14 + QW4_LD_W_MLP_HC_UP]
    mov     r8d, [r14 + QW4_LD_W_MLP_HC_INJ]
    mov     r9d, r13d
    call    qw4_dispatch_hc_pre_mix
    add     rsp, 16

    ; ------------------------------------------------------------------------
    ; 6. Shared Expert (Q4_0) + Shared Gate (F32) + MoE Router (Softmax Top-8)
    ; ------------------------------------------------------------------------
    ; Parallel from BLOCK_IN: sh_gu (NO_BARRIER) + sh_gate (NO_BARRIER) + router (WITH barrier)
    sub     rsp, 16
    mov     eax, r13d
    or      eax, ENG_Q4_FLAG_NO_BARRIER
    mov     [rsp + 0], eax
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_SH_GU]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_SH_GU
    mov     r8d, QW4_SH_GU_DIM          ; 1024
    mov     r9d, QW4_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    sub     rsp, 32
    mov     [rsp + 0], r13d
    mov     dword [rsp + 8], QW4_DIM
    mov     dword [rsp + 16], 1
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_SH_GATE]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_KV_AB_TMP
    mov     r8d, 1
    mov     r9d, QW4_DIM
    call    qw4_dispatch_f32_gemv_nobarrier
    add     rsp, 32

    ; Select router weight: stock (default) or fast (--router-mode fast)
    mov     eax, [r14 + QW4_LD_W_ROUTER_STOCK]
    cmp     dword [opt_router_mode], 0
    je      .router_w_ok
    test    dword [rbx + QW4S_HDR_FLAGS], QW4_HFLAG_HAS_SPLIT_ROUTERS
    jz      .router_w_ok
    mov     eax, [r14 + QW4_LD_W_ROUTER_FAST]
.router_w_ok:
    ; vk_moe_router_softmax (ROUTER_MODE==2, 48 B PC), dispatch (1, B, 1)
    mov     [rsp +  0], eax             ; w_router_off
    mov     dword [rsp +  4], 0xFFFFFFFF ; no bias
    mov     dword [rsp +  8], QW4_ARENA_BLOCK_IN
    mov     dword [rsp + 12], QW4_DIM
    mov     dword [rsp + 16], QW4_RB_ROUTER_B / 4
    mov     dword [rsp + 20], QW4_N_EXPERTS ; 256
    mov     dword [rsp + 24], QW4_DIM   ; 2048
    mov     dword [rsp + 28], QW4_TOP_K ; 8
    mov     [rsp + 32], r13d            ; batch
    mov     dword [rsp + 36], 0x3F800000 ; 1.0f
    mov     dword [rsp + 40], 0x1EB0C6F7 ; 1e-20f
    mov     dword [rsp + 44], 1         ; norm_topk = 1
    mov     rdi, r12
    mov     esi, P_MOE_ROUTER
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, 1
    mov     r9d, r13d
    call    eng_vk_dispatch

    ; vk_swiglu_packed: SH_GU -> SH_H (N=512), dispatch (8, B, 1)
    mov     dword [rsp +  0], QW4_ARENA_SH_GU
    mov     dword [rsp +  4], QW4_ARENA_SH_H
    mov     dword [rsp +  8], QW4_SH_FF
    mov     [rsp + 12], r13d
    mov     rdi, r12
    mov     esi, P_SWIGLU_PACKED
    mov     rdx, rsp
    mov     ecx, 16
    mov     r8d, QW4_SH_FF / 64         ; 8
    mov     r9d, r13d
    call    eng_vk_dispatch

    ; sh_down: Q4_0 [2048, 512] * SH_H -> BLOCK_OUT
    sub     rsp, 16
    mov     [rsp + 0], r13d
    mov     rdi, r12
    mov     esi, [r14 + QW4_LD_W_SH_DOWN]
    mov     edx, QW4_ARENA_SH_H
    mov     ecx, QW4_ARENA_BLOCK_OUT
    mov     r8d, QW4_DIM
    mov     r9d, QW4_SH_FF
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; For decode (B <= 4): also copy BLOCK_IN to readback_buf for CPU misses
    cmp     r13d, QW4_MAX_SLOTS
    ja      .submit_prefill_router

    mov     rdi, r12
    call    qw4_barrier_compute_to_xfer
    mov     r9d, r13d
    shl     r9, 13                      ; B * 8192 B
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_ARENA_BUF]
    mov     rdx, QW4_ARENA_BLOCK_IN * 4
    mov     rcx, [rbx + QW4S_READBACK_BUF]
    mov     r8,  QW4_RB_X_IO_B
    call    eng_vk_cmd_copy

    mov     rdi, rbx
    mov     rsi, r12
    call    qw4_end_submit_wait
    mov     dword [g_cmd_main_open], 0
    test    rax, rax
    js      .fail
    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_pre_moe_ns], rax

    ; ------------------------------------------------------------------------
    ; 7A. DECODE MoE (B <= 4): STRATA GPU hits overlapped with CPU AVX1 misses
    ; ------------------------------------------------------------------------
    mov     r10, [rbx + QW4S_READBACK_PTR]
    lea     rax, [r10 + QW4_RB_ROUTER_B]
    mov     [rsp + 64 + ESCL_IDS_PTR], rax
    lea     rax, [r10 + QW4_RB_ROUTER_B + 4]
    mov     [rsp + 64 + ESCL_WEIGHTS_PTR], rax
    lea     rax, [r10 + QW4_RB_HIT_LIST_B]
    mov     [rsp + 64 + ESCL_HIT_LIST_PTR], rax
    lea     rax, [g_miss_jobs]
    mov     [rsp + 64 + ESCL_MISS_JOBS_PTR], rax
    lea     rax, [g_promo_ids]
    mov     [rsp + 64 + ESCL_PROMO_IDS_PTR], rax
    mov     [rsp + 64 + ESCL_B], r13d
    mov     dword [rsp + 64 + ESCL_K_USED], QW4_TOP_K
    mov     dword [rsp + 64 + ESCL_ROUTER_STRIDE], 8
    mov     eax, [rsp + 144]            ; layer
    shl     eax, 8                      ; layer * 256
    mov     [rsp + 64 + ESCL_BASE_IDX], eax
    mov     eax, [rsp + 144]
    mov     [rsp + 64 + ESCL_LAYER_VAL], eax
    mov     dword [rsp + 64 + ESCL_K_FILL_FULL], (1 << 16) | 2

    lea     rdi, [rsp + 64]
    lea     rsi, [rsp + 128]
    call    eng_strata_classify_batch

    mov     r15d, [rsp + 128 + ESCR_N_HITS] ; n_hits
    test    r15d, r15d
    jz      .dec_cpu_only

    ; FAST PATH: 100% VRAM hit (n_misses == 0 && n_promos == 0) -> record MoE + combine
    ; directly into cmd_main and keep cmd_main OPEN for Layer L+1 (ZERO extra fences!)
    cmp     dword [rsp + 128 + ESCR_N_MISSES], 0
    jne     .dec_async_moe
    cmp     dword [rsp + 128 + ESCR_N_PROMOS], 0
    jne     .dec_async_moe

    mov     r12, [rbx + QW4S_CMD_MAIN]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail
    mov     dword [g_cmd_main_open], 1

    mov     r9d, r15d
    shl     r9, 4
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_READBACK_BUF]
    mov     edx, QW4_RB_HIT_LIST_B
    mov     rcx, [rbx + QW4S_ARENA_BUF]
    mov     r8,  QW4_ARENA_HIT_LIST * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    qw4_barrier_xfer_to_compute

    mov     dword [rsp +  0], 0
    mov     dword [rsp +  4], QW4_ARENA_BLOCK_IN
    mov     dword [rsp +  8], QW4_ARENA_MOE_HIDDEN
    mov     dword [rsp + 12], 0
    mov     dword [rsp + 16], QW4_MOE_FF
    mov     dword [rsp + 20], QW4_DIM
    mov     dword [rsp + 24], 0
    mov     dword [rsp + 28], 0
    mov     dword [rsp + 32], QW4_ARENA_HIT_LIST
    mov     [rsp + 36], r15d
    mov     dword [rsp + 40], QW4_DIM
    mov     dword [rsp + 44], QW4_MOE_FF
    mov     rdi, r12
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, QW4_MOE_FF
    mov     r9d, r15d
    call    eng_vk_dispatch

    mov     dword [rsp +  0], 1
    mov     dword [rsp +  4], QW4_ARENA_MOE_HIDDEN
    mov     dword [rsp +  8], QW4_ARENA_MOE_OUT
    mov     dword [rsp + 16], QW4_DIM
    mov     dword [rsp + 20], QW4_MOE_FF
    mov     dword [rsp + 24], 0
    mov     dword [rsp + 40], QW4_MOE_FF
    mov     dword [rsp + 44], QW4_DIM
    mov     rdi, r12
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, QW4_DIM
    mov     r9d, r13d
    call    eng_vk_dispatch
    jmp     .finish_moe_combine

.dec_async_moe:
    ; Record cmd_moe for GPU hits and submit ASYNC!
    mov     rdi, [rbx + QW4S_CMD_MOE]
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    ; Copy hit_list -> arena_buf + HIT_LIST
    mov     r9d, r15d
    shl     r9, 4                       ; n_hits * 16 B
    mov     rdi, [rbx + QW4S_CMD_MOE]
    mov     rsi, [rbx + QW4S_READBACK_BUF]
    mov     edx, QW4_RB_HIT_LIST_B
    mov     rcx, [rbx + QW4S_ARENA_BUF]
    mov     r8,  QW4_ARENA_HIT_LIST * 4
    call    eng_vk_cmd_copy
    mov     rdi, [rbx + QW4S_CMD_MOE]
    call    qw4_barrier_xfer_to_compute

    ; P_MOE_Q2_0 mode=0 (gate_up + SwiGLU): dispatch (512, n_hits, 1)
    mov     dword [rsp +  0], 0
    mov     dword [rsp +  4], QW4_ARENA_BLOCK_IN
    mov     dword [rsp +  8], QW4_ARENA_MOE_HIDDEN
    mov     dword [rsp + 12], 0
    mov     dword [rsp + 16], QW4_MOE_FF ; N = 512
    mov     dword [rsp + 20], QW4_DIM    ; K = 2048
    mov     dword [rsp + 24], 0
    mov     dword [rsp + 28], 0
    mov     dword [rsp + 32], QW4_ARENA_HIT_LIST
    mov     [rsp + 36], r15d             ; n_hits
    mov     dword [rsp + 40], QW4_DIM    ; x_stride = 2048
    mov     dword [rsp + 44], QW4_MOE_FF ; y_stride = 512
    mov     rdi, [rbx + QW4S_CMD_MOE]
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, QW4_MOE_FF
    mov     r9d, r15d
    call    eng_vk_dispatch

    ; P_MOE_Q2_0 mode=1 (down + accum): dispatch (2048, B, 1)
    mov     dword [rsp +  0], 1
    mov     dword [rsp +  4], QW4_ARENA_MOE_HIDDEN
    mov     dword [rsp +  8], QW4_ARENA_MOE_OUT
    mov     dword [rsp + 16], QW4_DIM    ; N = 2048
    mov     dword [rsp + 20], QW4_MOE_FF ; K = 512
    mov     dword [rsp + 24], 0          ; overwrite MOE_OUT
    mov     dword [rsp + 40], QW4_MOE_FF ; x_stride = 512
    mov     dword [rsp + 44], QW4_DIM    ; y_stride = 2048
    mov     rdi, [rbx + QW4S_CMD_MOE]
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, QW4_DIM
    mov     r9d, r13d
    call    eng_vk_dispatch

    mov     rdi, [rbx + QW4S_CMD_MOE]
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail
    mov     rdi, [rbx + QW4S_CMD_MOE]
    call    eng_vk_submit_async
    test    rax, rax
    js      .fail

.dec_cpu_only:
    ; Run CPU AVX1 misses overlapped with GPU
    mov     esi, [rsp + 128 + ESCR_N_MISSES]
    test    esi, esi
    jz      .dec_stage_promos
    call    sys_clock_ns
    mov     [eng_prof_t0], rax
    mov     esi, [rsp + 128 + ESCR_N_MISSES]
    mov     r10, [rbx + QW4S_READBACK_PTR]
    lea     rdi, [g_miss_jobs]
    mov     rdx, [rbx + QW4S_EXP_HOST_PTR]
    lea     rcx, [r10 + QW4_RB_X_IO_B]
    lea     r8,  [r10 + QW4_RB_CPU_OUT_B]
    mov     r9d, r13d
    call    eng_cpu_moe_run_misses
    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_cpu_miss_ns], rax

.dec_stage_promos:
    mov     edx, [rsp + 128 + ESCR_N_PROMOS]
    test    edx, edx
    jz      .dec_wait_gpu
    call    sys_clock_ns
    mov     [eng_prof_t0], rax
    mov     edx, [rsp + 128 + ESCR_N_PROMOS]
    mov     edi, [rsp + 144]
    shl     edi, 8
    lea     rsi, [g_promo_ids]
    call    eng_strata_stage_promos_batch
    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_promo_dma_ns], rax

.dec_wait_gpu:
    test    r15d, r15d
    jz      .dec_post
    call    sys_clock_ns
    mov     [eng_prof_t0], rax
    call    eng_vk_wait_fence
    push    rax
    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_gpu_wait_ns], rax
    pop     rax
    test    rax, rax
    js      .fail

.dec_post:
    ; Record post-MoE directly into cmd_main (keep OPEN for Layer L+1!)
    mov     r12, [rbx + QW4S_CMD_MAIN]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail
    mov     dword [g_cmd_main_open], 1

    mov     rdi, r12
    call    eng_strata_flush_promos

    ; Merge CPU misses into MOE_OUT
    cmp     dword [rsp + 128 + ESCR_N_MISSES], 0
    je      .dec_shared_gate
    test    r15d, r15d
    jnz     .dec_add_cpu
    ; n_hits == 0: copy rb_cpu_out -> arena MOE_OUT
    mov     r9d, r13d
    shl     r9, 13
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_READBACK_BUF]
    mov     edx, QW4_RB_CPU_OUT_B
    mov     rcx, [rbx + QW4S_ARENA_BUF]
    mov     r8,  QW4_ARENA_MOE_OUT * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    qw4_barrier_xfer_to_compute
    jmp     .dec_shared_gate
.dec_add_cpu:
    ; Zero-copy merge: vk_vec_add mode=1 (arena[MOE_OUT] += readback[CPU_OUT])
    mov     dword [rsp +  0], 1
    mov     dword [rsp +  4], QW4_ARENA_MOE_OUT
    mov     dword [rsp +  8], QW4_RB_CPU_OUT_B / 4
    mov     dword [rsp + 12], 0
    mov     dword [rsp + 16], 0
    mov     dword [rsp + 20], QW4_DIM
    mov     [rsp + 24], r13d
    mov     dword [rsp + 28], QW4_DIM
    mov     rdi, r12
    mov     esi, P_VEC_ADD
    mov     rdx, rsp
    mov     ecx, 32
    mov     r8d, QW4_DIM / 64           ; 32
    mov     r9d, r13d
    call    eng_vk_dispatch

.dec_shared_gate:
    jmp     .finish_moe_combine

    ; ------------------------------------------------------------------------
    ; 7B. PREFILL MoE (B > 4): GPU STRATA hits + GPU-streamed miss waves (<=32 exps/wave)
    ; ------------------------------------------------------------------------
.submit_prefill_router:
    mov     rdi, rbx
    mov     rsi, r12
    call    qw4_end_submit_wait
    mov     dword [g_cmd_main_open], 0
    test    rax, rax
    js      .fail

    ; Scan all B * 8 router entries:
    ;   - hits  -> rb_hit_list[0..n_hits-1]
    ;   - misses -> mark g_pf_miss_used[exp_id] = 1, collect unique list g_pf_miss_uniq[]
    lea     rdi, [g_pf_miss_slot]
    mov     eax, 0xFF
    mov     ecx, QW4_N_EXPERTS * 4
    rep     stosb                       ; fill with -1

    mov     r10, [rbx + QW4S_READBACK_PTR]
    ; Zero tok_hits[0..B-1] (B * 9 dwords)
    lea     rdi, [r10 + QW4_RB_TOK_HITS_B]
    xor     eax, eax
    mov     ecx, r13d
    imul    ecx, 9
    rep     stosd
    lea     r14, [r10 + QW4_RB_ROUTER_B]
    lea     r15, [r10 + QW4_RB_HIT_LIST_B]
    xor     ebp, ebp                    ; n_hits = 0
    mov     dword [rsp + 168], 0        ; n_unique_miss = 0
    mov     dword [rsp + 164], 0        ; wave_had_prior = 0

    mov     r8d, [rsp + 144]            ; layer
    shl     r8d, 8                      ; base_idx = layer * 256
    xor     r9d, r9d                    ; b = 0..B-1
.pf_b_lp:
    cmp     r9d, r13d
    jae     .pf_scan_done
    xor     ecx, ecx                    ; k = 0..7
.pf_k_lp:
    cmp     ecx, QW4_TOP_K
    jae     .pf_next_b
    mov     eax, r9d
    shl     eax, 3
    add     eax, ecx                    ; idx = b*8 + k
    mov     edx, [r14 + rax * 8 + 0]    ; exp_id
    mov     r11d, [r14 + rax * 8 + 4]   ; weight_bits
    lea     edi, [r8d + edx]            ; flat_idx
    push    rcx
    push    rdx
    push    r8
    push    r9                          ; 4 pushes (32B) keep 16B alignment; eng_strata_lookup preserves r11
    call    eng_strata_lookup           ; eax = slot or -1
    pop     r9
    pop     r8
    pop     rdx
    pop     rcx
    test    eax, eax
    js      .pf_is_miss
    ; Hit: write {b, hit_idx=ebp, slot=eax, weight=r11d} + record in tok_hits[b]
    mov     r10, rbp
    shl     r10, 4
    mov     [r15 + r10 + 0], r9d
    mov     [r15 + r10 + 4], ebp
    mov     [r15 + r10 + 8], eax
    mov     [r15 + r10 + 12], r11d
    mov     r10, [rbx + QW4S_READBACK_PTR]
    add     r10, QW4_RB_TOK_HITS_B
    imul    rax, r9, 36
    add     r10, rax
    mov     eax, [r10]
    mov     [r10 + rax * 4 + 4], ebp
    inc     eax
    mov     [r10], eax
    inc     ebp
    jmp     .pf_next_k
.pf_is_miss:
    ; Mark exp_id (edx) in unique miss list if not yet seen
    lea     r10, [g_pf_miss_slot]
    cmp     dword [r10 + rdx * 4], -1
    jne     .pf_next_k
    mov     eax, [rsp + 168]            ; n_unique_miss
    mov     [r10 + rdx * 4], eax
    lea     r10, [g_pf_miss_uniq]
    mov     [r10 + rax * 4], edx
    inc     dword [rsp + 168]
.pf_next_k:
    inc     ecx
    jmp     .pf_k_lp
.pf_next_b:
    inc     r9d
    jmp     .pf_b_lp
.pf_scan_done:

    ; Wave 0: dispatch all STRATA hits (if ebp > 0)
    test    ebp, ebp
    jz      .pf_miss_waves_start

    mov     r12, [rbx + QW4S_CMD_MOE]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     r9, rbp
    shl     r9, 4
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_READBACK_BUF]
    mov     edx, QW4_RB_HIT_LIST_B
    mov     rcx, [rbx + QW4S_ARENA_BUF]
    mov     r8,  QW4_ARENA_HIT_LIST * 4
    call    eng_vk_cmd_copy
    mov     r9d, r13d
    imul    r9, 36
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_READBACK_BUF]
    mov     edx, QW4_RB_TOK_HITS_B
    mov     rcx, [rbx + QW4S_ARENA_BUF]
    mov     r8,  QW4_ARENA_TOK_HITS * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    qw4_barrier_xfer_to_compute

    ; mode 0
    mov     dword [rsp +  0], 0
    mov     dword [rsp +  4], QW4_ARENA_BLOCK_IN
    mov     dword [rsp +  8], QW4_ARENA_MOE_HIDDEN
    mov     dword [rsp + 12], 0
    mov     dword [rsp + 16], QW4_MOE_FF
    mov     dword [rsp + 20], QW4_DIM
    mov     dword [rsp + 24], 0
    mov     dword [rsp + 28], 0
    mov     dword [rsp + 32], QW4_ARENA_HIT_LIST
    mov     [rsp + 36], ebp
    mov     dword [rsp + 40], QW4_DIM
    mov     dword [rsp + 44], QW4_MOE_FF
    mov     rdi, r12
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, QW4_MOE_FF
    mov     r9d, ebp
    call    eng_vk_dispatch

    ; mode 1 (add_flag = 0, indexed via QW4_ARENA_TOK_HITS)
    mov     dword [rsp +  0], 1
    mov     dword [rsp +  4], QW4_ARENA_MOE_HIDDEN
    mov     dword [rsp +  8], QW4_ARENA_MOE_OUT
    mov     dword [rsp + 12], QW4_ARENA_TOK_HITS
    mov     dword [rsp + 16], QW4_DIM
    mov     dword [rsp + 20], QW4_MOE_FF
    mov     dword [rsp + 24], 0
    mov     dword [rsp + 40], QW4_MOE_FF
    mov     dword [rsp + 44], QW4_DIM
    mov     rdi, r12
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, QW4_DIM
    mov     r9d, r13d
    call    eng_vk_dispatch

    mov     rdi, rbx
    mov     rsi, r12
    call    qw4_end_submit_wait
    test    rax, rax
    js      .fail
    mov     dword [rsp + 164], 1        ; wave_had_prior = 1

.pf_miss_waves_start:
    mov     dword [rsp + 172], 0        ; cur_unique_idx = 0

.pf_wave_lp:
    mov     eax, [rsp + 172]
    cmp     eax, [rsp + 168]            ; cur_unique_idx >= n_unique_miss
    jae     .pf_waves_done

    ; w_cnt = min(32, n_unique_miss - cur_unique_idx)
    mov     ecx, [rsp + 168]
    sub     ecx, eax
    cmp     ecx, QW4_PREFILL_SCRATCH_SLOTS
    jbe     .wcnt_ok
    mov     ecx, QW4_PREFILL_SCRATCH_SLOTS
.wcnt_ok:
    mov     r15d, ecx                   ; r15d = w_cnt (1..32)

    ; Reset g_pf_wave_map[0..255] = -1, map this wave's experts -> scratch slots
    lea     rdi, [g_pf_wave_map]
    mov     eax, 0xFF
    mov     ecx, QW4_N_EXPERTS * 4
    rep     stosb

    mov     r12, [rbx + QW4S_CMD_MOE]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    ; Copy w_cnt experts to staging_buf and enqueue DMA to scratch slots
    xor     ebp, ebp                    ; wi = 0..w_cnt-1
.pf_dma_lp:
    cmp     ebp, r15d
    jae     .pf_dma_done
    mov     eax, [rsp + 172]
    add     eax, ebp
    lea     rcx, [g_pf_miss_uniq]
    mov     edx, [rcx + rax * 4]        ; exp_id (0..255)
    mov     rax, [rbx + QW4S_STRATA_SLOTS]
    add     rax, rbp                    ; vram_scratch_slot
    lea     rcx, [g_pf_wave_map]
    mov     [rcx + rdx * 4], eax        ; wave_map[exp_id] = scratch_slot

    ; flat_idx = layer * 256 + exp_id
    mov     r8d, [rsp + 144]
    shl     r8d, 8
    add     r8d, edx
    imul    r8, QW4_EXP_STRIDE_B
    mov     rsi, [rbx + QW4S_EXP_HOST_PTR]
    add     rsi, r8

    mov     r9, rbp
    imul    r9, QW4_EXP_STRIDE_B
    mov     rdi, [rbx + QW4S_STAGING_PTR]
    add     rdi, r9
    mov     rcx, QW4_EXP_STRIDE_B >> 3
    rep     movsq

    ; DMA staging + r9 -> expert_cache_buf + (strata_slots + ebp) * STRIDE
    mov     r8, [rbx + QW4S_STRATA_SLOTS]
    add     r8, rbp
    imul    r8, QW4_EXP_STRIDE_B
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_STAGING_BUF]
    mov     rdx, r9
    mov     rcx, [rbx + QW4S_EXP_CACHE_BUF]
    mov     r9,  QW4_EXP_STRIDE_B
    call    eng_vk_cmd_copy

    inc     ebp
    jmp     .pf_dma_lp
.pf_dma_done:

    ; Build wave hit_list + tok_hits for all (b, k) whose exp_id is in g_pf_wave_map
    mov     r10, [rbx + QW4S_READBACK_PTR]
    lea     rdi, [r10 + QW4_RB_TOK_HITS_B]
    xor     eax, eax
    mov     ecx, r13d
    imul    ecx, 9
    rep     stosd
    lea     r14, [r10 + QW4_RB_ROUTER_B]
    lea     rsi, [r10 + QW4_RB_HIT_LIST_B]
    lea     rcx, [g_pf_wave_map]
    xor     ebp, ebp                    ; wave_n_hits = 0
    xor     r9d, r9d                    ; b = 0..B-1
.pf_wb_lp:
    cmp     r9d, r13d
    jae     .pf_wb_done
    xor     r8d, r8d                    ; k = 0..7
.pf_wk_lp:
    cmp     r8d, QW4_TOP_K
    jae     .pf_wb_next
    mov     eax, r9d
    shl     eax, 3
    add     eax, r8d
    mov     edx, [r14 + rax * 8 + 0]    ; exp_id
    mov     edi, [rcx + rdx * 4]        ; scratch_slot or -1
    test    edi, edi
    js      .pf_wk_next
    mov     r11d, [r14 + rax * 8 + 4]   ; weight_bits
    mov     r10, rbp
    shl     r10, 4
    mov     [rsi + r10 + 0], r9d
    mov     [rsi + r10 + 4], ebp
    mov     [rsi + r10 + 8], edi
    mov     [rsi + r10 + 12], r11d
    mov     r10, [rbx + QW4S_READBACK_PTR]
    add     r10, QW4_RB_TOK_HITS_B
    imul    rax, r9, 36
    add     r10, rax
    mov     eax, [r10]
    mov     [r10 + rax * 4 + 4], ebp
    inc     eax
    mov     [r10], eax
    inc     ebp
.pf_wk_next:
    inc     r8d
    jmp     .pf_wk_lp
.pf_wb_next:
    inc     r9d
    jmp     .pf_wb_lp
.pf_wb_done:

    ; Copy wave hit_list -> arena_buf + HIT_LIST + barrier
    mov     r9, rbp
    shl     r9, 4
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_READBACK_BUF]
    mov     edx, QW4_RB_HIT_LIST_B
    mov     rcx, [rbx + QW4S_ARENA_BUF]
    mov     r8,  QW4_ARENA_HIT_LIST * 4
    call    eng_vk_cmd_copy
    mov     r9d, r13d
    imul    r9, 36
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_READBACK_BUF]
    mov     edx, QW4_RB_TOK_HITS_B
    mov     rcx, [rbx + QW4S_ARENA_BUF]
    mov     r8,  QW4_ARENA_TOK_HITS * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    qw4_barrier_xfer_to_compute

    ; Dispatch P_MOE_Q2_0 mode 0 + mode 1 (add_flag = wave_had_prior)
    mov     dword [rsp +  0], 0
    mov     dword [rsp +  4], QW4_ARENA_BLOCK_IN
    mov     dword [rsp +  8], QW4_ARENA_MOE_HIDDEN
    mov     dword [rsp + 12], 0
    mov     dword [rsp + 16], QW4_MOE_FF
    mov     dword [rsp + 20], QW4_DIM
    mov     dword [rsp + 24], 0
    mov     dword [rsp + 28], 0
    mov     dword [rsp + 32], QW4_ARENA_HIT_LIST
    mov     [rsp + 36], ebp
    mov     dword [rsp + 40], QW4_DIM
    mov     dword [rsp + 44], QW4_MOE_FF
    mov     rdi, r12
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, QW4_MOE_FF
    mov     r9d, ebp
    call    eng_vk_dispatch

    mov     dword [rsp +  0], 1
    mov     dword [rsp +  4], QW4_ARENA_MOE_HIDDEN
    mov     dword [rsp +  8], QW4_ARENA_MOE_OUT
    mov     dword [rsp + 12], QW4_ARENA_TOK_HITS
    mov     dword [rsp + 16], QW4_DIM
    mov     dword [rsp + 20], QW4_MOE_FF
    mov     eax, [rsp + 164]            ; add_flag = wave_had_prior
    mov     [rsp + 24], eax
    mov     dword [rsp + 40], QW4_MOE_FF
    mov     dword [rsp + 44], QW4_DIM
    mov     rdi, r12
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, QW4_DIM
    mov     r9d, r13d
    call    eng_vk_dispatch

    mov     rdi, rbx
    mov     rsi, r12
    call    qw4_end_submit_wait
    test    rax, rax
    js      .fail

    mov     dword [rsp + 164], 1        ; wave_had_prior = 1
    add     [rsp + 172], r15d           ; cur_unique_idx += w_cnt
    jmp     .pf_wave_lp

.pf_waves_done:
    mov     r12, [rbx + QW4S_CMD_MAIN]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail
    mov     dword [g_cmd_main_open], 1

.finish_moe_combine:
    ; ------------------------------------------------------------------------
    ; 8. HC_SHARED_GATE (mode=5): BLOCK_OUT = sigmoid(KV_AB_TMP) * BLOCK_OUT + MOE_OUT
    ; ------------------------------------------------------------------------
    mov     dword [rsp +  0], QW4_ARENA_BLOCK_OUT
    mov     dword [rsp +  4], QW4_ARENA_KV_AB_TMP
    mov     dword [rsp +  8], QW4_ARENA_BLOCK_OUT
    mov     dword [rsp + 12], QW4_ARENA_MOE_OUT
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], QW4_DIM
    mov     dword [rsp + 24], QW4_HC_COUNT
    mov     dword [rsp + 28], 5         ; HC_SHARED_GATE
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     dword [rsp + 40], 0
    mov     dword [rsp + 44], 0
    mov     rdi, r12
    mov     esi, P_GATED_RESIDUAL
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, r13d
    mov     r9d, 1
    call    eng_vk_dispatch

    ; 9. HC_COMBINE (mode=3): H_STATE += 2*sigmoid(HC_INJ*0.25) * BLOCK_OUT
    mov     dword [rsp +  0], QW4_ARENA_BLOCK_OUT
    mov     dword [rsp +  4], QW4_ARENA_HC_INJ
    mov     dword [rsp +  8], QW4_ARENA_H_STATE
    mov     dword [rsp + 12], 0
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], QW4_DIM
    mov     dword [rsp + 24], QW4_HC_COUNT
    mov     dword [rsp + 28], 3         ; HC_COMBINE
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     dword [rsp + 40], 0
    mov     dword [rsp + 44], 0
    mov     rdi, r12
    mov     esi, P_GATED_RESIDUAL
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, r13d
    mov     r9d, 1
    call    eng_vk_dispatch

    ; Keep cmd_main OPEN so Layer L+1 (or final_mixer+lm_head) appends with ZERO fence bubble!
    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 184
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 qw4_vk_prefill_chunk(uint32 seq_id [edi], const uint32 *toks [rsi],
;                            uint32 start_pos [edx], uint32 count [ecx],
;                            uint32 need_last_logits [r8d], uint32 *out_tok [r9])
; ============================================================================
qw4_vk_prefill_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 8 + 48 + 24 = 80 -> 16B aligned

    lea     rbx, [g_qw4]
    test    ecx, ecx
    jz      .ok
    test    rsi, rsi
    jz      .err_args

    mov     eax, edi
    cmp     rax, [rbx + QW4S_N_SLOTS]
    jae     .err_args
    mov     r10d, edx
    mov     r11d, ecx
    add     r10, r11
    cmp     r10, [rbx + QW4S_CAP_PER_SLOT]
    ja      .err_args

    mov     [rsp + 0], r8d              ; need_last_logits
    mov     [rsp + 8], r9               ; out_tok
    mov     r12, rsi                    ; cur_toks
    mov     r13d, edx                   ; cur_pos
    mov     r14d, ecx                   ; remaining

    lea     rcx, [g_pf_seq_arr]
    xor     eax, eax
.fill_seq:
    mov     [rcx + rax * 4], edi
    inc     eax
    cmp     eax, QW4_MAX_PREFILL_BATCH
    jb      .fill_seq

.chunk_lp:
    test    r14d, r14d
    jz      .ok
    mov     r15d, QW4_MAX_PREFILL_BATCH
    cmp     r14d, r15d
    cmovb   r15d, r14d

    lea     rcx, [g_pf_pos_arr]
    xor     eax, eax
.fill_pos:
    lea     edx, [r13d + eax]
    mov     [rcx + rax * 4], edx
    inc     eax
    cmp     eax, r15d
    jb      .fill_pos

    xor     r8d, r8d
    cmp     r14d, r15d
    jne     .do_chunk
    cmp     dword [rsp + 0], 0
    je      .do_chunk
    mov     r8d, 2                      ; last token only (B - 1)
.do_chunk:
    mov     rdi, r12
    lea     rsi, [g_pf_seq_arr]
    lea     rdx, [g_pf_pos_arr]
    mov     ecx, r15d
    mov     r9,  [rsp + 8]
    xor     r10d, r10d                  ; out_logits = NULL
    mov     r11d, 1                     ; is_single_slot = 1
    call    _qw4_vk_batch_common
    test    rax, rax
    js      .done

    mov     eax, r15d
    shl     rax, 2
    add     r12, rax
    add     r13d, r15d
    sub     r14d, r15d
    jmp     .chunk_lp

.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 qw4_vk_forward_batch(const uint32 *tok_ids [rdi], const uint32 *positions [rsi],
;                            uint64 B [rdx], uint32 *out_tokens [rcx],
;                            float *out_logits_or_null [r8])
; int64 qw4_vk_step_batch(const uint32 *tok_ids [rdi], const uint32 *seq_ids [rsi],
;                         const uint32 *positions [rdx], uint32 B [ecx],
;                         uint32 compute_logits [r8d], uint32 *out_tokens [r9])
; ============================================================================
qw4_vk_forward_batch:
    mov     r10, r8                     ; out_logits_or_null
    mov     r9,  rcx                    ; out_tokens
    mov     rcx, rdx                    ; B
    mov     rdx, rsi                    ; positions
    xor     esi, esi                    ; seq_ids = NULL (identity 0..B-1)
    mov     r8d, 1                      ; compute_logits = 1
    xor     r11d, r11d                  ; is_single_slot = 0
    jmp     _qw4_vk_batch_common

qw4_vk_step_batch:
    mov     ecx, ecx                    ; zero-extend B
    xor     r10d, r10d                  ; out_logits = NULL
    xor     r11d, r11d                  ; is_single_slot = 0

_qw4_vk_batch_common:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame (120 B; 8 + 48 + 120 = 176 -> 16B aligned):
    ;   [rsp +  0 .. 63] : PC scratch
    ;   [rsp + 64]       : out_tokens
    ;   [rsp + 72]       : out_logits
    ;   [rsp + 80]       : B (u32)
    ;   [rsp + 84]       : max_pos (u32)
    ;   [rsp + 88]       : is_single_slot (u32)
    ;   [rsp + 92]       : compute_logits (0, 1, or 2)
    sub     rsp, 120

    lea     rbx, [g_qw4]
    test    rcx, rcx
    jz      .err_args
    cmp     rcx, QW4_MAX_PREFILL_BATCH
    ja      .err_args
    ; Reject B_out > QW4_MAX_BATCH when final logits/argmax runs with B_out = B
    cmp     r8d, 2
    je      .args_ok
    test    r8d, r8d
    jnz     .chk_max_batch
    test    r10, r10
    jz      .args_ok
.chk_max_batch:
    cmp     rcx, QW4_MAX_BATCH
    ja      .err_args
.args_ok:

    mov     [rsp + 64], r9
    mov     [rsp + 72], r10
    mov     [rsp + 80], ecx             ; B
    mov     [rsp + 88], r11d            ; is_single_slot
    mov     [rsp + 92], r8d             ; compute_logits

    mov     r12, rdi                    ; tok_ids
    mov     r14, rsi                    ; seq_ids (or NULL)
    mov     r13, rdx                    ; positions

    ; 1. Populate META_IDS in readback_ptr & compute max_pos
    mov     r10, [rbx + QW4S_READBACK_PTR]
    mov     r11, [rbx + QW4S_N_SLOTS]
    xor     ebp, ebp                    ; max_pos = 0
    xor     eax, eax
.meta_lp:
    cmp     eax, [rsp + 80]
    jae     .meta_done
    mov     ecx, [r12 + rax * 4]
    mov     [r10 + QW4_RB_META_IDS_B + QW4_ARENA_TOK_IDS * 4 + rax * 4], ecx
    mov     ecx, [r13 + rax * 4]
    cmp     rcx, [rbx + QW4S_CAP_PER_SLOT]
    jae     .err_args
    mov     [r10 + QW4_RB_META_IDS_B + QW4_ARENA_POS_IDS * 4 + rax * 4], ecx
    cmp     ecx, ebp
    cmova   ebp, ecx
    mov     edx, eax
    test    r14, r14
    jz      .chk_seq
    mov     edx, [r14 + rax * 4]
.chk_seq:
    cmp     rdx, r11
    jae     .err_args
    mov     [r10 + QW4_RB_META_IDS_B + QW4_ARENA_SEQ_IDS * 4 + rax * 4], edx
    inc     eax
    jmp     .meta_lp
.meta_done:
    mov     [rsp + 84], ebp             ; max_pos

    ; 2. CPU Q4_0 token_embd lookup -> readback_ptr + QW4_RB_X_IO_B
    mov     rdi, [rbx + QW4S_EMB_HOST_PTR]
    mov     rsi, r12
    mov     edx, [rsp + 80]
    lea     rcx, [r10 + QW4_RB_X_IO_B]
    mov     r8d, QW4_DIM
    call    eng_cpu_q4_embed_lookup

    ; 3. If PLE enabled, compute PLE n-gram embeddings [B, 2048] into g_ple_emb_buf now
    cmp     qword [rbx + QW4S_PLE_ENABLED], 0
    je      .run_layers
    mov     rdi, r12
    mov     rsi, r14
    mov     edx, [rsp + 80]
    lea     rcx, [g_ple_emb_buf]
    call    qw4_ple_lookup_batch

.run_layers:
    ; 4. Run all 40 layers (0..39)
    mov     dword [g_cmd_main_open], 0
    xor     r12d, r12d
.layer_lp:
    xor     r8d, r8d                    ; skip_moe = 0
    cmp     r12d, QW4_N_LAYERS - 1
    jne     .call_layer
    cmp     dword [rsp + 92], 0
    jne     .call_layer
    cmp     qword [rsp + 72], 0
    jne     .call_layer
    mov     r8d, 1
.call_layer:
    mov     edi, r12d
    mov     esi, [rsp + 80]
    mov     edx, [rsp + 84]
    mov     ecx, [rsp + 88]
    call    qw4_run_layer
    test    rax, rax
    js      .fail
    inc     r12d
    cmp     r12d, QW4_N_LAYERS
    jb      .layer_lp

    ; 5. Final mixer + lm_head + argmax (if compute_logits != 0 or out_logits != NULL)
    cmp     dword [rsp + 92], 0
    jne     .do_final
    cmp     qword [rsp + 72], 0
    jne     .do_final
    ; No logits needed: flush cmd_main if still open
    cmp     dword [g_cmd_main_open], 0
    je      .ok
    mov     rdi, rbx
    mov     rsi, [rbx + QW4S_CMD_MAIN]
    call    qw4_end_submit_wait
    mov     dword [g_cmd_main_open], 0
    test    rax, rax
    js      .fail
    jmp     .ok

.do_final:
    call    sys_clock_ns
    mov     [eng_prof_t0], rax
    mov     r12, [rbx + QW4S_CMD_MAIN]
    cmp     dword [g_cmd_main_open], 0
    jne     .final_cmd_ready
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail
    mov     dword [g_cmd_main_open], 1
.final_cmd_ready:

    ; For compute_logits == 2 (prefill chunk last token only):
    ; Copy H_STATE[B-1] -> H_STATE[0] so final_mixer + lm_head runs with B_out = 1!
    mov     r13d, [rsp + 80]            ; B_out = B
    cmp     dword [rsp + 92], 2
    jne     .final_mix
    mov     eax, r13d
    dec     eax
    jz      .set_bout1
    mov     rdx, rax
    shl     rdx, 15                     ; (B-1) * 8192 * 4
    add     rdx, QW4_ARENA_H_STATE * 4
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_ARENA_BUF]
    mov     rcx, rsi
    mov     r8,  QW4_ARENA_H_STATE * 4
    mov     r9d, QW4_HC_DIM * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    qw4_barrier_xfer_to_compute
.set_bout1:
    mov     r13d, 1

.final_mix:
    ; final_mixer (FP32 down/up, w_inj = 0xFFFFFFFF) -> BLOCK_IN [B_out, 2048]
    sub     rsp, 16
    mov     dword [rsp + 0], 1          ; is_f32_down_up = 1
    mov     rdi, r12
    mov     esi, [rbx + QW4S_W_FINAL_HC_NORM]
    mov     edx, [rbx + QW4S_W_FINAL_HC_DOWN]
    mov     ecx, [rbx + QW4S_W_FINAL_HC_UP]
    mov     r8d, 0xFFFFFFFF
    mov     r9d, r13d
    call    qw4_dispatch_hc_pre_mix
    add     rsp, 16

    ; If out_logits != NULL: compute full logits -> ARENA_LOGITS -> readback
    cmp     qword [rsp + 72], 0
    je      .lm_argmax_only

    sub     rsp, 16
    mov     [rsp + 0], r13d
    mov     rdi, r12
    mov     esi, [rbx + QW4S_W_LM_HEAD]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_LOGITS
    mov     r8d, QW4_VOCAB_SIZE
    mov     r9d, QW4_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; Copy logits -> readback_buf + QW4_RB_LOGITS_B
    mov     rdi, r12
    call    qw4_barrier_compute_to_xfer
    mov     r9d, r13d
    imul    r9, QW4_VOCAB_SIZE * 4
    mov     rdi, r12
    mov     rsi, [rbx + QW4S_ARENA_BUF]
    mov     rdx, QW4_ARENA_LOGITS * 4
    mov     rcx, [rbx + QW4S_READBACK_BUF]
    mov     r8,  QW4_RB_LOGITS_B
    call    eng_vk_cmd_copy

.lm_argmax_only:
    ; Fused lm_head + argmax -> readback_buf[0..B_out-1]
    sub     rsp, 16
    mov     [rsp + 0], r13d
    mov     rdi, r12
    mov     esi, [rbx + QW4S_W_LM_HEAD]
    mov     edx, QW4_ARENA_BLOCK_IN
    mov     ecx, QW4_ARENA_ARGMAX_PAIRS
    mov     r8d, QW4_VOCAB_SIZE
    mov     r9d, QW4_DIM
    call    eng_vk_dispatch_lmhead_argmax
    add     rsp, 16

    mov     rdi, rbx
    mov     rsi, r12
    call    qw4_end_submit_wait
    mov     dword [g_cmd_main_open], 0
    test    rax, rax
    js      .fail
    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_lm_head_ns], rax

    ; Copy argmax token IDs to out_tokens
    mov     rdi, [rsp + 64]
    test    rdi, rdi
    jz      .copy_logits
    mov     rsi, [rbx + QW4S_READBACK_PTR]
    xor     ecx, ecx
.cp_toks:
    cmp     ecx, r13d
    jae     .copy_logits
    mov     eax, [rsi + rcx * 4]
    mov     [rdi + rcx * 4], eax
    inc     ecx
    jmp     .cp_toks

.copy_logits:
    mov     rdi, [rsp + 72]
    test    rdi, rdi
    jz      .ok
    mov     rsi, [rbx + QW4S_READBACK_PTR]
    add     rsi, QW4_RB_LOGITS_B
    mov     rcx, r13
    imul    rcx, QW4_VOCAB_SIZE * 4
    shr     rcx, 3
    rep     movsq

.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
    jmp     .done
.fail:
    mov     dword [g_cmd_main_open], 0
    mov     rax, -1
.done:
    add     rsp, 120
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Read-only data: SPIR-V Shader Table & Constants
; ============================================================================
section .rodata

str_ple_bin_rel:    db "hf/ple_ngram.bin", 0
str_ple_idx_rel:    db "hf/ple_ngram_index.bin", 0

align 4
f_inv_sqrt_128:     dd 0.0883883476

align 8
qw4_spv_table:
    dq eng_spv_vk_rmsnorm,           eng_spv_vk_rmsnorm_size           ;  0: P_RMSNORM
    dq eng_spv_vk_q4_gemm_b1,        eng_spv_vk_q4_gemm_b1_size        ;  1: P_Q4_GEMM_B1
    dq eng_spv_vk_q4_gemm_b4,        eng_spv_vk_q4_gemm_b4_size        ;  2: P_Q4_GEMM_B4
    dq eng_spv_vk_q4_gemm_b8,        eng_spv_vk_q4_gemm_b8_size        ;  3: P_Q4_GEMM_B8
    dq eng_spv_vk_lmhead_argmax_b1,  eng_spv_vk_lmhead_argmax_b1_size  ;  4: P_LMHEAD_B1
    dq eng_spv_vk_lmhead_argmax_b4,  eng_spv_vk_lmhead_argmax_b4_size  ;  5: P_LMHEAD_B4
    dq eng_spv_vk_lmhead_argmax_b8,  eng_spv_vk_lmhead_argmax_b8_size  ;  6: P_LMHEAD_B8
    dq eng_spv_vk_argmax_pairs,      eng_spv_vk_argmax_pairs_size      ;  7: P_ARGMAX_PAIRS
    dq eng_spv_vk_swiglu_packed,     eng_spv_vk_swiglu_packed_size     ;  8: P_SWIGLU_PACKED
    dq eng_spv_vk_vec_add,           eng_spv_vk_vec_add_size           ;  9: P_VEC_ADD
    dq spv_qw4_f32_gemv,             spv_qw4_f32_gemv_end - spv_qw4_f32_gemv ; 10: P_F32_GEMV
    dq spv_qw4_gated_res,            spv_qw4_gated_res_end - spv_qw4_gated_res ; 11: P_GATED_RESIDUAL
    dq spv_qw4_deltanet,             spv_qw4_deltanet_end - spv_qw4_deltanet ; 12: P_DELTANET
    dq spv_qw4_ple_gate,             spv_qw4_ple_gate_end - spv_qw4_ple_gate ; 13: P_PLE_GATE
    dq spv_qw4_qsa_attn,             spv_qw4_qsa_attn_end - spv_qw4_qsa_attn ; 14: P_QSA_ATTN
    dq spv_qw4_moe_router,           spv_qw4_moe_router_end - spv_qw4_moe_router ; 15: P_MOE_ROUTER
    dq spv_qw4_moe_q2_0,             spv_qw4_moe_q2_0_end - spv_qw4_moe_q2_0 ; 16: P_MOE_Q2_0

qw4_spv_b32_entry:
    dq eng_spv_vk_q4_gemm_b32,       eng_spv_vk_q4_gemm_b32_size

align 4
spv_qw4_f32_gemv:       incbin "ik2_f32_gemv.spv"
spv_qw4_f32_gemv_end:
align 4
spv_qw4_gated_res:      incbin "vk_gated_residual.spv"
spv_qw4_gated_res_end:
align 4
spv_qw4_deltanet:       incbin "vk_deltanet.spv"
spv_qw4_deltanet_end:
align 4
spv_qw4_ple_gate:       incbin "vk_ple_gate.spv"
spv_qw4_ple_gate_end:
align 4
spv_qw4_qsa_attn:       incbin "vk_qsa_attn.spv"
spv_qw4_qsa_attn_end:
align 4
spv_qw4_moe_router:     incbin "vk_moe_router_softmax.spv"
spv_qw4_moe_router_end:
align 4
spv_qw4_moe_q2_0:       incbin "qw4_moe_q2_0.spv"
spv_qw4_moe_q2_0_end:

; ============================================================================
; Uninitialized BSS
; ============================================================================
section .bss
alignb 64
g_qw4:                  resb QW4S_STRUCT_SIZE
alignb 64
g_miss_jobs:            resb QW4_MAX_BATCH * QW4_TOP_K * ENG_MJOB_SIZE
alignb 32
g_promo_ids:            resd ENG_STRATA_MAX_PROMOS * 4
alignb 64
g_pf_seq_arr:           resd QW4_MAX_PREFILL_BATCH
g_pf_pos_arr:           resd QW4_MAX_PREFILL_BATCH
g_pf_miss_slot:         resd QW4_N_EXPERTS
g_pf_miss_uniq:         resd QW4_N_EXPERTS
g_pf_wave_map:          resd QW4_N_EXPERTS
g_cmd_main_open:        resd 1
alignb 64
g_ple_path_buf:         resb 1024
alignb 64
g_ple_emb_buf:          resd QW4_MAX_PREFILL_BATCH * QW4_PLE_EMBED_DIM ; 4.00 MiB

section .note.GNU-stack noalloc noexec nowrite progbits


; ============================================================================
; int64 qw4_end_submit_wait(rdi=vkctx, rsi=cmd)
; Ends command buffer before calling vkrt_submit_wait.
; ============================================================================
section .text
qw4_end_submit_wait:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     rdi, r12
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail
    mov     rdi, rbx
    mov     rsi, r12
    call    vkrt_submit_wait
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: void qw4_barrier_xfer_to_compute(VkCommandBuffer cmd [rdi])
; Tail-call to vkrt_barrier(cmd, TRANSFER, COMPUTE, TRANSFER_WRITE, SHADER_RW)
; ============================================================================
qw4_barrier_xfer_to_compute:
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    jmp     vkrt_barrier

; ============================================================================
; Internal: void qw4_barrier_compute_to_xfer(VkCommandBuffer cmd [rdi])
; Tail-call to vkrt_barrier(cmd, COMPUTE, TRANSFER, SHADER_WRITE, TRANSFER_READ)
; ============================================================================
qw4_barrier_compute_to_xfer:
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    jmp     vkrt_barrier

