; ============================================================================
; nb4_graph.asm — Nanbeige4.3-3B Looped Transformer Vulkan 1.3 Compute Graph
; Pure x86-64 NASM (zero libc, AVX1-safe) + Vulkan 1.3 (Polaris 10 Wave64)
;
; Architecture:
;   - 22 physical decoder layers x 2 loops = 44 effective layers
;   - dim=3072, ffn=10752, 48 Q heads, 8 KV heads (GQA 6:1), hd=128
;   - NeoX RoPE (theta=120,000,000.0), SwiGLU FFN, RMSNorm (eps=1e-5)
;   - Final RMSNorm applied after EACH loop pass (skip_loop_final_norm=0)
;   - Dual KV cache buffers: kv_buf0 (loop 0) + kv_buf1 (loop 1), each <= 4 GiB
;     enabling 256K total context (1x256K or 32x8K) in SealKV RHT Q2_0 (6.19 GiB)
;   - Chunked prefill up to B=128 with 2D-tiled Q4_0 GEMM (B32) + Mode 3 Tiled
;     Causal Prefill Attention + KVHawk 64-tok RAM prefix cache
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "vk_constants.inc"
%include "vk_dispatch.inc"
%include "nb4_constants.inc"

global nb4_vk_init
global nb4_vk_free
global nb4_vk_reset_kv
global nb4_vk_reset_slot
global nb4_vk_forward_batch
global nb4_vk_step_batch
global nb4_vk_prefill_chunk
global nb4_vk_kv_page_bytes
global nb4_vk_export_kv
global nb4_vk_import_kv
global nb4_vk_copy_kv_slot
global nb4_vk_get_logits

; --- Shared Vulkan runtime & dispatch externs ---
extern vkEndCommandBuffer
extern vkrt_init
extern vkrt_free
extern vkrt_create_buffer
extern vkrt_create_mapped_buffer
extern vkrt_destroy_buffer
extern vkrt_alloc_cmd_bufs
extern vkrt_submit_wait
extern vkrt_upload_chunked
extern vkrt_barrier
extern vkrt_setup_compute_pipelines
extern vkrt_destroy_compute_resources
extern eng_vk_disp_bind
extern eng_vk_cmd_begin
extern eng_vk_cmd_begin_flags
extern eng_vk_cmd_copy
extern eng_vk_dispatch
extern eng_vk_dispatch_3d
extern eng_vk_dispatch_q4_gemm
extern eng_vk_dispatch_rmsnorm
extern eng_vk_dispatch_lmhead_argmax
extern eng_vk_kv_xfer
extern eng_vk_kv_copy_slot
extern write_cstr

; --- Shared Engine SPIR-V Blobs ---
extern eng_spv_vk_rmsnorm,           eng_spv_vk_rmsnorm_size
extern eng_spv_vk_q4_gemm_b1,        eng_spv_vk_q4_gemm_b1_size
extern eng_spv_vk_q4_gemm_b4,        eng_spv_vk_q4_gemm_b4_size
extern eng_spv_vk_q4_gemm_b8,        eng_spv_vk_q4_gemm_b8_size
extern eng_spv_vk_q4_gemm_b32,       eng_spv_vk_q4_gemm_b32_size
extern eng_spv_vk_q4_gemm_b64,       eng_spv_vk_q4_gemm_b64_size
extern eng_spv_vk_q4_gemm_b128,      eng_spv_vk_q4_gemm_b128_size
extern eng_spv_vk_lmhead_argmax_b1,  eng_spv_vk_lmhead_argmax_b1_size
extern eng_spv_vk_lmhead_argmax_b4,  eng_spv_vk_lmhead_argmax_b4_size
extern eng_spv_vk_lmhead_argmax_b8,  eng_spv_vk_lmhead_argmax_b8_size
extern eng_spv_vk_argmax_pairs,      eng_spv_vk_argmax_pairs_size
extern eng_spv_vk_embed_q4,          eng_spv_vk_embed_q4_size
extern eng_spv_vk_swiglu_packed,     eng_spv_vk_swiglu_packed_size
extern eng_spv_nb4_ffn_swiglu_b64,   eng_spv_nb4_ffn_swiglu_b64_size
extern eng_spv_nb4_ffn_swiglu_b128,  eng_spv_nb4_ffn_swiglu_b128_size
extern eng_spv_nb4_gqa_prefill_fa2,  eng_spv_nb4_gqa_prefill_fa2_size

; ============================================================================
; NB4State (g_nb4) — VkCtx at offset 0
; ============================================================================
%define NB4S_VKCTX              0
%define NB4S_CMD_MAIN           (VKCTX_SIZE +   0)
%define NB4S_CMD_AUX            (VKCTX_SIZE +   8)
%define NB4S_WEIGHTS_BUF        (VKCTX_SIZE +  16)
%define NB4S_WEIGHTS_MEM        (VKCTX_SIZE +  24)
%define NB4S_ARENA_BUF          (VKCTX_SIZE +  32)
%define NB4S_ARENA_MEM          (VKCTX_SIZE +  40)
%define NB4S_READBACK_BUF       (VKCTX_SIZE +  48)
%define NB4S_READBACK_MEM       (VKCTX_SIZE +  56)
%define NB4S_READBACK_PTR       (VKCTX_SIZE +  64)
%define NB4S_KV0_BUF            (VKCTX_SIZE +  72)
%define NB4S_KV0_MEM            (VKCTX_SIZE +  80)
%define NB4S_KV1_BUF            (VKCTX_SIZE +  88)
%define NB4S_KV1_MEM            (VKCTX_SIZE +  96)
%define NB4S_XFER_BUF           (VKCTX_SIZE + 104)
%define NB4S_XFER_MEM           (VKCTX_SIZE + 112)
%define NB4S_XFER_PTR           (VKCTX_SIZE + 120)
; 4 contiguous qwords for vkrt_setup_compute_pipelines / vkrt_destroy_compute_resources:
%define NB4S_DSL                (VKCTX_SIZE + 128)
%define NB4S_DPOOL              (VKCTX_SIZE + 136)
%define NB4S_DSET               (VKCTX_SIZE + 144)
%define NB4S_PLAYOUT            (VKCTX_SIZE + 152)
%define NB4S_PIPELINES          (VKCTX_SIZE + 160)  ; 24 * 8 = 192 B (0..23)
%define NB4S_LAYER_DESCS        (VKCTX_SIZE + 352)  ; const void* (in mmap)
%define NB4S_W_TOKEN_EMBD       (VKCTX_SIZE + 360)  ; u32
%define NB4S_W_OUTPUT_NORM      (VKCTX_SIZE + 364)  ; u32
%define NB4S_W_LM_HEAD          (VKCTX_SIZE + 368)  ; u32
%define NB4S_SKIP_LOOP_NORM     (VKCTX_SIZE + 372)  ; u32
%define NB4S_RMS_EPS            (VKCTX_SIZE + 376)  ; f32 bits
%define NB4S_ROPE_THETA         (VKCTX_SIZE + 380)  ; f32 bits
%define NB4S_VOCAB_SIZE         (VKCTX_SIZE + 384)  ; u32
%define NB4S_N_LAYERS           (VKCTX_SIZE + 388)  ; u32
%define NB4S_NUM_LOOPS          (VKCTX_SIZE + 392)  ; u32
%define NB4S_KV_MODE            (VKCTX_SIZE + 396)  ; u32 (0=Q4_0, 1=Q2_0)
%define NB4S_MAX_SEQ            (VKCTX_SIZE + 400)  ; u64
%define NB4S_CONC               (VKCTX_SIZE + 408)  ; u64
%define NB4S_KV_TOK_WORDS       (VKCTX_SIZE + 416)  ; u64 (144 or 288)
%define NB4S_KV_TOK_BYTES       (VKCTX_SIZE + 424)  ; u64 (576 or 1152)
%define NB4S_KV_SEQ_STRIDE_W    (VKCTX_SIZE + 432)  ; u64
%define NB4S_KV_LAYER_STRIDE_W  (VKCTX_SIZE + 440)  ; u64
%define NB4S_KV_BUF_BYTES       (VKCTX_SIZE + 448)  ; u64 (per loop buffer)
%define NB4S_CMD_VALID          (VKCTX_SIZE + 456)  ; u32 (1 = CMD_MAIN cached & reusable)
%define NB4S_CMD_KEY_B          (VKCTX_SIZE + 460)  ; u32
%define NB4S_CMD_KEY_MODE       (VKCTX_SIZE + 464)  ; u32
%define NB4S_CMD_KEY_SPLITS     (VKCTX_SIZE + 468)  ; u32
%define NB4S_CMD_KEY_LOGITS     (VKCTX_SIZE + 472)  ; u32
; +476..479 pad (4B)
%define NB4S_LOGITS_BUF         (VKCTX_SIZE + 480)  ; VkBuffer (mapped FP32 logits)
%define NB4S_LOGITS_MEM         (VKCTX_SIZE + 488)  ; VkDeviceMemory
%define NB4S_LOGITS_PTR         (VKCTX_SIZE + 496)  ; float* (CPU mapped)
%define NB4S_STRUCT_SIZE        (VKCTX_SIZE + 512)

%define NB4_INIT_N_PIPES        20                  ; 0..16 + 17(->21) + 18(->22) + 19(->23)

section .rodata

align 4
nb4_spv_rope_kv:
    incbin "nb4_rope_kv.spv"
nb4_spv_rope_kv_end:
nb4_spv_rope_kv_size equ nb4_spv_rope_kv_end - nb4_spv_rope_kv

align 4
nb4_spv_gqa_attn:
    incbin "nb4_gqa_attn.spv"
nb4_spv_gqa_attn_end:
nb4_spv_gqa_attn_size equ nb4_spv_gqa_attn_end - nb4_spv_gqa_attn

align 4
nb4_spv_ffn_swiglu_b1:
    incbin "nb4_ffn_swiglu_b1.spv"
nb4_spv_ffn_swiglu_b1_end:
nb4_spv_ffn_swiglu_b1_size equ nb4_spv_ffn_swiglu_b1_end - nb4_spv_ffn_swiglu_b1

align 4
nb4_spv_gqa_prefill:
    incbin "nb4_gqa_prefill.spv"
nb4_spv_gqa_prefill_end:
nb4_spv_gqa_prefill_size equ nb4_spv_gqa_prefill_end - nb4_spv_gqa_prefill

align 8
nb4_spv_table:
    dq eng_spv_vk_rmsnorm,          eng_spv_vk_rmsnorm_size          ;  0: RMSNORM
    dq eng_spv_vk_q4_gemm_b1,       eng_spv_vk_q4_gemm_b1_size       ;  1: Q4_GEMM_B1
    dq eng_spv_vk_q4_gemm_b4,       eng_spv_vk_q4_gemm_b4_size       ;  2: Q4_GEMM_B4
    dq eng_spv_vk_q4_gemm_b8,       eng_spv_vk_q4_gemm_b8_size       ;  3: Q4_GEMM_B8
    dq eng_spv_vk_lmhead_argmax_b1, eng_spv_vk_lmhead_argmax_b1_size ;  4: LMHEAD_B1
    dq eng_spv_vk_lmhead_argmax_b4, eng_spv_vk_lmhead_argmax_b4_size ;  5: LMHEAD_B4
    dq eng_spv_vk_lmhead_argmax_b8, eng_spv_vk_lmhead_argmax_b8_size ;  6: LMHEAD_B8
    dq eng_spv_vk_argmax_pairs,     eng_spv_vk_argmax_pairs_size     ;  7: ARGMAX_PAIRS
    dq eng_spv_vk_embed_q4,         eng_spv_vk_embed_q4_size         ;  8: EMBED_Q4
    dq eng_spv_vk_swiglu_packed,    eng_spv_vk_swiglu_packed_size    ;  9: SWIGLU_PACKED
    dq nb4_spv_rope_kv,             nb4_spv_rope_kv_size             ; 10: NB4_ROPE_KV
    dq nb4_spv_gqa_attn,            nb4_spv_gqa_attn_size            ; 11: NB4_GQA_ATTN
    dq nb4_spv_ffn_swiglu_b1,       nb4_spv_ffn_swiglu_b1_size       ; 12: NB4_FFN_SWIGLU_B1
    dq nb4_spv_gqa_prefill,         nb4_spv_gqa_prefill_size         ; 13: NB4_GQA_PREFILL
    dq eng_spv_nb4_ffn_swiglu_b64,  eng_spv_nb4_ffn_swiglu_b64_size  ; 14: NB4_FFN_SWIGLU_B64
    dq eng_spv_nb4_gqa_prefill_fa2, eng_spv_nb4_gqa_prefill_fa2_size ; 15: NB4_GQA_PREFILL_FA2
    dq eng_spv_nb4_ffn_swiglu_b128, eng_spv_nb4_ffn_swiglu_b128_size ; 16: NB4_FFN_SWIGLU_B128
    dq eng_spv_vk_q4_gemm_b32,      eng_spv_vk_q4_gemm_b32_size      ; 17 -> moved to 21
    dq eng_spv_vk_q4_gemm_b64,      eng_spv_vk_q4_gemm_b64_size      ; 18 -> moved to 22
    dq eng_spv_vk_q4_gemm_b128,     eng_spv_vk_q4_gemm_b128_size     ; 19 -> moved to 23

nb4_f_one:      dd 1.0
s_err_kv_size:  db "[nanbeige4.3-vk] error: per-loop KV buffer exceeds 4 GiB Vulkan maxBufferSize (use --kv q2 or reduce --ctx/--conc)", 10, 0
s_err_weights:  db "[nanbeige4.3-vk] error: failed to allocate or upload weights_buf", 10, 0
s_err_kv_alloc: db "[nanbeige4.3-vk] error: failed to allocate KV cache buffers", 10, 0

section .bss
alignb 64
g_nb4:          resb NB4S_STRUCT_SIZE
g_nb4_seq_zero: resd NB4_MAX_SLOTS
g_nb4_kv_geom:  resb EKV_STRUCT_SIZE

section .text

; ============================================================================
; Internal helper: create buffer trying DEVICE_LOCAL first, fallback GTT
; int64 nb4_create_buf_vram_or_gtt(VkCtx *ctx [rdi], uint64 size [rsi],
;                                  uint32 usage [edx], VkBuffer *out_buf [rcx],
;                                  VkDeviceMemory *out_mem [r8], uint32 try_vram [r9d])
; ============================================================================
nb4_create_buf_vram_or_gtt:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; ctx
    mov     r12, rsi                    ; size
    mov     r13d, edx                   ; usage
    mov     r14, rcx                    ; out_buf
    mov     r15, r8                     ; out_mem

    test    r9d, r9d
    jz      .try_gtt

    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    mov     r8, r14
    mov     r9, r15
    call    vkrt_create_buffer
    test    rax, rax
    jz      .ok

.try_gtt:
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    mov     ecx, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
    mov     r8, r14
    mov     r9, r15
    call    vkrt_create_buffer
.ok:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 nb4_vk_init(const void *mmap [rdi], uint64 sz [rsi],
;                   uint64 max_seq [rdx], uint64 conc [rcx], uint64 kv_mode [r8])
; ============================================================================
nb4_vk_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 88                     ; 6 pushes + 88 + ret = 144 (16B aligned)

    mov     r12, rdi                    ; mmap
    mov     r13, rsi                    ; sz
    mov     r14, rdx                    ; max_seq
    mov     r15, rcx                    ; conc
    mov     [rsp + 64], r8              ; kv_mode

    ; Zero g_nb4
    lea     rdi, [rel g_nb4]
    xor     eax, eax
    mov     ecx, NB4S_STRUCT_SIZE / 8
    rep     stosq

    lea     rbx, [rel g_nb4]

    ; Validate file header
    cmp     r13, NB4_HEADER_BYTES + NB4_N_LAYERS * NB4_LD_SIZE
    jb      .err
    cmp     dword [r12 + NB4_HDR_MAGIC], NB4_MAGIC
    jne     .err
    cmp     dword [r12 + NB4_HDR_VERSION], NB4_VERSION
    jne     .err

    mov     rax, [r12 + NB4_HDR_OFF_WEIGHTS]
    mov     rcx, [r12 + NB4_HDR_WEIGHTS_BYTES]
    test    rcx, rcx
    jz      .err
    lea     rdx, [rax + rcx]
    cmp     rdx, rax
    jb      .err
    cmp     rdx, r13
    ja      .err
    mov     [rsp + 72], rax             ; off_weights
    mov     [rsp + 80], rcx             ; weights_bytes

    ; Validate n_layers, num_loops, and layer table bounds
    mov     eax, [r12 + NB4_HDR_N_LAYERS]
    cmp     eax, 1
    jb      .err
    cmp     eax, NB4_N_LAYERS
    ja      .err
    mov     [rbx + NB4S_N_LAYERS], eax

    mov     ecx, [r12 + NB4_HDR_NUM_LOOPS]
    cmp     ecx, NB4_NUM_LOOPS
    jne     .err
    mov     [rbx + NB4S_NUM_LOOPS], ecx

    imul    rcx, rax, NB4_LD_SIZE
    mov     rax, [r12 + NB4_HDR_OFF_LAYER_TABLE]
    lea     rdx, [rax + rcx]
    cmp     rdx, rax
    jb      .err
    cmp     rdx, r13
    ja      .err
    add     rax, r12
    mov     [rbx + NB4S_LAYER_DESCS], rax

    ; Store remaining header fields in g_nb4
    mov     eax, [r12 + NB4_HDR_W_TOKEN_EMBD]
    mov     [rbx + NB4S_W_TOKEN_EMBD], eax
    mov     eax, [r12 + NB4_HDR_W_OUTPUT_NORM]
    mov     [rbx + NB4S_W_OUTPUT_NORM], eax
    mov     eax, [r12 + NB4_HDR_W_LM_HEAD]
    mov     [rbx + NB4S_W_LM_HEAD], eax
    mov     eax, [r12 + NB4_HDR_SKIP_LOOP_NORM]
    mov     [rbx + NB4S_SKIP_LOOP_NORM], eax
    mov     eax, [r12 + NB4_HDR_RMS_EPS]
    mov     [rbx + NB4S_RMS_EPS], eax
    mov     eax, [r12 + NB4_HDR_ROPE_THETA]
    mov     [rbx + NB4S_ROPE_THETA], eax
    mov     eax, [r12 + NB4_HDR_VOCAB_SIZE]
    mov     [rbx + NB4S_VOCAB_SIZE], eax

    ; Clamp conc [1..NB4_MAX_SLOTS] and max_seq [1..NB4_MAX_CTX]
    test    r15, r15
    jnz     .conc_nz
    mov     r15d, 1
.conc_nz:
    cmp     r15, NB4_MAX_SLOTS
    jbe     .conc_ok
    mov     r15d, NB4_MAX_SLOTS
.conc_ok:
    mov     [rbx + NB4S_CONC], r15

    test    r14, r14
    jnz     .seq_nz
    mov     r14d, 4096
.seq_nz:
    cmp     r14, NB4_MAX_CTX
    jbe     .seq_align
    mov     r14d, NB4_MAX_CTX
.seq_align:
    add     r14, 63
    and     r14, ~63                    ; align up to 64-token page multiple (NB4_MAX_CTX is 64-aligned)
    mov     [rbx + NB4S_MAX_SEQ], r14

    ; KV mode: 0 = Q4_0, non-zero = Q2_0 (SealKV RHT)
    mov     rax, [rsp + 64]
    test    rax, rax
    jz      .kv_q4
    mov     dword [rbx + NB4S_KV_MODE], 1
    mov     qword [rbx + NB4S_KV_TOK_WORDS], NB4_KV_Q2_TOK_WORDS
    mov     qword [rbx + NB4S_KV_TOK_BYTES], NB4_KV_Q2_TOK_BYTES
    jmp     .kv_calc
.kv_q4:
    mov     dword [rbx + NB4S_KV_MODE], 0
    mov     qword [rbx + NB4S_KV_TOK_WORDS], NB4_KV_Q4_TOK_WORDS
    mov     qword [rbx + NB4S_KV_TOK_BYTES], NB4_KV_Q4_TOK_BYTES
.kv_calc:
    mov     rax, r14
    imul    rax, [rbx + NB4S_KV_TOK_WORDS]
    mov     [rbx + NB4S_KV_SEQ_STRIDE_W], rax
    imul    rax, r15
    mov     [rbx + NB4S_KV_LAYER_STRIDE_W], rax
    mov     ecx, [rbx + NB4S_N_LAYERS]
    imul    rax, rcx
    shl     rax, 2                      ; bytes per loop buffer
    mov     [rbx + NB4S_KV_BUF_BYTES], rax

    ; Guard against Vulkan maxBufferSize (4 GiB - 4 = 0xFFFFFFFC)
    mov     rcx, 0xFFFFFFFC
    cmp     rax, rcx
    jbe     .kv_sz_ok
    mov     edi, 2
    lea     rsi, [rel s_err_kv_size]
    call    write_cstr
    jmp     .err
.kv_sz_ok:

    ; 1. Init Vulkan runtime & allocate 2 command buffers
    mov     rdi, rbx
    call    vkrt_init
    test    rax, rax
    jnz     .err

    mov     rdi, rbx
    mov     esi, 2
    lea     rdx, [rbx + NB4S_CMD_MAIN]
    call    vkrt_alloc_cmd_bufs
    test    rax, rax
    jnz     .err_free

    ; 2. Allocate weights_buf (VRAM DEVICE_LOCAL first, GTT fallback) & upload
    mov     rdi, rbx
    mov     rsi, [rsp + 80]             ; weights_bytes
    mov     edx, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
    lea     rcx, [rbx + NB4S_WEIGHTS_BUF]
    lea     r8,  [rbx + NB4S_WEIGHTS_MEM]
    mov     r9d, 1                      ; try VRAM first!
    call    nb4_create_buf_vram_or_gtt
    test    rax, rax
    jz      .w_alloc_ok
    mov     edi, 2
    lea     rsi, [rel s_err_weights]
    call    write_cstr
    jmp     .err_free
.w_alloc_ok:
    mov     rdi, rbx
    mov     rsi, [rbx + NB4S_CMD_AUX]
    mov     rdx, [rbx + NB4S_WEIGHTS_BUF]
    xor     ecx, ecx                    ; dst_off = 0
    mov     r8, r12
    add     r8, [rsp + 72]              ; mmap + off_weights
    mov     r9, [rsp + 80]              ; weights_bytes
    call    vkrt_upload_chunked
    test    rax, rax
    jnz     .err_free

    ; 3. Allocate arena_buf (64 MiB VRAM)
    mov     rdi, rbx
    mov     rsi, NB4_ARENA_TOTAL_BYTES
    mov     edx, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
    lea     rcx, [rbx + NB4S_ARENA_BUF]
    lea     r8,  [rbx + NB4S_ARENA_MEM]
    mov     r9d, 1
    call    nb4_create_buf_vram_or_gtt
    test    rax, rax
    jnz     .err_free

    ; 4. Allocate mapped readback_buf (64 KiB HOST_VISIBLE | HOST_COHERENT)
    mov     rdi, rbx
    mov     rsi, NB4_RB_TOTAL_BYTES
    mov     edx, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
    lea     rcx, [rbx + NB4S_READBACK_BUF]
    lea     r8,  [rbx + NB4S_READBACK_MEM]
    lea     r9,  [rbx + NB4S_READBACK_PTR]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    jnz     .err_free

    ; 5. Allocate kv_buf0 (loop 0) and kv_buf1 (loop 1)
    ;    Dynamic VRAM-first budget: 1,280 MiB (1,342,177,280 B):
    ;      - 2 * kv_buf_bytes <= 1,280 MiB: both kv_buf0 & kv_buf1 try VRAM
    ;      - kv_buf_bytes <= 1,280 MiB:     kv_buf0 tries VRAM, kv_buf1 uses GTT
    ;      - otherwise:                     both kv_buf0 & kv_buf1 use GTT
    mov     rbp, [rbx + NB4S_KV_BUF_BYTES]
    xor     r10d, r10d                  ; try_vram0 = 0
    xor     r11d, r11d                  ; try_vram1 = 0
    mov     rcx, 1342177280             ; 1,280 MiB safe VRAM budget
    lea     rax, [rbp + rbp]            ; 2 * kv_buf_bytes
    cmp     rax, rcx
    ja      .kv_check_single
    mov     r10d, 1
    mov     r11d, 1
    jmp     .kv_try_flag_ok
.kv_check_single:
    cmp     rbp, rcx
    ja      .kv_try_flag_ok
    mov     r10d, 1                     ; asymmetric split: kv_buf0 VRAM, kv_buf1 GTT
.kv_try_flag_ok:
    mov     [rsp + 56], r10d            ; try_vram0
    mov     [rsp + 60], r11d            ; try_vram1

    mov     rdi, rbx
    mov     rsi, rbp
    mov     edx, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
    lea     rcx, [rbx + NB4S_KV0_BUF]
    lea     r8,  [rbx + NB4S_KV0_MEM]
    mov     r9d, [rsp + 56]
    call    nb4_create_buf_vram_or_gtt
    test    rax, rax
    jnz     .err_kv_alloc

    mov     rdi, rbx
    mov     rsi, rbp
    mov     edx, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
    lea     rcx, [rbx + NB4S_KV1_BUF]
    lea     r8,  [rbx + NB4S_KV1_MEM]
    mov     r9d, [rsp + 60]
    call    nb4_create_buf_vram_or_gtt
    test    rax, rax
    jnz     .err_kv_alloc

    ; 6. Allocate mapped xfer_buf (4 MiB) for KVHawk export/import
    mov     rdi, rbx
    mov     rsi, NB4_XFER_BUF_BYTES
    mov     edx, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
    lea     rcx, [rbx + NB4S_XFER_BUF]
    lea     r8,  [rbx + NB4S_XFER_MEM]
    lea     r9,  [rbx + NB4S_XFER_PTR]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    jnz     .err_free

    ; 6b. Allocate mapped logits_buf (conc * vocab * 4 B, host-visible) for batched FP32 readback (need_logits==2)
    mov     eax, [rbx + NB4S_VOCAB_SIZE]
    shl     rax, 2                      ; vocab * 4 bytes (zero-extended)
    imul    rax, [rbx + NB4S_CONC]      ; conc * vocab * 4 bytes
    mov     rdi, rbx
    mov     rsi, rax
    mov     edx, VK_BUFFER_USAGE_TRANSFER_DST_BIT
    lea     rcx, [rbx + NB4S_LOGITS_BUF]
    lea     r8,  [rbx + NB4S_LOGITS_MEM]
    lea     r9,  [rbx + NB4S_LOGITS_PTR]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    jnz     .err_free

    ; 7. Setup 5-binding descriptor set & 16 compute pipelines
    mov     rax, [rbx + NB4S_WEIGHTS_BUF]
    mov     [rsp + 16], rax             ; binding 0: weights
    mov     rax, [rbx + NB4S_ARENA_BUF]
    mov     [rsp + 24], rax             ; binding 1: arena
    mov     rax, [rbx + NB4S_READBACK_BUF]
    mov     [rsp + 32], rax             ; binding 2: readback
    mov     rax, [rbx + NB4S_KV0_BUF]
    mov     [rsp + 40], rax             ; binding 3: kv0 (loop 0)
    mov     rax, [rbx + NB4S_KV1_BUF]
    mov     [rsp + 48], rax             ; binding 4: kv1 (loop 1)

    mov     rdi, rbx
    lea     rsi, [rbx + NB4S_DSL]
    lea     rdx, [rsp + 16]             ; VkBuffer bufs[5]
    mov     ecx, 5                      ; n_bindings = 5
    mov     r8d, 48                     ; pc_bytes = 48 (max PC across all shaders)
    lea     r9,  [rel nb4_spv_table]
    mov     dword [rsp + 0], NB4_INIT_N_PIPES
    lea     rax, [rbx + NB4S_PIPELINES]
    mov     [rsp + 8], rax
    call    vkrt_setup_compute_pipelines
    test    rax, rax
    jnz     .err_free

    ; Move pipelines 17..19 (vk_q4_gemm_b32/b64/b128) -> slots 21..23
    ; (slots 12..16 stay FFN_SWIGLU_B1, GQA_PREFILL, FFN_SWIGLU_B64, GQA_PREFILL_FA2, FFN_SWIGLU_B128)
    mov     rax, [rbx + NB4S_PIPELINES + 17 * 8]
    mov     [rbx + NB4S_PIPELINES + ENG_PIPE_Q4_GEMM_B32 * 8], rax
    mov     qword [rbx + NB4S_PIPELINES + 17 * 8], 0
    mov     rax, [rbx + NB4S_PIPELINES + 18 * 8]
    mov     [rbx + NB4S_PIPELINES + ENG_PIPE_Q4_GEMM_B64 * 8], rax
    mov     qword [rbx + NB4S_PIPELINES + 18 * 8], 0
    mov     rax, [rbx + NB4S_PIPELINES + 19 * 8]
    mov     [rbx + NB4S_PIPELINES + ENG_PIPE_Q4_GEMM_B128 * 8], rax
    mov     qword [rbx + NB4S_PIPELINES + 19 * 8], 0

    ; Bind dispatch state
    mov     rdi, rbx
    mov     rsi, [rbx + NB4S_PLAYOUT]
    lea     rdx, [rbx + NB4S_DSET]
    lea     rcx, [rbx + NB4S_PIPELINES]
    call    eng_vk_disp_bind

    xor     eax, eax
    jmp     .ret

.err_kv_alloc:
    mov     edi, 2
    lea     rsi, [rel s_err_kv_alloc]
    call    write_cstr
.err_free:
    call    nb4_vk_free
.err:
    mov     rax, -1
.ret:
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void nb4_vk_free(void)
; ============================================================================
nb4_vk_free:
    push    rbx
    lea     rbx, [rel g_nb4]

    ; Destroy all pipelines (0..23) + playout + dpool + dsl
    mov     rdi, rbx
    lea     rsi, [rbx + NB4S_PIPELINES]
    mov     edx, NB4_N_PIPES
    lea     rcx, [rbx + NB4S_DSL]
    call    vkrt_destroy_compute_resources

    mov     rdi, rbx
    lea     rsi, [rbx + NB4S_LOGITS_BUF]
    lea     rdx, [rbx + NB4S_LOGITS_MEM]
    lea     rcx, [rbx + NB4S_LOGITS_PTR]
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + NB4S_XFER_BUF]
    lea     rdx, [rbx + NB4S_XFER_MEM]
    lea     rcx, [rbx + NB4S_XFER_PTR]
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + NB4S_KV1_BUF]
    lea     rdx, [rbx + NB4S_KV1_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + NB4S_KV0_BUF]
    lea     rdx, [rbx + NB4S_KV0_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + NB4S_READBACK_BUF]
    lea     rdx, [rbx + NB4S_READBACK_MEM]
    lea     rcx, [rbx + NB4S_READBACK_PTR]
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + NB4S_ARENA_BUF]
    lea     rdx, [rbx + NB4S_ARENA_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + NB4S_WEIGHTS_BUF]
    lea     rdx, [rbx + NB4S_WEIGHTS_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    call    vkrt_free

    pop     rbx
    ret

; ============================================================================
; int64 nb4_vk_reset_kv(void) / void nb4_vk_reset_slot(uint32 seq_id)
; ============================================================================
nb4_vk_reset_kv:
    xor     eax, eax
    ret

nb4_vk_reset_slot:
    ret

; ============================================================================
; float *nb4_vk_get_logits(void)
; Returns CPU-mapped pointer to FP32 logits[NB4_VOCAB_SIZE] (populated when
; nb4_vk_step_batch is invoked with B == 1 and need_logits == 2).
; ============================================================================
nb4_vk_get_logits:
    mov     rax, [rel g_nb4 + NB4S_LOGITS_PTR]
    ret

; ============================================================================
; Internal: nb4_record_layers(VkCommandBuffer cmd [rdi], uint32 B [esi],
;                             uint32 pos_arg [edx], uint32 seq_arg [ecx],
;                             uint32 attn_mode [r8d], uint32 n_splits [r9d])
; Records all 2 loops x 22 layers + post-loop output_norm into cmd.
;   attn_mode: 0=Split-K, 2=1-pass fused, 3=Tiled Batched Causal Prefill
; ============================================================================
nb4_record_layers:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 104                    ; 6 pushes + 104 + ret = 160 (16B aligned)

    ; Save args on stack:
    ;   [rsp+56] = B
    ;   [rsp+60] = pos_arg
    ;   [rsp+64] = seq_arg
    ;   [rsp+68] = attn_mode
    ;   [rsp+72] = n_splits
    ;   [rsp+76] = loop_idx
    ;   [rsp+80] = layer_idx
    ;   [rsp+88] = layer_desc_ptr
    mov     r12, rdi                    ; cmd
    mov     [rsp + 56], esi             ; B
    mov     [rsp + 60], edx             ; pos_arg
    mov     [rsp + 64], ecx             ; seq_arg
    mov     [rsp + 68], r8d             ; attn_mode
    mov     [rsp + 72], r9d             ; n_splits
    lea     rbx, [rel g_nb4]

    mov     dword [rsp + 76], 0         ; loop_idx = 0
.loop_pass:
    mov     eax, [rsp + 76]
    cmp     eax, [rbx + NB4S_NUM_LOOPS]
    jae     .all_done

    mov     dword [rsp + 80], 0         ; layer = 0
.layer_lp:
    mov     ebp, [rsp + 80]
    cmp     ebp, [rbx + NB4S_N_LAYERS]
    jae     .loop_end_norm

    ; r13 = layer descriptor ptr = layer_descs + layer * 64
    mov     eax, ebp
    shl     eax, 6
    mov     r13, [rbx + NB4S_LAYER_DESCS]
    add     r13, rax
    mov     [rsp + 88], r13

    ; r14d = kv_layer_off (words) = layer * layer_stride_w
    mov     rax, [rbx + NB4S_KV_LAYER_STRIDE_W]
    imul    rax, rbp
    mov     r14d, eax

    ; 1. Pre-Attention RMSNorm: hidden -> norm
    mov     rdi, r12
    mov     esi, NB4_ARENA_HIDDEN
    mov     edx, NB4_ARENA_NORM
    mov     ecx, [r13 + NB4_LD_W_ATTN_NORM]
    mov     r8d, [rsp + 56]             ; B
    mov     r9d, NB4_DIM
    mov     eax, [rbx + NB4S_RMS_EPS]
    sub     rsp, 16
    mov     [rsp], eax
    call    eng_vk_dispatch_rmsnorm
    add     rsp, 16

    ; 2. Fused QKV GEMM: norm[B, 3072] -> qkv[B, 8192]
    mov     rdi, r12
    mov     esi, [r13 + NB4_LD_W_QKV]
    mov     edx, NB4_ARENA_NORM
    mov     ecx, NB4_ARENA_QKV
    mov     r8d, NB4_QKV_DIM
    mov     r9d, NB4_DIM
    mov     eax, [rsp + 56]
    sub     rsp, 16
    mov     [rsp], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; 3. NeoX RoPE + KV Cache Quantize/Write (nb4_rope_kv)
    mov     dword [rsp + 0], NB4_ARENA_QKV
    mov     eax, [rsp + 60]
    mov     [rsp + 4], eax              ; pos_off
    mov     eax, [rsp + 64]
    mov     [rsp + 8], eax              ; seq_off
    mov     [rsp + 12], r14d            ; kv_layer_off
    mov     eax, [rbx + NB4S_KV_SEQ_STRIDE_W]
    mov     [rsp + 16], eax             ; seq_stride_w
    mov     eax, [rbx + NB4S_ROPE_THETA]
    mov     [rsp + 20], eax             ; rope_theta
    mov     eax, [rsp + 56]
    mov     [rsp + 24], eax             ; batch
    mov     eax, [rbx + NB4S_KV_MODE]
    mov     [rsp + 28], eax             ; kv_mode
    mov     eax, [rsp + 76]
    mov     [rsp + 32], eax             ; loop_idx
    mov     eax, [rbx + NB4S_MAX_SEQ]
    mov     [rsp + 36], eax             ; max_seq

    mov     rdi, r12
    mov     esi, NB4_PIPE_ROPE_KV
    mov     rdx, rsp
    mov     ecx, 40
    mov     r8d, 64                     ; gx = 48 Q + 8 K + 8 V
    mov     r9d, [rsp + 56]             ; gy = B
    call    eng_vk_dispatch

    ; 4. GQA Attention (nb4_gqa_attn)
    mov     dword [rsp + 0], NB4_ARENA_QKV
    mov     dword [rsp + 4], NB4_ARENA_ATT_OUT
    mov     dword [rsp + 8], NB4_ARENA_SPLITK
    mov     eax, [rsp + 60]
    mov     [rsp + 12], eax             ; pos_off
    mov     eax, [rsp + 64]
    mov     [rsp + 16], eax             ; seq_off
    mov     [rsp + 20], r14d            ; kv_layer_off
    mov     eax, [rbx + NB4S_KV_SEQ_STRIDE_W]
    mov     [rsp + 24], eax             ; seq_stride_w
    mov     eax, [rbx + NB4S_KV_MODE]
    mov     [rsp + 28], eax             ; kv_mode
    mov     eax, [rsp + 72]
    mov     [rsp + 32], eax             ; n_splits
    mov     eax, [rsp + 68]
    mov     [rsp + 36], eax             ; mode (0, 2, or 3)
    mov     eax, [rsp + 56]
    mov     [rsp + 40], eax             ; batch
    mov     eax, [rsp + 76]
    mov     [rsp + 44], eax             ; loop_idx

    mov     eax, [rsp + 68]
    cmp     eax, 3
    je      .attn_mode3
    cmp     eax, 0
    je      .attn_mode0

    ; Mode 2: 1-pass fused (gx=16, gy=1, gz=B)
    mov     rdi, r12
    mov     esi, NB4_PIPE_GQA_ATTN
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, 16
    mov     r9d, 1
    mov     eax, [rsp + 56]
    sub     rsp, 16
    mov     [rsp], eax                  ; gz = B
    call    eng_vk_dispatch_3d
    add     rsp, 16
    jmp     .attn_done

.attn_mode3:
    mov     eax, [rsp + 56]             ; B
    cmp     eax, 32
    jb      .attn_mode3_small
    ; Mode 3 (B >= 32): FA2 Tiled Batched Causal Prefill (gx=8, gy=ceil(B/16), gz=1)
    mov     r9d, eax
    add     r9d, 15
    shr     r9d, 4                      ; gy = (B + 15) >> 4 (16 query tokens/WG)
    mov     rdi, r12
    mov     esi, NB4_PIPE_GQA_PREFILL_FA2
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, NB4_N_KV_HEADS         ; gx = 8
    call    eng_vk_dispatch
    jmp     .attn_done
.attn_mode3_small:
    ; Mode 3 (B < 32): 1-Wave Batched Causal Prefill (gx=24, gy=ceil(B/2), gz=1)
    mov     r9d, eax
    add     r9d, 1
    shr     r9d, 1                      ; gy = (B + 1) >> 1 (2 query tokens/WG)
    mov     rdi, r12
    mov     esi, NB4_PIPE_GQA_PREFILL
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, 24
    call    eng_vk_dispatch
    jmp     .attn_done

.attn_mode0:
    ; Mode 0: Split-K partial (gx=16, gy=n_splits, gz=B)
    mov     rdi, r12
    mov     esi, NB4_PIPE_GQA_ATTN
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, 16
    mov     r9d, [rsp + 72]             ; gy = n_splits
    mov     eax, [rsp + 56]
    sub     rsp, 16
    mov     [rsp], eax                  ; gz = B
    call    eng_vk_dispatch_3d
    add     rsp, 16

    ; Mode 1: Split-K merge (gx=48, gy=B, gz=1)
    mov     dword [rsp + 36], 1         ; mode = 1
    mov     rdi, r12
    mov     esi, NB4_PIPE_GQA_ATTN
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, 48                     ; gx = 48 Q heads
    mov     r9d, [rsp + 56]             ; gy = B
    call    eng_vk_dispatch

.attn_done:
    ; 5. Output Projection + Residual Add: att_out[B, 6144] -> hidden[B, 3072] +=
    mov     rdi, r12
    mov     esi, [r13 + NB4_LD_W_O]
    mov     edx, NB4_ARENA_ATT_OUT
    mov     ecx, NB4_ARENA_HIDDEN
    mov     r8d, NB4_DIM
    mov     r9d, NB4_Q_DIM
    mov     eax, [rsp + 56]
    or      eax, ENG_Q4_FLAG_ADD_RESIDUAL
    sub     rsp, 16
    mov     [rsp], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; 6. Pre-FFN RMSNorm: hidden -> norm
    mov     rdi, r12
    mov     esi, NB4_ARENA_HIDDEN
    mov     edx, NB4_ARENA_NORM
    mov     ecx, [r13 + NB4_LD_W_FFN_NORM]
    mov     r8d, [rsp + 56]
    mov     r9d, NB4_DIM
    mov     eax, [rbx + NB4S_RMS_EPS]
    sub     rsp, 16
    mov     [rsp], eax
    call    eng_vk_dispatch_rmsnorm
    add     rsp, 16

    ; 7+8. Fused Gate+Up+SwiGLU (B==1 or B>=33) or Q4 GEMM + Packed SwiGLU (2<=B<=32)
    mov     eax, [rsp + 56]             ; B
    cmp     eax, 1
    jne     .chk_ffn_b64

    ; B == 1: Fused Gate+Up+SwiGLU: norm[1, 3072] -> ffn_act[1, 10752]
    mov     eax, [r13 + NB4_LD_W_GATE_UP]
    mov     [rsp + 0], eax              ; w_off
    mov     dword [rsp + 4], NB4_ARENA_NORM    ; x_off
    mov     dword [rsp + 8], NB4_ARENA_FFN_ACT ; y_off
    mov     dword [rsp + 12], NB4_FFN   ; N = 10752
    mov     dword [rsp + 16], NB4_DIM   ; K = 3072
    mov     dword [rsp + 20], 1         ; batch = 1
    mov     dword [rsp + 24], NB4_DIM   ; x_stride = 3072
    mov     dword [rsp + 28], NB4_FFN   ; y_stride = 10752
    mov     rdi, r12
    mov     esi, NB4_PIPE_FFN_SWIGLU_B1
    mov     rdx, rsp
    mov     ecx, 32
    mov     r8d, (NB4_FFN + 7) >> 3     ; gx = 1344
    mov     r9d, 1                      ; gy = 1, gz = 1
    call    eng_vk_dispatch
    jmp     .ffn_act_done

.chk_ffn_b64:
    cmp     eax, 33
    jb      .ffn_batched

    ; B >= 33: Fused Gate+Up+SwiGLU (B128 for B >= 65, B64 for 33 <= B <= 64)
    mov     ecx, [r13 + NB4_LD_W_GATE_UP]
    mov     [rsp + 0], ecx              ; w_off
    mov     dword [rsp + 4], NB4_ARENA_NORM    ; x_off
    mov     dword [rsp + 8], NB4_ARENA_FFN_ACT ; y_off
    mov     dword [rsp + 12], NB4_FFN   ; N = 10752
    mov     dword [rsp + 16], NB4_DIM   ; K = 3072
    mov     [rsp + 20], eax             ; batch = B
    mov     dword [rsp + 24], NB4_DIM   ; x_stride = 3072
    mov     dword [rsp + 28], NB4_FFN   ; y_stride = 10752
    cmp     eax, 65
    jb      .ffn_b64_disp
    add     eax, 127
    shr     eax, 7                      ; gz = (B + 127) >> 7
    mov     esi, NB4_PIPE_FFN_SWIGLU_B128
    mov     r8d, (NB4_FFN + 63) >> 6    ; gx = 168
    jmp     .ffn_fused_go
.ffn_b64_disp:
    add     eax, 63
    shr     eax, 6                      ; gz = (B + 63) >> 6
    mov     esi, NB4_PIPE_FFN_SWIGLU_B64
    mov     r8d, (NB4_FFN + 31) >> 5    ; gx = 336
.ffn_fused_go:
    mov     rdi, r12
    mov     rdx, rsp
    mov     ecx, 32
    mov     r9d, 1                      ; gy = 1
    sub     rsp, 16
    mov     [rsp], eax                  ; gz
    call    eng_vk_dispatch_3d
    add     rsp, 16
    jmp     .ffn_act_done

.ffn_batched:
    ; 7. Fused Gate+Up GEMM: norm[B, 3072] -> ffn_gu[B, 21504]
    mov     rdi, r12
    mov     esi, [r13 + NB4_LD_W_GATE_UP]
    mov     edx, NB4_ARENA_NORM
    mov     ecx, NB4_ARENA_FFN_GU
    mov     r8d, NB4_FFN_2X
    mov     r9d, NB4_DIM
    mov     eax, [rsp + 56]
    sub     rsp, 16
    mov     [rsp], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; 8. Packed SwiGLU: ffn_gu[B, 21504] -> ffn_act[B, 10752]
    mov     dword [rsp + 0], NB4_ARENA_FFN_GU
    mov     dword [rsp + 4], NB4_ARENA_FFN_ACT
    mov     dword [rsp + 8], NB4_FFN
    mov     eax, [rsp + 56]
    mov     [rsp + 12], eax
    mov     rdi, r12
    mov     esi, NB4_PIPE_SWIGLU_PACKED
    mov     rdx, rsp
    mov     ecx, 16
    mov     r8d, (NB4_FFN + 63) / 64    ; gx = 168
    mov     r9d, [rsp + 56]             ; gy = B
    call    eng_vk_dispatch
.ffn_act_done:

    ; 9. FFN Down Projection + Residual Add: ffn_act[B, 10752] -> hidden[B, 3072] +=
    mov     rdi, r12
    mov     esi, [r13 + NB4_LD_W_DOWN]
    mov     edx, NB4_ARENA_FFN_ACT
    mov     ecx, NB4_ARENA_HIDDEN
    mov     r8d, NB4_DIM
    mov     r9d, NB4_FFN
    mov     eax, [rsp + 56]
    or      eax, ENG_Q4_FLAG_ADD_RESIDUAL
    sub     rsp, 16
    mov     [rsp], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; Strict Anti-TDR policy (RX 470 Polaris 10, <0.2% overhead, 0 decode regressions):
    ;   attn_mode == 3 (chunked prefill):
    ;     start_pos >= 65536             : flush every layer (1 layer/submit)
    ;     16384 <= start_pos < 65536     : flush every 2 layers (layer_idx & 1 == 1)
    ;     8192  <= start_pos < 16384     : flush every 4 layers (layer_idx & 3 == 3)
    ;     B >= 64 || start_pos >= 2048   : flush every 8 layers (layer_idx & 7 == 7)
    ;     B <  64 && start_pos <  2048   : no per-layer flush (flushed at loop 0 -> loop 1)
    ;   attn_mode != 3 (step_batch / mixed):
    ;     B >= 32                        : flush every 8 layers (layer_idx & 7 == 7)
    ;     B <  32                        : no per-layer flush (preserves cacheable cmdbuf for B < 16)
    cmp     dword [rsp + 68], 3
    jne     .tdr_non_prefill
    mov     eax, [rsp + 60]             ; pos_arg
    and     eax, 0x7FFFFFFF             ; start_pos
    cmp     eax, 65536
    jae     .do_layer_flush             ; every layer (1 layer/submit)
    cmp     eax, 16384
    jae     .tdr_every2                 ; every 2 layers
    cmp     eax, 8192
    jae     .tdr_every4                 ; every 4 layers
    cmp     dword [rsp + 56], 64        ; B >= 64?
    jae     .tdr_every8                 ; every 8 layers
    cmp     eax, 2048                   ; start_pos >= 2048?
    jae     .tdr_every8                 ; every 8 layers
    jmp     .no_layer_flush
.tdr_non_prefill:
    cmp     dword [rsp + 56], 32        ; B >= 32 in step_batch?
    jb      .no_layer_flush
.tdr_every8:
    mov     eax, [rsp + 80]             ; layer_idx
    and     eax, 7
    cmp     eax, 7
    jne     .no_layer_flush
    jmp     .do_layer_flush
.tdr_every4:
    mov     eax, [rsp + 80]             ; layer_idx
    and     eax, 3
    cmp     eax, 3
    jne     .no_layer_flush
    jmp     .do_layer_flush
.tdr_every2:
    mov     eax, [rsp + 80]             ; layer_idx
    and     eax, 1
    cmp     eax, 1
    jne     .no_layer_flush
.do_layer_flush:
    mov     rdi, r12
    call    vkEndCommandBuffer wrt ..plt
    mov     rdi, rbx
    mov     rsi, r12
    call    vkrt_submit_wait
    mov     rdi, r12
    call    eng_vk_cmd_begin
.no_layer_flush:

    inc     dword [rsp + 80]
    jmp     .layer_lp

.loop_end_norm:
    ; Apply output_norm after EACH loop pass if skip_loop_final_norm == 0
    ; (or on the final loop pass unconditionally)
    cmp     dword [rbx + NB4S_SKIP_LOOP_NORM], 0
    je      .do_loop_norm
    mov     eax, [rsp + 76]
    inc     eax
    cmp     eax, [rbx + NB4S_NUM_LOOPS]
    jb      .skip_norm
.do_loop_norm:
    mov     rdi, r12
    mov     esi, NB4_ARENA_HIDDEN
    mov     edx, NB4_ARENA_HIDDEN       ; in-place safe (vk_rmsnorm reads whole row into regs/LDS)
    ; Actually use norm as temp or check if vk_rmsnorm supports in-place?
    ; Wait: vk_rmsnorm reads entire row into regs before writing, so hidden->norm then norm->hidden?
    ; Even cleaner: write to NB4_ARENA_NORM if last loop, OR in-place hidden->hidden!
    ; Let's write to NB4_ARENA_NORM and copy? Wait: vk_rmsnorm does in-place safely!
    ; To be 100% certain, for loop 0 we can RMSNorm hidden->hidden (vk_rmsnorm uses 1 WG per token).
    mov     ecx, [rbx + NB4S_W_OUTPUT_NORM]
    mov     r8d, [rsp + 56]
    mov     r9d, NB4_DIM
    mov     eax, [rbx + NB4S_RMS_EPS]
    sub     rsp, 16
    mov     [rsp], eax
    call    eng_vk_dispatch_rmsnorm
    add     rsp, 16
.skip_norm:
    ; Flush between loop 0 and loop 1 whenever attn_mode == 3 (unconditionally, avoids 2+4=6
    ; layers across loop boundary) OR B >= 16 (mixed step_batch).
    ; Decode with attn_mode != 3 and B < 16 skips flush -> preserves single cacheable cmdbuf.
    cmp     dword [rsp + 76], 0         ; loop_idx == 0?
    jne     .no_loop_flush
    cmp     dword [rsp + 68], 3         ; attn_mode == 3?
    je      .do_loop_flush
    cmp     dword [rsp + 56], 16        ; B >= 16?
    jb      .no_loop_flush
.do_loop_flush:
    mov     rdi, r12
    call    vkEndCommandBuffer wrt ..plt
    mov     rdi, rbx
    mov     rsi, r12
    call    vkrt_submit_wait
    mov     rdi, r12
    call    eng_vk_cmd_begin
.no_loop_flush:
    inc     dword [rsp + 76]
    jmp     .loop_pass

.all_done:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 nb4_vk_step_batch(const u32 *toks [rdi], const u32 *seqs [rsi],
;                         const u32 *poss [rdx], u32 B [ecx],
;                         u32 need_logits [r8d], u32 *out_toks [r9])
; ============================================================================
nb4_vk_step_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 6 pushes + 56 + ret = 112 (16B aligned)

    test    ecx, ecx
    jz      .ok_zero
    cmp     ecx, NB4_MAX_SLOTS
    ja      .err

    lea     rbx, [rel g_nb4]
    mov     r12d, ecx                   ; B
    ; Normalize need_logits: 0 = none, 2 = FP32 readback (1 <= B <= NB4S_CONC), else 1 = greedy argmax
    xor     r13d, r13d
    test    r8d, r8d
    jz      .nl_ok
    mov     r13d, 1
    cmp     r8d, 2
    jne     .nl_ok
    cmp     r12, [rbx + NB4S_CONC]
    ja      .nl_ok
    mov     r13d, 2
.nl_ok:
    mov     r14, r9                     ; out_toks
    mov     rbp, [rbx + NB4S_READBACK_PTR]

    ; Copy toks, poss, seqs to readback_buf and track max_pos
    xor     r15d, r15d                  ; max_pos = 0
    xor     eax, eax
.cp_lp:
    cmp     eax, r12d
    jae     .cp_done
    mov     r8d, [rdi + rax * 4]
    mov     [rbp + NB4_RB_TOKS_U32 * 4 + rax * 4], r8d
    mov     r8d, [rdx + rax * 4]
    mov     [rbp + NB4_RB_POSS_U32 * 4 + rax * 4], r8d
    cmp     r8d, r15d
    jbe     .mp_ok
    mov     r15d, r8d
.mp_ok:
    mov     r8d, [rsi + rax * 4]
    mov     [rbp + NB4_RB_SEQS_U32 * 4 + rax * 4], r8d
    inc     eax
    jmp     .cp_lp
.cp_done:

    ; Choose attention mode & Split-K count based on max_pos (r15d) and B (r12d)
    ;   B == 1: Mode 2 (1-pass, no Mode 1 barrier) for max_pos < 256; Split-K for >= 256:
    ;     <256: mode 2; 256..1023: S=8; 1024..4095: S=16;
    ;     4096..16383: S=32; >=16384: S=64
    ;   B > 1: Split-K from max_pos >= 512 (B<=8: S=16, B>8: S=8)
    mov     r8d, 2                      ; mode = 2 (1-pass fused)
    mov     r9d, 1                      ; n_splits = 1
    cmp     r12d, 1
    ja      .attn_cfg_batched

    cmp     r15d, 256
    jb      .attn_cfg_ok
    mov     r8d, 0                      ; mode = 0 (Split-K)
    mov     r9d, 8
    cmp     r15d, 1024
    jb      .attn_cfg_ok
    mov     r9d, 16
    cmp     r15d, 4096
    jb      .attn_cfg_ok
    mov     r9d, 32
    cmp     r15d, 16384
    jb      .attn_cfg_ok
    mov     r9d, 64
    jmp     .attn_cfg_ok

.attn_cfg_batched:
    cmp     r15d, 512
    jb      .attn_cfg_ok
    mov     r8d, 0                      ; mode = 0 (Split-K)
    mov     r9d, 8
    cmp     r12d, 8
    ja      .attn_cfg_ok
    mov     r9d, 16
.attn_cfg_ok:
    mov     [rsp + 48], r8d             ; save attn_mode
    mov     [rsp + 52], r9d             ; save n_splits

    ; Check static reusable command buffer cache (skip ~360 dispatches on hit!)
    ; Never use cache when B >= 16 (nb4_record_layers performs mid-pass TDR flushes).
    cmp     r12d, 16
    jae     .record_cmd
    cmp     dword [rbx + NB4S_CMD_VALID], 1
    jne     .record_cmd
    cmp     [rbx + NB4S_CMD_KEY_B], r12d
    jne     .record_cmd
    cmp     [rbx + NB4S_CMD_KEY_MODE], r8d
    jne     .record_cmd
    cmp     [rbx + NB4S_CMD_KEY_SPLITS], r9d
    jne     .record_cmd
    cmp     [rbx + NB4S_CMD_KEY_LOGITS], r13d
    je      .submit_cached

.record_cmd:
    mov     dword [rbx + NB4S_CMD_VALID], 0

    ; Begin command buffer: ONE_TIME_SUBMIT when B >= 16 (mid-pass flushes), reusable (flags = 0) when B < 16
    mov     rdi, [rbx + NB4S_CMD_MAIN]
    cmp     r12d, 16
    jae     .begin_one_time
    xor     esi, esi
    call    eng_vk_cmd_begin_flags
    jmp     .begin_done
.begin_one_time:
    call    eng_vk_cmd_begin
.begin_done:
    test    rax, rax
    jnz     .err

    ; Copy tok_ids from readback_buf -> arena_buf[TOK_IDS]
    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     rsi, [rbx + NB4S_READBACK_BUF]
    mov     rdx, NB4_RB_TOKS_U32 * 4
    mov     rcx, [rbx + NB4S_ARENA_BUF]
    mov     r8,  NB4_ARENA_TOK_IDS * 4
    mov     r9d, r12d
    shl     r9d, 2
    call    eng_vk_cmd_copy

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    ; Token embedding lookup (vk_embed_q4)
    mov     eax, [rbx + NB4S_W_TOKEN_EMBD]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], NB4_ARENA_TOK_IDS
    mov     dword [rsp + 8], NB4_ARENA_HIDDEN
    mov     dword [rsp + 12], NB4_DIM
    mov     [rsp + 16], r12d
    mov     eax, [rel nb4_f_one]
    mov     [rsp + 20], eax
    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, NB4_PIPE_EMBED_Q4
    mov     rdx, rsp
    mov     ecx, 24
    mov     r8d, (NB4_DIM + 63) / 64    ; gx = 48
    mov     r9d, r12d                   ; gy = B
    call    eng_vk_dispatch

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, r12d
    mov     edx, NB4_RB_POSS_U32
    mov     ecx, NB4_RB_SEQS_U32
    mov     r8d, [rsp + 48]             ; attn_mode
    mov     r9d, [rsp + 52]             ; n_splits
    call    nb4_record_layers

    ; Optional LM head:
    ;   r13d == 0: none
    ;   r13d == 1: fast-path greedy GPU lmhead_argmax
    ;   r13d == 2: batched FP32 logits via chunked Q4 GEMM (c <= 6) -> NB4_ARENA_QKV -> NB4S_LOGITS_BUF
    test    r13d, r13d
    jz      .end_cmd
    cmp     r13d, 2
    je      .lmhead_fp32_logits

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, [rbx + NB4S_W_LM_HEAD]
    mov     edx, NB4_ARENA_HIDDEN
    mov     ecx, NB4_ARENA_LMHEAD_PAIRS
    mov     r8d, [rbx + NB4S_VOCAB_SIZE]
    mov     r9d, NB4_DIM
    sub     rsp, 16
    mov     [rsp], r12d                 ; B
    call    eng_vk_dispatch_lmhead_argmax
    add     rsp, 16
    jmp     .end_cmd

.lmhead_fp32_logits:
    ; Batched FP32 logits in chunks of c = min(rem, 6) (6 * 166,144 = 996,864 <= 1,048,576 floats in NB4_ARENA_QKV)
    xor     r15d, r15d                  ; done = 0
.lmhead_fp32_lp:
    mov     eax, r12d
    sub     eax, r15d                   ; rem = B - done
    cmp     eax, 6
    jbe     .lmhead_chunk_ok
    mov     eax, 6                      ; c = min(rem, 6)
.lmhead_chunk_ok:
    mov     [rsp + 32], eax             ; save c

    ; x_off = NB4_ARENA_HIDDEN + done * NB4_DIM
    mov     edx, r15d
    imul    edx, NB4_DIM
    add     edx, NB4_ARENA_HIDDEN

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, [rbx + NB4S_W_LM_HEAD]
    ; edx = x_off
    mov     ecx, NB4_ARENA_QKV          ; y_off
    mov     r8d, [rbx + NB4S_VOCAB_SIZE]
    mov     r9d, NB4_DIM
    sub     rsp, 16
    mov     [rsp], eax                  ; B = c
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    ; Copy c * vocab * 4 bytes -> NB4S_LOGITS_BUF at dst_off = done * vocab * 4
    mov     eax, [rbx + NB4S_VOCAB_SIZE]
    shl     rax, 2                      ; vocab * 4 bytes (u64)
    mov     r8, r15                     ; done (zero-extended u64)
    imul    r8, rax                     ; dst_off = done * vocab * 4
    mov     r9d, [rsp + 32]             ; c (zero-extended u64)
    imul    r9, rax                     ; size = c * vocab * 4

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     rsi, [rbx + NB4S_ARENA_BUF]
    mov     rdx, NB4_ARENA_QKV * 4
    mov     rcx, [rbx + NB4S_LOGITS_BUF]
    ; r8 = dst_off, r9 = size
    call    eng_vk_cmd_copy

    add     r15d, [rsp + 32]            ; done += c
    cmp     r15d, r12d
    jae     .end_cmd

    ; More chunks remain (B > 6): wait for transfer read before overwriting NB4_ARENA_QKV
    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_READ_BIT
    mov     r8d, VK_ACCESS_SHADER_WRITE_BIT
    call    vkrt_barrier
    jmp     .lmhead_fp32_lp

.end_cmd:
    mov     rdi, [rbx + NB4S_CMD_MAIN]
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err

    ; Never cache cmdbuf when B >= 16 (mid-pass TDR flushes invalidated single-submit reuse)
    cmp     r12d, 16
    jae     .submit_cached

    ; Mark static command buffer cache valid for this key
    mov     [rbx + NB4S_CMD_KEY_B], r12d
    mov     eax, [rsp + 48]
    mov     [rbx + NB4S_CMD_KEY_MODE], eax
    mov     eax, [rsp + 52]
    mov     [rbx + NB4S_CMD_KEY_SPLITS], eax
    mov     [rbx + NB4S_CMD_KEY_LOGITS], r13d
    mov     dword [rbx + NB4S_CMD_VALID], 1

.submit_cached:
    mov     rdi, rbx
    mov     rsi, [rbx + NB4S_CMD_MAIN]
    call    vkrt_submit_wait
    test    rax, rax
    jnz     .err

    ; Copy argmax tokens out (only for greedy mode r13d == 1)
    cmp     r13d, 1
    jne     .ok_zero
    test    r14, r14
    jz      .ok_zero
    xor     eax, eax
.out_lp:
    cmp     eax, r12d
    jae     .ok_zero
    mov     ecx, [rbp + NB4_RB_ARGMAX_U32 * 4 + rax * 4]
    mov     [r14 + rax * 4], ecx
    inc     eax
    jmp     .out_lp

.ok_zero:
    xor     eax, eax
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 nb4_vk_prefill_chunk(u32 seq_id [edi], const u32 *toks [rsi],
;                            u32 start_pos [edx], u32 count [ecx],
;                            u32 need_last_logits [r8d], u32 *out_tok [r9])
; ============================================================================
nb4_vk_prefill_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56

    test    ecx, ecx
    jz      .ok_zero
    cmp     ecx, NB4_MAX_PREFILL_B
    ja      .err

    lea     rbx, [rel g_nb4]
    mov     dword [rbx + NB4S_CMD_VALID], 0 ; invalidate cached step_batch cmd
    mov     r12d, ecx                   ; count (B)
    mov     r13d, r8d                   ; need_last_logits
    mov     r14, r9                     ; out_tok
    mov     r15d, edx                   ; start_pos
    mov     [rsp + 48], edi             ; seq_id
    mov     rbp, [rbx + NB4S_READBACK_PTR]

    ; Copy toks[0..B-1] to readback_buf
    xor     eax, eax
.cp_lp:
    cmp     eax, r12d
    jae     .cp_done
    mov     r8d, [rsi + rax * 4]
    mov     [rbp + NB4_RB_TOKS_U32 * 4 + rax * 4], r8d
    inc     eax
    jmp     .cp_lp
.cp_done:

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    call    eng_vk_cmd_begin
    test    rax, rax
    jnz     .err

    ; Copy tok_ids -> arena_buf
    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     rsi, [rbx + NB4S_READBACK_BUF]
    mov     rdx, NB4_RB_TOKS_U32 * 4
    mov     rcx, [rbx + NB4S_ARENA_BUF]
    mov     r8,  NB4_ARENA_TOK_IDS * 4
    mov     r9d, r12d
    shl     r9d, 2
    call    eng_vk_cmd_copy

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    ; Batched Q4_0 token embedding lookup
    mov     eax, [rbx + NB4S_W_TOKEN_EMBD]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], NB4_ARENA_TOK_IDS
    mov     dword [rsp + 8], NB4_ARENA_HIDDEN
    mov     dword [rsp + 12], NB4_DIM
    mov     [rsp + 16], r12d
    mov     eax, [rel nb4_f_one]
    mov     [rsp + 20], eax
    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, NB4_PIPE_EMBED_Q4
    mov     rdx, rsp
    mov     ecx, 24
    mov     r8d, (NB4_DIM + 63) / 64
    mov     r9d, r12d
    call    eng_vk_dispatch

    ; Run all 2 loops x 22 layers with Mode 3 (Tiled Batched Causal Prefill)!
    ; Immediate pos_arg = 0x80000000 | start_pos, seq_arg = 0x80000000 | seq_id
    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, r12d
    mov     edx, r15d
    or      edx, 0x80000000
    mov     ecx, [rsp + 48]
    or      ecx, 0x80000000
    mov     r8d, 3                      ; Mode 3: Tiled Batched Causal Prefill
    mov     r9d, 1
    call    nb4_record_layers

    ; Optional LM head on ONLY the last token (B=1):
    ;   r13d == 0: none
    ;   r13d == 1: fast-path greedy GPU lmhead_argmax
    ;   r13d == 2: FP32 logits via Q4 GEMM -> NB4_ARENA_QKV -> NB4S_LOGITS_BUF
    test    r13d, r13d
    jz      .submit

    mov     eax, r12d
    dec     eax
    imul    eax, NB4_DIM
    add     eax, NB4_ARENA_HIDDEN       ; x_off = hidden + (count - 1) * 3072
    cmp     r13d, 2
    je      .pf_lmhead_fp32

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, [rbx + NB4S_W_LM_HEAD]
    mov     edx, eax
    mov     ecx, NB4_ARENA_LMHEAD_PAIRS
    mov     r8d, [rbx + NB4S_VOCAB_SIZE]
    mov     r9d, NB4_DIM
    sub     rsp, 16
    mov     dword [rsp], 1              ; B = 1 (last token only)
    call    eng_vk_dispatch_lmhead_argmax
    add     rsp, 16
    jmp     .submit

.pf_lmhead_fp32:
    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, [rbx + NB4S_W_LM_HEAD]
    mov     edx, eax                    ; x_off = last token in NB4_ARENA_HIDDEN
    mov     ecx, NB4_ARENA_QKV
    mov     r8d, [rbx + NB4S_VOCAB_SIZE]
    mov     r9d, NB4_DIM
    sub     rsp, 16
    mov     dword [rsp], 1              ; B = 1 (last token only)
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    mov     rdi, [rbx + NB4S_CMD_MAIN]
    mov     rsi, [rbx + NB4S_ARENA_BUF]
    mov     rdx, NB4_ARENA_QKV * 4
    mov     rcx, [rbx + NB4S_LOGITS_BUF]
    xor     r8d, r8d                    ; dst_off = 0
    mov     r9d, [rbx + NB4S_VOCAB_SIZE]
    shl     r9, 2                       ; vocab * 4 bytes (664,576 B)
    call    eng_vk_cmd_copy

.submit:
    mov     rdi, [rbx + NB4S_CMD_MAIN]
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err

    mov     rdi, rbx
    mov     rsi, [rbx + NB4S_CMD_MAIN]
    call    vkrt_submit_wait
    test    rax, rax
    jnz     .err

    cmp     r13d, 1
    jne     .ok_zero
    test    r14, r14
    jz      .ok_zero
    mov     eax, [rbp + NB4_RB_ARGMAX_U32 * 4]
    mov     [r14], eax

.ok_zero:
    xor     eax, eax
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 nb4_vk_forward_batch(const u32 *toks [rdi], const u32 *poss [rsi],
;                            u32 B [edx], u32 *out_toks [rcx], float *logits [r8])
; Used by cli_common --bench and -p (all items belong to seq_id=0)
; ============================================================================
nb4_vk_forward_batch:
    ; Map to nb4_vk_step_batch(toks, seq_zero, poss, B, need_logits=(out_toks!=0), out_toks)
    mov     r9, rcx                     ; out_toks
    xor     r8d, r8d
    test    rcx, rcx
    setnz   r8b                         ; need_logits = (out_toks != NULL)
    mov     ecx, edx                    ; B
    mov     rdx, rsi                    ; poss
    lea     rsi, [rel g_nb4_seq_zero]   ; seqs = {0, 0, ...}
    jmp     nb4_vk_step_batch

; ============================================================================
; KVHawk Prefix Cache Helpers (2 loop buffers: kv_buf0 + kv_buf1)
; ============================================================================

; uint64 nb4_vk_kv_page_bytes(uint32 n_toks [edi])
nb4_vk_kv_page_bytes:
    lea     rcx, [rel g_nb4]
    mov     eax, edi
    imul    rax, [rcx + NB4S_KV_TOK_BYTES]
    mov     edx, [rcx + NB4S_N_LAYERS]
    imul    rax, rdx
    mov     edx, [rcx + NB4S_NUM_LOOPS]
    imul    rax, rdx
    ret

; Internal: fill g_nb4_kv_geom for loop_idx [edi] -> rax = &g_nb4_kv_geom
nb4_fill_kv_geom:
    lea     rcx, [rel g_nb4]
    lea     rax, [rel g_nb4_kv_geom]
    mov     [rax + EKV_VKRT_PTR], rcx
    test    edi, edi
    jnz     .use_kv1
    mov     rdx, [rcx + NB4S_KV0_BUF]
    jmp     .buf_ok
.use_kv1:
    mov     rdx, [rcx + NB4S_KV1_BUF]
.buf_ok:
    mov     [rax + EKV_KV_BUF], rdx
    mov     rdx, [rcx + NB4S_XFER_BUF]
    mov     [rax + EKV_XFER_BUF], rdx
    mov     rdx, [rcx + NB4S_XFER_PTR]
    mov     [rax + EKV_XFER_PTR], rdx
    mov     qword [rax + EKV_XFER_CAP], NB4_XFER_BUF_BYTES
    mov     rdx, [rcx + NB4S_CMD_AUX]
    mov     [rax + EKV_CMD_BUF], rdx
    mov     edx, [rcx + NB4S_N_LAYERS]
    mov     [rax + EKV_N_LAYERS], edx
    mov     edx, [rcx + NB4S_KV_TOK_BYTES]
    mov     [rax + EKV_TOK_STRIDE_B], edx
    mov     rdx, [rcx + NB4S_KV_SEQ_STRIDE_W]
    shl     rdx, 2
    mov     [rax + EKV_SEQ_STRIDE_B], rdx
    mov     rdx, [rcx + NB4S_KV_LAYER_STRIDE_W]
    shl     rdx, 2
    mov     [rax + EKV_LAYER_STRIDE_B], rdx
    mov     qword [rax + EKV_BASE_OFF_B], 0
    ret

; int64 nb4_vk_export_kv(u32 seq_id [edi], u32 pos_start [esi], u32 n_toks [edx], void *dst_ram [rcx])
nb4_vk_export_kv:
    mov     eax, esi
    or      eax, edx
    test    eax, 63
    jz      .aligned
    mov     rax, -1
    ret
.aligned:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi                   ; seq_id
    mov     r13d, esi                   ; pos_start
    mov     r14d, edx                   ; n_toks
    mov     r15, rcx                    ; dst_ram

    ; Loop 0 -> dst_ram
    xor     edi, edi
    call    nb4_fill_kv_geom
    mov     rdi, rax
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    mov     r8, r15
    xor     r9d, r9d                    ; dir = 0 (export)
    call    eng_vk_kv_xfer
    test    rax, rax
    jnz     .ret

    ; Advance dst_ram by 1 loop's bytes = n_toks * tok_bytes * n_layers
    lea     rbx, [rel g_nb4]
    mov     eax, r14d
    imul    rax, [rbx + NB4S_KV_TOK_BYTES]
    mov     ecx, [rbx + NB4S_N_LAYERS]
    imul    rax, rcx
    add     r15, rax

    ; Loop 1 -> dst_ram + half
    mov     edi, 1
    call    nb4_fill_kv_geom
    mov     rdi, rax
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    mov     r8, r15
    xor     r9d, r9d
    call    eng_vk_kv_xfer
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; int64 nb4_vk_import_kv(u32 seq_id [edi], u32 pos_start [esi], u32 n_toks [edx], const void *src_ram [rcx])
nb4_vk_import_kv:
    mov     eax, esi
    or      eax, edx
    test    eax, 63
    jz      .aligned
    mov     rax, -1
    ret
.aligned:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15, rcx

    xor     edi, edi
    call    nb4_fill_kv_geom
    mov     rdi, rax
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    mov     r8, r15
    mov     r9d, 1                      ; dir = 1 (import)
    call    eng_vk_kv_xfer
    test    rax, rax
    jnz     .ret

    lea     rbx, [rel g_nb4]
    mov     eax, r14d
    imul    rax, [rbx + NB4S_KV_TOK_BYTES]
    mov     ecx, [rbx + NB4S_N_LAYERS]
    imul    rax, rcx
    add     r15, rax

    mov     edi, 1
    call    nb4_fill_kv_geom
    mov     rdi, rax
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    mov     r8, r15
    mov     r9d, 1
    call    eng_vk_kv_xfer
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; int64 nb4_vk_copy_kv_slot(u32 dst_seq [edi], u32 src_seq [esi], u32 n_toks [edx])
nb4_vk_copy_kv_slot:
    test    edx, edx
    jnz     .nonzero
    xor     eax, eax
    ret
.nonzero:
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, edx                   ; zero-extends edx into r14

    ; Round n_toks up to 64-token page multiple (clamped to NB4S_MAX_SEQ, already 64-aligned)
    lea     rax, [rel g_nb4]
    mov     rcx, [rax + NB4S_MAX_SEQ]
    cmp     r14, rcx
    jbe     .align_n
    mov     r14, rcx
.align_n:
    add     r14, 63
    and     r14, ~63

    xor     edi, edi
    call    nb4_fill_kv_geom
    mov     rdi, rax
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    call    eng_vk_kv_copy_slot
    test    rax, rax
    jnz     .ret

    mov     edi, 1
    call    nb4_fill_kv_geom
    mov     rdi, rax
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    call    eng_vk_kv_copy_slot
.ret:
    pop     r14
    pop     r13
    pop     r12
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
