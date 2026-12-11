; ==========
; q35_graph.asm - Qwen3.5-4B hybrid (24 GDN + 9 full-attn) Vulkan 1.3 runtime
; Pure x86-64 NASM (zero libc) + Vulkan 1.3, RX 470 (Polaris 10, Wave64)
; Flat residual stream (no hyper-connections, no MoE, no PLE).
; ==========

bits 64
default rel

%include "constants.inc"
%include "vk_constants.inc"
%include "vk_dispatch.inc"
%include "cpu_common.inc"
%include "q35_constants.inc"
%include "q35_gpu.inc"
%include "q35_shaders.inc"

global q35_vk_init
global q35_vk_free
global q35_vk_reset_kv
global q35_vk_reset_slot
global q35_vk_prefill_chunk
global q35_vk_forward_batch
global q35_vk_step_batch
global q35_vk_kv_page_bytes
global q35_vk_export_kv
global q35_vk_import_kv
global q35_vk_copy_kv_slot

; ==========
; Q35State (g_q35) - VkCtx first, then the rest
; ==========
%define Q35S_VKCTX              0
%define Q35S_CMD_MAIN           (VKCTX_SIZE +   0)
%define Q35S_CMD_AUX            (VKCTX_SIZE +   8)
%define Q35S_WEIGHTS_BUF        (VKCTX_SIZE +  16)
%define Q35S_WEIGHTS_MEM        (VKCTX_SIZE +  24)
%define Q35S_ARENA_BUF          (VKCTX_SIZE +  32)
%define Q35S_ARENA_MEM          (VKCTX_SIZE +  40)
%define Q35S_READBACK_BUF       (VKCTX_SIZE +  48)
%define Q35S_READBACK_MEM       (VKCTX_SIZE +  56)
%define Q35S_READBACK_PTR       (VKCTX_SIZE +  64)
%define Q35S_KV_BUF             (VKCTX_SIZE +  72)
%define Q35S_KV_MEM             (VKCTX_SIZE +  80)
%define Q35S_STATE_BUF          (VKCTX_SIZE +  88)
%define Q35S_STATE_MEM          (VKCTX_SIZE +  96)
%define Q35S_STAGING_BUF        (VKCTX_SIZE + 104)
%define Q35S_STAGING_MEM        (VKCTX_SIZE + 112)
%define Q35S_STAGING_PTR        (VKCTX_SIZE + 120)
%define Q35S_DSL                (VKCTX_SIZE + 128)
%define Q35S_DPOOL              (VKCTX_SIZE + 136)
%define Q35S_DSET               (VKCTX_SIZE + 144)
%define Q35S_PLAYOUT            (VKCTX_SIZE + 152)
%define Q35S_PIPELINES          (VKCTX_SIZE + 160)  ; P_COUNT * 8
%define Q35S_MMAP_BASE          (VKCTX_SIZE + 288)
%define Q35S_MMAP_SIZE          (VKCTX_SIZE + 296)
%define Q35S_LAYER_DESCS        (VKCTX_SIZE + 304)
%define Q35S_SSM_TABLE          (VKCTX_SIZE + 312)
%define Q35S_GPU_SRC_PTR        (VKCTX_SIZE + 320)
%define Q35S_GPU_BYTES          (VKCTX_SIZE + 328)
%define Q35S_EMB_HOST_PTR       (VKCTX_SIZE + 336)
%define Q35S_W_LM_HEAD          (VKCTX_SIZE + 344)  ; u32
%define Q35S_W_FINAL_NORM       (VKCTX_SIZE + 348)  ; u32
%define Q35S_RMS_EPS            (VKCTX_SIZE + 352)  ; f32 bits
%define Q35S_ROPE_THETA         (VKCTX_SIZE + 356)  ; f32 bits
%define Q35S_KQ_SCALE           (VKCTX_SIZE + 360)  ; f32 bits
%define Q35S_ROPE_DIM           (VKCTX_SIZE + 364)  ; u32
%define Q35S_EOS_ID             (VKCTX_SIZE + 368)  ; u32
%define Q35S_N_SLOTS            (VKCTX_SIZE + 376)  ; u64
%define Q35S_CAP_PER_SLOT       (VKCTX_SIZE + 384)  ; u64
%define Q35S_KV_SEQ_STRIDE_W    (VKCTX_SIZE + 392)  ; u64
%define Q35S_KV_LAYER_STRIDE_W  (VKCTX_SIZE + 400)  ; u64
%define Q35S_KV_TOTAL_BYTES     (VKCTX_SIZE + 408)  ; u64
%define Q35S_STATE_TOTAL_BYTES  (VKCTX_SIZE + 416)  ; u64
%define Q35S_INV_FREQ_OFF       (VKCTX_SIZE + 424)  ; u32 (arena float offset)
%define Q35_RB_DBG_X            12582912  ; 12 MiB: past logits+argmax, 33*32 B snapshots
%define Q35S_SCRATCH_F32        (VKCTX_SIZE + 608)
%define Q35S_POS_CUR            (VKCTX_SIZE + 584)  ; u32: position of item 0
%define Q35S_STRUCT_SIZE        (VKCTX_SIZE + 640)  ; LAYER_SUBIDX ends at +564
%define Q35S_LAYER_SUBIDX        (VKCTX_SIZE + 432)  ; 33 * 4 = 132 B (ends +564)

section .bss
align 64
g_q35:  resb Q35S_STRUCT_SIZE
g_q35_cmd_open: resd 1
g_q35_seq_arr:  resd Q35_MAX_B
g_q35_pos_arr:  resd Q35_MAX_B

section .rodata
q35_f_one:  dd 1.0
q35_f_256:  dq 256.0
q35_d_sign_mask: dq 0x8000000000000000
q35_dbg_cmdfail: db 'CMDFAIL', 10
q35_dbg_cmdfail_len equ $ - q35_dbg_cmdfail
q35_dbg_H: db 'H='
q35_dbg_E: db 'E:'
q35_dbg_L: db 'L='
q35_dbg_colon: db ':'
q35_dbg_million: dq 1000000.0
q35_dbg_sp: db ' '
q35_dbg_prefix: db "[q35-dbg] layer="
q35_dbg_prefix_len equ $ - q35_dbg_prefix
q35_dbg_rc:     db " rc="
q35_dbg_rc_len equ $ - q35_dbg_rc
q35_dbg_nl:     db 10

section .text

; --- Engine / Vulkan externs ---
extern vkEndCommandBuffer
extern vkCmdFillBuffer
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
extern vkrt_destroy_compute_resources
extern eng_vk_disp_bind
extern eng_vk_cmd_begin
extern eng_vk_cmd_copy
extern eng_vk_dispatch
extern eng_vk_dispatch_q4_gemm
extern eng_vk_dispatch_lmhead_argmax
extern vkResetCommandBuffer
extern eng_cpu_q4_embed_lookup
extern log_f64
extern exp_f64

; ==========
; Internal helpers
; ==========

; void q35_barrier_xfer_to_compute(VkCommandBuffer cmd [rdi])
q35_barrier_xfer_to_compute:
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    jmp     vkrt_barrier

; void q35_barrier_compute_to_xfer(VkCommandBuffer cmd [rdi])
q35_barrier_compute_to_xfer:
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    jmp     vkrt_barrier

; int64 q35_end_submit_wait(Q35State *s [rdi], VkCommandBuffer cmd [rsi])
q35_end_submit_wait:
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

; ==========
; int64 q35_vk_init(const void *mmap [rdi], uint64 size [rsi],
;                   uint64 max_seq_per_slot [rdx], uint64 n_slots [rcx], uint64 kv_mode [r8])
; ==========
q35_vk_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72

    mov     r12, rdi                    ; mmap_base
    mov     r13, rsi                    ; mmap_size
    mov     r14, rdx                    ; max_seq
    mov     r15, rcx                    ; n_slots

    test    r12, r12
    jz      .err_args
    cmp     r13, Q35_OFF_TOKENIZER_ALIGN
    jb      .err_args
    cmp     dword [r12 + Q35_HDR_MAGIC], Q35_MAGIC
    jne     .err_args
    cmp     dword [r12 + Q35_HDR_VERSION], Q35_VERSION
    jne     .err_args

    test    r14, r14
    jnz     .seq_ok
    mov     r14, Q35_MAX_CTX
.seq_ok:
    cmp     r14, Q35_MAX_CTX
    jbe     .seq_cap
    mov     r14, Q35_MAX_CTX
.seq_cap:
    test    r15, r15
    jnz     .bs_ok
    mov     r15, 1
.bs_ok:
    cmp     r15, Q35_MAX_SLOTS
    jbe     .bs_cap
    mov     r15, Q35_MAX_SLOTS
.bs_cap:

    lea     rbx, [g_q35]
    ZERO_MEM rbx, Q35S_STRUCT_SIZE
    mov     [rbx + Q35S_MMAP_BASE], r12
    mov     [rbx + Q35S_MMAP_SIZE], r13

    mov     rax, [r12 + Q35_HDR_OFF_LAYER_TABLE]
    add     rax, r12
    mov     [rbx + Q35S_LAYER_DESCS], rax
    ; SSM side table follows the LayerDesc array
    lea     rcx, [rax + Q35_N_LAYERS * Q35_LD_SIZE]
    mov     [rbx + Q35S_SSM_TABLE], rcx
    ; per-layer recurrent sub-index (0..23); full-attn layers keep the running count
    xor     ecx, ecx                    ; running rec count
    xor     edx, edx                    ; layer
.subidx_lp:
    cmp     edx, Q35_N_LAYERS
    jae     .subidx_done
    mov     r8d, edx
    imul    r8, Q35_LD_SIZE
    cmp     dword [rax + r8 + Q35_LD_IS_FULL], 0
    jne     .subidx_full
    ; recurrent layer: index among recurrent layers (0..23)
    mov     [rbx + Q35S_LAYER_SUBIDX + rdx * 4], ecx
    inc     ecx
    jmp     .next_layer
.subidx_full:
    ; full-attention layer: index among FULL layers (0..8) = layer - n_rec_so_far
    mov     r9d, edx
    sub     r9d, ecx
    mov     [rbx + Q35S_LAYER_SUBIDX + rdx * 4], r9d
.next_layer:
    inc     edx
    jmp     .subidx_lp
.subidx_done:
    mov     rax, [r12 + Q35_HDR_OFF_WEIGHTS]
    add     rax, r12
    mov     [rbx + Q35S_GPU_SRC_PTR], rax
    mov     rax, [r12 + Q35_HDR_WEIGHTS_BYTES]
    mov     [rbx + Q35S_GPU_BYTES], rax
    ; token_embd offset is in words, relative to the weights base
    mov     rax, [r12 + Q35_HDR_OFF_TOKEN_EMBD]
    shl     rax, 2
    add     rax, [rbx + Q35S_GPU_SRC_PTR]
    mov     [rbx + Q35S_EMB_HOST_PTR], rax

    ; per-layer recurrent sub-index and full-layer index
    mov     rcx, [rbx + Q35S_LAYER_DESCS]
    xor     edx, edx                   ; layer
    xor     r8d, r8d                   ; rec count
    xor     r9d, r9d                   ; full count
.subidx_lp2:
    cmp     edx, Q35_N_LAYERS
    jae     .subidx_done2
    mov     eax, edx
    imul    rax, Q35_LD_SIZE
    cmp     dword [rcx + rax + Q35_LD_IS_FULL], 0
    jne     .is_full
    mov     [rbx + Q35S_LAYER_SUBIDX + rdx * 4], r8d
    inc     r8d
    jmp     .next2
.is_full:
    mov     [rbx + Q35S_LAYER_SUBIDX + rdx * 4], r9d
    inc     r9d
.next2:
    inc     edx
    jmp     .subidx_lp2
.subidx_done2:

    mov     eax, [r12 + Q35_HDR_W_LM_HEAD]
    mov     [rbx + Q35S_W_LM_HEAD], eax
    mov     eax, [r12 + Q35_HDR_OFF_OUTPUT_NORM]
    mov     [rbx + Q35S_W_FINAL_NORM], eax
    mov     eax, [r12 + Q35_HDR_RMS_EPS]
    mov     [rbx + Q35S_RMS_EPS], eax
    mov     eax, [r12 + Q35_HDR_ROPE_THETA]
    mov     [rbx + Q35S_ROPE_THETA], eax
    mov     eax, [r12 + Q35_HDR_KQ_SCALE]
    mov     [rbx + Q35S_KQ_SCALE], eax
    mov     eax, [r12 + Q35_HDR_ROPE_DIM]
    mov     [rbx + Q35S_ROPE_DIM], eax
    mov     eax, [r12 + Q35_HDR_EOS_ID]
    mov     [rbx + Q35S_EOS_ID], eax

    mov     [rbx + Q35S_N_SLOTS], r15
    mov     [rbx + Q35S_CAP_PER_SLOT], r14

    ; FP32 KV: 9 full-attn layers, K+V, n_kv_heads * head_dim per token
    mov     rax, Q35_FULL_HKV
    imul    rax, Q35_FULL_HD               ; 1024 floats per K (and V)
    shl     rax, 1                        ; K + V = 2048
    imul    rax, r14                      ; * cap_per_slot
    mov     [rbx + Q35S_KV_SEQ_STRIDE_W], rax
    imul    rax, r15                      ; * n_slots
    mov     [rbx + Q35S_KV_LAYER_STRIDE_W], rax
    imul    rax, Q35_N_FULL_LAYERS         ; * 9
    shl     rax, 2                        ; words -> bytes
    mov     [rbx + Q35S_KV_TOTAL_BYTES], rax

    ; State: 24 rec layers * (conv 3*8192 + rec 32*128*128) floats * n_slots
    mov     rax, Q35_STATE_TOTAL       ; 24 rec layers * per-layer state
    imul    rax, r15                  ; * n_slots
    shl     rax, 2                    ; floats -> bytes
    mov     [rbx + Q35S_STATE_TOTAL_BYTES], rax

    ; inv_freq lives at the top of the arena
    mov     eax, Q35_ARENA_INV_FREQ
    mov     [rbx + Q35S_INV_FREQ_OFF], eax

    ; 1. Vulkan runtime
    mov     rdi, rbx
    call    vkrt_init
    test    rax, rax
    js      .err_inst

    ; 2. Command buffers (main + aux)
    mov     rdi, rbx
    mov     esi, 2
    lea     rdx, [rbx + Q35S_CMD_MAIN]
    call    vkrt_alloc_cmd_bufs
    test    rax, rax
    js      .err_cmd

    ; 3a. weights_buf
    mov     rdi, rbx
    mov     rsi, [rbx + Q35S_GPU_BYTES]
    mov     edx, VK_BUF_USAGE_WEIGHTS
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + Q35S_WEIGHTS_BUF]
    lea     r9, [rbx + Q35S_WEIGHTS_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .err_bufs

    ; 3b. arena_buf
    mov     rdi, rbx
    mov     rsi, Q35_ARENA_TOTAL_FLOATS * 4
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + Q35S_ARENA_BUF]
    lea     r9, [rbx + Q35S_ARENA_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .err_bufs

    ; 3c. readback_buf (HOST_CACHED)
    mov     rdi, rbx
    mov     rsi, Q35_RB_TOTAL_BYTES
    mov     edx, VK_BUF_USAGE_READBACK
    lea     rcx, [rbx + Q35S_READBACK_BUF]
    call    vkrt_create_cached_mapped_buffer
    test    rax, rax
    js      .err_bufs

    ; 3d. kv_buf
    mov     rdi, rbx
    mov     rsi, [rbx + Q35S_KV_TOTAL_BYTES]
    mov     edx, VK_BUF_USAGE_KV
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + Q35S_KV_BUF]
    lea     r9, [rbx + Q35S_KV_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .err_bufs

    ; 3e. state_buf
    mov     rdi, rbx
    mov     rsi, [rbx + Q35S_STATE_TOTAL_BYTES]
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + Q35S_STATE_BUF]
    lea     r9, [rbx + Q35S_STATE_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .err_bufs

    ; 3f. staging_buf (32 MiB HOST_VISIBLE)
    mov     rdi, rbx
    mov     rsi, 32 * 1024 * 1024
    mov     edx, VK_BUF_USAGE_XFER
    lea     rcx, [rbx + Q35S_STAGING_BUF]
    lea     r8, [rbx + Q35S_STAGING_MEM]
    lea     r9, [rbx + Q35S_STAGING_PTR]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .err_bufs

    ; 4. Upload dense weights in 32 MiB chunks
    mov     rdi, rbx
    mov     rsi, [rbx + Q35S_CMD_MAIN]
    mov     rdx, [rbx + Q35S_WEIGHTS_BUF]
    xor     ecx, ecx
    mov     r8, [rbx + Q35S_GPU_SRC_PTR]
    mov     r9, [rbx + Q35S_GPU_BYTES]
    call    vkrt_upload_chunked
    test    rax, rax
    js      .err_bufs

    ; 5. Descriptor set + pipeline layout + pipelines
    mov     rax, [rbx + Q35S_WEIGHTS_BUF]
    mov     [rsp + 0], rax
    mov     rax, [rbx + Q35S_ARENA_BUF]
    mov     [rsp + 8], rax
    mov     rax, [rbx + Q35S_READBACK_BUF]
    mov     [rsp + 16], rax
    mov     rax, [rbx + Q35S_KV_BUF]
    mov     [rsp + 24], rax
    mov     rax, [rbx + Q35S_ARENA_BUF]
    mov     [rsp + 32], rax
    mov     rax, [rbx + Q35S_STATE_BUF]
    mov     [rsp + 40], rax

    mov     rdx, rsp
    sub     rsp, 16
    mov     dword [rsp + 0], P_COUNT
    lea     rax, [rbx + Q35S_PIPELINES]
    mov     [rsp + 8], rax
    mov     rdi, rbx
    lea     rsi, [rbx + Q35S_DSL]
    mov     ecx, Q35_NUM_BINDINGS
    mov     r8d, Q35_PUSH_CONST_SIZE
    lea     r9, [q35_spv_table]
    call    vkrt_setup_compute_pipelines
    add     rsp, 16
    test    rax, rax
    js      .err_pipes

    mov     rdi, rbx
    mov     rsi, [rbx + Q35S_PLAYOUT]
    lea     rdx, [rbx + Q35S_DSET]
    lea     rcx, [rbx + Q35S_PIPELINES]
    call    eng_vk_disp_bind

    ; zero the GDN state and the KV cache (they are DEVICE_LOCAL, not zero-initialised)
    mov     rdi, [rbx + Q35S_CMD_MAIN]
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .err_bufs
    mov     rdi, [rbx + Q35S_CMD_MAIN]
    mov     rsi, [rbx + Q35S_STATE_BUF]
    xor     edx, edx
    mov     rcx, [rbx + Q35S_STATE_TOTAL_BYTES]
    xor     r8d, r8d
    call    vkCmdFillBuffer
    mov     rdi, [rbx + Q35S_CMD_MAIN]
    mov     rsi, [rbx + Q35S_KV_BUF]
    xor     edx, edx
    mov     rcx, [rbx + Q35S_KV_TOTAL_BYTES]
    xor     r8d, r8d
    call    vkCmdFillBuffer
    mov     rdi, rbx
    mov     rsi, [rbx + Q35S_CMD_MAIN]
    call    q35_end_submit_wait
    test    rax, rax
    js      .err_bufs

    ; 6. Populate inv_freq in the host-visible staging buffer, then upload
    ;    inv_freq[i] = theta^(-2i/head_dim) for i in [0, rope_dim/2)
    call    q35_build_inv_freq
    test    rax, rax
    js      .err_bufs

    ; 7. Zero KV + state
    call    q35_vk_reset_kv
    test    rax, rax
    js      .err_bufs

    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
    jmp     .done
.err_inst:
.err_cmd:
.err_bufs:
.err_pipes:
    mov     rdi, rbx
    call    q35_vk_free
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

; ==========
; int64 q35_build_inv_freq(void)
; Fills inv_freq[rope_dim/2] into the arena's tail region via staging upload.
; inv_freq[i] = exp(-ln(theta) * 2i / head_dim)   (head_dim = 256)
; ==========
q35_build_inv_freq:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16

    lea     rbx, [g_q35]
    mov     r12, [rbx + Q35S_STAGING_PTR]
    mov     eax, [rbx + Q35S_ROPE_DIM]
    shr     eax, 1                     ; half = rope_dim / 2 = 32
    mov     r13d, eax
    test    eax, eax
    jz      .ok

    movss   xmm0, [rbx + Q35S_ROPE_THETA]
    vcvtss2sd xmm0, xmm0, xmm0
    call    log_f64                    ; xmm0 = ln(theta)
    movsd   [rsp], xmm0

    mov     dword [rsp + 8], 0          ; i (kept on stack: exp_f64 clobbers rcx)
.lp:
    mov     ecx, [rsp + 8]
    cmp     ecx, r13d
    jae     .upload
    mov     eax, ecx
    add     eax, eax                   ; 2i (zero-extended)
    vcvtsi2sd xmm1, xmm1, rax
    mulsd   xmm1, [rsp]                 ; 2i * ln(theta)
    divsd   xmm1, [rel q35_f_256]       ; / head_dim
    movsd   xmm2, [rel q35_d_sign_mask]
    xorpd   xmm1, xmm2                 ; -...
    movapd  xmm0, xmm1
    call    exp_f64
    mov     ecx, [rsp + 8]
    cvtsd2ss xmm0, xmm0
    movss   [r12 + rcx * 4], xmm0
    inc     ecx
    mov     [rsp + 8], ecx
    jmp     .lp

.upload:
    mov     rdi, rbx
    mov     rsi, [rbx + Q35S_CMD_MAIN]
    mov     rdx, [rbx + Q35S_ARENA_BUF]
    mov     ecx, [rbx + Q35S_INV_FREQ_OFF]
    shl     rcx, 2
    mov     r8, r12
    mov     r9d, r13d
    shl     r9, 2
    call    vkrt_upload_chunked
    test    rax, rax
    js      .done
.ok:
    xor     eax, eax
.done:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; ==========
; void q35_vk_free(void)
; ==========
q35_vk_free:
    push    rbx
    lea     rbx, [g_q35]

    ; 1. Pipelines + descriptor set/layout/pool/layout
    mov     rdi, rbx
    lea     rsi, [rbx + Q35S_PIPELINES]
    mov     edx, P_COUNT
    lea     rcx, [rbx + Q35S_DSL]
    call    vkrt_destroy_compute_resources

    ; 2. Buffers (before the device goes away)
    mov     rdi, rbx
    lea     rsi, [rbx + Q35S_WEIGHTS_BUF]
    lea     rdx, [rbx + Q35S_WEIGHTS_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + Q35S_ARENA_BUF]
    lea     rdx, [rbx + Q35S_ARENA_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + Q35S_KV_BUF]
    lea     rdx, [rbx + Q35S_KV_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + Q35S_STATE_BUF]
    lea     rdx, [rbx + Q35S_STATE_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + Q35S_READBACK_BUF]
    lea     rdx, [rbx + Q35S_READBACK_MEM]
    lea     rcx, [rbx + Q35S_READBACK_PTR]
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + Q35S_STAGING_BUF]
    lea     rdx, [rbx + Q35S_STAGING_MEM]
    lea     rcx, [rbx + Q35S_STAGING_PTR]
    call    vkrt_destroy_buffer

    ; 3. Vulkan runtime
    mov     rdi, rbx
    call    vkrt_free

    ZERO_MEM rbx, Q35S_STRUCT_SIZE
    xor     eax, eax
    pop     rbx
    ret

; ==========
; int64 q35_vk_reset_kv(void)
; ==========
q35_vk_reset_kv:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [g_q35]
    mov     r12, [rbx + Q35S_CMD_AUX]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r12
    mov     rsi, [rbx + Q35S_KV_BUF]
    xor     edx, edx
    mov     rcx, [rbx + Q35S_KV_TOTAL_BYTES]
    xor     r8d, r8d
    call    vkCmdFillBuffer

    mov     rdi, r12
    mov     rsi, [rbx + Q35S_STATE_BUF]
    xor     edx, edx
    mov     rcx, [rbx + Q35S_STATE_TOTAL_BYTES]
    xor     r8d, r8d
    call    vkCmdFillBuffer

    mov     rdi, rbx
    mov     rsi, r12
    call    q35_end_submit_wait
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ==========
; void q35_vk_reset_slot(uint32 seq_id [edi])
; ==========
q35_vk_reset_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    lea     rbx, [g_q35]
    mov     ebp, edi
    cmp     rbp, [rbx + Q35S_N_SLOTS]
    jae     .done

    mov     r12, [rbx + Q35S_CMD_AUX]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .done

    xor     r13d, r13d
.lp:
    cmp     r13d, Q35_N_REC_LAYERS
    jae     .flush
    mov     rax, r13
    imul    rax, [rbx + Q35S_N_SLOTS]
    add     rax, rbp
    imul    rax, Q35_STATE_PER_LAYER * 4
    mov     rdi, r12
    mov     rsi, [rbx + Q35S_STATE_BUF]
    mov     rdx, rax
    mov     rcx, Q35_STATE_PER_LAYER * 4
    xor     r8d, r8d
    call    vkCmdFillBuffer
    inc     r13d
    jmp     .lp
.flush:
    mov     rdi, rbx
    mov     rsi, r12
    call    q35_end_submit_wait
.done:
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ==========
; uint64 q35_vk_kv_page_bytes(uint64 n_toks [rdi])
; KV per token (K+V FP32, 9 layers) + per-slot state snapshot.
; ==========
q35_vk_kv_page_bytes:
    lea     rcx, [g_q35]
    mov     rax, rdi
    imul    rax, [rcx + Q35S_KV_SEQ_STRIDE_W]
    shr     rax, 0                      ; already per-token words
    shl     rax, 2                      ; words -> bytes (9 layers already folded in)
    mov     rdx, Q35_STATE_PER_LAYER * Q35_N_REC_LAYERS * 4
    add     rax, rdx
    ret

; ==========
; int64 q35_vk_export_kv(uint32 seq_id [edi], uint32 pos_start [esi],
;                       uint32 n_toks [edx], void *dst_ram [rcx])
; ==========
q35_vk_export_kv:
    mov     r8, rcx
    xor     r9d, r9d                   ; is_import = 0
    jmp     q35_vk_kv_xfer_common

; ==========
; int64 q35_vk_import_kv(uint32 seq_id [edi], uint32 pos_start [esi],
;                        uint32 n_toks [edx], const void *src_ram [rcx])
; ==========
q35_vk_import_kv:
    mov     r8, rcx
    mov     r9d, 1                     ; is_import = 1
    jmp     q35_vk_kv_xfer_common

; ==========
; int64 q35_vk_copy_kv_slot(uint32 dst_seq [edi], uint32 src_seq [esi], uint32 n_toks [edx])
; ==========
q35_vk_copy_kv_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    lea     rbx, [g_q35]
    mov     ebp, edi
    mov     r13d, esi
    mov     r14d, edx
    cmp     rbp, [rbx + Q35S_N_SLOTS]
    jae     .err
    cmp     r13, [rbx + Q35S_N_SLOTS]
    jae     .err

    mov     r12, [rbx + Q35S_CMD_AUX]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .err

    ; KV: per full layer, copy n_toks * 2048 floats (K+V)
    xor     r15d, r15d
.lp:
    cmp     r15d, Q35_N_FULL_LAYERS
    jae     .state_lp
    mov     rax, r15
    imul    rax, [rbx + Q35S_KV_LAYER_STRIDE_W]
    mov     rcx, rbp
    imul    rcx, [rbx + Q35S_KV_SEQ_STRIDE_W]
    add     rax, rcx
    mov     rdx, r13
    imul    rdx, [rbx + Q35S_KV_SEQ_STRIDE_W]
    add     rdx, rax
    sub     rdx, rax                   ; src_off - dst_off handled below
    mov     rdi, r12
    mov     rsi, [rbx + Q35S_KV_BUF]
    mov     rcx, rax                   ; dst_off (bytes below)
    mov     r8, [rbx + Q35S_KV_BUF]
    mov     r9d, r14d
    imul    r9, Q35_FULL_HKV * Q35_FULL_HD * 2 * 4
    shl     rcx, 2
    mov     rax, r15
    imul    rax, [rbx + Q35S_KV_LAYER_STRIDE_W]
    mov     rdx, r13
    imul    rdx, [rbx + Q35S_KV_SEQ_STRIDE_W]
    add     rdx, rax
    shl     rdx, 2
    call    eng_vk_cmd_copy
    inc     r15d
    jmp     .lp
.state_lp:
    ; Copy per-slot GDN state for this slot (n_toks does not matter)
    xor     r15d, r15d
.slp:
    cmp     r15d, Q35_N_REC_LAYERS
    jae     .flush
    mov     rax, r15
    imul    rax, [rbx + Q35S_N_SLOTS]
    add     rax, rbp
    imul    rax, Q35_STATE_PER_LAYER * 4
    mov     rdi, r12
    mov     rsi, [rbx + Q35S_STATE_BUF]
    mov     rdx, rax
    mov     rcx, [rbx + Q35S_STATE_BUF]
    mov     r8, r15
    imul    r8, [rbx + Q35S_N_SLOTS]
    add     r8, r13
    imul    r8, Q35_STATE_PER_LAYER * 4
    mov     r9, Q35_STATE_PER_LAYER * 4
    call    eng_vk_cmd_copy
    inc     r15d
    jmp     .slp
.flush:
    mov     rdi, rbx
    mov     rsi, r12
    call    q35_end_submit_wait
    jmp     .done
.err:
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

; ==========
; Internal: int64 q35_vk_kv_xfer_common(uint32 seq_id [edi], uint32 pos_start [esi],
;                                        uint32 n_toks [edx], void *ram [rcx],
;                                        uint64 is_import [r9])
; ==========
q35_vk_kv_xfer_common:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    lea     rbx, [g_q35]
    mov     ebp, edi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15, r8
    mov     [rsp], r9
    cmp     rbp, [rbx + Q35S_N_SLOTS]
    jae     .err
    mov     eax, r13d
    add     eax, r14d
    cmp     rax, [rbx + Q35S_CAP_PER_SLOT]
    ja      .err

    test    r14d, r14d
    jz      .ok

    ; Stage to/from staging_buf in <= 32 MiB slices
    mov     r12, [rbx + Q35S_CMD_AUX]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .err

    ; KV part: for each full layer, copy n_toks * 2048 floats
    xor     r10d, r10d
.klp:
    cmp     r10d, Q35_N_FULL_LAYERS
    jae     .state
    mov     rax, r10
    imul    rax, [rbx + Q35S_KV_LAYER_STRIDE_W]
    mov     rcx, rbp
    imul    rcx, [rbx + Q35S_KV_SEQ_STRIDE_W]
    add     rax, rcx
    mov     rcx, r13
    imul    rcx, Q35_FULL_HKV * Q35_FULL_HD * 2
    add     rax, rcx                   ; kv word offset of (layer, seq, pos)
    shl     rax, 2                    ; bytes
    mov     r9, r14
    imul    r9, Q35_FULL_HKV * Q35_FULL_HD * 2 * 4
    mov     rdi, r12
    cmp     qword [rsp], 0
    jne     .imp_kv
    ; export: kv_buf -> staging
    mov     rsi, [rbx + Q35S_KV_BUF]
    mov     rdx, rax
    mov     rcx, [rbx + Q35S_STAGING_BUF]
    xor     r8d, r8d
    call    eng_vk_cmd_copy
    jmp     .kdone
.imp_kv:
    mov     rsi, [rbx + Q35S_STAGING_BUF]
    xor     edx, edx
    mov     rcx, [rbx + Q35S_KV_BUF]
    mov     r8, rax
    call    eng_vk_cmd_copy
.kdone:
    inc     r10d
    jmp     .klp
.state:
    ; GDN state for this slot
    xor     r10d, r10d
.slp:
    cmp     r10d, Q35_N_REC_LAYERS
    jae     .flush
    mov     rax, r10
    imul    rax, [rbx + Q35S_N_SLOTS]
    add     rax, rbp
    imul    rax, Q35_STATE_PER_LAYER * 4
    mov     r9, Q35_STATE_PER_LAYER * 4
    mov     rdi, r12
    cmp     qword [rsp], 0
    jne     .imp_st
    mov     rsi, [rbx + Q35S_STATE_BUF]
    mov     rdx, rax
    mov     rcx, [rbx + Q35S_STAGING_BUF]
    xor     r8d, r8d
    call    eng_vk_cmd_copy
    jmp     .sdone
.imp_st:
    mov     rsi, [rbx + Q35S_STAGING_BUF]
    xor     edx, edx
    mov     rcx, [rbx + Q35S_STATE_BUF]
    mov     r8, rax
    call    eng_vk_cmd_copy
.sdone:
    inc     r10d
    jmp     .slp
.flush:
    mov     rdi, rbx
    mov     rsi, r12
    call    q35_end_submit_wait
.ok:
    xor     eax, eax
    jmp     .done
.err:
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

; ==========
; Internal: int64 q35_run_layer(uint32 layer [edi], uint32 B [esi],
;                               uint32 is_single_slot [ecx])
; Runs one decoder layer, appending to the open cmd_main.
; ==========
q35_run_layer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 88                    ; PC scratch (64) + locals

    ; save args (cmdfail path clobbers rdi)
    mov     qword [rsp + 76], 0         ; pad/flag
    mov     dword [rsp + 84], ecx       ; is_single_slot

    mov     [rsp + 64], edi             ; layer
    mov     [rsp + 68], esi             ; B
    mov     [rsp + 72], ecx             ; is_single_slot

    lea     rbx, [g_q35]
    mov     eax, edi
    imul    rax, Q35_LD_SIZE
    mov     r14, [rbx + Q35S_LAYER_DESCS]
    add     r14, rax                   ; LayerDesc*
    mov     r12, [rbx + Q35S_CMD_MAIN]
    mov     r13d, esi                  ; B

    ; --- attn_norm: X -> XN ---
    mov     dword [rsp +  0], Q35_ARENA_X
    mov     dword [rsp +  4], Q35_ARENA_XN
    mov     eax, [r14 + Q35_LD_ATTN_NORM]
    mov     [rsp +  8], eax
    mov     dword [rsp + 12], Q35_DIM
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], 0         ; mode 0
    mov     eax, [rbx + Q35S_RMS_EPS]
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 0
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     rdi, r12
    mov     esi, P_RMSNORM
    mov     rdx, rsp
    mov     ecx, Q35_PUSH_CONST_SIZE
    mov     r8d, r13d
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- branch: GDN or full attention ---
    cmp     dword [r14 + Q35_LD_IS_FULL], 0
    jne     .full

    ; ---------- GDN ----------
    ; qkv: Q4_0 [8192, 2560] * XN -> QKV
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_QKV]
    mov     edx, Q35_ARENA_XN
    mov     ecx, Q35_ARENA_QKV_OR_QG
    mov     r8d, Q35_SSM_QKV_DIM
    mov     r9d, Q35_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; z: Q4_0 [4096, 2560] -> Z_OR_KV (reuse alpha/beta slots? no: separate)
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_QGATE]
    mov     edx, Q35_ARENA_XN
    mov     ecx, Q35_ARENA_Z_OR_KV      ; z gate [B,4096] (OUT is the GDN output)
    mov     r8d, Q35_SSM_VAL_DIM
    mov     r9d, Q35_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; alpha: Q4_0 [32, 2560] -> AB[0..32)
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_SSM_ALPHA]
    mov     edx, Q35_ARENA_XN
    mov     ecx, Q35_ARENA_AB
    mov     r8d, Q35_SSM_HEADS
    mov     r9d, Q35_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; beta: Q4_0 [32, 2560] -> AB[32..64)
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_SSM_BETA]
    mov     edx, Q35_ARENA_XN
    mov     ecx, Q35_ARENA_AB + 32
    mov     r8d, Q35_SSM_HEADS
    mov     r9d, Q35_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; conv: QKV in place
    mov     eax, [rsp + 64]
    ; sub-index g = layer index among rec layers (precomputed at init? use running count)
    ; Compute on the fly: g = layer - floor((layer+1)/4) for this architecture is unsafe;
    ; instead store g in the layer desc pad? Simpler: keep a per-layer sub index array.
    mov     ebp, [rbx + Q35S_LAYER_SUBIDX + rax * 4]
    mov     rax, rbp
    imul    rax, Q35_STATE_PER_LAYER
    mov     dword [rsp +  0], Q35_ARENA_QKV_OR_QG
    mov     dword [rsp +  4], Q35_ARENA_QKV_OR_QG
    mov     dword [rsp +  8], Q35_ARENA_AB
    mov     dword [rsp + 12], Q35_ARENA_QKV_OR_QG
    mov     dword [rsp + 16], Q35_ARENA_SEQ_IDS
    shl     rax, 2
    mov     [rsp + 20], eax
    mov     dword [rsp + 24], Q35_GDN_CONV_FLOATS ; conv-state slot stride (3*C), not the whole layer
    mov     rax, [rbx + Q35S_SSM_TABLE]
    mov     rcx, rbp
    shl     rcx, 4
    add     rax, rcx
    mov     eax, [rax + Q35_SX_OUT]     ; conv_t [8192,4] in the SSM side table
    mov     [rsp + 28], eax
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     dword [rsp + 40], 0         ; ab_stride (0 -> 64); unused in conv mode
    mov     dword [rsp + 44], 0         ; b_rel_off (0 -> 32); unused in conv mode
    mov     [rsp + 48], r13d
    mov     dword [rsp + 52], Q35_SSM_QKV_DIM
    mov     dword [rsp + 56], 0
    mov     eax, [rbx + Q35S_RMS_EPS]
    mov     [rsp + 60], eax
    mov     rdi, r12
    mov     esi, P_DELTANET
    mov     rdx, rsp
    mov     ecx, 64
    mov     r8d, Q35_SSM_QKV_DIM / 128
    mov     r9d, 1
    call    eng_vk_dispatch

    ; GDN step: QKV + AB -> OUT
    mov     rax, rbp
    imul    rax, Q35_STATE_PER_LAYER
    add     rax, Q35_GDN_CONV_FLOATS
    mov     dword [rsp +  4], Q35_ARENA_Z_OR_KV   ; z gate
    mov     dword [rsp + 12], Q35_ARENA_OUT
    mov     [rsp + 20], eax
    mov     dword [rsp + 24], Q35_STATE_PER_LAYER
    mov     eax, [r14 + Q35_LD_SSM_A]
    mov     [rsp + 28], eax
    mov     rax, [rbx + Q35S_SSM_TABLE]
    ; SSM side table entry g: dt_bias at +0, norm at +4 (16 B entries)
    mov     rcx, rbp
    shl     rcx, 4
    add     rax, rcx
    mov     ecx, [rax + Q35_SX_DT_BIAS]
    mov     [rsp + 32], ecx
    mov     ecx, [rax + Q35_SX_NORM]
    mov     [rsp + 36], ecx
    mov     dword [rsp + 40], 64
    mov     dword [rsp + 44], 32
    cmp     dword [rsp + 72], 0
    je      .multi
    mov     dword [rsp + 48], 1
    mov     [rsp + 52], r13d
    mov     r9d, 1
    jmp     .disp
.multi:
    mov     [rsp + 48], r13d
    mov     dword [rsp + 52], 1
    mov     r9d, r13d
.disp:
    mov     dword [rsp + 56], 1
    mov     rdi, r12
    mov     esi, P_DELTANET
    mov     rdx, rsp
    mov     ecx, 64
    mov     r8d, Q35_SSM_HEADS
    call    eng_vk_dispatch

    ; DEBUG L0: dump GDN output (ARENA_OUT) - layer 0 only
    cmp     dword [rsp + 64], 0
    jne     .gdn_dump_done
    mov     rdi, r12
    call    q35_barrier_compute_to_xfer
    mov     rdi, r12
    mov     rsi, [rbx + Q35S_ARENA_BUF]
    mov     edx, Q35_ARENA_OUT * 4
    mov     rcx, [rbx + Q35S_READBACK_BUF]
    mov     r8, 700000
    mov     r9d, 4096 * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    q35_barrier_xfer_to_compute
.gdn_dump_done:

    ; out_proj: Q4_0 [2560, 4096] * OUT -> BLOCK_OUT (ssm_out for rec layers)
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_SSM_OUT]
    mov     edx, Q35_ARENA_OUT
    mov     ecx, Q35_ARENA_BLOCK_OUT
    mov     r8d, Q35_DIM
    mov     r9d, Q35_SSM_VAL_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16
    jmp     .combine

.full:
    ; ---------- Full attention ----------
    ; q + gate: Q4_0 [8192, 2560] * XN -> QG
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_QKV]
    mov     edx, Q35_ARENA_XN
    mov     ecx, Q35_ARENA_QKV_OR_QG
    mov     r8d, Q35_FULL_QG_DIM
    mov     r9d, Q35_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; k: Q4_0 [1024, 2560] -> KV tmp [B,1024]
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_K]
    mov     edx, Q35_ARENA_XN
    mov     ecx, Q35_ARENA_Z_OR_KV
    mov     r8d, Q35_FULL_KV_DIM
    mov     r9d, Q35_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; v: Q4_0 [1024, 2560] -> KV tmp + 1024
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_V]
    mov     edx, Q35_ARENA_XN
    mov     ecx, Q35_ARENA_Z_OR_KV + 1024
    mov     r8d, Q35_FULL_KV_DIM
    mov     r9d, Q35_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; rope+kv (mode 5): QG q part, K/V -> kv_buf
    mov     dword [rsp +  0], Q35_ARENA_QKV_OR_QG
    mov     dword [rsp +  4], Q35_ARENA_Z_OR_KV
    mov     dword [rsp +  8], Q35_ARENA_Z_OR_KV + 1024
    mov     eax, [r14 + Q35_LD_QNORM]
    mov     [rsp + 12], eax
    mov     eax, [r14 + Q35_LD_KNORM]
    mov     [rsp + 16], eax
    mov     eax, [rbx + Q35S_INV_FREQ_OFF]
    mov     [rsp + 20], eax
    ; kv_layer_off = (full-layer index) * kv_layer_stride_w
    mov     ecx, [rsp + 64]
    mov     edx, [rbx + Q35S_LAYER_SUBIDX + rcx * 4]
    imul    rdx, [rbx + Q35S_KV_LAYER_STRIDE_W]
    mov     [rsp + 24], edx
    mov     rax, [rbx + Q35S_KV_SEQ_STRIDE_W]
    mov     [rsp + 28], eax
    mov     dword [rsp + 32], Q35_FULL_HQ
    mov     dword [rsp + 36], Q35_FULL_HD
    ; pc[10] = pos (base position of item 0; mode 5 adds b5 per batch item)
    mov     eax, [rbx + Q35S_POS_CUR]
    mov     [rsp + 40], eax
    ; pc[11] = kv_cap (positions per slot in the KV cache)
    mov     eax, [rbx + Q35S_CAP_PER_SLOT]
    mov     [rsp + 44], eax
    ; pc[12] = eps bits for the QK RMSNorm
    mov     eax, [rbx + Q35S_RMS_EPS]
    mov     [rsp + 48], eax
    ; pc[13] = n_rot (partial RoPE: rotate only the first rope_dim lanes)
    mov     eax, [rbx + Q35S_ROPE_DIM]
    mov     [rsp + 52], eax
    ; pc[14] = q_stride, pc[15] = k/v_stride (per batch item)
    mov     dword [rsp + 56], Q35_FULL_HQ * Q35_FULL_HD
    mov     dword [rsp + 60], Q35_FULL_KV_DIM
    mov     rdi, r12
    mov     esi, P_ROPE_KV
    mov     rdx, rsp
    mov     ecx, 64
    mov     r8d, Q35_FULL_HQ + Q35_FULL_HKV
    mov     r9d, r13d
    call    eng_vk_dispatch

    ; gqa attn (mode 5): q_off,k_cache_w_off,v_cache_w_off,out_off,head_dim,
    ;                    max_seq,pos,gqa_ratio,scale
    mov     dword [rsp +  0], Q35_ARENA_QKV_OR_QG
    mov     eax, [rsp + 24]             ; already in words
    mov     [rsp +  4], eax             ; k_cache word offset
    mov     ecx, [rbx + Q35S_CAP_PER_SLOT]
    imul    ecx, Q35_FULL_HKV * Q35_FULL_HD
    add     eax, ecx
    mov     [rsp +  8], eax             ; v_cache word offset (after K region)
    mov     dword [rsp + 12], Q35_ARENA_OUT
    ; GQA_MODE=5 layout: head_dim@16 max_seq@20 pos@24 gqa_ratio@28 scale@32 gate_off@36
    mov     dword [rsp + 16], Q35_FULL_HD
    mov     eax, [rbx + Q35S_CAP_PER_SLOT]
    mov     [rsp + 20], eax             ; max_seq
    mov     eax, [rbx + Q35S_POS_CUR]
    mov     [rsp + 24], eax             ; pos
    mov     dword [rsp + 28], Q35_FULL_HQ / Q35_FULL_HKV
    movss   xmm0, [rbx + Q35S_KQ_SCALE]
    movd    [rsp + 32], xmm0
    mov     dword [rsp + 36], Q35_ARENA_QKV_OR_QG + Q35_FULL_HQ * Q35_FULL_HD  ; gate_off
    mov     rdi, r12
    mov     esi, P_GQA_ATTN
    mov     rdx, rsp
    mov     ecx, 40
    mov     r8d, Q35_FULL_HQ
    mov     r9d, 1
    call    eng_vk_dispatch

    ; attn_output: Q4_0 [2560, 2048] * ATTN_OUT -> BLOCK_OUT
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_OUT]
    mov     edx, Q35_ARENA_OUT
    mov     ecx, Q35_ARENA_BLOCK_OUT
    mov     r8d, Q35_DIM
    mov     r9d, Q35_FULL_HQ * Q35_FULL_HD
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

.combine:
    ; out_proj -> BLOCK_OUT is done per branch; residual add X += BLOCK_OUT
    mov     dword [rsp +  0], 0
    mov     dword [rsp +  4], Q35_ARENA_X
    mov     dword [rsp +  8], Q35_ARENA_BLOCK_OUT
    mov     dword [rsp + 12], 0
    mov     dword [rsp + 16], 0
    mov     dword [rsp + 20], Q35_DIM
    mov     [rsp + 24], r13d
    mov     dword [rsp + 28], Q35_DIM
    mov     rdi, r12
    mov     esi, P_VEC_ADD
    mov     rdx, rsp
    mov     ecx, 32
    mov     r8d, Q35_DIM
    mov     r9d, r13d
    call    eng_vk_dispatch

    ; DEBUG L0: dump out_proj result (BLOCK_OUT) and post-attn XN
    cmp     dword [rsp + 64], 0
    jne     .pp_dump_done
    mov     rdi, r12
    call    q35_barrier_compute_to_xfer
    mov     rdi, r12
    mov     rsi, [rbx + Q35S_ARENA_BUF]
    mov     edx, Q35_ARENA_BLOCK_OUT * 4
    mov     rcx, [rbx + Q35S_READBACK_BUF]
    mov     r8, 640000
    mov     r9d, 2560 * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    q35_barrier_xfer_to_compute
.pp_dump_done:

    ; post_attention_norm -> XN
    mov     dword [rsp +  0], Q35_ARENA_X
    mov     dword [rsp +  4], Q35_ARENA_XN
    mov     eax, [r14 + Q35_LD_POST_NORM]
    mov     [rsp +  8], eax
    mov     dword [rsp + 12], Q35_DIM
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], 0
    mov     eax, [rbx + Q35S_RMS_EPS]
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 0
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     rdi, r12
    mov     esi, P_RMSNORM
    mov     rdx, rsp
    mov     ecx, Q35_PUSH_CONST_SIZE
    mov     r8d, r13d
    mov     r9d, 1
    call    eng_vk_dispatch

    ; ffn_gate: Q4_0 [9216, 2560] * XN -> GATE_UP
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_FFN_GATE]
    mov     edx, Q35_ARENA_XN
    mov     ecx, Q35_ARENA_GATE_UP
    mov     r8d, Q35_FFN
    mov     r9d, Q35_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; ffn_up: Q4_0 [9216, 2560] * XN -> FFN_H
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_FFN_UP]
    mov     edx, Q35_ARENA_XN
    mov     ecx, Q35_ARENA_FFN_H
    mov     r8d, Q35_FFN
    mov     r9d, Q35_DIM
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; swiglu (ACT_MODE=0): separate gate/up planes -> out[N]
    mov     dword [rsp +  0], Q35_ARENA_GATE_UP
    mov     dword [rsp +  4], Q35_ARENA_FFN_H
    mov     dword [rsp +  8], Q35_FFN
    mov     dword [rsp + 12], 0         ; stride 0 -> hidden_dim (NOT batch)
    mov     rdi, r12
    mov     esi, P_SWIGLU
    mov     rdx, rsp
    mov     ecx, 16
    mov     r8d, Q35_FFN / 64
    mov     r9d, r13d
    call    eng_vk_dispatch

    ; ffn_down: Q4_0 [2560, 9216] * GATE_UP (swiglu result, in place) -> BLOCK_OUT
    sub     rsp, 16
    mov     [rsp], r13d
    mov     rdi, r12
    mov     esi, [r14 + Q35_LD_FFN_DOWN]
    mov     edx, Q35_ARENA_GATE_UP
    mov     ecx, Q35_ARENA_BLOCK_OUT
    mov     r8d, Q35_DIM
    mov     r9d, Q35_FFN
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; residual X += BLOCK_OUT
    mov     dword [rsp +  0], 0
    mov     dword [rsp +  4], Q35_ARENA_X
    mov     dword [rsp +  8], Q35_ARENA_BLOCK_OUT
    mov     dword [rsp + 12], 0
    mov     dword [rsp + 16], 0
    mov     dword [rsp + 20], Q35_DIM
    mov     [rsp + 24], r13d
    mov     dword [rsp + 28], Q35_DIM
    mov     rdi, r12
    mov     esi, P_VEC_ADD
    mov     rdx, rsp
    mov     ecx, 32
    mov     r8d, Q35_DIM
    mov     r9d, r13d
    call    eng_vk_dispatch

    xor     eax, eax
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ==========
; SPIR-V table (index = pipeline index P_*)
; ==========
section .rodata
align 8
q35_spv_table:
    dq eng_spv_vk_rmsnorm,               eng_spv_vk_rmsnorm_size          ;  0
    dq eng_spv_vk_q4_gemm_b1,            eng_spv_vk_q4_gemm_b1_size       ;  1
    dq eng_spv_vk_q4_gemm_b4,            eng_spv_vk_q4_gemm_b4_size       ;  2
    dq eng_spv_vk_q4_gemm_b8,            eng_spv_vk_q4_gemm_b8_size       ;  3
    dq eng_spv_vk_lmhead_argmax_b1,      eng_spv_vk_lmhead_argmax_b1_size ;  4
    dq eng_spv_vk_lmhead_argmax_b4,      eng_spv_vk_lmhead_argmax_b4_size ;  5
    dq eng_spv_vk_lmhead_argmax_b8,      eng_spv_vk_lmhead_argmax_b8_size ;  6
    dq eng_spv_vk_argmax_pairs,          eng_spv_vk_argmax_pairs_size     ;  7
    dq eng_spv_vk_swiglu,                eng_spv_vk_swiglu_size           ;  8
    dq eng_spv_vk_vec_add,               eng_spv_vk_vec_add_size          ;  9
    dq q35_spv_vk_f32_gemv,              q35_spv_vk_f32_gemv_size         ; 10
    dq q35_spv_q35_gqa_attn,             q35_spv_q35_gqa_attn_size         ; 11
    dq q35_spv_q35_rope_kv,             q35_spv_q35_rope_kv_size        ; 12
    dq q35_spv_q35_deltanet,             q35_spv_q35_deltanet_size         ; 13
    dq q35_spv_vk_embed_q4,              q35_spv_vk_embed_q4_size         ; 14

section .note.GNU-stack noalloc noexec nowrite progbits

section .text

; ==========
; Internal: int64 q35_vk_batch_common(const uint32 *tok_ids [rdi], const uint32 *seq_ids [rsi],
;                                     const uint32 *positions [rdx], uint32 B [ecx],
;                                     uint32 compute_logits [r8d], uint32 *out_tokens [r9],
;                                     float *out_logits [r10], uint32 is_single_slot [r11])
; ==========
q35_vk_batch_common:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    lea     rbx, [g_q35]
    test    ecx, ecx
    jz      .err_args
    cmp     ecx, Q35_MAX_B
    ja      .err_args
    mov     [rsp + 48], r9             ; out_tokens
    mov     [rsp + 56], r10            ; out_logits
    mov     [rsp + 68], r8d            ; compute_logits (NOT [rsp+60]: that aliases the 8-byte out_logits ptr at [rsp+56])
    mov     [rsp + 64], r11d           ; is_single_slot
    mov     r13d, ecx                 ; B
    mov     r12, rdi                  ; tok_ids
    mov     r14, rsi                  ; seq_ids
    mov     r15, rdx                  ; positions

    ; 1. META: tok/pos/seq ids -> readback (later copied to arena)
    mov     rbp, [rbx + Q35S_READBACK_PTR]
    xor     eax, eax
.meta_lp:
    cmp     eax, r13d
    jae     .meta_done
    mov     ecx, [r12 + rax * 4]
    mov     [rbp + Q35_ARENA_TOK_IDS * 4 + rax * 4], ecx
    test    eax, eax
    jnz     .meta_store_done
    mov     ecx, [r15]                 ; position of item 0 (NOT the token id)
    mov     [rbx + Q35S_POS_CUR], ecx
.meta_store_done:
    mov     ecx, [r15 + rax * 4]
    cmp     rcx, [rbx + Q35S_CAP_PER_SLOT]
    jae     .err_args
    mov     [rbp + Q35_ARENA_POS_IDS * 4 + rax * 4], ecx
    mov     edx, eax
    test    r14, r14
    jz     .seq_ok
    mov     edx, [r14 + rax * 4]
.seq_ok:
    cmp     rdx, [rbx + Q35S_N_SLOTS]
    jae     .err_args
    mov     [rbp + Q35_ARENA_SEQ_IDS * 4 + rax * 4], edx
    inc     eax
    jmp     .meta_lp
.meta_done:

    ; 2. Token embedding: full Q4_0 row dequant (model-local inline)
    ;    row_bytes = 1440 (1280 nibbles + 80 fp16 scales at +1280)
    mov     r8, [rbx + Q35S_EMB_HOST_PTR]
    xor     r9d, r9d                    ; b = token index
.emb_tok_lp:
    cmp     r9d, r13d
    jae     .emb_done
    mov     eax, [r12 + r9 * 4]          ; token id
    imul    rax, rax, 1440
    lea     r10, [r8 + rax]              ; row ptr
    lea     r11, [rbp + Q35_X_IO_B]
    mov     eax, r9d
    imul    rax, Q35_DIM * 4
    add     r11, rax                    ; out ptr
    xor     edi, edi                    ; block index
.emb_blk_lp:
    movzx   eax, word [r10 + 1280 + rdi * 2]
    mov     esi, eax
    shr     esi, 10
    and     esi, 0x1F
    add     esi, 112
    shl     esi, 23
    mov     edx, eax
    and     edx, 0x3FF
    shl     edx, 13
    or      esi, edx
    mov     edx, eax
    shr     edx, 15
    shl     edx, 31
    or      esi, edx
    movd    xmm2, esi                   ; scale as f32
    mov     rdx, rdi
    shl     rdx, 4
    add     rdx, r10                    ; block nibble bytes
    xor     ecx, ecx
.emb_nib_lp:
    movzx   esi, byte [rdx + rcx]
    mov     eax, esi
    and     eax, 15
    sub     eax, 8
    cvtsi2ss xmm0, eax
    mulss   xmm0, xmm2
    movss   [r11], xmm0
    shr     esi, 4
    sub     esi, 8
    cvtsi2ss xmm1, esi
    mulss   xmm1, xmm2
    movss   [r11 + 4], xmm1
    add     r11, 8
    inc     ecx
    cmp     ecx, 16
    jb      .emb_nib_lp
    inc     edi
    cmp     edi, 80
    jb      .emb_blk_lp
    inc     r9d
    jmp     .emb_tok_lp
.emb_done:

    ; 3. Open cmd_main and copy META + X to arena
    mov     r12, [rbx + Q35S_CMD_MAIN]
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r12
    mov     rsi, [rbx + Q35S_READBACK_BUF]
    xor     edx, edx
    mov     rcx, [rbx + Q35S_ARENA_BUF]
    xor     r8d, r8d
    mov     r9d, 384 * 4
    call    eng_vk_cmd_copy

    mov     r9d, r13d
    imul    r9, Q35_DIM * 4
    mov     rdi, r12
    mov     rsi, [rbx + Q35S_READBACK_BUF]
    mov     edx, Q35_X_IO_B
    mov     rcx, [rbx + Q35S_ARENA_BUF]
    mov     r8,  Q35_ARENA_X * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    q35_barrier_xfer_to_compute

    ; DEBUG: dump arena X
    mov     rdi, r12
    mov     rsi, [rbx + Q35S_ARENA_BUF]
    mov     edx, Q35_ARENA_X * 4
    mov     rcx, [rbx + Q35S_READBACK_BUF]
    mov     r8, Q35_RB_SAFE_B
    mov     r9d, 2560 * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    q35_barrier_xfer_to_compute

    ; 4. Run all 33 layers

    xor     r12d, r12d
.layer_lp:
    mov     edi, r12d
    mov     esi, r13d
    mov     ecx, [rsp + 64]
    call    q35_run_layer
    test    rax, rax
    jns     .layer_ok
    ; debug: report failing layer index on stderr
    mov     rdx, rax
    mov     ecx, r12d
    call    q35_dbg_layer_fail
    jmp     .fail
.layer_ok:
    ; DEBUG: copy X (residual stream) after this layer into readback at
    ; Q35_RB_LOGITS_B + layer*Q35_DIM*4 so the host can diff per layer.
    mov     rdi, [rbx + Q35S_CMD_MAIN]
    mov     rsi, [rbx + Q35S_ARENA_BUF]
    mov     edx, Q35_ARENA_X * 4
    mov     rcx, [rbx + Q35S_READBACK_BUF]
    mov     eax, r12d
    imul    eax, Q35_DIM * 4
    add     eax, Q35_RB_LOGITS_B      ; inside the logits region the CLI writes out
    mov     r8, rax
    mov     r9d, Q35_DIM * 4
    call    eng_vk_cmd_copy
    mov     rdi, [rbx + Q35S_CMD_MAIN]
    call    q35_barrier_xfer_to_compute

    inc     r12d
    cmp     r12d, Q35_N_LAYERS
    jb      .layer_lp

    ; 5. Final RMSNorm + lm head + argmax
    mov     r12, [rbx + Q35S_CMD_MAIN]

    ; final norm: X -> XN (multiplicative weight, batch = B)
    mov     dword [rsp +  0], Q35_ARENA_X
    mov     dword [rsp +  4], Q35_ARENA_XN
    mov     eax, [rbx + Q35S_W_FINAL_NORM]
    mov     [rsp +  8], eax
    mov     dword [rsp + 12], Q35_DIM
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], 0
    mov     eax, [rbx + Q35S_RMS_EPS]
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 0
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     rdi, r12
    mov     esi, P_RMSNORM
    mov     rdx, rsp
    mov     ecx, Q35_PUSH_CONST_SIZE
    mov     r8d, r13d
    mov     r9d, 1
    call    eng_vk_dispatch

    ; full lm_head GEMM when logits are requested (last token only, B=1)
    cmp     dword [rsp + 68], 0
    jmp     .no_full_lmhead
    mov     rdi, r12
    mov     esi, [rbx + Q35S_W_LM_HEAD]
    mov     edx, Q35_ARENA_XN
    mov     eax, r13d
    dec     eax
    imul    eax, Q35_DIM
    add     edx, eax
    mov     ecx, Q35_ARENA_ARGMAX_PAIRS
    mov     r8d, Q35_VOCAB_SIZE
    mov     r9d, Q35_DIM
    sub     rsp, 16
    mov     dword [rsp], 1
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16
    mov     rdi, r12
    call    q35_barrier_compute_to_xfer
    mov     rdi, r12
    mov     rsi, [rbx + Q35S_ARENA_BUF]
    mov     edx, Q35_ARENA_ARGMAX_PAIRS * 4
    mov     rcx, [rbx + Q35S_READBACK_BUF]
    mov     r8,  Q35_RB_LOGITS_B
    mov     r9,  Q35_VOCAB_SIZE * 4
    call    eng_vk_cmd_copy
    mov     rdi, r12
    call    q35_barrier_xfer_to_compute
.no_full_lmhead:

    ; lm head + argmax: XN x token_embd -> argmax pairs -> readback tokens
    sub     rsp, 16
    mov     [rsp + 0], r13d             ; B (callee reads it at [rsp + 8] after the call)
    mov     rdi, r12
    mov     esi, [rbx + Q35S_W_LM_HEAD]
    mov     edx, Q35_ARENA_XN
    mov     ecx, Q35_ARENA_ARGMAX_PAIRS
    mov     r8d, Q35_VOCAB_SIZE
    mov     r9d, Q35_DIM
    call    eng_vk_dispatch_lmhead_argmax
    add     rsp, 16

    ; submit the whole forward (33 layers + norm + lm head)
    mov     rdi, rbx
    mov     rsi, r12
    call    q35_end_submit_wait
    test    rax, rax
    js      .fail


    ; copy logits (full vocab) when the caller asked for them
    cmp     dword [rsp + 68], 0
    je      .no_logits
    mov     rdi, [rsp + 56]
    test    rdi, rdi
    jz      .no_logits
    mov     rsi, [rbx + Q35S_READBACK_PTR]
    add     rsi, Q35_RB_LOGITS_B
    xor     ecx, ecx
.cp_logits:
    cmp     ecx, Q35_VOCAB_SIZE
    jae     .no_logits
    mov     eax, [rsi + rcx * 4]
    mov     [rdi + rcx * 4], eax
    inc     ecx
    jmp     .cp_logits
.no_logits:
    mov     rdi, [rsp + 48]
    test    rdi, rdi
    jz      .ok
    mov     rsi, [rbx + Q35S_READBACK_PTR]
    xor     ecx, ecx
.cp_toks:
    cmp     ecx, r13d
    jae     .ok
    mov     eax, [rsi + rcx * 4]
    mov     [rdi + rcx * 4], eax
    inc     ecx
    jmp     .cp_toks
.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
    jmp     .done
.fail:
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

; ==========
; Internal: uint32 q35_cpu_argmax_pairs(const float *pairs [rdi], uint32 n [esi])
; pairs are (val, idx) float pairs; returns the index of the max value.
; ==========
q35_cpu_argmax_pairs:
    xor     eax, eax
    xor     ecx, ecx
    movss   xmm1, [rdi]
    mov     eax, 0
.lp:
    cmp     ecx, esi
    jae     .done
    movss   xmm0, [rdi + rcx * 8]
    comiss  xmm0, xmm1
    jbe     .next
    movaps  xmm1, xmm0
    mov     eax, dword [rdi + rcx * 8 + 4]
.next:
    inc     ecx
    jmp     .lp
.done:
    ret

; ==========
; int64 q35_vk_forward_batch(const uint32 *tok_ids [rdi], const uint32 *positions [rsi],
;                            uint64 B [rdx], uint32 *out_tokens [rcx], float *out_logits [r8])
; ==========
q35_vk_forward_batch:
    mov     r10, r8
    mov     r9, rcx
    mov     rcx, rdx
    mov     rdx, rsi
    xor     esi, esi                   ; seq_ids = NULL
    mov     r8d, 1                     ; compute_logits = 1
    xor     r11d, r11d
    jmp     q35_vk_batch_common

; ==========
; int64 q35_vk_step_batch(const uint32 *tok_ids [rdi], const uint32 *seq_ids [rsi],
;                         const uint32 *positions [rdx], uint32 B [ecx],
;                         uint32 compute_logits [r8d], uint32 *out_tokens [r9])
; ==========
q35_vk_step_batch:
    mov     ecx, ecx
    xor     r10d, r10d                 ; out_logits = NULL
    xor     r11d, r11d
    jmp     q35_vk_batch_common

; ==========
; int64 q35_vk_prefill_chunk(uint32 seq_id [edi], const uint32 *toks [rsi],
;                            uint32 start_pos [edx], uint32 count [ecx],
;                            uint32 need_last_logits [r8d], uint32 *out_tok [r9])
; ==========
q35_vk_prefill_chunk:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16                    ; 5 pushes + 16B -> 16B aligned

    lea     rbx, [g_q35]
    test    ecx, ecx
    jz      .ok
    mov     r12, rsi                   ; toks
    mov     r13d, edx                  ; pos
    mov     r14d, ecx                  ; remaining
    mov     [rsp], r9                  ; out_tok
    mov     [rsp + 4], edi             ; seq_id

    ; Fill seq/pos arrays for the chunk (single slot prefill)
    lea     rdi, [g_q35_seq_arr]
    lea     rsi, [g_q35_pos_arr]
    xor     eax, eax
.fill:
    cmp     eax, r14d
    jae     .run
    mov     edx, [rsp + 4]
    mov     [rdi + rax * 4], edx       ; seq id
    lea     edx, [r13d + eax]
    mov     [rsi + rax * 4], edx
    inc     eax
    jmp     .fill
.run:
    mov     rdi, r12
    lea     rsi, [g_q35_seq_arr]
    lea     rdx, [g_q35_pos_arr]
    mov     ecx, r14d
    xor     r8d, r8d
    mov     r9, [rsp]
    xor     r10d, r10d
    mov     r11d, 1                    ; is_single_slot
    call    q35_vk_batch_common
    jmp     .done
.ok:
    xor     eax, eax
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ==========
; Internal: void q35_dbg_layer_fail(int64 rc [rdx], uint32 layer [ecx])
q35_dbg_dump_f32:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     rbx, rdi
    mov     ebp, esi
    add     rbp, rbx
    mov     r12d, edx
.lp:
    vmovss  xmm0, [rbp]
    vcvtss2sd xmm0, xmm0, xmm0
    vmulsd  xmm0, xmm0, [rel q35_dbg_million]
    vcvttsd2si r13, xmm0
    mov     rdi, r13
    call    q35_write_u64_stderr
    lea     rsi, [rel q35_dbg_sp]
    mov     edx, 1
    call    q35_write_stderr
    add     rbp, 4
    dec     r12d
    jnz     .lp
    lea     rsi, [rel q35_dbg_nl]
    mov     edx, 1
    call    q35_write_stderr
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

q35_dbg_layer_fail:
    push    rbx
    sub     rsp, 48
    mov     rbx, rdx
    mov     [rsp + 40], ecx
    lea     rsi, [rel q35_dbg_prefix]
    mov     edx, q35_dbg_prefix_len
    call    q35_write_stderr
    mov     rdi, [rsp + 40]
    call    q35_write_u64_stderr
    lea     rsi, [rel q35_dbg_rc]
    mov     edx, q35_dbg_rc_len
    call    q35_write_stderr
    mov     rdi, rbx
    call    q35_write_u64_stderr
    lea     rsi, [rel q35_dbg_nl]
    mov     edx, 1
    call    q35_write_stderr
    add     rsp, 48
    pop     rbx
    ret

; void q35_write_stderr(const char *buf [rsi], uint64 len [rdx])
q35_write_stderr:
    mov     eax, 1                     ; SYS_write
    mov     edi, 2                     ; stderr
    syscall
    ret

; void q35_write_u64_stderr(uint64 v [rdi])
q35_write_u64_stderr:
    push    rbx
    sub     rsp, 32
    lea     rbx, [rsp + 31]
    mov     rax, rdi
    mov     ecx, 10
    mov     byte [rbx], 0
    test    rax, rax
    jnz     .lp
    dec     rbx
    mov     byte [rbx], '0'
    jmp     .out
.lp:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    test    rax, rax
    jnz     .lp
.out:
    lea     rdx, [rsp + 31]
    sub     rdx, rbx
    mov     rsi, rbx
    call    q35_write_stderr
    add     rsp, 32
    pop     rbx
    ret
