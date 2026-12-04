; ============================================================================
; lfm3_vulkan.asm — Pure x86-64 NASM Vulkan 1.3 Engine for LFM3-1.7B-Looped
;                   (256K resident VRAM context, Q4 weights, Q8_0 KV-cache)
; Zero C, zero libc — shared/vk_runtime.asm + shared/vk/shaders/ + syscalls
;
; Exports:
;   g_ctx, g_lfm3
;   int64  lfm3_model_init(const char *path, uint64 max_seq_override)
;   void   lfm3_model_free(void)
;   int64  lfm3_vk_init(void)
;   int64  lfm3_vk_reset_state(void)
;   int64  lfm3_vk_save_state(uint32 slot)
;   int64  lfm3_vk_load_state(uint32 slot)
;   uint64 lfm3_vk_snapshot_size(uint64 n_tokens)
;   int64  lfm3_vk_export_snapshot(void *dst, uint64 n_tokens)
;   int64  lfm3_vk_import_snapshot(const void *src, uint64 n_tokens)
;   uint32 lfm3_vk_forward(uint32 token_id, uint64 pos,
;                          int compute_logits, int copy_logits_to_cpu)
;   uint32 lfm3_vk_prefill_batch(const uint32 *tokens, uint64 count,
;                                uint64 start_pos, int compute_logits_last,
;                                int copy_logits_to_cpu)
;   void   lfm3_vk_free(void)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "lfm3_constants.inc"

extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_munmap
extern log_f64
extern exp_f64

; --- Shared Vulkan runtime (shared/vk_runtime.asm) ---
extern vkrt_init
extern vkrt_free
extern vkrt_create_buffer
extern vkrt_create_mapped_buffer
extern vkrt_destroy_buffer
extern vkrt_alloc_cmd_bufs
extern vkrt_end_submit_reset
extern vkrt_upload_chunked
extern vkrt_barrier
extern vkrt_barrier_compute
extern vkrt_setup_descriptors
extern vkrt_create_pipeline_layout
extern vkrt_create_pipelines
extern vkrt_destroy_pipelines

; --- Direct libvulkan.so.1 symbols (command recording & teardown) ---
extern vkDeviceWaitIdle
extern vkBeginCommandBuffer
extern vkDestroyDescriptorSetLayout
extern vkDestroyDescriptorPool
extern vkDestroyPipelineLayout
extern vkCmdBindPipeline
extern vkCmdBindDescriptorSets
extern vkCmdPushConstants
extern vkCmdDispatch
extern vkCmdCopyBuffer
extern vkCmdFillBuffer

global g_ctx
global g_lfm3
global lfm3_model_init
global lfm3_model_free
global lfm3_vk_init
global lfm3_vk_reset_state
global lfm3_vk_save_state
global lfm3_vk_load_state
global lfm3_vk_snapshot_size
global lfm3_vk_export_snapshot
global lfm3_vk_import_snapshot
global lfm3_vk_forward
global lfm3_vk_prefill_batch
global lfm3_vk_free

; Q4_0 (fp16 scales): 18B per 32 weights = 36B (9 words) per 64 weights (K % 64 == 0)
%macro Q4_STRIDE_W 1
    shr     %1, 6
    imul    %1, 9
%endmacro

section .text

; ============================================================================
; int64 lfm3_model_init(const char *path [rdi], uint64 max_seq_override [rsi])
; Opens & mmaps .lfm3bin v1, validates header, populates g_ctx & g_lfm3,
; allocates host scratch buffers (logits, probs, prompt, gen) via mmap.
; Returns 0 on success, negative error code on failure.
; ============================================================================
lfm3_model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8          ; 6 pushes(48) + 152 + ret(8) = 208 (16B aligned)
    cld

    mov     r13, rdi                    ; save path across ZERO_MEM (clobbers rdi)
    mov     r12, rsi                    ; max_seq_override
    ZERO_MEM rel g_ctx, CTX_SIZE
    ZERO_MEM rel g_lfm3, LFM3_ST_TOTAL_SIZE

    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_lfm3]

    ; Open .lfm3bin read-only
    mov     rdi, r13
    call    sys_openat_ro
    test    rax, rax
    js      .err_open
    mov     r13, rax                    ; fd

    ; fstat -> file size
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]

    ; mmap entire file
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base

    mov     rdi, r13
    call    sys_close

    test    r15, r15
    js      .err_mmap

    ; Validate header bounds, magic "LFM3", version 1, file_size
    cmp     r14, LFM3_HEADER_BYTES
    jb      .err_hdr
    cmp     dword [r15 + LHDR_MAGIC], LFM3_MAGIC
    jne     .err_hdr
    cmp     dword [r15 + LHDR_VERSION], LFM3_VERSION
    jne     .err_hdr
    cmp     [r15 + LHDR_FILE_SIZE], r14
    ja      .err_hdr

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14

    ; Load scalar dimensions
    mov     eax, [r15 + LHDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + LHDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + LHDR_N_LAYERS]
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + LHDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + LHDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + LHDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax
    mov     eax, [r15 + LHDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax

    ; Validate core dimensions
    mov     rax, [rbx + CTX_DIM]
    test    rax, rax
    jz      .err_hdr
    test    rax, 63
    jnz     .err_hdr
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    test    rax, rax
    jz      .err_hdr
    test    rax, 63
    jnz     .err_hdr
    mov     rax, [rbx + CTX_N_LAYERS]
    test    rax, rax
    jz      .err_hdr
    mov     rax, [rbx + CTX_N_HEADS]
    test    rax, rax
    jz      .err_hdr
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    test    rcx, rcx
    jz      .err_hdr
    xor     edx, edx
    div     rcx
    test    rdx, rdx
    jnz     .err_hdr
    mov     [rbp + LFM3_ST_GQA_RATIO], eax

    cmp     qword [rbx + CTX_VOCAB_SIZE], 0
    je      .err_hdr

    mov     rax, [rbx + CTX_HEAD_DIM]
    cmp     rax, 128
    jne     .err_hdr

    ; q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    test    rax, 63
    jnz     .err_hdr
    mov     [rbx + CTX_Q_DIM], rax

    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    ; max_seq_len with optional CLI override
    mov     eax, [r15 + LHDR_MAX_SEQ_LEN]
    test    eax, eax
    jz      .err_hdr
    test    r12, r12
    jz      .use_hdr_seq
    cmp     r12, rax
    ja      .use_hdr_seq
    mov     rax, r12
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

    ; LFM3-specific header fields (shader-pinned kernel=7, sliding_window=256)
    mov     eax, [r15 + LHDR_CONV_KERNEL]
    cmp     eax, 7
    jne     .err_hdr
    mov     [rbp + LFM3_ST_CONV_KERNEL], rax
    mov     eax, [r15 + LHDR_SLIDING_WINDOW]
    cmp     eax, 256
    jne     .err_hdr
    mov     [rbp + LFM3_ST_SLIDING_WIN], rax

    mov     eax, [r15 + LHDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + LHDR_ROPE_THETA_FULL]
    mov     [rbp + LFM3_ST_ROPE_THETA_FULL], eax
    mov     eax, [r15 + LHDR_ROPE_THETA_SWA]
    mov     [rbp + LFM3_ST_ROPE_THETA_SWA], eax
    mov     eax, [r15 + LHDR_PARTIAL_ROT_FULL]
    mov     [rbp + LFM3_ST_PARTIAL_ROT_FULL], eax

    mov     eax, [r15 + LHDR_BOS_ID]
    mov     [rbp + LFM3_ST_BOS_ID], rax
    mov     eax, [r15 + LHDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + LHDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + LHDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax

    mov     eax, [r15 + LHDR_N_CONV_LAYERS]
    mov     [rbp + LFM3_ST_N_CONV_LAYERS], rax
    mov     eax, [r15 + LHDR_N_SWA_LAYERS]
    mov     [rbp + LFM3_ST_N_SWA_LAYERS], rax
    mov     eax, [r15 + LHDR_N_FULL_LAYERS]
    mov     [rbp + LFM3_ST_N_FULL_LAYERS], rax

    ; Validate tokenizer section & all 4 sub-offsets without 64-bit overflow
    mov     rax, [r15 + LHDR_OFF_TOKENIZER]
    cmp     rax, r14
    ja      .err_hdr
    mov     r8, r14
    sub     r8, rax                     ; rem = file_size - off_tokenizer
    cmp     r8, 32
    jb      .err_hdr
    lea     r9, [r15 + rax]             ; tok_base

    ; TOKH_OFF_B2T: <= rem && rem - off >= 1024
    mov     rcx, [r9 + TOKH_OFF_B2T]
    cmp     rcx, r8
    ja      .err_hdr
    mov     rdx, r8
    sub     rdx, rcx
    cmp     rdx, 1024
    jb      .err_hdr
    lea     rax, [r9 + rcx]
    mov     [rbx + CTX_B2T_PTR], rax

    ; TOKH_OFF_OFFSETS: <= rem && rem - off >= (vocab_size + 1) * 4
    mov     rcx, [r9 + TOKH_OFF_OFFSETS]
    cmp     rcx, r8
    ja      .err_hdr
    mov     rdx, r8
    sub     rdx, rcx
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    inc     rax
    shl     rax, 2
    cmp     rdx, rax
    jb      .err_hdr
    lea     rax, [r9 + rcx]
    mov     [rbx + CTX_TOK_OFFS_PTR], rax

    ; TOKH_OFF_BYTES: <= rem
    mov     rcx, [r9 + TOKH_OFF_BYTES]
    cmp     rcx, r8
    ja      .err_hdr
    lea     rax, [r9 + rcx]
    mov     [rbx + CTX_TOK_BYTES_PTR], rax

    ; TOKH_OFF_HT: <= rem && rem - off >= (ht_mask + 1) * 16
    mov     rcx, [r9 + TOKH_OFF_HT]
    cmp     rcx, r8
    ja      .err_hdr
    mov     rdx, r8
    sub     rdx, rcx
    mov     rax, [rbx + CTX_HT_MASK]
    inc     rax
    shl     rax, 4
    cmp     rdx, rax
    jb      .err_hdr
    lea     rax, [r9 + rcx]
    mov     [rbx + CTX_HT_PTR], rax

    ; Validate off_embed & off_final_norm
    mov     rax, [r15 + LHDR_OFF_EMBED]
    cmp     rax, r14
    jae     .err_hdr
    lea     rcx, [r15 + rax]
    mov     [rbx + CTX_EMB_PTR], rcx

    mov     rcx, [r15 + LHDR_OFF_FINAL_NORM]
    cmp     rcx, r14
    ja      .err_hdr
    mov     rdx, r14
    sub     rdx, rcx                    ; r14 - off_final_norm
    mov     r8, [rbx + CTX_DIM]
    shl     r8, 2                       ; dim * 4
    cmp     rdx, r8
    jb      .err_hdr
    cmp     rcx, rax
    jb      .err_hdr
    lea     rdx, [r15 + rcx]
    mov     [rbx + CTX_FINAL_NORM_PTR], rdx
    sub     rcx, rax
    shr     rcx, 2
    mov     rdx, 0xFFFFFFFF
    cmp     rcx, rdx
    ja      .err_hdr
    mov     [rbp + LFM3_ST_FINAL_NORM_W], ecx

    ; Validate off_layer_table without 64-bit wraparound
    mov     r8, [r15 + LHDR_OFF_LAYER_TABLE]
    cmp     r8, r14
    ja      .err_hdr
    mov     rdx, r14
    sub     rdx, r8                     ; r14 - off_layer_table
    mov     rcx, [rbx + CTX_N_LAYERS]
    imul    rcx, LDESC_SIZE
    cmp     rcx, rdx
    ja      .err_hdr
    lea     r9, [r15 + r8]
    mov     [rbp + LFM3_ST_LAYER_TBL_PTR], r9

    ; Validate every LayerDesc[0..n_layers-1]: type, cache_slot, and weight word offsets
    mov     r10, r14
    sub     r10, [r15 + LHDR_OFF_EMBED]
    shr     r10, 2                      ; max_weight_words = (r14 - off_embed) >> 2
    xor     ecx, ecx
.chk_layer_lp:
    cmp     rcx, [rbx + CTX_N_LAYERS]
    jae     .chk_layers_done
    mov     eax, [r9 + LDESC_TYPE]
    mov     edx, [r9 + LDESC_CACHE_SLOT]
    cmp     eax, LFM3_LAYER_CONV
    je      .chk_slot_conv
    cmp     eax, LFM3_LAYER_SWA
    je      .chk_slot_swa
    cmp     eax, LFM3_LAYER_FULL
    jne     .err_hdr
    cmp     rdx, [rbp + LFM3_ST_N_FULL_LAYERS]
    jae     .err_hdr
    jmp     .chk_w_offs
.chk_slot_conv:
    cmp     rdx, [rbp + LFM3_ST_N_CONV_LAYERS]
    jae     .err_hdr
    jmp     .chk_w_offs
.chk_slot_swa:
    cmp     rdx, [rbp + LFM3_ST_N_SWA_LAYERS]
    jae     .err_hdr
.chk_w_offs:
    mov     edx, [r9 + LDESC_W_OP_NORM]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_POST_OP_NORM]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_FFN_NORM]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_POST_FFN_NORM]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_OP_A]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_OP_B]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_OP_C]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_FFN_GATE_UP]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_FFN_DOWN]
    cmp     rdx, r10
    jae     .err_hdr
    test    eax, eax                    ; W_OP_D used when type != 0 (swa/full)
    jz      .chk_layer_next
    mov     edx, [r9 + LDESC_W_OP_D]
    cmp     rdx, r10
    jae     .err_hdr
.chk_layer_next:
    add     r9, LDESC_SIZE
    inc     rcx
    jmp     .chk_layer_lp
.chk_layers_done:

    ; Allocate host scratch arena for logits, probs, prompt, gen
    xor     r12, r12
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; vocab * 4
    mov     [rbx + CTX_BUF_LOGITS], r12
    add     r12, rax
    ALIGN64 r12
    mov     [rbx + CTX_BUF_PROBS], r12
    add     r12, rax
    ALIGN64 r12
    mov     [rbx + CTX_BUF_PROMPT], r12
    add     r12, LFM3_MAX_PROMPT_TOKS * 4
    ALIGN64 r12
    mov     [rbx + CTX_BUF_GEN], r12
    add     r12, LFM3_MAX_GEN_TOKS * 4
    ALIGN64 r12
    mov     [rbx + CTX_ARENA_SIZE], r12

    mov     rdi, r12
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    add     [rbx + CTX_BUF_LOGITS], rax
    add     [rbx + CTX_BUF_PROBS], rax
    add     [rbx + CTX_BUF_PROMPT], rax
    add     [rbx + CTX_BUF_GEN], rax

    xor     eax, eax
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     qword [rbx + CTX_MMAP_BASE], 0
    mov     rax, -4
    jmp     .ret
.err_hdr:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     qword [rbx + CTX_MMAP_BASE], 0
    mov     rax, -3
    jmp     .ret
.err_mmap:
    mov     rax, -2
    jmp     .ret
.err_close:
    mov     rdi, r13
    call    sys_close
.err_open:
    mov     rax, -1
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void lfm3_model_free(void)
; ============================================================================
lfm3_model_free:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_file
    mov     rsi, [rbx + CTX_ARENA_SIZE]
    call    sys_munmap
    mov     qword [rbx + CTX_ARENA_BASE], 0
.unmap_file:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    sys_munmap
    mov     qword [rbx + CTX_MMAP_BASE], 0
.done:
    pop     rbx
    ret

; ============================================================================
; Thin Vulkan Runtime Wrappers (delegating to shared/vk_runtime.asm)
; ============================================================================
vk_submit_and_wait:
    lea     rdi, [rel g_lfm3 + LFM3_VKCTX]
    mov     rsi, [rel g_lfm3 + LFM3_ST_CMD_BUF]
    jmp     vkrt_end_submit_reset

vk_barrier_compute:
    mov     rdi, [rel g_lfm3 + LFM3_ST_CMD_BUF]
    jmp     vkrt_barrier_compute

; void vk_emit_barrier(uint32 src_stage [edi], uint32 dst_stage [esi],
;                      uint32 src_access [edx], uint32 dst_access [ecx])
vk_emit_barrier:
    mov     r8d, ecx
    mov     ecx, edx
    mov     edx, esi
    mov     esi, edi
    mov     rdi, [rel g_lfm3 + LFM3_ST_CMD_BUF]
    jmp     vkrt_barrier

; void vk_dispatch_pipe(pipe_idx [edi], pc [rsi], gx [edx])
; void vk_dispatch_pipe_2d(pipe_idx [edi], pc [rsi], gx [edx], gy [ecx])
; void vk_dispatch_pipe_3d(pipe_idx [edi], pc [rsi], gx [edx], gy [ecx], gz [r8d])
vk_dispatch_pipe:
    mov     ecx, 1
vk_dispatch_pipe_2d:
    mov     r8d, 1
vk_dispatch_pipe_3d:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes(40) + ret(8) = 48 (16B aligned)

    lea     rbx, [rel g_lfm3]
    mov     r12, rsi
    mov     r13d, edx                   ; group_x
    mov     r14d, ecx                   ; group_y
    mov     r15d, r8d                   ; group_z

    mov     eax, edi
    mov     rdx, [rbx + LFM3_ST_PIPELINES + rax*8]
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    call    vkCmdBindPipeline wrt ..plt

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_PIPE_LAYOUT]
    mov     edx, VK_SHADER_STAGE_COMPUTE_BIT
    xor     ecx, ecx
    mov     r8d, LFM3_PUSH_CONST_SIZE
    mov     r9, r12
    call    vkCmdPushConstants wrt ..plt

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     esi, r13d
    mov     edx, r14d
    mov     ecx, r15d
    call    vkCmdDispatch wrt ..plt

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: void compute_inv_freq_f32(float *dst [rdi], uint64 head_dim [rsi],
;                                     uint64 rot_half [rdx], float theta [xmm0])
; Computes inv_freq[i] = theta^(-2*i/head_dim) for i < rot_half, else 0.0f.
; ============================================================================
compute_inv_freq_f32:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 24                     ; 4 pushes(32) + 24 + ret(8) = 64 (16B aligned)

    mov     r12, rdi                    ; dst
    mov     r13, rsi                    ; head_dim
    mov     r14, rdx                    ; rot_half

    cvtss2sd xmm0, xmm0
    call    log_f64                     ; xmm0 = ln(theta)
    cvtsi2sd xmm1, r13                  ; (double)head_dim
    divsd   xmm0, xmm1                  ; ln(theta) / head_dim
    xorpd   xmm0, [rel lfm3_d_sign]     ; -ln(theta) / head_dim
    movsd   [rsp], xmm0                 ; step

    shr     r13, 1                      ; half_dim = head_dim / 2
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    cmp     rbx, r14
    jae     .store_zero
    lea     rax, [rbx + rbx]            ; 2 * i
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rsp]
    call    exp_f64
    cvtsd2ss xmm0, xmm0
    movss   [r12 + rbx*4], xmm0
    inc     rbx
    jmp     .lp
.store_zero:
    mov     dword [r12 + rbx*4], 0
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 lfm3_vk_reset_state(void)
; Zeroes conv_state in arena_buf via vkCmdFillBuffer (for init & /clear).
; ============================================================================
lfm3_vk_reset_state:
    push    rbx
    sub     rsp, 48                     ; 1 push(8) + 48 + ret(8) = 64 (16B aligned)
    lea     rbx, [rel g_lfm3]

    mov     rcx, [rbx + LFM3_ST_CONV_STATE_BYTES]
    test    rcx, rcx
    jz      .ok

    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    mov     edx, [rbx + LFM3_ST_OFF_CONV_STATE]
    shl     rdx, 2                      ; dstOffset in bytes
    mov     rcx, [rbx + LFM3_ST_CONV_STATE_BYTES]
    xor     r8d, r8d                    ; data = 0
    call    vkCmdFillBuffer wrt ..plt

    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err
.ok:
    xor     eax, eax
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 48
    pop     rbx
    ret

; ============================================================================
; int64 lfm3_vk_save_state(uint32 slot [edi])  (slot in {0, 1})
; int64 lfm3_vk_load_state(uint32 slot [edi])  (slot in {0, 1})
; Copies live conv_state (arena_buf) + live swa_kv (kv_buf) to/from checkpoint
; slot in a single Vulkan command buffer (~0.05 ms on Polaris 10).
; ============================================================================
lfm3_vk_save_state:
    xor     esi, esi                    ; dir = 0 (save: live -> ckpt)
    jmp     lfm3_vk_copy_state_common

lfm3_vk_load_state:
    mov     esi, 1                      ; dir = 1 (load: ckpt -> live)

lfm3_vk_copy_state_common:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 80                     ; 3 pushes(24) + 80 + ret(8) = 112 (16B aligned)
    lea     rbx, [rel g_lfm3]
    mov     r12d, edi                   ; slot (0 or 1)
    mov     r13d, esi                   ; dir (0=save, 1=load)
    cmp     r12d, 1
    ja      .err

    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err

    ; 1. Copy conv_state in arena_buf if conv_state_bytes > 0
    mov     rcx, [rbx + LFM3_ST_CONV_STATE_BYTES]
    test    rcx, rcx
    jz      .copy_swa
    mov     eax, [rbx + LFM3_ST_OFF_CONV_STATE]
    shl     rax, 2                      ; live conv byte offset
    mov     edx, [rbx + LFM3_ST_OFF_CONV_CKPT0]
    test    r12d, r12d
    jz      .conv_slot_ok
    mov     edx, [rbx + LFM3_ST_OFF_CONV_CKPT1]
.conv_slot_ok:
    shl     rdx, 2                      ; ckpt conv byte offset
    test    r13d, r13d
    jz      .conv_dir_ok
    xchg    rax, rdx                    ; load: src=ckpt, dst=live
.conv_dir_ok:
    mov     [rsp + 48 + VK_BUF_COPY_SRC_OFF], rax
    mov     [rsp + 48 + VK_BUF_COPY_DST_OFF], rdx
    mov     [rsp + 48 + VK_BUF_COPY_COPY_SIZE], rcx
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    mov     rdx, rsi
    mov     ecx, 1
    lea     r8, [rsp + 48]
    call    vkCmdCopyBuffer wrt ..plt

.copy_swa:
    ; 2. Copy swa_kv in kv_buf if swa_kv_bytes > 0
    mov     rcx, [rbx + LFM3_ST_SWA_KV_BYTES]
    test    rcx, rcx
    jz      .do_submit
    mov     eax, [rbx + LFM3_ST_SWA_KV_BASE_W]
    shl     rax, 2                      ; live swa byte offset
    mov     edx, [rbx + LFM3_ST_SWA_CKPT0_W]
    test    r12d, r12d
    jz      .swa_slot_ok
    mov     edx, [rbx + LFM3_ST_SWA_CKPT1_W]
.swa_slot_ok:
    shl     rdx, 2                      ; ckpt swa byte offset
    test    r13d, r13d
    jz      .swa_dir_ok
    xchg    rax, rdx                    ; load: src=ckpt, dst=live
.swa_dir_ok:
    mov     [rsp + 48 + VK_BUF_COPY_SRC_OFF], rax
    mov     [rsp + 48 + VK_BUF_COPY_DST_OFF], rdx
    mov     [rsp + 48 + VK_BUF_COPY_COPY_SIZE], rcx
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_KV_BUF]
    mov     rdx, rsi
    mov     ecx, 1
    lea     r8, [rsp + 48]
    call    vkCmdCopyBuffer wrt ..plt

.do_submit:
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err
    xor     eax, eax
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 80
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; uint64 lfm3_vk_snapshot_size(uint64 n_tokens [rdi]) -> rax
; Returns exact byte size of [conv_state | swa_kv | full_kv(0..n_tokens)].
; ============================================================================
lfm3_vk_snapshot_size:
    lea     r8, [rel g_lfm3]
    lea     r9, [rel g_ctx]
    mov     rax, [r8 + LFM3_ST_N_FULL_LAYERS]
    shl     rax, 1                      ; 2 * n_full_layers (K + V)
    imul    rax, [r9 + CTX_N_KV_HEADS]  ; n_slices = 2 * n_full_layers * n_kv_heads
    imul    rax, rdi                    ; n_slices * n_tokens
    imul    rax, LFM3_KV_Q8_WORDS_PER_HD * 4 ; * 136 bytes per token-head
    add     rax, [r8 + LFM3_ST_CONV_STATE_BYTES]
    add     rax, [r8 + LFM3_ST_SWA_KV_BYTES]
    ret

; ============================================================================
; int64 lfm3_vk_export_snapshot(void *dst [rdi], uint64 n_tokens [rsi]) -> rax
; int64 lfm3_vk_import_snapshot(const void *src [rdi], uint64 n_tokens [rsi]) -> rax
; Copies [conv_state | swa_kv | full_kv(0..n_tokens)] between GPU VRAM and
; host RAM via the persistent 4 MiB DMA transfer buffer. Returns 0 or -1.
; ============================================================================
lfm3_vk_export_snapshot:
    xor     edx, edx                    ; dir = 0 (GPU -> RAM)
    jmp     lfm3_vk_snapshot_common

lfm3_vk_import_snapshot:
    mov     edx, 1                      ; dir = 1 (RAM -> GPU)

lfm3_vk_snapshot_common:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 1656                   ; 48 + 8 + 1656 = 1712 (1712 % 16 == 0)
    cld

    lea     rbx, [rel g_lfm3]
    lea     rbp, [rel g_ctx]
    mov     r12, rdi                    ; host_ptr (cursor)
    mov     r13, rsi                    ; n_tokens
    mov     r14d, edx                   ; dir (0=export, 1=import)

    cmp     r13, [rbp + CTX_MAX_SEQ]
    ja      .snap_err
    mov     rax, [rbx + LFM3_ST_XFER_MAP]
    test    rax, rax
    jz      .snap_err

    ; --- 1. Transfer conv_state (arena_buf <-> host_ptr) ---
    mov     r15, [rbx + LFM3_ST_CONV_STATE_BYTES]
    test    r15, r15
    jz      .snap_swa
    cmp     r15, LFM3_XFER_BUF_BYTES
    ja      .snap_err

    test    r14d, r14d
    jz      .conv_exp
    mov     rdi, [rbx + LFM3_ST_XFER_MAP]
    mov     rsi, r12
    mov     rcx, r15
    rep     movsb
    mov     qword [rsp + 32 + VK_BUF_COPY_SRC_OFF], 0
    mov     eax, [rbx + LFM3_ST_OFF_CONV_STATE]
    shl     rax, 2
    mov     [rsp + 32 + VK_BUF_COPY_DST_OFF], rax
    mov     [rsp + 32 + VK_BUF_COPY_COPY_SIZE], r15
    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_XFER_BUF]
    mov     rdx, [rbx + LFM3_ST_ARENA_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 32]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    add     r12, r15
    jmp     .snap_swa

.conv_exp:
    mov     eax, [rbx + LFM3_ST_OFF_CONV_STATE]
    shl     rax, 2
    mov     [rsp + 32 + VK_BUF_COPY_SRC_OFF], rax
    mov     qword [rsp + 32 + VK_BUF_COPY_DST_OFF], 0
    mov     [rsp + 32 + VK_BUF_COPY_COPY_SIZE], r15
    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    mov     rdx, [rbx + LFM3_ST_XFER_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 32]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    mov     rdi, r12
    mov     rsi, [rbx + LFM3_ST_XFER_MAP]
    mov     rcx, r15
    rep     movsb
    add     r12, r15

.snap_swa:
    ; --- 2. Transfer swa_kv (kv_buf[swa_base] <-> host_ptr) ---
    mov     r15, [rbx + LFM3_ST_SWA_KV_BYTES]
    test    r15, r15
    jz      .snap_full
    cmp     r15, LFM3_XFER_BUF_BYTES
    ja      .snap_err

    test    r14d, r14d
    jz      .swa_exp
    mov     rdi, [rbx + LFM3_ST_XFER_MAP]
    mov     rsi, r12
    mov     rcx, r15
    rep     movsb
    mov     qword [rsp + 32 + VK_BUF_COPY_SRC_OFF], 0
    mov     eax, [rbx + LFM3_ST_SWA_KV_BASE_W]
    shl     rax, 2
    mov     [rsp + 32 + VK_BUF_COPY_DST_OFF], rax
    mov     [rsp + 32 + VK_BUF_COPY_COPY_SIZE], r15
    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_XFER_BUF]
    mov     rdx, [rbx + LFM3_ST_KV_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 32]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    add     r12, r15
    jmp     .snap_full

.swa_exp:
    mov     eax, [rbx + LFM3_ST_SWA_KV_BASE_W]
    shl     rax, 2
    mov     [rsp + 32 + VK_BUF_COPY_SRC_OFF], rax
    mov     qword [rsp + 32 + VK_BUF_COPY_DST_OFF], 0
    mov     [rsp + 32 + VK_BUF_COPY_COPY_SIZE], r15
    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_KV_BUF]
    mov     rdx, [rbx + LFM3_ST_XFER_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 32]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    mov     rdi, r12
    mov     rsi, [rbx + LFM3_ST_XFER_MAP]
    mov     rcx, r15
    rep     movsb
    add     r12, r15

.snap_full:
    ; --- 3. Batched transfer of all full-KV slices (2 * n_full_layers * n_kv_heads) ---
    test    r13, r13
    jz      .snap_ok
    mov     rax, [rbx + LFM3_ST_N_FULL_LAYERS]
    shl     rax, 1
    imul    rax, [rbp + CTX_N_KV_HEADS]
    test    rax, rax
    jz      .snap_ok
    mov     [rsp + 56], rax             ; n_slices

    mov     rax, r13
    imul    rax, LFM3_KV_Q8_WORDS_PER_HD * 4
    mov     [rsp + 64], rax             ; slice_bytes = n_tokens * 136

    mov     rax, [rbp + CTX_MAX_SEQ]
    imul    rax, LFM3_KV_Q8_WORDS_PER_HD * 4
    mov     [rsp + 72], rax             ; head_stride_bytes = max_seq * 136

    mov     qword [rsp + 80], 0         ; cur_slice = 0
    mov     qword [rsp + 88], 0         ; cur_slice_off = 0

.snap_batch_lp:
    mov     rax, [rsp + 80]
    cmp     rax, [rsp + 56]
    jae     .snap_ok

    mov     qword [rsp + 96], 0         ; batch_bytes = 0
    mov     qword [rsp + 104], 0        ; batch_count = 0

.snap_pack_lp:
    mov     rax, [rsp + 80]             ; cur_slice
    cmp     rax, [rsp + 56]
    jae     .snap_flush
    mov     rcx, [rsp + 104]            ; batch_count
    cmp     rcx, 64
    jae     .snap_flush
    mov     rdx, LFM3_XFER_BUF_BYTES
    sub     rdx, [rsp + 96]             ; xfer_rem
    jz      .snap_flush

    mov     r8, [rsp + 64]              ; slice_bytes
    sub     r8, [rsp + 88]              ; slice_rem = slice_bytes - cur_slice_off
    cmp     r8, rdx
    jbe     .snap_chk_ok
    mov     r8, rdx                     ; chunk = min(slice_rem, xfer_rem)
.snap_chk_ok:
    mov     r9, rax
    imul    r9, [rsp + 72]
    add     r9, [rsp + 88]              ; kv_off
    mov     r10, [rsp + 96]             ; xfer_off

    imul    r11, rcx, 24
    lea     r11, [rsp + 112 + r11]
    test    r14d, r14d
    jz      .pack_exp
    mov     [r11 + VK_BUF_COPY_SRC_OFF], r10
    mov     [r11 + VK_BUF_COPY_DST_OFF], r9
    jmp     .pack_sz
.pack_exp:
    mov     [r11 + VK_BUF_COPY_SRC_OFF], r9
    mov     [r11 + VK_BUF_COPY_DST_OFF], r10
.pack_sz:
    mov     [r11 + VK_BUF_COPY_COPY_SIZE], r8

    add     [rsp + 96], r8              ; batch_bytes += chunk
    inc     qword [rsp + 104]           ; batch_count++
    add     [rsp + 88], r8              ; cur_slice_off += chunk
    mov     r9, [rsp + 88]
    cmp     r9, [rsp + 64]
    jb      .snap_pack_lp
    mov     qword [rsp + 88], 0
    inc     qword [rsp + 80]
    jmp     .snap_pack_lp

.snap_flush:
    mov     r15, [rsp + 96]             ; batch_bytes
    test    r15, r15
    jz      .snap_ok

    test    r14d, r14d
    jz      .flush_exp
    mov     rdi, [rbx + LFM3_ST_XFER_MAP]
    mov     rsi, r12
    mov     rcx, r15
    rep     movsb

    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_XFER_BUF]
    mov     rdx, [rbx + LFM3_ST_KV_BUF]
    mov     ecx, [rsp + 104]
    lea     r8, [rsp + 112]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    add     r12, r15
    jmp     .snap_batch_lp

.flush_exp:
    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_KV_BUF]
    mov     rdx, [rbx + LFM3_ST_XFER_BUF]
    mov     ecx, [rsp + 104]
    lea     r8, [rsp + 112]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    mov     rdi, r12
    mov     rsi, [rbx + LFM3_ST_XFER_MAP]
    mov     rcx, r15
    rep     movsb
    add     r12, r15
    jmp     .snap_batch_lp

.snap_ok:
    xor     eax, eax
    jmp     .snap_ret
.snap_err:
    mov     rax, -1
.snap_ret:
    add     rsp, 1656
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 lfm3_vk_init(void)
; Initializes shared VkCtx via vkrt_init, creates 4 SSBOs + tok_stage + xfer,
; validates maxStorageBufferRange + 64-bit overflows, uploads weights & RoPE
; tables via vkrt_upload_chunked, zeroes conv_state, creates 16 pipelines.
; ============================================================================
lfm3_vk_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 264                    ; 6 pushes(48) + 264 + ret(8) = 320 (16B aligned)
    cld

    lea     rbx, [rel g_lfm3]
    lea     rbp, [rel g_ctx]

    ; --- 1. Precompute scalars & Q4 row strides ---
    mov     rax, [rbp + CTX_HEAD_DIM]
    cvtsi2ss xmm0, rax
    sqrtss  xmm0, xmm0
    movss   xmm1, [rel lfm3_f_one]
    divss   xmm1, xmm0
    movss   [rbx + LFM3_ST_ATT_SCALE], xmm1

    mov     rax, [rbp + CTX_DIM]
    Q4_STRIDE_W rax
    mov     [rbx + LFM3_ST_Q4_DIM_STRIDE_W], eax

    mov     rax, [rbp + CTX_Q_DIM]
    Q4_STRIDE_W rax
    mov     [rbx + LFM3_ST_Q4_QDIM_STRIDE_W], eax

    mov     rax, [rbp + CTX_HIDDEN_DIM]
    Q4_STRIDE_W rax
    mov     [rbx + LFM3_ST_Q4_HID_STRIDE_W], eax

    ; --- 2. Initialize shared Vulkan runtime (Instance, Device, ACE Queue, Pool, Fence) ---
    lea     rdi, [rbx + LFM3_VKCTX]
    call    vkrt_init
    test    rax, rax
    js      .err_inst

    ; --- 3. Allocate 1 primary command buffer ---
    lea     rdi, [rbx + LFM3_VKCTX]
    mov     esi, 1
    lea     rdx, [rbx + LFM3_ST_CMD_BUF]
    call    vkrt_alloc_cmd_bufs
    test    rax, rax
    js      .err_cmd

    ; --- 4. Compute arena_buf, kv_buf, weights_buf, readback_buf sizes (64-bit) ---
    xor     r12, r12                    ; running byte offset

    ; x, xb, op_out: dim * 4 each
    mov     rcx, [rbp + CTX_DIM]
    shl     rcx, 2
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_X], eax
    add     r12, rcx
    ALIGN64 r12

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_XB], eax
    add     r12, rcx
    ALIGN64 r12

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_OP_OUT], eax
    add     r12, rcx
    ALIGN64 r12

    ; q, k, v, attn_gate: CONTIGUOUS (q_dim + 2*kv_dim + n_heads floats)
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_Q], eax
    mov     rdx, [rbp + CTX_Q_DIM]
    shl     rdx, 2
    add     r12, rdx

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_K], eax
    mov     r8, [rbp + CTX_KV_DIM]
    shl     r8, 2
    add     r12, r8

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_V], eax
    add     r12, r8

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_ATTN_GATE], eax
    mov     r8, [rbp + CTX_N_HEADS]
    shl     r8, 2
    add     r12, r8
    ALIGN64 r12

    ; bcx: 3 * dim * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_BCX], eax
    lea     r8, [rcx + rcx*2]           ; 3 * dim * 4
    add     r12, r8
    ALIGN64 r12

    ; att_out: q_dim * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_ATT_OUT], eax
    add     r12, rdx                    ; q_dim * 4
    ALIGN64 r12

    ; gate, up: CONTIGUOUS (2 * hidden_dim floats)
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_GATE], eax
    mov     rcx, [rbp + CTX_HIDDEN_DIM]
    shl     rcx, 2
    add     r12, rcx

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_UP], eax
    add     r12, rcx
    ALIGN64 r12

    ; logits: vocab_size * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_LOGITS], eax
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    shl     rcx, 2
    add     r12, rcx
    ALIGN64 r12

    ; inv_freq_full & inv_freq_swa: (head_dim / 2) * 4 bytes each
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shl     rcx, 1
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_INV_FULL], eax
    add     r12, rcx
    ALIGN64 r12

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_INV_SWA], eax
    add     r12, rcx
    ALIGN64 r12

    ; conv_state: n_conv_layers * dim * (conv_kernel - 1) * 4 bytes
    mov     r13, r12                    ; conv_state byte offset (64-bit)
    mov     rax, [rbx + LFM3_ST_CONV_KERNEL]
    dec     rax                         ; conv_kernel - 1
    imul    rax, [rbp + CTX_DIM]        ; slot_floats = dim * (conv_kernel - 1)
    mov     rdx, 0xFFFFFFFF
    cmp     rax, rdx
    ja      .err_bufs
    mov     [rbx + LFM3_ST_CONV_SLOT_FLOATS], eax
    imul    rax, [rbx + LFM3_ST_N_CONV_LAYERS]
    cmp     rax, rdx
    ja      .err_bufs
    shl     rax, 2                      ; total conv_state bytes
    mov     [rbx + LFM3_ST_CONV_STATE_BYTES], rax
    add     r12, rax
    ALIGN64 r12

    ; Prefix-cache conv_state checkpoint slots 0 and 1 in arena_buf
    mov     rcx, r12
    shr     rcx, 2
    mov     [rbx + LFM3_ST_OFF_CONV_CKPT0], ecx
    add     r12, rax
    ALIGN64 r12
    mov     rcx, r12
    shr     rcx, 2
    mov     [rbx + LFM3_ST_OFF_CONV_CKPT1], ecx
    add     r12, rax
    ALIGN64 r12

    ; split_scratch: n_heads * LFM3_GQA_MAX_SPLITS * 130 * 4 bytes (64B aligned)
    mov     r14, r12                    ; split_scratch byte offset (64-bit)
    mov     rax, [rbp + CTX_N_HEADS]
    imul    rax, LFM3_GQA_MAX_SPLITS * 130 * 4
    add     r12, rax
    ALIGN64 r12

    mov     rax, r13
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_CONV_STATE], eax
    mov     rax, r14
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_SPLIT_SCRATCH], eax

    ; Batched prefill arena buffers (B <= LFM3_BATCH_MAX = 64, 64B aligned)
    %macro ALLOC_BATCH_F32 2
        mov     rax, r12
        shr     rax, 2
        mov     [rbx + %1], eax
        mov     rax, %2
        shl     rax, 2
        add     r12, rax
        ALIGN64 r12
    %endmacro

    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_TOK_IDS, LFM3_BATCH_MAX
    mov     rcx, [rbp + CTX_DIM]
    imul    rcx, LFM3_BATCH_MAX
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_X, rcx
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_XB, rcx
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_OP_OUT, rcx

    mov     rcx, [rbp + CTX_Q_DIM]
    mov     rax, [rbp + CTX_KV_DIM]
    lea     rcx, [rcx + rax*2]
    add     rcx, [rbp + CTX_N_HEADS]    ; qkvg_dim
    imul    rcx, LFM3_BATCH_MAX
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_QKVG, rcx

    mov     rcx, [rbp + CTX_DIM]
    lea     rcx, [rcx + rcx*2]          ; 3 * dim
    imul    rcx, LFM3_BATCH_MAX
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_BCX, rcx

    mov     rcx, [rbp + CTX_Q_DIM]
    imul    rcx, LFM3_BATCH_MAX
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_ATT_OUT, rcx

    mov     rcx, [rbp + CTX_HIDDEN_DIM]
    shl     rcx, 1                      ; 2 * hidden_dim
    imul    rcx, LFM3_BATCH_MAX
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_GATE_UP, rcx

    ; Validate arena_size > 0, (arena_size >> 2) <= 0xFFFFFFFF, <= maxStorageBufferRange
    test    r12, r12
    jz      .err_bufs
    mov     rax, r12
    shr     rax, 2
    cmp     rax, rdx
    ja      .err_bufs
    cmp     r12, [rbx + VKCTX_MAX_SSBO_RANGE]
    ja      .err_bufs
    mov     [rbx + LFM3_ST_ARENA_SIZE], r12

    ; weights_size = file_size - off_embed
    mov     rax, [rbp + CTX_MMAP_BASE]
    add     rax, [rbp + CTX_MMAP_SIZE]
    cmp     rax, [rbp + CTX_EMB_PTR]
    jbe     .err_bufs
    sub     rax, [rbp + CTX_EMB_PTR]
    mov     rcx, rax
    shr     rcx, 2
    cmp     rcx, rdx
    ja      .err_bufs
    cmp     rax, [rbx + VKCTX_MAX_SSBO_RANGE]
    ja      .err_bufs
    mov     [rbx + LFM3_ST_WEIGHTS_SIZE], rax

    ; readback_size = max(64, vocab_size * 4)
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    shl     rax, 2
    cmp     rax, 64
    jae     .rb_sz_ok
    mov     eax, 64
.rb_sz_ok:
    test    rax, rax
    jz      .err_bufs
    cmp     rax, [rbx + VKCTX_MAX_SSBO_RANGE]
    ja      .err_bufs
    mov     [rbx + LFM3_ST_READBACK_SIZE], rax

    ; kv_buf (binding 3, Q8_0 INT8 KV-cache)
    mov     rax, [rbp + CTX_N_KV_HEADS]
    shl     rax, 1                      ; 2 * n_kv_heads
    imul    rax, LFM3_KV_Q8_WORDS_PER_HD
    mov     r13, rax                    ; 2 * n_kv_heads * 34

    mov     r14, r13
    imul    r14, [rbp + CTX_MAX_SEQ]    ; full_layer_words
    cmp     r14, rdx
    ja      .err_bufs

    mov     r15, r14
    imul    r15, [rbx + LFM3_ST_N_FULL_LAYERS] ; swa_base_words
    cmp     r15, rdx
    ja      .err_bufs

    mov     rcx, r13
    imul    rcx, [rbx + LFM3_ST_SLIDING_WIN]   ; swa_layer_words
    cmp     rcx, rdx
    ja      .err_bufs

    mov     r8, rcx
    imul    r8, [rbx + LFM3_ST_N_SWA_LAYERS] ; swa_total_words
    mov     r9, r8
    shl     r9, 2
    mov     [rbx + LFM3_ST_SWA_KV_BYTES], r9

    mov     r9, r15
    add     r9, r8                      ; end of live SWA = ckpt0_w
    cmp     r9, rdx
    ja      .err_bufs
    mov     [rbx + LFM3_ST_SWA_CKPT0_W], r9d

    add     r9, r8                      ; end of ckpt0 = ckpt1_w
    cmp     r9, rdx
    ja      .err_bufs
    mov     [rbx + LFM3_ST_SWA_CKPT1_W], r9d

    add     r9, r8                      ; total_kv_words (live + 2 SWA ckpt slots)
    cmp     r9, rdx
    ja      .err_bufs

    mov     rax, r9
    shl     rax, 2                      ; total_kv_bytes
    cmp     rax, 64
    jae     .kv_sz_min_ok
    mov     eax, 64
.kv_sz_min_ok:
    cmp     rax, [rbx + VKCTX_MAX_SSBO_RANGE]
    ja      .err_bufs

    mov     [rbx + LFM3_ST_FULL_KV_LAYER_W], r14d
    mov     [rbx + LFM3_ST_SWA_KV_BASE_W], r15d
    mov     [rbx + LFM3_ST_SWA_KV_LAYER_W], ecx
    mov     [rbx + LFM3_ST_KV_SIZE], rax

    ; --- 5. Create permanent GPU buffers via shared vkrt_create[_mapped]_buffer ---
    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, [rbx + LFM3_ST_WEIGHTS_SIZE]
    mov     edx, VK_BUF_USAGE_WEIGHTS
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8,  [rbx + LFM3_ST_WEIGHTS_BUF]
    lea     r9,  [rbx + LFM3_ST_WEIGHTS_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .err_bufs

    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, [rbx + LFM3_ST_ARENA_SIZE]
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8,  [rbx + LFM3_ST_ARENA_BUF]
    lea     r9,  [rbx + LFM3_ST_ARENA_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .err_bufs

    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, [rbx + LFM3_ST_READBACK_SIZE]
    mov     edx, VK_BUF_USAGE_READBACK
    lea     rcx, [rbx + LFM3_ST_READBACK_BUF]
    lea     r8,  [rbx + LFM3_ST_READBACK_MEM]
    lea     r9,  [rbx + LFM3_ST_READBACK_MAP]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .err_bufs

    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, [rbx + LFM3_ST_KV_SIZE]
    mov     edx, VK_BUF_USAGE_KV
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8,  [rbx + LFM3_ST_KV_BUF]
    lea     r9,  [rbx + LFM3_ST_KV_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .err_bufs

    ; Persistent 256B staging buffer for batched token IDs
    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, LFM3_BATCH_MAX * 4
    mov     edx, VK_BUF_USAGE_STAGING
    lea     rcx, [rbx + LFM3_ST_TOK_STAGE_BUF]
    lea     r8,  [rbx + LFM3_ST_TOK_STAGE_MEM]
    lea     r9,  [rbx + LFM3_ST_TOK_STAGE_MAP]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .err_bufs

    ; Persistent 4 MiB DMA transfer buffer for RAM prefix-cache snapshots
    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, LFM3_XFER_BUF_BYTES
    mov     edx, VK_BUF_USAGE_XFER
    lea     rcx, [rbx + LFM3_ST_XFER_BUF]
    lea     r8,  [rbx + LFM3_ST_XFER_MEM]
    lea     r9,  [rbx + LFM3_ST_XFER_MAP]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .err_bufs

    ; --- 6. Upload weights (64 MiB chunks, rep movsq) + inv_freq_full + inv_freq_swa ---
    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, [rbx + LFM3_ST_CMD_BUF]
    mov     rdx, [rbx + LFM3_ST_WEIGHTS_BUF]
    xor     ecx, ecx
    mov     r8,  [rbp + CTX_EMB_PTR]
    mov     r9,  [rbx + LFM3_ST_WEIGHTS_SIZE]
    call    vkrt_upload_chunked
    test    rax, rax
    js      .err_bufs

    ; Compute & upload inv_freq_full (head_dim=128 -> 64 floats = 256B on stack [rsp..rsp+255])
    mov     rax, [rbp + CTX_HEAD_DIM]
    cvtsi2ss xmm0, rax
    mulss   xmm0, [rbx + LFM3_ST_PARTIAL_ROT_FULL]
    cvttss2si rdx, xmm0
    shr     rdx, 1                      ; rot_half (32 for head_dim=128, 0.5)
    mov     rdi, rsp
    mov     rsi, [rbp + CTX_HEAD_DIM]
    movss   xmm0, [rbx + LFM3_ST_ROPE_THETA_FULL]
    call    compute_inv_freq_f32

    mov     r14, [rbp + CTX_HEAD_DIM]
    shl     r14, 1                      ; (head_dim / 2) * 4 bytes (256B)
    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, [rbx + LFM3_ST_CMD_BUF]
    mov     rdx, [rbx + LFM3_ST_ARENA_BUF]
    mov     ecx, [rbx + LFM3_ST_OFF_INV_FULL]
    shl     rcx, 2
    mov     r8,  rsp
    mov     r9,  r14
    call    vkrt_upload_chunked
    test    rax, rax
    js      .err_bufs

    ; Compute & upload inv_freq_swa (full head_dim / 2 rotary)
    mov     rdi, rsp
    mov     rsi, [rbp + CTX_HEAD_DIM]
    mov     rdx, rsi
    shr     rdx, 1                      ; rot_half = head_dim / 2 (64)
    movss   xmm0, [rbx + LFM3_ST_ROPE_THETA_SWA]
    call    compute_inv_freq_f32

    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, [rbx + LFM3_ST_CMD_BUF]
    mov     rdx, [rbx + LFM3_ST_ARENA_BUF]
    mov     ecx, [rbx + LFM3_ST_OFF_INV_SWA]
    shl     rcx, 2
    mov     r8,  rsp
    mov     r9,  r14
    call    vkrt_upload_chunked
    test    rax, rax
    js      .err_bufs

    ; Zero conv_state in VRAM via vkCmdFillBuffer
    call    lfm3_vk_reset_state
    test    rax, rax
    jnz     .err_bufs

    ; --- 7. Descriptors (4 STORAGE_BUFFER bindings: 0=weights, 1=arena, 2=readback, 3=kv) ---
    mov     rax, [rbx + LFM3_ST_WEIGHTS_BUF]
    mov     [rsp + 0], rax
    mov     rax, [rbx + LFM3_ST_ARENA_BUF]
    mov     [rsp + 8], rax
    mov     rax, [rbx + LFM3_ST_READBACK_BUF]
    mov     [rsp + 16], rax
    mov     rax, [rbx + LFM3_ST_KV_BUF]
    mov     [rsp + 24], rax

    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, rsp
    mov     edx, LFM3_NUM_BINDINGS
    lea     rcx, [rbx + LFM3_ST_DESC_LAYOUT]
    lea     r8,  [rbx + LFM3_ST_DESC_POOL]
    lea     r9,  [rbx + LFM3_ST_DESC_SET]
    call    vkrt_setup_descriptors
    test    rax, rax
    js      .err_desc

    ; --- 8. Pipeline Layout (1 descriptor set + 64B push constants) ---
    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, [rbx + LFM3_ST_DESC_LAYOUT]
    mov     edx, LFM3_PUSH_CONST_SIZE
    lea     rcx, [rbx + LFM3_ST_PIPE_LAYOUT]
    call    vkrt_create_pipeline_layout
    test    rax, rax
    js      .err_pipe

    ; --- 9. Create all 16 Compute Pipelines from embedded SPIR-V ---
    lea     rdi, [rbx + LFM3_VKCTX]
    mov     rsi, [rbx + LFM3_ST_PIPE_LAYOUT]
    lea     rdx, [rel lfm3_spv_table]
    mov     ecx, LFM3_NUM_PIPELINES
    lea     r8,  [rbx + LFM3_ST_PIPELINES]
    call    vkrt_create_pipelines
    test    rax, rax
    js      .err_pipe

    xor     eax, eax
    jmp     .ret

.err_inst:
    mov     r15, -2
    jmp     .fail_cleanup
.err_cmd:
    mov     r15, -6
    jmp     .fail_cleanup
.err_bufs:
    mov     r15, -7
    jmp     .fail_cleanup
.err_desc:
    mov     r15, -8
    jmp     .fail_cleanup
.err_pipe:
    mov     r15, -9
.fail_cleanup:
    call    lfm3_vk_free
    mov     rax, r15
.ret:
    add     rsp, 264
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; uint32 lfm3_vk_forward(uint32 token_id [edi], uint64 pos [rsi],
;                        int compute_logits [edx], int copy_logits_to_cpu [ecx])
; Records entire LFM3 forward pass into 1 command buffer, submits & waits.
; Returns argmax token_id (or 0 if !compute_logits / copy_logits_to_cpu),
; or 0xFFFFFFFF (-1) on Vulkan error.
; ============================================================================
lfm3_vk_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 184                    ; 6 pushes(48) + 184 + ret(8) = 240 (16B aligned)
    cld

    mov     eax, edi
    mov     [rsp + 112], rax
    mov     [rsp + 120], rsi
    mov     eax, edx
    mov     [rsp + 128], rax
    mov     eax, ecx
    mov     [rsp + 136], rax

    lea     rbx, [rel g_lfm3]
    lea     rbp, [rel g_ctx]

    ; --- 1. vkBeginCommandBuffer ---
    ZERO_MEM rsp + 80, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + 80 + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + 80 + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    lea     rsi, [rsp + 80]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err_fwd

    ; --- 2. Bind Descriptor Set 0 once ---
    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], 0
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rbx + LFM3_ST_PIPE_LAYOUT]
    xor     ecx, ecx
    mov     r8d, 1
    lea     r9,  [rbx + LFM3_ST_DESC_SET]
    call    vkCmdBindDescriptorSets wrt ..plt

    ; --- 3. lfm3_embed_q4 (token_id -> x) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_EMB_TOKEN_ID], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_EMB_DIM], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_EMB_ROW_STRIDE_W], eax
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_EMB_DST_OFF], eax
    mov     dword [rsp + 16 + PC_EMB_W_WORD_OFF], 0

    add     edx, 63
    shr     edx, 6
    mov     edi, LPIPE_EMBED_Q4
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; --- 4. Layer Loop (l = 0 .. n_layers - 1) ---
    mov     qword [rsp + 144], 0
.layer_lp:
    mov     r12, [rsp + 144]
    cmp     r12, [rbp + CTX_N_LAYERS]
    jae     .layers_done

    mov     r14, r12
    shl     r14, 6                      ; l * 64
    add     r14, [rbx + LFM3_ST_LAYER_TBL_PTR]

    ; --- 4a. Pre-op RMSNorm: x -> xb (add_residual = 0) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    mov     eax, [r14 + LDESC_TYPE]
    cmp     eax, LFM3_LAYER_CONV
    jne     .op_attn

    ; === Conv Layer (layer_type == 0) ===
    ; 1) shared vk_q4_gemm_b1(w_op_a, xb -> bcx, N=3*dim, K=dim, batch=1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_A]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BCX]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    lea     edx, [rax + rax*2]          ; N = 3 * dim
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     dword [rsp + 16 + PC_GEMM_BATCH], 1

    add     edx, 15
    shr     edx, 4
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; 2) lfm3_short_conv(bcx, conv_state[slot], w_op_b -> op_out, dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BCX]
    mov     [rsp + 16 + PC_CONV_BCX_OFF], eax
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, [rbx + LFM3_ST_CONV_SLOT_FLOATS]
    add     eax, [rbx + LFM3_ST_OFF_CONV_STATE]
    mov     [rsp + 16 + PC_CONV_STATE_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_B]
    mov     [rsp + 16 + PC_CONV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_OP_OUT]
    mov     [rsp + 16 + PC_CONV_OUT_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_CONV_DIM], edx
    mov     eax, [rbx + LFM3_ST_CONV_KERNEL]
    mov     [rsp + 16 + PC_CONV_KERNEL], eax

    add     edx, 63
    shr     edx, 6
    mov     edi, LPIPE_SHORT_CONV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; 3) shared vk_q4_gemm_b1(w_op_c, op_out -> xb, N=dim, K=dim, batch=1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_C]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_OP_OUT]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     [rsp + 16 + PC_GEMM_K], edx
    mov     dword [rsp + 16 + PC_GEMM_BATCH], 1

    add     edx, 15
    shr     edx, 4
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute
    jmp     .post_op_norm

.op_attn:
    ; === Attention Layer (layer_type == 1 SWA or 2 Full) ===
    cmp     eax, LFM3_LAYER_SWA
    je      .is_swa_cfg
    mov     ecx, [rbx + LFM3_ST_FULL_KV_LAYER_W]
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, ecx
    mov     [rsp + 152], eax            ; k_cache_w_off
    shr     ecx, 1
    add     eax, ecx
    mov     [rsp + 156], eax            ; v_cache_w_off
    mov     eax, [rbp + CTX_MAX_SEQ]
    mov     [rsp + 160], eax            ; cache_len
    mov     dword [rsp + 164], 0        ; is_swa = 0
    mov     eax, [rbx + LFM3_ST_OFF_INV_FULL]
    mov     [rsp + 168], eax            ; inv_freq_off
    jmp     .attn_qkvg

.is_swa_cfg:
    mov     ecx, [rbx + LFM3_ST_SWA_KV_LAYER_W]
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, ecx
    add     eax, [rbx + LFM3_ST_SWA_KV_BASE_W]
    mov     [rsp + 152], eax            ; k_cache_w_off
    shr     ecx, 1
    add     eax, ecx
    mov     [rsp + 156], eax            ; v_cache_w_off
    mov     eax, [rbx + LFM3_ST_SLIDING_WIN]
    mov     [rsp + 160], eax            ; cache_len
    mov     dword [rsp + 164], 1        ; is_swa = 1
    mov     eax, [rbx + LFM3_ST_OFF_INV_SWA]
    mov     [rsp + 168], eax            ; inv_freq_off

.attn_qkvg:
    ; 1) Fused Q+K+V+Gate vk_q4_gemm_b1(w_op_a, xb -> q, N=q_dim+2*kv_dim+n_heads, K=dim, batch=1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_A]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_Q]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    mov     edx, [rbp + CTX_Q_DIM]
    mov     eax, [rbp + CTX_KV_DIM]
    lea     edx, [rdx + rax*2]
    add     edx, [rbp + CTX_N_HEADS]    ; N = q_dim + 2*kv_dim + n_heads
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     dword [rsp + 16 + PC_GEMM_BATCH], 1

    add     edx, 15
    shr     edx, 4
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; 2) lfm3_qk_norm_rope_kvq8
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_Q]
    mov     [rsp + 16 + PC_QK_Q_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_K]
    mov     [rsp + 16 + PC_QK_K_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_V]
    mov     [rsp + 16 + PC_QK_V_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_B]   ; q_norm
    mov     [rsp + 16 + PC_QK_W_Q_NORM], eax
    mov     eax, [r14 + LDESC_W_OP_C]   ; k_norm
    mov     [rsp + 16 + PC_QK_W_K_NORM], eax
    mov     eax, [rsp + 168]            ; inv_freq_off
    mov     [rsp + 16 + PC_QK_INV_FREQ_OFF], eax
    mov     eax, [rsp + 152]            ; k_cache_w_off
    mov     [rsp + 16 + PC_QK_K_CACHE_W_OFF], eax
    mov     eax, [rsp + 156]            ; v_cache_w_off
    mov     [rsp + 16 + PC_QK_V_CACHE_W_OFF], eax
    mov     edx, [rbp + CTX_N_HEADS]
    mov     [rsp + 16 + PC_QK_N_HEADS], edx
    add     edx, [rbp + CTX_N_KV_HEADS] ; gx = n_heads + n_kv_heads
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_QK_HEAD_DIM], eax
    mov     eax, [rsp + 120]            ; pos
    mov     [rsp + 16 + PC_QK_POS], eax
    mov     eax, [rsp + 160]            ; cache_len
    mov     [rsp + 16 + PC_QK_CACHE_LEN], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_QK_EPS], eax
    mov     eax, [rsp + 164]            ; is_swa
    mov     [rsp + 16 + PC_QK_IS_SWA], eax

    mov     edi, LPIPE_QK_ROPE_KVQ8
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; 3) GQA Attention: single-pass if n_steps <= 128, else 2-stage FlashDecoding Split-K
    mov     rax, [rsp + 120]            ; pos
    inc     rax                         ; pos + 1
    cmp     dword [rsp + 164], 0        ; is_swa != 0?
    je      .gqa_steps_ok
    mov     rcx, [rbx + LFM3_ST_SLIDING_WIN]
    cmp     rax, rcx
    jbe     .gqa_steps_ok
    mov     rax, rcx
.gqa_steps_ok:
    cmp     rax, 128
    ja      .gqa_splitk

    ; Fast path (n_steps <= 128): single-pass lfm3_gqa_attn_q8
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_Q]
    mov     [rsp + 16 + PC_ATT_Q_OFF], eax
    mov     eax, [rsp + 152]
    mov     [rsp + 16 + PC_ATT_K_CACHE_W_OFF], eax
    mov     eax, [rsp + 156]
    mov     [rsp + 16 + PC_ATT_V_CACHE_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_ATT_OUT]
    mov     [rsp + 16 + PC_ATT_OUT_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_ATTN_GATE]
    mov     [rsp + 16 + PC_ATT_GATE_OFF], eax
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_ATT_HEAD_DIM], eax
    mov     eax, [rsp + 160]
    mov     [rsp + 16 + PC_ATT_CACHE_LEN], eax
    mov     eax, [rsp + 120]
    mov     [rsp + 16 + PC_ATT_POS], eax
    mov     eax, [rbx + LFM3_ST_GQA_RATIO]
    mov     [rsp + 16 + PC_ATT_GQA_RATIO], eax
    mov     eax, [rbx + LFM3_ST_ATT_SCALE]
    mov     [rsp + 16 + PC_ATT_SCALE], eax
    mov     eax, [rsp + 164]
    mov     [rsp + 16 + PC_ATT_IS_SWA], eax
    mov     edx, [rbp + CTX_N_HEADS]

    mov     edi, LPIPE_GQA_ATTN_Q8
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    jmp     .gqa_done_barrier

.gqa_splitk:
    mov     r15d, 16
    cmp     rax, 1024
    jbe     .splits_ok
    mov     r15d, LFM3_GQA_MAX_SPLITS   ; 32
.splits_ok:
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_Q]
    mov     [rsp + 16 + PC_SPLK_Q_OFF], eax
    mov     eax, [rsp + 152]
    mov     [rsp + 16 + PC_SPLK_K_CACHE_W_OFF], eax
    mov     eax, [rsp + 156]
    mov     [rsp + 16 + PC_SPLK_V_CACHE_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_SPLIT_SCRATCH]
    mov     [rsp + 16 + PC_SPLK_SCRATCH_OFF], eax
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_SPLK_HEAD_DIM], eax
    mov     eax, [rsp + 160]
    mov     [rsp + 16 + PC_SPLK_CACHE_LEN], eax
    mov     eax, [rsp + 120]
    mov     [rsp + 16 + PC_SPLK_POS], eax
    mov     eax, [rbx + LFM3_ST_GQA_RATIO]
    mov     [rsp + 16 + PC_SPLK_GQA_RATIO], eax
    mov     eax, [rbx + LFM3_ST_ATT_SCALE]
    mov     [rsp + 16 + PC_SPLK_SCALE], eax
    mov     eax, [rsp + 164]
    mov     [rsp + 16 + PC_SPLK_IS_SWA], eax
    mov     [rsp + 16 + PC_SPLK_N_SPLITS], r15d

    mov     edi, LPIPE_GQA_SPLITK
    lea     rsi, [rsp + 16]
    mov     edx, [rbp + CTX_N_KV_HEADS]
    mov     ecx, r15d
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_SPLIT_SCRATCH]
    mov     [rsp + 16 + PC_RED_SCRATCH_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_ATT_OUT]
    mov     [rsp + 16 + PC_RED_OUT_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_ATTN_GATE]
    mov     [rsp + 16 + PC_RED_GATE_OFF], eax
    mov     [rsp + 16 + PC_RED_N_SPLITS], r15d
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_RED_HEAD_DIM], eax

    mov     edi, LPIPE_GQA_REDUCE
    lea     rsi, [rsp + 16]
    mov     edx, [rbp + CTX_N_HEADS]
    call    vk_dispatch_pipe

.gqa_done_barrier:
    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ; 4) O-proj vk_q4_gemm_b1(w_op_d, att_out -> xb, N=dim, K=q_dim, batch=1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_D]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_ATT_OUT]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     eax, [rbp + CTX_Q_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    mov     dword [rsp + 16 + PC_GEMM_BATCH], 1

    add     edx, 15
    shr     edx, 4
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

.post_op_norm:
    ; --- Sandwich Post-Op RMSNorm + Residual: x += rmsnorm(xb, w_post_op_norm) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_POST_OP_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 1

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; === FFN (common to all layers) ===
    ; 1) lfm3_rmsnorm(x -> xb, w_ffn_norm, add_residual=0)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_FFN_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; 2) Fused Gate+Up vk_q4_gemm_b1(w_ffn_gate_up, xb -> gate, N=2*hidden_dim, K=dim, batch=1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_FFN_GATE_UP]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_GATE]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    add     edx, edx                    ; N = 2 * hidden_dim
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    mov     dword [rsp + 16 + PC_GEMM_BATCH], 1

    add     edx, 15
    shr     edx, 4
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; 3) shared vk_swiglu(gate, up, hidden_dim, stride=hidden_dim), dispatch(ceil(ceil(hid/4)/64), 1, 1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_GATE]
    mov     [rsp + 16 + PC_SWI_GATE_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_UP]
    mov     [rsp + 16 + PC_SWI_UP_OFF], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    mov     [rsp + 16 + PC_SWI_HIDDEN_DIM], edx
    mov     [rsp + 16 + PC_SWI_STRIDE], edx

    add     edx, 3
    shr     edx, 2
    add     edx, 63
    shr     edx, 6
    mov     edi, LPIPE_SWIGLU
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; 4) Down vk_q4_gemm_b1(w_ffn_down, gate -> xb, N=dim, K=hidden_dim, batch=1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_FFN_DOWN]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_GATE]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     eax, [rbp + CTX_HIDDEN_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    mov     dword [rsp + 16 + PC_GEMM_BATCH], 1

    add     edx, 15
    shr     edx, 4
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; 5) Sandwich Post-FFN RMSNorm + Residual: x += rmsnorm(xb, w_post_ffn_norm)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_POST_FFN_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 1

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    inc     qword [rsp + 144]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 128], 0
    je      .submit

    ; --- 5. Final RMSNorm: x -> xb (add_residual = 0) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [rbx + LFM3_ST_FINAL_NORM_W]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; --- 6. Tied LM-head vk_q4_gemm_b1(0, xb -> logits, N=vocab_size, K=dim, batch=1) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     dword [rsp + 16 + PC_GEMM_W_OFF], 0
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     edx, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    mov     dword [rsp + 16 + PC_GEMM_BATCH], 1

    add     edx, 15
    shr     edx, 4
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    cmp     qword [rsp + 136], 0
    je      .do_argmax

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_TRANSFER_READ_BIT
    call    vk_emit_barrier

    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_SRC_OFF], rax
    mov     qword [rsp + 80 + VK_BUF_COPY_DST_OFF], 0
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_COPY_SIZE], rax

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    mov     rdx, [rbx + LFM3_ST_READBACK_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 80]
    call    vkCmdCopyBuffer wrt ..plt
    jmp     .submit

.do_argmax:
    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ; shared vk_argmax_raw.spv (12B PC: logits_off, vocab_size, batch=1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_ARG_LOGITS_OFF], eax
    mov     eax, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_ARG_VOCAB_SIZE], eax
    mov     dword [rsp + 16 + PC_ARG_BATCH], 1

    mov     edi, LPIPE_ARGMAX
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

.submit:
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err_fwd

    cmp     qword [rsp + 128], 0
    je      .ret_zero

    cmp     qword [rsp + 136], 0
    je      .ret_argmax

    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbx + LFM3_ST_READBACK_MAP]
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    shl     rcx, 2
    rep     movsb
.ret_zero:
    xor     eax, eax
    jmp     .ret

.ret_argmax:
    mov     rax, [rbx + LFM3_ST_READBACK_MAP]
    mov     eax, [rax]
    jmp     .ret

.err_fwd:
    mov     eax, 0xFFFFFFFF

.ret:
    add     rsp, 184
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; uint32 lfm3_vk_prefill_batch(const uint32 *tokens [rdi], uint64 count [rsi],
;                              uint64 start_pos [rdx], int compute_logits_last [ecx],
;                              int copy_logits_to_cpu [r8d])
; Processes count (1..64) tokens in one batched command buffer.
; Uses shared vk_q4_gemm_b8.spv (gz = (count+7)>>3, gx = (N+15)>>4),
; shared vk_swiglu.spv (vec4), shared vk_q4_gemm_b1.spv & vk_argmax_raw.spv.
; ============================================================================
lfm3_vk_prefill_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 200                    ; 6 pushes(48) + 200 + ret(8) = 256 (16B aligned)
    cld

    lea     rbx, [rel g_lfm3]
    lea     rbp, [rel g_ctx]

    test    rsi, rsi
    jz      .b_err
    cmp     rsi, LFM3_BATCH_MAX
    ja      .b_err
    mov     rax, [rbp + CTX_MAX_SEQ]
    cmp     rdx, rax
    jae     .b_err
    sub     rax, rdx
    cmp     rsi, rax
    ja      .b_err

    mov     [rsp + 112], rsi            ; count
    mov     [rsp + 120], rdx            ; start_pos
    mov     eax, ecx
    mov     [rsp + 128], rax            ; compute_logits_last
    mov     eax, r8d
    mov     [rsp + 136], rax            ; copy_logits_to_cpu

    mov     rax, rsi
    add     rax, 7
    shr     rax, 3
    mov     [rsp + 176], eax            ; gemm_gz = (count + 7) >> 3

    mov     eax, [rbp + CTX_Q_DIM]
    mov     ecx, [rbp + CTX_KV_DIM]
    lea     eax, [rax + rcx*2]
    add     eax, [rbp + CTX_N_HEADS]
    mov     [rsp + 172], eax            ; qkvg_dim

    ; Copy count * 4 bytes of token IDs -> tok_stage_map
    mov     r12, rdi
    mov     rdi, [rbx + LFM3_ST_TOK_STAGE_MAP]
    mov     rsi, r12
    mov     rcx, [rsp + 112]
    shl     rcx, 2
    rep     movsb

    ; --- 1. vkBeginCommandBuffer ---
    ZERO_MEM rsp + 80, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + 80 + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + 80 + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    lea     rsi, [rsp + 80]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .b_err

    ; --- 2. Upload token IDs: tok_stage_buf -> arena_buf + batch_tok_ids*4 ---
    mov     qword [rsp + 80 + VK_BUF_COPY_SRC_OFF], 0
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_TOK_IDS]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_DST_OFF], rax
    mov     rax, [rsp + 112]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_COPY_SIZE], rax

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_TOK_STAGE_BUF]
    mov     rdx, [rbx + LFM3_ST_ARENA_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 80]
    call    vkCmdCopyBuffer wrt ..plt

    mov     edi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ; --- 3. Bind Descriptor Set 0 once ---
    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], 0
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rbx + LFM3_ST_PIPE_LAYOUT]
    xor     ecx, ecx
    mov     r8d, 1
    lea     r9,  [rbx + LFM3_ST_DESC_SET]
    call    vkCmdBindDescriptorSets wrt ..plt

    ; --- 4. lfm3_embed_q4_batch: dispatch(dim/64, count, 1) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_TOK_IDS]
    mov     [rsp + 16 + PC_EMB_TOKEN_ID], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_EMB_DIM], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_EMB_ROW_STRIDE_W], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_EMB_DST_OFF], eax
    mov     dword [rsp + 16 + PC_EMB_W_WORD_OFF], 0
    mov     [rsp + 16 + PC_BEM_DST_STRIDE], edx

    shr     edx, 6                      ; dim / 64
    mov     ecx, [rsp + 112]            ; count
    mov     edi, LPIPE_EMBED_Q4_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d
    call    vk_barrier_compute

    ; --- 5. Layer Loop (l = 0 .. n_layers - 1) ---
    mov     qword [rsp + 144], 0
.b_layer_lp:
    mov     r12, [rsp + 144]
    cmp     r12, [rbp + CTX_N_LAYERS]
    jae     .b_layers_done

    mov     r14, r12
    shl     r14, 6
    add     r14, [rbx + LFM3_ST_LAYER_TBL_PTR]

    ; 5a. Pre-op RMSNorm batch: batch_x -> batch_xb (add_res=0)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     [rsp + 16 + PC_BRMS_SRC_STRIDE], eax
    mov     [rsp + 16 + PC_BRMS_DST_STRIDE], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM_BATCH
    lea     rsi, [rsp + 16]
    mov     edx, [rsp + 112]            ; count
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    mov     eax, [r14 + LDESC_TYPE]
    cmp     eax, LFM3_LAYER_CONV
    jne     .b_op_attn

    ; === Conv Layer Batch ===
    ; 1) shared vk_q4_gemm_b8: batch_xb -> batch_bcx (N=3*dim, K=dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_A]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_BCX]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    mov     [rsp + 16 + PC_GEMM_X_STRIDE], eax
    lea     edx, [rax + rax*2]          ; N = 3 * dim
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     [rsp + 16 + PC_GEMM_Y_STRIDE], edx
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_GEMM_BATCH], eax

    add     edx, 31
    shr     edx, 5
    mov     ecx, 1
    mov     r8d, [rsp + 176]            ; gz = (count + 7) >> 3
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_3d
    call    vk_barrier_compute

    ; 2) Short Conv batch: batch_bcx, conv_state[slot], w_op_b -> batch_op_out
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_BCX]
    mov     [rsp + 16 + PC_CONV_BCX_OFF], eax
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, [rbx + LFM3_ST_CONV_SLOT_FLOATS]
    add     eax, [rbx + LFM3_ST_OFF_CONV_STATE]
    mov     [rsp + 16 + PC_CONV_STATE_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_B]
    mov     [rsp + 16 + PC_CONV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_OP_OUT]
    mov     [rsp + 16 + PC_CONV_OUT_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_CONV_DIM], edx
    mov     [rsp + 16 + PC_BCONV_OUT_STRIDE], edx
    lea     eax, [rdx + rdx*2]
    mov     [rsp + 16 + PC_BCONV_BCX_STRIDE], eax
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_BCONV_B], eax

    shr     edx, 6                      ; dim / 64
    mov     edi, LPIPE_SHORT_CONV_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; 3) shared vk_q4_gemm_b8: batch_op_out -> batch_xb (N=dim, K=dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_C]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_OP_OUT]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     [rsp + 16 + PC_GEMM_K], edx
    mov     [rsp + 16 + PC_GEMM_X_STRIDE], edx
    mov     [rsp + 16 + PC_GEMM_Y_STRIDE], edx
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_GEMM_BATCH], eax

    add     edx, 31
    shr     edx, 5
    mov     ecx, 1
    mov     r8d, [rsp + 176]
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_3d
    call    vk_barrier_compute
    jmp     .b_post_op_norm

.b_op_attn:
    cmp     eax, LFM3_LAYER_SWA
    je      .b_swa_cfg
    mov     ecx, [rbx + LFM3_ST_FULL_KV_LAYER_W]
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, ecx
    mov     [rsp + 152], eax            ; k_cache_w_off
    shr     ecx, 1
    add     eax, ecx
    mov     [rsp + 156], eax            ; v_cache_w_off
    mov     eax, [rbp + CTX_MAX_SEQ]
    mov     [rsp + 160], eax            ; cache_len
    mov     dword [rsp + 164], 0        ; is_swa = 0
    mov     eax, [rbx + LFM3_ST_OFF_INV_FULL]
    mov     [rsp + 168], eax
    jmp     .b_attn_qkvg

.b_swa_cfg:
    mov     ecx, [rbx + LFM3_ST_SWA_KV_LAYER_W]
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, ecx
    add     eax, [rbx + LFM3_ST_SWA_KV_BASE_W]
    mov     [rsp + 152], eax
    shr     ecx, 1
    add     eax, ecx
    mov     [rsp + 156], eax
    mov     eax, [rbx + LFM3_ST_SLIDING_WIN]
    mov     [rsp + 160], eax
    mov     dword [rsp + 164], 1
    mov     eax, [rbx + LFM3_ST_OFF_INV_SWA]
    mov     [rsp + 168], eax

.b_attn_qkvg:
    ; 1) QKV+Gate shared vk_q4_gemm_b8: batch_xb -> batch_qkvg (N=qkvg_dim, K=dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_A]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_QKVG]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    mov     [rsp + 16 + PC_GEMM_X_STRIDE], eax
    mov     edx, [rsp + 172]            ; qkvg_dim
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     [rsp + 16 + PC_GEMM_Y_STRIDE], edx
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_GEMM_BATCH], eax

    add     edx, 31
    shr     edx, 5
    mov     ecx, 1
    mov     r8d, [rsp + 176]
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_3d
    call    vk_barrier_compute

    ; 2) lfm3_qk_norm_rope_kvq8_batch: dispatch(n_heads + n_kv_heads, count, 1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_QKVG]
    mov     [rsp + 16 + PC_QK_Q_OFF], eax
    add     eax, [rbp + CTX_Q_DIM]
    mov     [rsp + 16 + PC_QK_K_OFF], eax
    add     eax, [rbp + CTX_KV_DIM]
    mov     [rsp + 16 + PC_QK_V_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_B]
    mov     [rsp + 16 + PC_QK_W_Q_NORM], eax
    mov     eax, [r14 + LDESC_W_OP_C]
    mov     [rsp + 16 + PC_QK_W_K_NORM], eax
    mov     eax, [rsp + 168]
    mov     [rsp + 16 + PC_QK_INV_FREQ_OFF], eax
    mov     eax, [rsp + 152]
    mov     [rsp + 16 + PC_QK_K_CACHE_W_OFF], eax
    mov     eax, [rsp + 156]
    mov     [rsp + 16 + PC_QK_V_CACHE_W_OFF], eax
    mov     edx, [rbp + CTX_N_HEADS]
    mov     [rsp + 16 + PC_QK_N_HEADS], edx
    add     edx, [rbp + CTX_N_KV_HEADS] ; group_x
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_QK_HEAD_DIM], eax
    mov     eax, [rsp + 120]            ; start_pos
    mov     [rsp + 16 + PC_QK_POS], eax
    mov     eax, [rsp + 160]
    mov     [rsp + 16 + PC_QK_CACHE_LEN], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_QK_EPS], eax
    mov     eax, [rsp + 164]
    mov     [rsp + 16 + PC_QK_IS_SWA], eax
    mov     eax, [rsp + 172]            ; qkvg_dim
    mov     [rsp + 16 + PC_BQK_Q_STRIDE], eax
    mov     [rsp + 16 + PC_BQK_KV_STRIDE], eax

    mov     ecx, [rsp + 112]            ; group_y = count
    mov     edi, LPIPE_QK_NORM_ROPE_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d
    call    vk_barrier_compute

    ; 3) lfm3_gqa_attn_batch_q8: dispatch(n_heads, count, 1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_QKVG]
    mov     [rsp + 16 + PC_ATT_Q_OFF], eax
    mov     ecx, [rbp + CTX_Q_DIM]
    add     eax, ecx
    add     eax, [rbp + CTX_KV_DIM]
    add     eax, [rbp + CTX_KV_DIM]     ; gate_off = q + q_dim + 2*kv_dim
    mov     [rsp + 16 + PC_ATT_GATE_OFF], eax
    mov     eax, [rsp + 152]
    mov     [rsp + 16 + PC_ATT_K_CACHE_W_OFF], eax
    mov     eax, [rsp + 156]
    mov     [rsp + 16 + PC_ATT_V_CACHE_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_ATT_OUT]
    mov     [rsp + 16 + PC_ATT_OUT_OFF], eax
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_ATT_HEAD_DIM], eax
    mov     eax, [rsp + 160]
    mov     [rsp + 16 + PC_ATT_CACHE_LEN], eax
    mov     eax, [rsp + 120]            ; start_pos
    mov     [rsp + 16 + PC_ATT_POS], eax
    mov     eax, [rbx + LFM3_ST_GQA_RATIO]
    mov     [rsp + 16 + PC_ATT_GQA_RATIO], eax
    mov     eax, [rbx + LFM3_ST_ATT_SCALE]
    mov     [rsp + 16 + PC_ATT_SCALE], eax
    mov     eax, [rsp + 164]
    mov     [rsp + 16 + PC_ATT_IS_SWA], eax
    mov     eax, [rsp + 172]            ; qkvg_dim
    mov     [rsp + 16 + PC_BATT_Q_STRIDE], eax
    mov     [rsp + 16 + PC_BATT_GATE_STRIDE], eax
    mov     [rsp + 16 + PC_BATT_OUT_STRIDE], ecx ; q_dim

    mov     edx, [rbp + CTX_N_HEADS]
    mov     ecx, [rsp + 112]
    mov     edi, LPIPE_GQA_ATTN_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d
    call    vk_barrier_compute

    ; 4) O-proj shared vk_q4_gemm_b8: batch_att_out -> batch_xb (N=dim, K=q_dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_D]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_ATT_OUT]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     eax, [rbp + CTX_Q_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    mov     [rsp + 16 + PC_GEMM_X_STRIDE], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     [rsp + 16 + PC_GEMM_Y_STRIDE], edx
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_GEMM_BATCH], eax

    add     edx, 31
    shr     edx, 5
    mov     ecx, 1
    mov     r8d, [rsp + 176]
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_3d
    call    vk_barrier_compute

.b_post_op_norm:
    ; Sandwich Post-Op RMSNorm + Residual batch: batch_x += rmsnorm(batch_xb)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_POST_OP_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     [rsp + 16 + PC_BRMS_SRC_STRIDE], eax
    mov     [rsp + 16 + PC_BRMS_DST_STRIDE], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 1

    mov     edi, LPIPE_RMSNORM_BATCH
    lea     rsi, [rsp + 16]
    mov     edx, [rsp + 112]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; === FFN Batch ===
    ; 1) FFN RMSNorm batch: batch_x -> batch_xb
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_FFN_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     [rsp + 16 + PC_BRMS_SRC_STRIDE], eax
    mov     [rsp + 16 + PC_BRMS_DST_STRIDE], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM_BATCH
    lea     rsi, [rsp + 16]
    mov     edx, [rsp + 112]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; 2) Gate+Up shared vk_q4_gemm_b8: batch_xb -> batch_gate_up (N=2*hidden_dim, K=dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_FFN_GATE_UP]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_GATE_UP]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    mov     [rsp + 16 + PC_GEMM_X_STRIDE], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    add     edx, edx                    ; 2 * hidden_dim
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     [rsp + 16 + PC_GEMM_Y_STRIDE], edx
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_GEMM_BATCH], eax

    add     edx, 31
    shr     edx, 5
    mov     ecx, 1
    mov     r8d, [rsp + 176]
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_3d
    call    vk_barrier_compute

    ; 3) shared vk_swiglu(batch_gate_up, +hid, hid, stride=2*hid): dispatch(ceil(ceil(hid/4)/64), count, 1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_GATE_UP]
    mov     [rsp + 16 + PC_SWI_GATE_OFF], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    add     eax, edx
    mov     [rsp + 16 + PC_SWI_UP_OFF], eax
    mov     [rsp + 16 + PC_SWI_HIDDEN_DIM], edx
    lea     eax, [rdx + rdx]
    mov     [rsp + 16 + PC_SWI_STRIDE], eax

    add     edx, 3
    shr     edx, 2
    add     edx, 63
    shr     edx, 6
    mov     ecx, [rsp + 112]
    mov     edi, LPIPE_SWIGLU
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d
    call    vk_barrier_compute

    ; 4) Down shared vk_q4_gemm_b8: batch_gate_up -> batch_xb (N=dim, K=hidden_dim, x_stride=2*hidden_dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_FFN_DOWN]
    mov     [rsp + 16 + PC_GEMM_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_GATE_UP]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     eax, [rbp + CTX_HIDDEN_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    add     eax, eax
    mov     [rsp + 16 + PC_GEMM_X_STRIDE], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     [rsp + 16 + PC_GEMM_Y_STRIDE], edx
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_GEMM_BATCH], eax

    add     edx, 31
    shr     edx, 5
    mov     ecx, 1
    mov     r8d, [rsp + 176]
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_3d
    call    vk_barrier_compute

    ; 5) Sandwich Post-FFN RMSNorm + Residual batch: batch_x += rmsnorm(batch_xb)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_POST_FFN_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     [rsp + 16 + PC_BRMS_SRC_STRIDE], eax
    mov     [rsp + 16 + PC_BRMS_DST_STRIDE], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 1

    mov     edi, LPIPE_RMSNORM_BATCH
    lea     rsi, [rsp + 16]
    mov     edx, [rsp + 112]
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    inc     qword [rsp + 144]
    jmp     .b_layer_lp

.b_layers_done:
    cmp     qword [rsp + 128], 0
    je      .b_submit

    ; --- 6. Final RMSNorm on last token: batch_x + (count-1)*dim -> xb ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rsp + 112]
    dec     eax
    imul    eax, [rbp + CTX_DIM]
    add     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [rbx + LFM3_ST_FINAL_NORM_W]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe
    call    vk_barrier_compute

    ; --- 7. Tied LM-head vk_q4_gemm_b1: xb -> logits (N=vocab_size, K=dim, batch=1) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     dword [rsp + 16 + PC_GEMM_W_OFF], 0
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMM_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_GEMM_Y_OFF], eax
    mov     edx, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_GEMM_N], edx
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMM_K], eax
    mov     dword [rsp + 16 + PC_GEMM_BATCH], 1

    add     edx, 15
    shr     edx, 4
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    cmp     qword [rsp + 136], 0
    je      .b_do_argmax

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_TRANSFER_READ_BIT
    call    vk_emit_barrier

    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_SRC_OFF], rax
    mov     qword [rsp + 80 + VK_BUF_COPY_DST_OFF], 0
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_COPY_SIZE], rax

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    mov     rdx, [rbx + LFM3_ST_READBACK_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 80]
    call    vkCmdCopyBuffer wrt ..plt
    jmp     .b_submit

.b_do_argmax:
    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ; shared vk_argmax_raw.spv (12B PC: logits_off, vocab_size, batch=1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_ARG_LOGITS_OFF], eax
    mov     eax, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_ARG_VOCAB_SIZE], eax
    mov     dword [rsp + 16 + PC_ARG_BATCH], 1

    mov     edi, LPIPE_ARGMAX
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

.b_submit:
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .b_err

    cmp     qword [rsp + 128], 0
    je      .b_ret_zero
    cmp     qword [rsp + 136], 0
    je      .b_ret_argmax

    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbx + LFM3_ST_READBACK_MAP]
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    shl     rcx, 2
    rep     movsb
.b_ret_zero:
    xor     eax, eax
    jmp     .b_ret

.b_ret_argmax:
    mov     rax, [rbx + LFM3_ST_READBACK_MAP]
    mov     eax, [rax]
    jmp     .b_ret

.b_err:
    mov     eax, 0xFFFFFFFF

.b_ret:
    add     rsp, 200
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void lfm3_vk_free(void)
; Tears down pipelines, layout, descriptors, all 6 buffers (including XFER_BUF
; and XFER_MAP!), and delegates core Vulkan teardown to vkrt_free.
; ============================================================================
lfm3_vk_free:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes(16) + 8 + ret(8) = 32 (16B aligned)
    cld

    lea     rbx, [rel g_lfm3]
    mov     r12, [rbx + VKCTX_DEVICE]
    test    r12, r12
    jz      .free_rt

    mov     rdi, r12
    call    vkDeviceWaitIdle wrt ..plt

    lea     rdi, [rbx + LFM3_VKCTX]
    lea     rsi, [rbx + LFM3_ST_PIPELINES]
    mov     edx, LFM3_NUM_PIPELINES
    call    vkrt_destroy_pipelines

    mov     rsi, [rbx + LFM3_ST_PIPE_LAYOUT]
    test    rsi, rsi
    jz      .free_desc_pool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipelineLayout wrt ..plt
    mov     qword [rbx + LFM3_ST_PIPE_LAYOUT], 0

.free_desc_pool:
    mov     rsi, [rbx + LFM3_ST_DESC_POOL]
    test    rsi, rsi
    jz      .free_desc_layout
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorPool wrt ..plt
    mov     qword [rbx + LFM3_ST_DESC_POOL], 0
    mov     qword [rbx + LFM3_ST_DESC_SET], 0

.free_desc_layout:
    mov     rsi, [rbx + LFM3_ST_DESC_LAYOUT]
    test    rsi, rsi
    jz      .free_bufs
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorSetLayout wrt ..plt
    mov     qword [rbx + LFM3_ST_DESC_LAYOUT], 0

.free_bufs:
    ; Destroy all 6 buffers cleanly (fixing XFER_BUF/XFER_MAP leak)
    lea     rdi, [rbx + LFM3_VKCTX]
    lea     rsi, [rbx + LFM3_ST_KV_BUF]
    lea     rdx, [rbx + LFM3_ST_KV_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    lea     rdi, [rbx + LFM3_VKCTX]
    lea     rsi, [rbx + LFM3_ST_TOK_STAGE_BUF]
    lea     rdx, [rbx + LFM3_ST_TOK_STAGE_MEM]
    lea     rcx, [rbx + LFM3_ST_TOK_STAGE_MAP]
    call    vkrt_destroy_buffer

    lea     rdi, [rbx + LFM3_VKCTX]
    lea     rsi, [rbx + LFM3_ST_XFER_BUF]
    lea     rdx, [rbx + LFM3_ST_XFER_MEM]
    lea     rcx, [rbx + LFM3_ST_XFER_MAP]
    call    vkrt_destroy_buffer

    lea     rdi, [rbx + LFM3_VKCTX]
    lea     rsi, [rbx + LFM3_ST_READBACK_BUF]
    lea     rdx, [rbx + LFM3_ST_READBACK_MEM]
    lea     rcx, [rbx + LFM3_ST_READBACK_MAP]
    call    vkrt_destroy_buffer

    lea     rdi, [rbx + LFM3_VKCTX]
    lea     rsi, [rbx + LFM3_ST_ARENA_BUF]
    lea     rdx, [rbx + LFM3_ST_ARENA_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    lea     rdi, [rbx + LFM3_VKCTX]
    lea     rsi, [rbx + LFM3_ST_WEIGHTS_BUF]
    lea     rdx, [rbx + LFM3_ST_WEIGHTS_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

.free_rt:
    mov     qword [rbx + LFM3_ST_CMD_BUF], 0
    lea     rdi, [rbx + LFM3_VKCTX]
    call    vkrt_free

    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Read-only data: constants & 16 embedded SPIR-V shaders (4 shared + 12 LFM3)
; ============================================================================
section .rodata

align 16
lfm3_d_sign:    dq 0x8000000000000000, 0
lfm3_f_one:     dd 1.0

align 4
spv_embed_q4:
    incbin "lfm3_embed_q4.spv"
spv_embed_q4_end:

align 4
spv_rmsnorm:
    incbin "lfm3_rmsnorm.spv"
spv_rmsnorm_end:

align 4
spv_q4_gemv:
    incbin "vk_q4_gemm_b1.spv"
spv_q4_gemv_end:

align 4
spv_short_conv:
    incbin "lfm3_short_conv.spv"
spv_short_conv_end:

align 4
spv_qk_norm_rope_kvq8:
    incbin "lfm3_qk_norm_rope_kvq8.spv"
spv_qk_norm_rope_kvq8_end:

align 4
spv_gqa_attn_q8:
    incbin "lfm3_gqa_attn_q8.spv"
spv_gqa_attn_q8_end:

align 4
spv_swiglu:
    incbin "vk_swiglu.spv"
spv_swiglu_end:

align 4
spv_argmax:
    incbin "vk_argmax_raw.spv"
spv_argmax_end:

align 4
spv_gqa_splitk:
    incbin "lfm3_gqa_attn_splitk.spv"
spv_gqa_splitk_end:

align 4
spv_gqa_reduce:
    incbin "lfm3_gqa_reduce.spv"
spv_gqa_reduce_end:

align 4
spv_q4_gemm_batch:
    incbin "vk_q4_gemm_b8.spv"
spv_q4_gemm_batch_end:

align 4
spv_rmsnorm_batch:
    incbin "lfm3_rmsnorm_batch.spv"
spv_rmsnorm_batch_end:

align 4
spv_short_conv_batch:
    incbin "lfm3_short_conv_batch.spv"
spv_short_conv_batch_end:

align 4
spv_gqa_attn_batch:
    incbin "lfm3_gqa_attn_batch_q8.spv"
spv_gqa_attn_batch_end:

align 4
spv_embed_q4_batch:
    incbin "lfm3_embed_q4_batch.spv"
spv_embed_q4_batch_end:

align 4
spv_qk_norm_rope_batch:
    incbin "lfm3_qk_norm_rope_kvq8_batch.spv"
spv_qk_norm_rope_batch_end:

align 8
lfm3_spv_table:
    dq spv_embed_q4           - lfm3_spv_table, spv_embed_q4_end           - spv_embed_q4
    dq spv_rmsnorm            - lfm3_spv_table, spv_rmsnorm_end            - spv_rmsnorm
    dq spv_q4_gemv            - lfm3_spv_table, spv_q4_gemv_end            - spv_q4_gemv
    dq spv_short_conv         - lfm3_spv_table, spv_short_conv_end         - spv_short_conv
    dq spv_qk_norm_rope_kvq8  - lfm3_spv_table, spv_qk_norm_rope_kvq8_end  - spv_qk_norm_rope_kvq8
    dq spv_gqa_attn_q8        - lfm3_spv_table, spv_gqa_attn_q8_end        - spv_gqa_attn_q8
    dq spv_swiglu             - lfm3_spv_table, spv_swiglu_end             - spv_swiglu
    dq spv_argmax             - lfm3_spv_table, spv_argmax_end             - spv_argmax
    dq spv_gqa_splitk         - lfm3_spv_table, spv_gqa_splitk_end         - spv_gqa_splitk
    dq spv_gqa_reduce         - lfm3_spv_table, spv_gqa_reduce_end         - spv_gqa_reduce
    dq spv_q4_gemm_batch      - lfm3_spv_table, spv_q4_gemm_batch_end      - spv_q4_gemm_batch
    dq spv_rmsnorm_batch      - lfm3_spv_table, spv_rmsnorm_batch_end      - spv_rmsnorm_batch
    dq spv_short_conv_batch   - lfm3_spv_table, spv_short_conv_batch_end   - spv_short_conv_batch
    dq spv_gqa_attn_batch     - lfm3_spv_table, spv_gqa_attn_batch_end     - spv_gqa_attn_batch
    dq spv_embed_q4_batch     - lfm3_spv_table, spv_embed_q4_batch_end     - spv_embed_q4_batch
    dq spv_qk_norm_rope_batch - lfm3_spv_table, spv_qk_norm_rope_batch_end - spv_qk_norm_rope_batch

section .bss
alignb 64
g_ctx:  resb CTX_SIZE
alignb 64
g_lfm3: resb LFM3_ST_TOTAL_SIZE
