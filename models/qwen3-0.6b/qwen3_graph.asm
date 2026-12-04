; ============================================================================
; vulkan.asm — Pure x86-64 NASM Vulkan 1.3 Compute Engine for Qwen3 Inference
; Zero C, zero libc — shared Vulkan runtime via shared/vk_runtime.asm (vkrt_*)
;
; Exports:
;   int64  vk_engine_init(void)
;   uint32 vk_transformer_forward(uint32 token_id, uint64 pos,
;                                 int compute_logits, int copy_logits_to_cpu)
;   void   vk_engine_free(void)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "qwen3_constants.inc"
%include "vk_dispatch.inc"

extern g_ctx

; --- Shared Vulkan runtime (engine/vk/vk_runtime.asm) ---
extern vkrt_init
extern vkrt_free
extern vkrt_create_buffer
extern vkrt_create_mapped_buffer
extern vkrt_destroy_buffer
extern vkrt_alloc_cmd_bufs
extern vkrt_end_submit_reset
extern vkrt_upload_chunked
extern vkrt_barrier
extern vkrt_setup_compute_pipelines
extern eng_spv_vk_rmsnorm, eng_spv_vk_rmsnorm_size
extern eng_spv_vk_swiglu, eng_spv_vk_swiglu_size
extern eng_spv_vk_argmax_raw, eng_spv_vk_argmax_raw_size
extern vkrt_destroy_compute_resources

; --- Shared Vulkan dispatch helpers (engine/vk/vk_dispatch.asm) ---
extern eng_vk_disp_bind
extern eng_vk_cmd_begin
extern eng_vk_cmd_copy
extern eng_vk_dispatch
extern eng_vk_dispatch_3d_nobarrier
extern eng_vk_kv_xfer

global vk_engine_init
global vk_transformer_forward
global vk_engine_free
global qwen3_vk_kv_page_bytes
global qwen3_vk_export_kv
global qwen3_vk_import_kv

section .text

; ============================================================================
; int64 vk_engine_init(void)
; Initializes Vulkan 1.3 compute engine via vkrt_*, allocates & uploads
; weights/arena/inv_freq, creates descriptor set & 7 compute pipelines.
; Returns 0 on success, negative error code on failure.
; ============================================================================
vk_engine_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 264                    ; 6 pushes(48) + 264 + ret(8) = 320 (16B aligned)
    cld

    ; Clear g_vk state
    ZERO_MEM rel g_vk, VK_STATE_SIZE

    lea     rbx, [rel g_vk]
    lea     rbp, [rel g_ctx]

    ; --- 1. Validate model dimensions ---
    mov     rax, [rbp + CTX_DIM]
    test    rax, rax
    jz      .err_dim
    test    rax, 63
    jnz     .err_dim

    mov     rax, [rbp + CTX_Q_DIM]
    test    rax, rax
    jz      .err_dim
    test    rax, 63
    jnz     .err_dim

    mov     rax, [rbp + CTX_HIDDEN_DIM]
    test    rax, rax
    jz      .err_dim
    test    rax, 63
    jnz     .err_dim

    mov     rax, [rbp + CTX_HEAD_DIM]
    test    rax, rax
    jz      .err_dim
    cmp     rax, 128
    ja      .err_dim

    ; Precompute cached scalars: att_scale = 1.0f / sqrt(head_dim)
    cvtsi2ss xmm0, rax
    sqrtss  xmm0, xmm0
    movss   xmm1, [rel vk_f_one]
    divss   xmm1, xmm0
    movss   [rbx + VK_ST_ATT_SCALE], xmm1

    ; gqa_ratio = n_heads / n_kv_heads
    mov     rax, [rbp + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbp + CTX_N_KV_HEADS]
    mov     [rbx + VK_ST_GQA_RATIO], eax

    ; Row strides in 32-bit words: (K + (K >> scale_shift)) >> 2
    mov     ecx, [rbp + CTX_SCALE_SHIFT]
    mov     rax, [rbp + CTX_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx
    shr     rax, 2
    mov     [rbx + VK_ST_DIM_STRIDE_W], eax

    mov     rax, [rbp + CTX_Q_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx
    shr     rax, 2
    mov     [rbx + VK_ST_Q_STRIDE_W], eax

    mov     rax, [rbp + CTX_HIDDEN_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx
    shr     rax, 2
    mov     [rbx + VK_ST_HID_STRIDE_W], eax

    ; layer_kv_stride = kv_dim * max_seq (in floats, must fit uint32)
    mov     rax, [rbp + CTX_KV_DIM]
    imul    rax, [rbp + CTX_MAX_SEQ]
    mov     rdx, 0xFFFFFFFF
    cmp     rax, rdx
    ja      .err_bufs
    mov     [rbx + VK_ST_LAYER_KV_STRIDE], eax

    ; final_norm word offset relative to CTX_EMB_PTR
    mov     rax, [rbp + CTX_FINAL_NORM_PTR]
    sub     rax, [rbp + CTX_EMB_PTR]
    shr     rax, 2
    mov     [rbx + VK_ST_FINAL_NORM_W], eax

    ; --- 2. Initialize shared Vulkan runtime (Async Compute ACE + global_priority) ---
    lea     rdi, [rbx + VK_CTX]
    call    vkrt_init
    test    rax, rax
    js      .err_inst

    ; --- 3. Allocate primary command buffer ---
    lea     rdi, [rbx + VK_CTX]
    mov     esi, 1
    lea     rdx, [rbx + VK_ST_CMD_BUF]
    call    vkrt_alloc_cmd_bufs
    test    rax, rax
    js      .err_cmd

    ; --- 4. Compute GPU arena_buf layout (64B aligned, stored as float offsets) ---
    xor     r12, r12                    ; running byte offset

    ; x: dim * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_X], eax
    mov     rcx, [rbp + CTX_DIM]
    shl     rcx, 2
    add     r12, rcx
    ALIGN64 r12

    ; xb: dim * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_XB], eax
    add     r12, rcx
    ALIGN64 r12

    ; q, k, v: CONTIGUOUS for fused Q+K+V GEMV!
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_Q], eax
    mov     rcx, [rbp + CTX_Q_DIM]
    shl     rcx, 2
    add     r12, rcx

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_K], eax
    mov     rdx, [rbp + CTX_KV_DIM]
    shl     rdx, 2
    add     r12, rdx

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_V], eax
    add     r12, rdx
    ALIGN64 r12

    ; att_out: q_dim * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_ATT_OUT], eax
    add     r12, rcx
    ALIGN64 r12

    ; gate, up: CONTIGUOUS for fused Gate+Up GEMV!
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_GATE], eax
    mov     rcx, [rbp + CTX_HIDDEN_DIM]
    shl     rcx, 2
    add     r12, rcx

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_UP], eax
    add     r12, rcx
    ALIGN64 r12

    ; logits: vocab_size * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_LOGITS], eax
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    shl     rcx, 2
    add     r12, rcx
    ALIGN64 r12

    ; inv_freq: (head_dim / 2) * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_INV_FREQ], eax
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shl     rcx, 1                      ; (head_dim / 2) * 4
    add     r12, rcx
    ALIGN64 r12

    ; k_cache & v_cache: n_layers * kv_dim * max_seq * 4 each
    mov     r13, r12                    ; k_cache_byte_off (64-bit)
    mov     rcx, [rbp + CTX_KV_DIM]
    imul    rcx, [rbp + CTX_MAX_SEQ]    ; kv_dim * max_seq (floats/layer)
    mov     rdx, 0xFFFFFFFF
    cmp     rcx, rdx
    ja      .err_bufs
    imul    rcx, [rbp + CTX_N_LAYERS]   ; total KV floats per cache (k or v)
    mov     r14, rcx
    shl     r14, 2                      ; total KV bytes per cache
    add     r12, r14
    ALIGN64 r12
    mov     r15, r12                    ; v_cache_byte_off (64-bit)
    add     r12, r14
    ALIGN64 r12                         ; r12 = arena_size (64-bit)

    ; Validate v_cache end float offset: (v_cache_off_f32 + n_layers * kv_dim * max_seq) <= 0xFFFFFFFF
    mov     rax, r15
    shr     rax, 2
    add     rax, rcx
    cmp     rax, rdx
    ja      .err_bufs

    ; Validate arena_size > 0, (arena_size >> 2) <= 0xFFFFFFFF, arena_size <= maxStorageBufferRange
    test    r12, r12
    jz      .err_bufs
    mov     rax, r12
    shr     rax, 2
    cmp     rax, rdx
    ja      .err_bufs
    cmp     r12, [rbx + VK_CTX + VKCTX_MAX_SSBO_RANGE]
    ja      .err_bufs

    ; Store 32-bit k_cache / v_cache float offsets and 64-bit arena_size
    mov     rax, r13
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_K_CACHE], eax
    mov     rax, r15
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_V_CACHE], eax
    mov     [rbx + VK_ST_ARENA_SIZE], r12

    ; weights_size = CTX_MMAP_BASE + CTX_MMAP_SIZE - CTX_EMB_PTR
    mov     rax, [rbp + CTX_MMAP_BASE]
    add     rax, [rbp + CTX_MMAP_SIZE]
    cmp     rax, [rbp + CTX_EMB_PTR]
    jbe     .err_bufs                   ; weights_size <= 0
    sub     rax, [rbp + CTX_EMB_PTR]
    mov     rcx, rax
    shr     rcx, 2
    cmp     rcx, rdx                    ; (weights_size >> 2) <= 0xFFFFFFFF
    ja      .err_bufs
    cmp     rax, [rbx + VK_CTX + VKCTX_MAX_SSBO_RANGE]
    ja      .err_bufs
    mov     [rbx + VK_ST_WEIGHTS_SIZE], rax

    ; readback_size = max(64, vocab_size * 4)
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    shl     rax, 2
    cmp     rax, 64
    jae     .rb_sz_ok
    mov     eax, 64
.rb_sz_ok:
    test    rax, rax
    jz      .err_bufs
    cmp     rax, [rbx + VK_CTX + VKCTX_MAX_SSBO_RANGE]
    ja      .err_bufs
    mov     [rbx + VK_ST_READBACK_SIZE], rax

    ; --- 5. Create permanent GPU buffers (weights, arena, readback) ---
    lea     rdi, [rbx + VK_CTX]
    mov     rsi, [rbx + VK_ST_WEIGHTS_SIZE]
    mov     edx, VK_BUF_USAGE_WEIGHTS
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8,  [rbx + VK_ST_WEIGHTS_BUF]
    lea     r9,  [rbx + VK_ST_WEIGHTS_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .err_bufs

    lea     rdi, [rbx + VK_CTX]
    mov     rsi, [rbx + VK_ST_ARENA_SIZE]
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8,  [rbx + VK_ST_ARENA_BUF]
    lea     r9,  [rbx + VK_ST_ARENA_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .err_bufs

    lea     rdi, [rbx + VK_CTX]
    mov     rsi, [rbx + VK_ST_READBACK_SIZE]
    mov     edx, VK_BUF_USAGE_ARENA     ; STORAGE | TRANSFER_DST | TRANSFER_SRC (KV import/export)
    lea     rcx, [rbx + VK_ST_READBACK_BUF]
    lea     r8,  [rbx + VK_ST_READBACK_MEM]
    lea     r9,  [rbx + VK_ST_READBACK_MAP]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .err_bufs

    ; --- 6. Upload weights (64 MiB chunks with rep movsq) & inv_freq ---
    lea     rdi, [rbx + VK_CTX]
    mov     rsi, [rbx + VK_ST_CMD_BUF]
    mov     rdx, [rbx + VK_ST_WEIGHTS_BUF]
    xor     ecx, ecx                    ; dst_off = 0
    mov     r8,  [rbp + CTX_EMB_PTR]
    mov     r9,  [rbx + VK_ST_WEIGHTS_SIZE]
    call    vkrt_upload_chunked
    test    rax, rax
    js      .err_bufs

    ; Convert half_dim (<= 64) FP64 values in CTX_BUF_INV_FREQ -> FP32 on stack [rsp + 0..255]
    mov     rsi, [rbp + CTX_BUF_INV_FREQ]
    mov     rdi, rsp
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
    mov     r14, rcx
    shl     r14, 2                      ; half_dim * 4 bytes
    xor     eax, eax
.conv_inv_lp:
    cmp     rax, rcx
    jae     .conv_inv_done
    movsd   xmm0, [rsi + rax*8]
    cvtsd2ss xmm0, xmm0
    movss   [rdi + rax*4], xmm0
    inc     rax
    jmp     .conv_inv_lp
.conv_inv_done:
    lea     rdi, [rbx + VK_CTX]
    mov     rsi, [rbx + VK_ST_CMD_BUF]
    mov     rdx, [rbx + VK_ST_ARENA_BUF]
    mov     ecx, [rbx + VK_ST_OFF_INV_FREQ]
    shl     rcx, 2                      ; byte offset in arena_buf
    mov     r8,  rsp
    mov     r9,  r14
    call    vkrt_upload_chunked
    test    rax, rax
    js      .err_bufs

    ; --- 7-9. Setup Descriptors (3 SSBOs), Pipeline Layout (64B PC) & 7 Compute Pipelines ---
    mov     rax, [rbx + VK_ST_WEIGHTS_BUF]
    mov     [rsp + 16], rax
    mov     rax, [rbx + VK_ST_ARENA_BUF]
    mov     [rsp + 24], rax
    mov     rax, [rbx + VK_ST_READBACK_BUF]
    mov     [rsp + 32], rax

    mov     dword [rsp + 0], VK_NUM_PIPELINES
    lea     rax, [rbx + VK_ST_PIPELINES]
    mov     [rsp + 8], rax
    lea     rdi, [rbx + VK_CTX]
    lea     rsi, [rbx + VK_ST_DESC_LAYOUT]
    lea     rdx, [rsp + 16]
    mov     ecx, 3
    mov     r8d, VK_PUSH_CONST_SIZE
    lea     r9,  [rel spv_table]
    call    vkrt_setup_compute_pipelines
    test    rax, rax
    js      .err_pipe

    ; Bind shared dispatch state (eng_vk_dispatch* / eng_vk_cmd_begin)
    lea     rdi, [rbx + VK_CTX]
    mov     rsi, [rbx + VK_ST_PIPE_LAYOUT]
    lea     rdx, [rbx + VK_ST_DESC_SET]
    lea     rcx, [rbx + VK_ST_PIPELINES]
    call    eng_vk_disp_bind

    xor     eax, eax
    jmp     .ret

.err_dim:
    mov     r15, -1
    jmp     .ret_err
.err_inst:
    mov     r15, -2
    jmp     .fail_cleanup
.err_cmd:
    mov     r15, -6
    jmp     .fail_cleanup
.err_bufs:
    mov     r15, -7
    jmp     .fail_cleanup
.err_pipe:
    mov     r15, -9
.fail_cleanup:
    call    vk_engine_free
.ret_err:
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
; uint32 vk_transformer_forward(uint32 token_id [edi], uint64 pos [rsi],
;                               int compute_logits [edx], int copy_logits_to_cpu [ecx])
; Records the entire Qwen3 forward pass into 1 command buffer, submits & waits.
; Returns argmax token_id if compute_logits && !copy_logits_to_cpu, else 0.
; ============================================================================
vk_transformer_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 248                    ; 6 pushes(48) + 248 + ret(8) = 304 (16B aligned)
    cld

    ; Stack frame layout:
    ;   [rsp + 0..15]   = stack args for vkCmdBindDescriptorSets (0, NULL)
    ;   [rsp + 16..79]  = 64B push-constant buffer
    ;   [rsp + 80..111] = VkCommandBufferBeginInfo (32B) / VkBufferCopy (24B)
    ;   [rsp + 112]     = token_id (uint64)
    ;   [rsp + 120]     = pos (uint64)
    ;   [rsp + 128]     = compute_logits (uint64)
    ;   [rsp + 136]     = copy_logits_to_cpu (uint64)
    ;   [rsp + 144]     = layer_idx l (uint64)
    ;   [rsp + 152]     = w_in_norm (u32),  [rsp + 156] = w_q_norm (u32)
    ;   [rsp + 160]     = w_k_norm (u32),   [rsp + 164] = w_post_norm (u32)
    ;   [rsp + 168]     = w_q_proj (u32),   [rsp + 172] = w_o_proj (u32)
    ;   [rsp + 176]     = w_gate_proj (u32),[rsp + 180] = w_down_proj (u32)
    ;   [rsp + 184]     = k_cache_layer_off (u32)
    ;   [rsp + 188]     = v_cache_layer_off (u32)
    ;   [rsp + 192]     = dim_stride_bytes (u64)
    ;   [rsp + 200]     = q_stride_bytes (u64)

    mov     eax, edi
    mov     [rsp + 112], rax            ; token_id
    mov     [rsp + 120], rsi            ; pos
    mov     eax, edx
    mov     [rsp + 128], rax            ; compute_logits
    mov     eax, ecx
    mov     [rsp + 136], rax            ; copy_logits_to_cpu

    lea     rbx, [rel g_vk]
    lea     rbp, [rel g_ctx]

    ; Precompute byte row strides matching transformer.asm
    mov     ecx, [rbp + CTX_SCALE_SHIFT]
    mov     rax, [rbp + CTX_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx
    mov     [rsp + 192], rax            ; dim_stride_bytes

    mov     rax, [rbp + CTX_Q_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx
    mov     [rsp + 200], rax            ; q_stride_bytes

    ; --- 1-2. Begin command buffer (ONE_TIME_SUBMIT) & bind descriptor set 0 ---
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .err_fwd

    ; --- 3. dequant_embed(token_id -> x) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     dword [rsp + 16 + PC_DEQ_W_WORD_OFF], 0
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_DEQ_DST_OFF], eax
    mov     eax, [rsp + 112]            ; token_id
    mov     [rsp + 16 + PC_DEQ_TOKEN_ID], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_DEQ_DIM], eax
    mov     ecx, [rbx + VK_ST_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_DEQ_ROW_STRIDE_W], ecx
    mov     ecx, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_DEQ_FP16_SCALES], ecx

    mov     r8d, eax
    add     r8d, 63
    shr     r8d, 6                      ; (dim + 63) / 64
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_DEQUANT
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- 4. Transformer Layer Loop (l = 0 .. n_layers - 1) ---
    mov     qword [rsp + 144], 0
.layer_lp:
    mov     r12, [rsp + 144]            ; l
    cmp     r12, [rbp + CTX_N_LAYERS]
    jae     .layers_done

    ; Compute all 11 tensor word offsets relative to CTX_EMB_PTR (100% matching transformer.asm)
    mov     r15, [rbp + CTX_EMB_PTR]
    mov     rax, r12
    imul    rax, [rbp + CTX_LAYER_STRIDE]
    add     rax, [rbp + CTX_LAYERS_PTR]

    ; 1) in_norm
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 152], edx
    mov     rcx, [rbp + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; 2) q_norm
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 156], edx
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; 3) k_norm
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 160], edx
    add     rax, rcx

    ; 4) post_norm
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 164], edx
    mov     rcx, [rbp + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; 5) q_proj [q_dim, dim]
    mov     r13, [rsp + 192]            ; dim_stride_bytes
    ALIGN64 rax
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 168], edx            ; w_q_proj (contiguous with k_proj, v_proj)
    mov     rcx, [rbp + CTX_Q_DIM]
    imul    rcx, r13
    add     rax, rcx

    ; 6) k_proj [kv_dim, dim]
    ALIGN64 rax
    mov     rcx, [rbp + CTX_KV_DIM]
    imul    rcx, r13
    add     rax, rcx

    ; 7) v_proj [kv_dim, dim]
    ALIGN64 rax
    add     rax, rcx

    ; 8) o_proj [dim, q_dim]
    ALIGN64 rax
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 172], edx            ; w_o_proj
    mov     rcx, [rsp + 200]            ; q_stride_bytes
    imul    rcx, [rbp + CTX_DIM]
    add     rax, rcx

    ; 9) gate_proj [hidden_dim, dim]
    ALIGN64 rax
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 176], edx            ; w_gate_proj (contiguous with up_proj)
    mov     rcx, [rbp + CTX_HIDDEN_DIM]
    imul    rcx, r13
    add     rax, rcx

    ; 10) up_proj [hidden_dim, dim]
    ALIGN64 rax
    add     rax, rcx

    ; 11) down_proj [dim, hidden_dim]
    ALIGN64 rax
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 180], edx            ; w_down_proj

    ; Per-layer KV cache float offsets
    mov     eax, [rbx + VK_ST_LAYER_KV_STRIDE]
    imul    eax, r12d
    mov     ecx, [rbx + VK_ST_OFF_K_CACHE]
    add     ecx, eax
    mov     [rsp + 184], ecx            ; k_cache_layer_off
    mov     ecx, [rbx + VK_ST_OFF_V_CACHE]
    add     ecx, eax
    mov     [rsp + 188], ecx            ; v_cache_layer_off

    ; --- Dispatch 4.1: rmsnorm(in_norm: x -> xb) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [rsp + 152]            ; w_in_norm
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     dword [rsp + 16 + PC_RMS_BATCH], 1
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax

    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_RMSNORM
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r8d, 1
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- Dispatch 4.2: q8_gemv(Q+K+V fused: xb -> q|k|v) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rsp + 168]            ; w_q_proj
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_Q]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_Q_DIM]
    mov     eax, [rbp + CTX_KV_DIM]
    lea     edx, [rdx + rax*2]          ; M = q_dim + 2 * kv_dim
    mov     [rsp + 16 + PC_GEMV_M], edx
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     eax, [rbx + VK_ST_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     eax, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_GEMV_FP16_SCALES], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    lea     r8d, [rdx + 3]
    shr     r8d, 2                      ; (M + 3) / 4
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_Q8_GEMV
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- Dispatch 4.3: qk_norm_rope_kv ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_Q]
    mov     [rsp + 16 + PC_QK_Q_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_K]
    mov     [rsp + 16 + PC_QK_K_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_V]
    mov     [rsp + 16 + PC_QK_V_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_INV_FREQ]
    mov     [rsp + 16 + PC_QK_INV_FREQ_OFF], eax
    mov     eax, [rsp + 184]
    mov     [rsp + 16 + PC_QK_K_CACHE_OFF], eax
    mov     eax, [rsp + 188]
    mov     [rsp + 16 + PC_QK_V_CACHE_OFF], eax
    mov     eax, [rsp + 156]            ; w_q_norm
    mov     [rsp + 16 + PC_QK_Q_NORM_W], eax
    mov     eax, [rsp + 160]            ; w_k_norm
    mov     [rsp + 16 + PC_QK_K_NORM_W], eax
    mov     edx, [rbp + CTX_N_HEADS]
    mov     [rsp + 16 + PC_QK_N_HEADS], edx
    add     edx, [rbp + CTX_N_KV_HEADS] ; gx = n_heads + n_kv_heads
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_QK_HEAD_DIM], eax
    mov     eax, [rsp + 120]            ; pos
    mov     [rsp + 16 + PC_QK_POS], eax
    mov     eax, [rbp + CTX_MAX_SEQ]
    mov     [rsp + 16 + PC_QK_MAX_SEQ], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_QK_EPS], eax

    mov     r8d, edx                    ; gx = n_heads + n_kv_heads
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_QK_ROPE_KV
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- Dispatch 4.4: gqa_attn ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_Q]
    mov     [rsp + 16 + PC_ATT_Q_OFF], eax
    mov     eax, [rsp + 184]
    mov     [rsp + 16 + PC_ATT_K_CACHE_OFF], eax
    mov     eax, [rsp + 188]
    mov     [rsp + 16 + PC_ATT_V_CACHE_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_ATT_OUT]
    mov     [rsp + 16 + PC_ATT_OUT_OFF], eax
    mov     edx, [rbp + CTX_N_HEADS]    ; gx = n_heads
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_ATT_HEAD_DIM], eax
    mov     eax, [rsp + 120]            ; pos
    mov     [rsp + 16 + PC_ATT_POS], eax
    mov     eax, [rbp + CTX_MAX_SEQ]
    mov     [rsp + 16 + PC_ATT_MAX_SEQ], eax
    mov     eax, [rbx + VK_ST_ATT_SCALE]
    mov     [rsp + 16 + PC_ATT_SCALE], eax
    mov     eax, [rbx + VK_ST_GQA_RATIO]
    mov     [rsp + 16 + PC_ATT_GQA_RATIO], eax

    mov     r8d, edx                    ; gx = n_heads
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_GQA_ATTN
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- Dispatch 4.5: q8_gemv(O-proj, add_residual=1: att_out -> x += ...) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rsp + 172]            ; w_o_proj
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_ATT_OUT]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_M], edx
    mov     eax, [rbp + CTX_Q_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     eax, [rbx + VK_ST_Q_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     eax, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_GEMV_FP16_SCALES], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 1

    lea     r8d, [rdx + 3]
    shr     r8d, 2                      ; (dim + 3) / 4
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_Q8_GEMV
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- Dispatch 4.6: rmsnorm(post_norm: x -> xb) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [rsp + 164]            ; w_post_norm
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     dword [rsp + 16 + PC_RMS_BATCH], 1
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax

    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_RMSNORM
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r8d, 1
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- Dispatch 4.7: q8_gemv(Gate+Up fused: xb -> gate|up) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rsp + 176]            ; w_gate_proj
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_GATE]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    add     edx, edx                    ; M = 2 * hidden_dim
    mov     [rsp + 16 + PC_GEMV_M], edx
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     eax, [rbx + VK_ST_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     eax, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_GEMV_FP16_SCALES], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    lea     r8d, [rdx + 3]
    shr     r8d, 2                      ; (2*hidden_dim + 3) / 4
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_Q8_GEMV
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- Dispatch 4.8: shared vk_swiglu(gate, up -> gate), vec4 (16B PC) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_GATE]
    mov     [rsp + 16 + PC_SWI_GATE_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_UP]
    mov     [rsp + 16 + PC_SWI_UP_OFF], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    mov     [rsp + 16 + PC_SWI_HIDDEN_DIM], edx
    mov     [rsp + 16 + PC_SWI_STRIDE], edx

    lea     r8d, [rdx + 3]
    shr     r8d, 2                      ; (hidden_dim + 3) >> 2
    add     r8d, 63
    shr     r8d, 6                      ; (((hidden_dim + 3) >> 2) + 63) >> 6
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_SWIGLU
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- Dispatch 4.9: q8_gemv(Down-proj, add_residual=1: gate -> x += ...) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rsp + 180]            ; w_down_proj
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_GATE]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_M], edx
    mov     eax, [rbp + CTX_HIDDEN_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     eax, [rbx + VK_ST_HID_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     eax, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_GEMV_FP16_SCALES], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 1

    lea     r8d, [rdx + 3]
    shr     r8d, 2                      ; (dim + 3) / 4
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_Q8_GEMV
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r9d, 1
    call    eng_vk_dispatch

    inc     qword [rsp + 144]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 128], 0        ; compute_logits == 0?
    je      .submit

    ; --- 5. Final RMSNorm (x -> x, in-place) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [rbx + VK_ST_FINAL_NORM_W]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     dword [rsp + 16 + PC_RMS_BATCH], 1
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax

    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_RMSNORM
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r8d, 1
    mov     r9d, 1
    call    eng_vk_dispatch

    ; --- 6. Tied LM-head GEMV (emb_ptr @ x -> logits) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     dword [rsp + 16 + PC_GEMV_W_WORD_OFF], 0
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_GEMV_M], edx
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     eax, [rbx + VK_ST_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     eax, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_GEMV_FP16_SCALES], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    lea     r8d, [rdx + 3]
    shr     r8d, 2                      ; (vocab_size + 3) / 4
    mov     dword [rsp + 0], 1          ; gz = 1
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_Q8_GEMV
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r9d, 1
    call    eng_vk_dispatch_3d_nobarrier

    cmp     qword [rsp + 136], 0        ; copy_logits_to_cpu != 0?
    je      .do_argmax

    ; Copy logits from arena_buf -> readback_buf
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     rsi, [rbx + VK_ST_ARENA_BUF]
    mov     edx, [rbx + VK_ST_OFF_LOGITS]
    shl     rdx, 2
    mov     rcx, [rbx + VK_ST_READBACK_BUF]
    xor     r8d, r8d
    mov     r9,  [rbp + CTX_VOCAB_SIZE]
    shl     r9,  2
    call    eng_vk_cmd_copy
    jmp     .submit

.do_argmax:
    ; Barrier SHADER_WRITE -> SHADER_READ, then dispatch shared vk_argmax_raw -> readback_buf[0]
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_READ_BIT
    call    vkrt_barrier

    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_ARG_LOGITS_OFF], eax
    mov     eax, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_ARG_VOCAB_SIZE], eax
    mov     dword [rsp + 16 + PC_ARG_BATCH], 1

    mov     dword [rsp + 0], 1          ; gz = 1
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPE_ARGMAX
    lea     rdx, [rsp + 16]
    mov     ecx, VK_PUSH_CONST_SIZE
    mov     r8d, 1
    mov     r9d, 1
    call    eng_vk_dispatch_3d_nobarrier

.submit:
    ; --- 7. End command buffer, submit, wait, reset ---
    lea     rdi, [rbx + VK_CTX]
    mov     rsi, [rbx + VK_ST_CMD_BUF]
    call    vkrt_end_submit_reset
    test    rax, rax
    js      .err_fwd

    ; --- 8. Readback / return ---
    cmp     qword [rsp + 128], 0        ; compute_logits == 0 -> return 0
    je      .ret_zero

    cmp     qword [rsp + 136], 0        ; copy_logits_to_cpu != 0?
    je      .ret_argmax

    ; Copy vocab_size * 4 bytes from readback_mapped -> [g_ctx + CTX_BUF_LOGITS]
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbx + VK_ST_READBACK_MAP]
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    shl     rcx, 2
    rep     movsb
.ret_zero:
    xor     eax, eax
    jmp     .ret

.ret_argmax:
    mov     rax, [rbx + VK_ST_READBACK_MAP]
    mov     eax, [rax]                  ; uint32 winning token_id
    cmp     eax, 0xFFFFFFFF             ; sanitize NaN-argmax sentinel -> 0
    jne     .ret
    xor     eax, eax
    jmp     .ret

.err_fwd:
    mov     eax, 0xFFFFFFFF             ; error sentinel (-1)

.ret:
    add     rsp, 248
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void vk_engine_free(void)
; Waits for device idle and destroys/frees all Vulkan objects in reverse order.
; ============================================================================
vk_engine_free:
    push    rbx
    sub     rsp, 16                     ; 1 push(8) + 16 + ret(8) = 32 (16B aligned)
    cld

    lea     rbx, [rel g_vk]
    cmp     qword [rbx + VK_CTX + VKCTX_DEVICE], 0
    je      .free_ctx

    lea     rdi, [rbx + VK_CTX]
    lea     rsi, [rbx + VK_ST_PIPELINES]
    mov     edx, VK_NUM_PIPELINES
    lea     rcx, [rbx + VK_ST_DESC_LAYOUT]
    call    vkrt_destroy_compute_resources
    lea     rdi, [rbx + VK_CTX]
    lea     rsi, [rbx + VK_ST_READBACK_BUF]
    lea     rdx, [rbx + VK_ST_READBACK_MEM]
    lea     rcx, [rbx + VK_ST_READBACK_MAP]
    call    vkrt_destroy_buffer

    lea     rdi, [rbx + VK_CTX]
    lea     rsi, [rbx + VK_ST_ARENA_BUF]
    lea     rdx, [rbx + VK_ST_ARENA_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    lea     rdi, [rbx + VK_CTX]
    lea     rsi, [rbx + VK_ST_WEIGHTS_BUF]
    lea     rdx, [rbx + VK_ST_WEIGHTS_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

.free_ctx:
    lea     rdi, [rbx + VK_CTX]
    call    vkrt_free

    ZERO_MEM rel g_vk, VK_STATE_SIZE

    add     rsp, 16
    pop     rbx
    ret


; ============================================================================
; uint64 qwen3_vk_kv_page_bytes(uint32 n_toks [edi])
; Returns total bytes for K + V across all layers for n_toks tokens:
;   2 * n_layers * kv_dim * 4 * n_toks  (= n_toks * n_layers * kv_dim * 8)
; ============================================================================
qwen3_vk_kv_page_bytes:
    mov     eax, edi                    ; zero-extended uint64 n_toks
    lea     rcx, [rel g_ctx]
    imul    rax, [rcx + CTX_N_LAYERS]
    imul    rax, [rcx + CTX_KV_DIM]
    shl     rax, 3                      ; * 2 (K + V) * 4 (FP32)
    ret

; ============================================================================
; int64 qwen3_vk_export_kv(uint32 seq_id [edi], uint32 pos_start [esi],
;                          uint32 n_toks [edx], void *ram_ptr [rcx])
; int64 qwen3_vk_import_kv(uint32 seq_id [edi], uint32 pos_start [esi],
;                          uint32 n_toks [edx], const void *ram_ptr [rcx])
; Transfers head-major FP32 K-cache and V-cache ([n_layers][n_kv_heads][max_seq][head_dim])
; in VK_ST_ARENA_BUF via two eng_vk_kv_xfer calls (flattening n_layers * n_kv_heads slices).
; Returns 0 on success, -1 on error.
; ============================================================================
qwen3_vk_export_kv:
    xor     r8d, r8d                    ; is_import = 0 (VRAM -> RAM)
    jmp     qwen3_vk_kv_xfer_common

qwen3_vk_import_kv:
    mov     r8d, 1                      ; is_import = 1 (RAM -> VRAM)

qwen3_vk_kv_xfer_common:
    test    edx, edx
    jz      .qkv_ok_fast                ; n_toks == 0 -> no-op success
    test    edi, edi
    jnz     .qkv_err_fast               ; single-slot model: seq_id must be 0
    test    rcx, rcx
    jz      .qkv_err_fast               ; NULL ram_ptr

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; 6 pushes(48) + 88 + ret(8) = 144 (16B aligned)
    ;   [rsp +  0..79] : EngKvGeom (80 bytes)
    ;   [rsp + 80..83] : uint32 is_import
    sub     rsp, 88

    lea     rbx, [rel g_vk]
    lea     rbp, [rel g_ctx]
    mov     r12d, esi                   ; pos_start (zero-extended)
    mov     r13d, edx                   ; n_toks    (zero-extended)
    mov     r14, rcx                    ; ram_ptr
    mov     [rsp + 80], r8d             ; is_import

    ; Validate initialized Vulkan handles and bounds (pos_start + n_toks <= max_seq)
    cmp     qword [rbx + VK_ST_ARENA_BUF], 0
    je      .qkv_err
    cmp     qword [rbx + VK_ST_READBACK_BUF], 0
    je      .qkv_err
    cmp     qword [rbx + VK_ST_READBACK_MAP], 0
    je      .qkv_err
    cmp     qword [rbx + VK_ST_CMD_BUF], 0
    je      .qkv_err
    lea     rax, [r12 + r13]
    cmp     rax, [rbp + CTX_MAX_SEQ]
    ja      .qkv_err

    ; Populate shared EngKvGeom (head-major: flatten n_layers * n_kv_heads slices)
    lea     rax, [rbx + VK_CTX]
    mov     [rsp + EKV_VKRT_PTR], rax
    mov     rax, [rbx + VK_ST_ARENA_BUF]
    mov     [rsp + EKV_KV_BUF], rax
    mov     rax, [rbx + VK_ST_READBACK_BUF]
    mov     [rsp + EKV_XFER_BUF], rax
    mov     rax, [rbx + VK_ST_READBACK_MAP]
    mov     [rsp + EKV_XFER_PTR], rax
    mov     rax, [rbx + VK_ST_READBACK_SIZE]
    mov     [rsp + EKV_XFER_CAP], rax
    mov     rax, [rbx + VK_ST_CMD_BUF]
    mov     [rsp + EKV_CMD_BUF], rax

    mov     rax, [rbp + CTX_N_LAYERS]
    imul    rax, [rbp + CTX_N_KV_HEADS]
    mov     [rsp + EKV_N_LAYERS], eax           ; n_layers * n_kv_heads
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shl     rcx, 2                              ; head_dim * 4 bytes/tok/slice
    mov     [rsp + EKV_TOK_STRIDE_B], ecx
    mov     qword [rsp + EKV_SEQ_STRIDE_B], 0   ; single-slot (seq_id == 0)
    imul    rcx, [rbp + CTX_MAX_SEQ]            ; max_seq * head_dim * 4 bytes/slice
    mov     [rsp + EKV_LAYER_STRIDE_B], rcx

    ; half_bytes = n_toks * n_layers * kv_dim * 4
    mov     r15, r13
    imul    r15, [rbp + CTX_N_LAYERS]
    imul    r15, [rbp + CTX_KV_DIM]
    shl     r15, 2

    ; --- Pass 1: K-cache (base = VK_ST_OFF_K_CACHE * 4, ram = ram_ptr) ---
    mov     eax, [rbx + VK_ST_OFF_K_CACHE]
    shl     rax, 2
    mov     [rsp + EKV_BASE_OFF_B], rax

    mov     rdi, rsp
    xor     esi, esi                            ; seq_id = 0
    mov     edx, r12d                           ; pos_start
    mov     ecx, r13d                           ; n_toks
    mov     r8, r14                             ; ram_ptr
    mov     r9d, [rsp + 80]                     ; is_import
    call    eng_vk_kv_xfer
    test    rax, rax
    js      .qkv_err

    ; --- Pass 2: V-cache (base = VK_ST_OFF_V_CACHE * 4, ram = ram_ptr + half_bytes) ---
    mov     eax, [rbx + VK_ST_OFF_V_CACHE]
    shl     rax, 2
    mov     [rsp + EKV_BASE_OFF_B], rax

    mov     rdi, rsp
    xor     esi, esi                            ; seq_id = 0
    mov     edx, r12d                           ; pos_start
    mov     ecx, r13d                           ; n_toks
    lea     r8, [r14 + r15]                     ; ram_ptr + half_bytes
    mov     r9d, [rsp + 80]                     ; is_import
    call    eng_vk_kv_xfer
    test    rax, rax
    js      .qkv_err

    xor     eax, eax
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.qkv_err:
    mov     rax, -1
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.qkv_ok_fast:
    xor     eax, eax
    ret
.qkv_err_fast:
    mov     rax, -1
    ret

; ============================================================================
; Read-only data: scalar constants & 7 embedded SPIR-V shaders (4B aligned)
;   5 Qwen3 Q8_0/FP32 shaders + 2 shared Polaris 10 shaders (vk_swiglu, vk_argmax_raw)
; ============================================================================
section .rodata

align 4
vk_f_one:       dd 1.0

align 4
spv_dequant_embed:
    incbin "qwen3_dequant_embed.spv"
spv_dequant_embed_end:

align 4
spv_q8_gemv:
    incbin "qwen3_q8_gemv.spv"
spv_q8_gemv_end:

align 4
spv_qk_norm_rope_kv:
    incbin "qwen3_qk_norm_rope_kv.spv"
spv_qk_norm_rope_kv_end:

align 4
spv_gqa_attn:
    incbin "qwen3_gqa_attn.spv"
spv_gqa_attn_end:

align 8
spv_table:
    dq spv_dequant_embed,     spv_dequant_embed_end   - spv_dequant_embed
    dq eng_spv_vk_rmsnorm,    eng_spv_vk_rmsnorm_size
    dq spv_q8_gemv,           spv_q8_gemv_end         - spv_q8_gemv
    dq spv_qk_norm_rope_kv,   spv_qk_norm_rope_kv_end - spv_qk_norm_rope_kv
    dq spv_gqa_attn,          spv_gqa_attn_end        - spv_gqa_attn
    dq eng_spv_vk_swiglu,     eng_spv_vk_swiglu_size
    dq eng_spv_vk_argmax_raw, eng_spv_vk_argmax_raw_size

; ============================================================================
; Uninitialized persistent engine state (.bss)
; ============================================================================
section .bss
alignb 64
g_vk:   resb VK_STATE_SIZE
