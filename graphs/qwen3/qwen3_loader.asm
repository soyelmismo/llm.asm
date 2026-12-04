; ============================================================================
; qwen3_loader.asm — Minimal Qwen3 .asmbin Model Loader & Validator (Vulkan)
;
; Extracted cleanly from transformer.asm: mmap, header validation, arena &
; RoPE inv_freq initialization only (zero CPU matmul/threads/forward code).
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_munmap
extern init_rope_freqs

section .text

global g_ctx
global g_model_err
global model_init
global model_free

; Helper macro: align reg up to 64 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8          ; 6 pushes (48) + 152 + 8(ret) = 208 (16B aligned)

    lea     rbx, [rel g_ctx]
    mov     r12, rsi                    ; max_seq_override

    ; Open .asmbin read-only
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     r13, rax                    ; fd

    ; fstat to get file size
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]   ; file size

    ; mmap entire .asmbin read-only
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base

    ; Close fd (mmap keeps mapping alive)
    mov     rdi, r13
    call    sys_close

    test    r15, r15
    js      .err_mmap

    ; The whole fixed header must be there before any field is read
    lea     rax, [rel me_short]
    cmp     r14, ASMBIN_HEADER_BYTES
    jb      .err_shape

    ; Verify header magic and version (v1 fp32 scales or v2 fp16 scales)
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_hdr
    mov     eax, [r15 + HDR_VERSION]
    cmp     eax, ASMBIN_VERSION
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V2
    jne     .err_bad_hdr
.ver_ok:
    ; Shape / layout checks
    mov     rdi, r15
    mov     rsi, r14
    call    model_check
    test    rax, rax
    jnz     .err_shape
    mov     eax, [r15 + HDR_VERSION]
    xor     ecx, ecx
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    setnz   cl
    cmp     eax, ASMBIN_VERSION_V2
    jb      .store_scale_mode
    mov     ecx, 1
.store_scale_mode:
    mov     [rbx + CTX_FP16_SCALES], ecx
    mov     edx, 3
    add     edx, ecx                    ; 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    mov     [rbx + CTX_SCALE_SHIFT], edx
    mov     edi, ecx

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14

    ; Load scalar dimensions from header
    mov     eax, [r15 + HDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + HDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + HDR_N_LAYERS]
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + HDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + HDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + HDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax

    ; q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    mov     eax, [r15 + HDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax
    mov     eax, [r15 + HDR_MAX_SEQ_LEN]
    test    r12, r12
    jz      .use_hdr_seq
    cmp     r12, rax
    ja      .use_hdr_seq
    mov     rax, r12
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

    mov     rax, [r15 + HDR_LAYER_STRIDE]
    mov     [rbx + CTX_LAYER_STRIDE], rax
    mov     eax, [r15 + HDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax
    mov     eax, [r15 + HDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + HDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + HDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + HDR_ROPE_THETA]
    mov     [rbx + CTX_ROPE_THETA], eax

    ; Resolve pointers into mmap'd .asmbin
    mov     rax, [r15 + HDR_OFF_TOKENIZER]
    add     rax, r15                    ; tok_base
    mov     rcx, [rax + TOKH_OFF_B2T]
    add     rcx, rax
    mov     [rbx + CTX_B2T_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_OFFSETS]
    add     rcx, rax
    mov     [rbx + CTX_TOK_OFFS_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_BYTES]
    add     rcx, rax
    mov     [rbx + CTX_TOK_BYTES_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_HT]
    add     rcx, rax
    mov     [rbx + CTX_HT_PTR], rcx

    mov     rax, [r15 + HDR_OFF_EMBED]
    add     rax, r15
    mov     [rbx + CTX_EMB_PTR], rax
    mov     rax, [r15 + HDR_OFF_LAYERS]
    add     rax, r15
    mov     [rbx + CTX_LAYERS_PTR], rax
    mov     rax, [r15 + HDR_OFF_FINAL_NORM]
    add     rax, r15
    mov     [rbx + CTX_FINAL_NORM_PTR], rax

    ; Compute single anonymous mmap arena size for all activation buffers + KV cache
    ; No sum or product below can wrap: model_check bounds dim, hidden_dim, q_dim
    ; and kv_dim by MODEL_MAX_K (2^14) and n_layers by 255, and vocab_size and
    ; max_seq are 32-bit, so the largest term (one KV cache) is below 2^56 bytes.
    ; An arena the machine cannot provide fails in sys_mmap_anon (-4).
    ; First pass: compute exact aligned offsets (stored temporarily as relative offsets!)
    xor     rbp, rbp                    ; running offset = 0

    %macro ALLOC_BUF 2
        ALIGN64 rbp
        mov     [rbx + %1], rbp
        add     rbp, %2
    %endmacro

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2                      ; dim * 4
    ALLOC_BUF CTX_BUF_X, rax
    ALLOC_BUF CTX_BUF_XB, rax

    ; Place buf_q, buf_k, buf_v CONTIGUOUSLY so Q+K+V execute in ONE fused matmul!
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_Q, rax
    mov     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2                      ; kv_dim * 4
    ALLOC_BUF CTX_BUF_K, rax
    ALLOC_BUF CTX_BUF_V, rax

    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_ATT_OUT, rax

    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2                      ; n_heads * max_seq * 4 (private per-head scores)
    ALLOC_BUF CTX_BUF_ATT_SCR, rax

    ; Place buf_gate and buf_up CONTIGUOUSLY so gate+up execute in ONE fused matmul!
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2                      ; hidden_dim * 4
    ALLOC_BUF CTX_BUF_GATE, rax
    ALLOC_BUF CTX_BUF_UP, rax

    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; vocab_size * 4
    ALLOC_BUF CTX_BUF_LOGITS, rax
    ALLOC_BUF CTX_BUF_PROBS, rax

    ; Activation Q8_0 buffers (max K = max(dim, q_dim, hidden_dim) <= hidden_dim + 4096)
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    cmp     rax, [rbx + CTX_Q_DIM]
    jae     .kmax_ok
    mov     rax, [rbx + CTX_Q_DIM]
.kmax_ok:
    ALLOC_BUF CTX_BUF_XQ, rax           ; max_K int8
    mov     rcx, rax
    shr     rcx, 3                      ; (max_K / 32) * 4
    ALLOC_BUF CTX_BUF_XS, rcx

    ; RoPE buffers: inv_freq (head_dim/2 * 8), cos (head_dim/2 * 4), sin (head_dim/2 * 4)
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; (head_dim/2) * 8 = head_dim * 4
    ALLOC_BUF CTX_BUF_INV_FREQ, rax
    shr     rax, 1                      ; (head_dim/2) * 4
    ALLOC_BUF CTX_BUF_COS, rax
    ALLOC_BUF CTX_BUF_SIN, rax

    ; Prompt & gen token buffers
    ALLOC_BUF CTX_BUF_PROMPT, MAX_PROMPT_TOKENS * 4
    ALLOC_BUF CTX_BUF_GEN,    MAX_GEN_TOKENS * 4

    ; KV-cache: each is n_layers * max_seq * kv_dim * 4 bytes
    mov     rax, [rbx + CTX_N_LAYERS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_K_CACHE, rax
    ALLOC_BUF CTX_BUF_V_CACHE, rax

    ALIGN64 rbp
    mov     [rbx + CTX_ARENA_SIZE], rbp

    ; Allocate arena via anonymous mmap
    mov     rdi, rbp
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    ; Relocate all 20 CTX_BUF_* offsets -> absolute pointers
    lea     rcx, [rbx + CTX_BUF_X]
    mov     edx, 20
.reloc_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp

    ; Precompute exact FP64 RoPE inverse frequencies
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
    mov     rsi, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

    xor     eax, eax                    ; success!
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     qword [rbx + CTX_MMAP_BASE], 0
    mov     qword [rbx + CTX_MMAP_SIZE], 0
    mov     rax, -4
    jmp     .ret
.err_shape:
    mov     [rel g_model_err], rax
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -5
    jmp     .ret
.err_bad_hdr:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -3
    jmp     .ret
.err_mmap:
    mov     rax, -2
    jmp     .ret
.err_close:
    mov     rdi, r13
    call    sys_close
.err:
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

; ----------------------------------------------------------------------------
; const char *model_check(const void *base, uint64 size)
; rdi = mapped .asmbin (magic and version already checked), rsi = file size.
; Returns 0 if the engine supports the header's shape and every tensor and
; tokenizer table lies inside the file, else a NUL-terminated "error: ...\n"
; line (model_init then returns -5 and main prints it). All arithmetic is
; 64-bit. Offsets and lengths read from the file are never added before they
; are checked: a length is compared with what is left after its offset.
; ----------------------------------------------------------------------------
model_check:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r14, rsi                    ; file size

    lea     rax, [rel me_trunc]
    cmp     [rdi + HDR_FILE_SIZE], r14
    ja      .mc_ret
    mov     edx, [rdi + HDR_FLAGS]
    ; Output projection: a file with off_lm_head set stores its own LM head,
    ; which this engine cannot use; with off_lm_head 0 the embedding matrix is
    ; the LM head and the tied flag must say so.
    lea     rax, [rel me_untied]
    cmp     qword [rdi + HDR_OFF_LM_HEAD], 0
    jne     .mc_ret
    lea     rax, [rel me_nohead]
    test    edx, HDR_FLAG_TIED_EMB
    jz      .mc_ret
    lea     rax, [rel me_qknorm]
    test    edx, HDR_FLAG_QK_NORM
    jz      .mc_ret
    lea     rax, [rel me_ht]
    cmp     dword [rdi + HDR_HT_MASK], MODEL_HT_MASK
    jne     .mc_ret
    ; dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab, max_seq
    lea     rax, [rel me_zero]
    xor     ecx, ecx
.mc_zero:
    cmp     dword [rdi + HDR_DIM + rcx*4], 0
    je      .mc_ret
    inc     ecx
    cmp     ecx, 8
    jb      .mc_zero

    mov     r9d, [rdi + HDR_DIM]
    mov     r10d, [rdi + HDR_HIDDEN_DIM]
    mov     r11d, [rdi + HDR_HEAD_DIM]
    mov     r12d, [rdi + HDR_N_LAYERS]
    lea     rax, [rel me_layers]
    cmp     r12, MODEL_MAX_LAYERS
    ja      .mc_ret
    lea     rax, [rel me_mul32]
    test    r9d, 31
    jnz     .mc_ret
    test    r10d, 31
    jnz     .mc_ret
    lea     rax, [rel me_hd]
    test    r11d, 31
    jnz     .mc_ret
    mov     eax, [rdi + HDR_N_HEADS]
    xor     edx, edx
    div     dword [rdi + HDR_N_KV_HEADS]
    lea     rax, [rel me_gqa]
    test    edx, edx
    jnz     .mc_ret
    mov     ebx, [rdi + HDR_N_HEADS]
    imul    rbx, r11                    ; q_dim (64-bit)
    mov     r13d, [rdi + HDR_N_KV_HEADS]
    imul    r13, r11                    ; kv_dim
    lea     rax, [rel me_maxk]
    cmp     r9, MODEL_MAX_K
    ja      .mc_ret
    cmp     r10, MODEL_MAX_K
    ja      .mc_ret
    cmp     rbx, MODEL_MAX_K
    ja      .mc_ret
    lea     rax, [rel me_vocab]
    mov     edx, [rdi + HDR_VOCAB_SIZE]
    cmp     edx, TOK_THINK_END
    jbe     .mc_ret
    cmp     [rdi + HDR_EOS_1], edx
    jae     .mc_ret
    cmp     [rdi + HDR_EOS_2], edx
    jae     .mc_ret

    ; scale shift: v2 or the fp16 flag -> 4, else 3 (as model_init)
    mov     ecx, 3
    cmp     dword [rdi + HDR_VERSION], ASMBIN_VERSION_V2
    je      .mc_sh4
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    jz      .mc_sh
.mc_sh4:
    mov     ecx, 4
.mc_sh:
    ; one layer, same pointer walk as transformer_forward (every factor is at
    ; most MODEL_MAX_K + MODEL_MAX_K/8, so the sum stays below 2^33)
    mov     r8, r9
    shr     r8, cl
    add     r8, r9                      ; r8 = row_stride(dim)
    lea     rax, [r9 + r11]
    shl     rax, 3                      ; 4 norms: (2*dim + 2*head_dim) * 4
    ALIGN64 rax
    mov     rdx, rbx
    imul    rdx, r8
    add     rax, rdx                    ; q_proj
    ALIGN64 rax
    mov     rdx, r13
    imul    rdx, r8
    add     rax, rdx                    ; k_proj
    ALIGN64 rax
    add     rax, rdx                    ; v_proj
    ALIGN64 rax
    mov     rdx, rbx
    shr     rdx, cl
    add     rdx, rbx
    imul    rdx, r9
    add     rax, rdx                    ; o_proj [dim, q_dim]
    ALIGN64 rax
    mov     rdx, r10
    imul    rdx, r8
    add     rax, rdx                    ; gate_proj
    ALIGN64 rax
    add     rax, rdx                    ; up_proj
    ALIGN64 rax
    mov     rdx, r10
    shr     rdx, cl
    add     rdx, r10
    imul    rdx, r9
    add     rax, rdx                    ; down_proj [dim, hidden_dim]
    cmp     rax, [rdi + HDR_LAYER_STRIDE]
    lea     rax, [rel me_stride]
    ja      .mc_ret

    ; every section inside the file: off <= size && len <= size - off
    mov     r15, r14                    ; .mc_in bound = file size
    lea     rax, [rel me_range]
    xor     esi, esi
    mov     rdx, [rdi + HDR_OFF_LAYERS]
    call    .mc_in                      ; rcx = size - off_layers
    mov     rax, rcx
    xor     edx, edx
    div     r12                         ; room per layer (n_layers != 0)
    cmp     [rdi + HDR_LAYER_STRIDE], rax
    lea     rax, [rel me_range]
    ja      .mc_ret
    mov     esi, [rdi + HDR_VOCAB_SIZE]
    imul    rsi, r8                     ; vocab * row_stride(dim) < 2^32 * 2^15
    mov     rdx, [rdi + HDR_OFF_EMBED]
    call    .mc_in
    lea     rsi, [r9 * 4]
    mov     rdx, [rdi + HDR_OFF_FINAL_NORM]
    call    .mc_in

    ; Tokenizer section: its fixed header first, then the four tables the
    ; header points to (offsets relative to the section start), bounded by
    ; what is left of the file after the section start.
    lea     rax, [rel me_tokhdr]
    mov     esi, TOK_HEADER_BYTES
    mov     rdx, [rdi + HDR_OFF_TOKENIZER]
    call    .mc_in
    mov     r15, rcx                    ; .mc_in bound = size - off_tokenizer
    lea     r12, [rdi + rdx]            ; tok_base
    lea     rax, [rel me_tok]
    mov     esi, TOK_B2T_BYTES
    mov     rdx, [r12 + TOKH_OFF_B2T]
    call    .mc_in
    mov     esi, TOK_HT_BYTES
    mov     rdx, [r12 + TOKH_OFF_HT]
    call    .mc_in
    mov     ebx, [rdi + HDR_VOCAB_SIZE]
    lea     rsi, [rbx*4 + 4]            ; uint32 tok_offsets[vocab + 1]
    mov     rdx, [r12 + TOKH_OFF_OFFSETS]
    call    .mc_in
    lea     r13, [r12 + rdx]            ; tok_offsets
    xor     esi, esi
    mov     rdx, [r12 + TOKH_OFF_BYTES]
    call    .mc_in                      ; rcx = room for tok_bytes
    ; tok_offsets must not descend, and the last one (the length of
    ; tok_bytes) must fit: then every token's bytes lie inside the file
    lea     rax, [rel me_tokoffs]
    mov     edx, [r13]
    xor     esi, esi
.mc_offs:
    inc     rsi
    mov     r8d, [r13 + rsi*4]
    cmp     r8d, edx
    jb      .mc_ret
    mov     edx, r8d
    cmp     rsi, rbx
    jb      .mc_offs
    cmp     rdx, rcx
    ja      .mc_ret
    xor     eax, eax
.mc_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; rdx = offset, rsi = length, r15 = bound, rax = error message. Returns with
; rcx = bound - offset if offset <= bound and length <= bound - offset;
; otherwise drops its return address and leaves model_check through .mc_ret
; with rax unchanged.
.mc_in:
    cmp     rdx, r15
    ja      .mc_out
    mov     rcx, r15
    sub     rcx, rdx
    cmp     rsi, rcx
    ja      .mc_out
    ret
.mc_out:
    add     rsp, 8
    jmp     .mc_ret

; ----------------------------------------------------------------------------
; void model_free(void)
; Unmaps arena and .asmbin file cleanly.
; ----------------------------------------------------------------------------
model_free:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_model
    mov     rsi, [rbx + CTX_ARENA_SIZE]
    call    sys_munmap
    mov     qword [rbx + CTX_ARENA_BASE], 0
    mov     qword [rbx + CTX_ARENA_SIZE], 0
.unmap_model:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    sys_munmap
    mov     qword [rbx + CTX_MMAP_BASE], 0
    mov     qword [rbx + CTX_MMAP_SIZE], 0
.done:
    pop     rbx
    ret

section .rodata
align 4

; model_check messages
me_trunc:  db "error: model file is shorter than its header says (truncated or incomplete copy)", 10, 0
me_short:  db "error: model file is shorter than the 128-byte .asmbin header", 10, 0
me_untied: db "error: model stores an untied lm_head (header off_lm_head), which is not supported", 10, 0
me_nohead: db "error: model header has neither tied embeddings nor an lm_head", 10, 0
me_qknorm: db "error: model header lacks the QK-norm flag: not a Qwen3 .asmbin", 10, 0
me_ht:     db "error: tokenizer merge table is not 2^19 slots", 10, 0
me_zero:   db "error: model header has a zero dimension", 10, 0
me_layers: db "error: model has more than 255 layers", 10, 0
me_mul32:  db "error: dim and hidden_dim must be multiples of 32", 10, 0
me_hd:     db "error: head_dim must be a multiple of 32", 10, 0
me_gqa:    db "error: n_heads must be a multiple of n_kv_heads", 10, 0
me_maxk:   db "error: dim, hidden_dim and n_heads*head_dim must be at most 16384", 10, 0
me_vocab:  db "error: vocab_size is too small for the Qwen3 special tokens", 10, 0
me_stride: db "error: layer_stride is smaller than one layer's tensors", 10, 0
me_range:  db "error: a tensor in the model header lies outside the file", 10, 0
me_tokhdr: db "error: tokenizer section header lies outside the file", 10, 0
me_tok:    db "error: a tokenizer table lies outside the file", 10, 0
me_tokoffs: db "error: tokenizer token offsets descend or run past the token bytes", 10, 0

section .bss
alignb 64
g_ctx: resb CTX_SIZE
g_model_err: resq 1                    ; message of the last model_init -5

section .note.GNU-stack noalloc noexec nowrite progbits
