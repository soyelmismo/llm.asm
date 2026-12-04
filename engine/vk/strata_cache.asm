; ============================================================================
; strata_cache.asm — Shared Strata CLOCK-2bit VRAM Cache, Async DMA Promotion
;                    Queue, & 6-Bucket Micro-Profiler
; Pure x86-64 NASM assembly (AVX1-safe, zero C, zero libc)
;
; Exported symbols:
;   void   eng_strata_init(const EngStrataCfg *cfg [rdi])
;   void   eng_strata_reset(void)
;   int32  eng_strata_lookup(uint32 flat_idx [edi])
;          -> eax = slot (>=0 on hit; updates hits & clock_bits)
;          -> eax = -1 on miss (updates misses & miss_cnt; edx = new miss_cnt)
;   uint32 eng_strata_promo_cap(uint32 miss_cnt [edi], uint32 k_fill [esi],
;                               uint32 k_full [edx]) -> eax (max promos allowed)
;   uint32 eng_strata_evict_and_assign(uint32 flat_idx [edi]) -> eax = dst_slot
;   uint32 eng_strata_stage_promo(uint32 flat_idx [edi], uint32 promo_idx [esi])
;          -> evicts/assigns slot, copies expert via AVX1 into staging_ptr,
;             enqueues DMA copy into pending_promos, returns dst_slot in eax.
;   uint32 eng_strata_flush_promos(VkCommandBuffer cmd [rdi]) -> eax = count
;   void   eng_strata_get_stats(uint64 *out4 [rdi])
;   void   eng_strata_prof_reset(void)
;   void   eng_strata_prof_get(uint64 *out6 [rdi])
;   Global profiler accumulators (for inline zero-overhead timing in graphs):
;     eng_prof_pre_moe_ns, eng_prof_cpu_miss_ns, eng_prof_gpu_wait_ns,
;     eng_prof_promo_dma_ns, eng_prof_lm_head_ns, eng_prof_other_ns, eng_prof_t0
; ============================================================================

bits 64
default rel

%include "strata_cache.inc"

extern eng_vk_cmd_copy

global eng_strata_init
global eng_strata_reset
global eng_strata_lookup
global eng_strata_promo_cap
global eng_strata_evict_and_assign
global eng_strata_stage_promo
global eng_strata_flush_promos
global eng_strata_get_stats
global eng_strata_prof_reset
global eng_strata_prof_get

global eng_prof_pre_moe_ns
global eng_prof_cpu_miss_ns
global eng_prof_gpu_wait_ns
global eng_prof_promo_dma_ns
global eng_prof_lm_head_ns
global eng_prof_other_ns
global eng_prof_t0

section .text

; ============================================================================
; void eng_strata_init(const EngStrataCfg *cfg [rdi])
; ============================================================================
eng_strata_init:
    mov     rax, [rdi + ESC_TOTAL_EXPERTS]
    mov     [rel g_sc_total_experts], rax
    mov     rax, [rdi + ESC_N_SLOTS]
    mov     [rel g_sc_n_slots], rax
    mov     rax, [rdi + ESC_EXPERT_BYTES]
    mov     [rel g_sc_expert_bytes], rax
    mov     rax, [rdi + ESC_STAGING_BUF]
    mov     [rel g_sc_staging_buf], rax
    mov     rax, [rdi + ESC_STAGING_PTR]
    mov     [rel g_sc_staging_ptr], rax
    mov     rax, [rdi + ESC_EXP_CACHE_BUF]
    mov     [rel g_sc_exp_cache_buf], rax
    mov     rax, [rdi + ESC_EXP_HOST_PTR]
    mov     [rel g_sc_exp_host_ptr], rax
    jmp     eng_strata_reset

; ============================================================================
; void eng_strata_reset(void)
; ============================================================================
eng_strata_reset:
    mov     rcx, [rel g_sc_total_experts]
    test    rcx, rcx
    jz      .zero_meta

    ; slot_table[total_experts] = -1 (int16)
    lea     rdi, [rel g_sc_slot_table]
    mov     eax, 0xFF
    shl     rcx, 1
    rep     stosb

    ; miss_cnt[total_experts] = 0
    lea     rdi, [rel g_sc_miss_cnt]
    xor     eax, eax
    mov     rcx, [rel g_sc_total_experts]
    rep     stosb

.zero_meta:
    mov     rcx, [rel g_sc_n_slots]
    test    rcx, rcx
    jz      .zero_scalars

    ; slot_owner[n_slots] = 0xFFFF (uint16)
    lea     rdi, [rel g_sc_slot_owner]
    mov     eax, 0xFF
    shl     rcx, 1
    rep     stosb

    ; clock_bits[n_slots] = 0
    lea     rdi, [rel g_sc_clock_bits]
    xor     eax, eax
    mov     rcx, [rel g_sc_n_slots]
    rep     stosb

.zero_scalars:
    mov     dword [rel g_sc_clock_hand], 0
    mov     dword [rel g_sc_slots_used], 0
    mov     qword [rel g_sc_hits], 0
    mov     qword [rel g_sc_misses], 0
    mov     qword [rel g_sc_promotions], 0
    mov     dword [rel g_sc_pending_cnt], 0
    ret

; ============================================================================
; int32 eng_strata_lookup(uint32 flat_idx [edi])
; On hit:  eax = slot (>= 0), hits++, clock_bits[slot] = min(3, +1).
; On miss: eax = -1, misses++, miss_cnt[flat_idx] = min(255, +1), edx = new miss_cnt.
; Clobbers: eax, edx, rcx, r8.
; ============================================================================
eng_strata_lookup:
    mov     ecx, edi
    lea     r8, [rel g_sc_slot_table]
    movsx   eax, word [r8 + rcx * 2]
    test    eax, eax
    js      .miss

    ; HIT
    inc     qword [rel g_sc_hits]
    lea     r8, [rel g_sc_clock_bits]
    movzx   edx, byte [r8 + rax]
    cmp     edx, 3
    jae     .hit_ret
    inc     edx
    mov     [r8 + rax], dl
.hit_ret:
    ret

.miss:
    inc     qword [rel g_sc_misses]
    lea     r8, [rel g_sc_miss_cnt]
    movzx   edx, byte [r8 + rcx]
    cmp     edx, 255
    jae     .miss_ret
    inc     edx
    mov     [r8 + rcx], dl
.miss_ret:
    mov     eax, -1
    ret

; ============================================================================
; uint32 eng_strata_promo_cap(uint32 miss_cnt [edi], uint32 k_fill [esi],
;                             uint32 k_full [edx])
; Returns max promotions allowed for this layer in eax (0 if gated out).
; ============================================================================
eng_strata_promo_cap:
    mov     eax, [rel g_sc_n_slots]
    sub     eax, [rel g_sc_slots_used]
    jbe     .full_cache
    ; Warm-fill: min(k_fill, n_slots - slots_used)
    cmp     eax, esi
    cmova   eax, esi
    ret
.full_cache:
    ; Full cache: 2-hit gate (miss_cnt >= 2)
    cmp     edi, 2
    jb      .zero
    mov     eax, edx
    ret
.zero:
    xor     eax, eax
    ret

; ============================================================================
; uint32 eng_strata_evict_and_assign(uint32 flat_idx [edi])
; CLOCK-2bit eviction + assignment. Returns allocated VRAM slot in eax.
; ============================================================================
eng_strata_evict_and_assign:
    mov     r8d, [rel g_sc_n_slots]
    mov     ecx, [rel g_sc_clock_hand]
    lea     r9, [rel g_sc_clock_bits]
.scan:
    movzx   eax, byte [r9 + rcx]
    test    eax, eax
    jz      .found
    dec     eax
    mov     [r9 + rcx], al
    inc     ecx
    cmp     ecx, r8d
    jb      .scan
    xor     ecx, ecx
    jmp     .scan
.found:
    lea     edx, [ecx + 1]
    cmp     edx, r8d
    jb      .hand_ok
    xor     edx, edx
.hand_ok:
    mov     [rel g_sc_clock_hand], edx

    lea     r10, [rel g_sc_slot_owner]
    movzx   eax, word [r10 + rcx * 2]
    cmp     eax, 0xFFFF
    jne     .evict_old
    inc     dword [rel g_sc_slots_used]
    jmp     .assign
.evict_old:
    lea     r11, [rel g_sc_slot_table]
    mov     word [r11 + rax * 2], -1
.assign:
    mov     eax, edi
    mov     [r10 + rcx * 2], ax
    lea     r11, [rel g_sc_slot_table]
    mov     [r11 + rax * 2], cx
    mov     byte [r9 + rcx], 1          ; initial CLOCK refcount = 1
    lea     r11, [rel g_sc_miss_cnt]
    mov     byte [r11 + rax], 0
    inc     qword [rel g_sc_promotions]
    mov     eax, ecx
    ret

; ============================================================================
; uint32 eng_strata_stage_promo(uint32 flat_idx [edi], uint32 promo_idx [esi])
; Evicts/assigns slot for flat_idx, AVX1-copies expert to staging_ptr +
; promo_idx * expert_bytes, and enqueues DMA copy in g_sc_pending_promos.
; Returns dst_slot in eax.
; ============================================================================
eng_strata_stage_promo:
    cmp     dword [rel g_sc_pending_cnt], ENG_STRATA_MAX_PROMOS
    jae     .queue_full
    cmp     esi, ENG_STRATA_MAX_PROMOS
    jae     .queue_full
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi                   ; flat_idx
    mov     r13d, esi                   ; promo_idx

    call    eng_strata_evict_and_assign
    mov     ebx, eax                    ; dst_slot

    mov     r9, [rel g_sc_expert_bytes] ; expert_bytes (multiple of 128)
    mov     rax, r12
    imul    rax, r9
    add     rax, [rel g_sc_exp_host_ptr]
    mov     rsi, rax                    ; src = exp_host_ptr + flat_idx * expert_bytes

    mov     rax, r13
    imul    rax, r9
    mov     r8, rax                     ; staging_off
    add     rax, [rel g_sc_staging_ptr]
    mov     rdi, rax                    ; dst = staging_ptr + staging_off

    mov     rcx, r9
    shr     rcx, 7                      ; / 128 bytes per iter
.copy_lp:
    vmovdqu ymm0, [rsi]
    vmovdqu ymm1, [rsi + 32]
    vmovdqu ymm2, [rsi + 64]
    vmovdqu ymm3, [rsi + 96]
    vmovdqu [rdi], ymm0
    vmovdqu [rdi + 32], ymm1
    vmovdqu [rdi + 64], ymm2
    vmovdqu [rdi + 96], ymm3
    add     rsi, 128
    add     rdi, 128
    dec     rcx
    jnz     .copy_lp
    vzeroupper

    ; Enqueue pending DMA copy
    mov     edx, [rel g_sc_pending_cnt]
    mov     rax, rdx
    shl     rax, 5                      ; * 32
    lea     r10, [rel g_sc_pending_promos]
    add     r10, rax
    mov     [r10 + ENG_PPROMO_STAGING_OFF], r8
    mov     rax, rbx
    imul    rax, r9
    mov     [r10 + ENG_PPROMO_DST_OFF], rax
    mov     [r10 + ENG_PPROMO_SIZE], r9
    inc     edx
    mov     [rel g_sc_pending_cnt], edx
.done:
    mov     eax, ebx
    pop     r13
    pop     r12
    pop     rbx
    ret
.queue_full:
    mov     rax, -1
    ret

; ============================================================================
; uint32 eng_strata_flush_promos(VkCommandBuffer cmd [rdi])
; Emits vkCmdCopyBuffer(staging_buf -> exp_cache_buf) for all queued promos.
; Returns count of flushed promos in eax.
; ============================================================================
eng_strata_flush_promos:
    mov     eax, [rel g_sc_pending_cnt]
    test    eax, eax
    jz      .ret_fast
    push    r12
    push    r13
    push    r14
    mov     r14, rdi                    ; cmd
    mov     r13d, eax                   ; count
    xor     r12d, r12d
.lp:
    cmp     r12d, r13d
    jae     .done
    mov     rax, r12
    shl     rax, 5
    lea     r10, [rel g_sc_pending_promos]
    add     r10, rax
    mov     rdi, r14
    mov     rsi, [rel g_sc_staging_buf]
    mov     rdx, [r10 + ENG_PPROMO_STAGING_OFF]
    mov     rcx, [rel g_sc_exp_cache_buf]
    mov     r8,  [r10 + ENG_PPROMO_DST_OFF]
    mov     r9,  [r10 + ENG_PPROMO_SIZE]
    call    eng_vk_cmd_copy
    inc     r12d
    jmp     .lp
.done:
    mov     dword [rel g_sc_pending_cnt], 0
    mov     eax, r13d
    pop     r14
    pop     r13
    pop     r12
.ret_fast:
    ret

; ============================================================================
; void eng_strata_get_stats(uint64 *out4 [rdi])
; Writes [hits, misses, promotions, n_slots].
; ============================================================================
eng_strata_get_stats:
    test    rdi, rdi
    jz      .ret
    mov     rax, [rel g_sc_hits]
    mov     [rdi + 0], rax
    mov     rax, [rel g_sc_misses]
    mov     [rdi + 8], rax
    mov     rax, [rel g_sc_promotions]
    mov     [rdi + 16], rax
    mov     rax, [rel g_sc_n_slots]
    mov     [rdi + 24], rax
.ret:
    ret

; ============================================================================
; void eng_strata_prof_reset(void)
; ============================================================================
eng_strata_prof_reset:
    xor     eax, eax
    mov     [rel eng_prof_pre_moe_ns], rax
    mov     [rel eng_prof_cpu_miss_ns], rax
    mov     [rel eng_prof_gpu_wait_ns], rax
    mov     [rel eng_prof_promo_dma_ns], rax
    mov     [rel eng_prof_lm_head_ns], rax
    mov     [rel eng_prof_other_ns], rax
    ret

; ============================================================================
; void eng_strata_prof_get(uint64 *out6 [rdi])
; ============================================================================
eng_strata_prof_get:
    test    rdi, rdi
    jz      .ret
    mov     rax, [rel eng_prof_pre_moe_ns]
    mov     [rdi + 0], rax
    mov     rax, [rel eng_prof_cpu_miss_ns]
    mov     [rdi + 8], rax
    mov     rax, [rel eng_prof_gpu_wait_ns]
    mov     [rdi + 16], rax
    mov     rax, [rel eng_prof_promo_dma_ns]
    mov     [rdi + 24], rax
    mov     rax, [rel eng_prof_lm_head_ns]
    mov     [rdi + 32], rax
    mov     rax, [rel eng_prof_other_ns]
    mov     [rdi + 40], rax
.ret:
    ret

section .bss
alignb 64
g_sc_total_experts:     resq 1
g_sc_n_slots:           resq 1
g_sc_expert_bytes:      resq 1
g_sc_staging_buf:       resq 1
g_sc_staging_ptr:       resq 1
g_sc_exp_cache_buf:     resq 1
g_sc_exp_host_ptr:      resq 1

g_sc_slot_table:        resw ENG_STRATA_MAX_EXPERTS
g_sc_slot_owner:        resw ENG_STRATA_MAX_SLOTS
g_sc_clock_bits:        resb ENG_STRATA_MAX_SLOTS
g_sc_miss_cnt:          resb ENG_STRATA_MAX_EXPERTS

alignb 8
g_sc_clock_hand:        resd 1
g_sc_slots_used:        resd 1
g_sc_pending_cnt:       resd 1
                        resd 1
g_sc_hits:              resq 1
g_sc_misses:            resq 1
g_sc_promotions:        resq 1

alignb 32
g_sc_pending_promos:    resb ENG_STRATA_MAX_PROMOS * ENG_PPROMO_STRIDE

alignb 8
eng_prof_pre_moe_ns:    resq 1
eng_prof_cpu_miss_ns:   resq 1
eng_prof_gpu_wait_ns:   resq 1
eng_prof_promo_dma_ns:  resq 1
eng_prof_lm_head_ns:    resq 1
eng_prof_other_ns:      resq 1
eng_prof_t0:            resq 1

section .note.GNU-stack noalloc noexec nowrite progbits
