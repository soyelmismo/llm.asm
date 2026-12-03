; ============================================================================
; ik2_cpu_q2_0.asm — Pure x86-64 NASM AVX1 CPU MoE Q2_0 Fallback + BF16 Embed
;                    for Inkling-2-Mini (10-inkling2-vulkan/)
;
; Constraints:
;   - 100% pure NASM x86-64 assembly: ZERO C, ZERO C++, ZERO libc, ZERO LUTs.
;   - Strictly AVX1 profile (Sandy Bridge / Intel Core i5-3470):
;       NO AVX2, NO FMA, NO F16C, NO BMI1/BMI2.
;   - Self-contained Linux clone()/futex() thread pool (up to 4 threads),
;     following the exact lock-free cache-line-isolated completion array +
;     hybrid spin-then-futex architecture of shared/threads.asm.
;   - Ronda 8A: Expert-deduplicated / grouped batch Q2_0 execution (m=1..8),
;     single weight-row read + unpack shared across up to 4 vectors/tile,
;     dynamic lock-xadd group load balancing (sorted by m desc), row-parallel
;     fallback for 1..3 groups (both m==1 and m>=2), and prefetcht0 lookahead.
;
; Q2_0 Symmetric Format (0 LUTs, block=64, 18 B/block):
;   Per row of length K (K=2304 -> 36 blocks, K=1152 -> 18 blocks):
;     [0 .. K/4 - 1]          : packed 2-bit quants (4 weights/byte, LSB-first:
;                               q = (byte >> (2*i)) & 3, val = d * (float(q) - 1.5f))
;     [K/4 .. K/4 + K/32 - 1] : K/64 fp16 scales (pure x86-64 scalar fp16->f32,
;                               converted only once every 64 weights)
;   Expert layout (2,239,488 B/expert):
;     +0         : gate_up [2304 rows x 648 B = 1,492,992 B]
;                    rows 0..1151 = gate, rows 1152..2303 = up (separated)
;     +1,492,992 : down    [2304 rows x 324 B =   746,496 B]
;
; SiTU Activation (exact match with ik2_moe_q2_0.comp):
;   safe_tanh(x) = tanh(clamp(x, -20.0, 20.0))
;   sig_g        = 1.0 / (1.0 + exp(-clamp(g, -88.0, 88.0)))
;   SiTU(g, u)   = (4.0 * safe_tanh(g * 0.25) * sig_g)
;                * (25.0 * safe_tanh(u * 0.04))
;
; Exported System V AMD64 ABI symbols:
;   int64 ik2_cpu_pool_init(uint64 n_threads)
;   void  ik2_cpu_pool_free(void)
;   int64 ik2_cpu_moe_run_misses(const Ik2MissJob *jobs, uint64 n_misses,
;                                const void *moe_experts_base,
;                                const float *x_in_batch,
;                                float *y_out_batch, uint64 B)
;   void  ik2_cpu_bf16_embed_lookup(const uint16 *token_embd_bf16,
;                                   const uint32 *tok_ids_u32,
;                                   uint64 B, float *out_f32)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "ik2_constants.inc"

; --- Local constants ---
%define IK2_CPU_MAX_THREADS     4
%define IK2_CLONE_FLAGS         0x01210F00  ; CLONE_THREAD_FLAGS | CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID
%define IK2_SPIN_WORKER         200000
%define IK2_SPIN_WAIT           8000
%define IK2_SPIN_RETRY          32

%define IK2_GU_N                IK2_FFN_DIM         ; 1152
%define IK2_GU_K                IK2_DIM             ; 2304
%define IK2_GU_NB               36                  ; 2304 / 64
%define IK2_GU_QBYTES           576                 ; 2304 / 4
%define IK2_GU_ROW_B            IK2_EXP_GU_ROW_B    ; 648
%define IK2_GU_HALF_B           746496              ; 1152 * 648

%define IK2_DN_N                IK2_DIM             ; 2304
%define IK2_DN_K                IK2_FFN_DIM         ; 1152
%define IK2_DN_NB               18                  ; 1152 / 64
%define IK2_DN_QBYTES           288                 ; 1152 / 4
%define IK2_DN_ROW_B            IK2_EXP_DOWN_ROW_B  ; 324

%define IK2_EMBD_ROW_B          4608                ; 2304 * 2 (BF16)
%define IK2_DIM_BYTES           9216                ; 2304 * 4 (F32)
%define IK2_FFN_BYTES           4608                ; 1152 * 4 (F32)
%define IK2_XSUM_STRIDE         144                 ; 36 * 4 (F32)

; Ik2MissJob struct (32 bytes)
%define IK2_JOB_B_IDX           0                   ; u32
%define IK2_JOB_PHYS_LAYER      4                   ; u32
%define IK2_JOB_EXP_ID          8                   ; u32
%define IK2_JOB_WEIGHT          12                  ; f32
%define IK2_JOB_EXP_OFF         16                  ; u64
%define IK2_JOB_RESERVED        24                  ; u64
%define IK2_JOB_SIZE            32

; Ik2MissGroup struct (64 bytes, cache-line aligned)
%define IK2_MAX_GROUPS          64
%define IK2_GRP_EXP_OFF         0                   ; u64
%define IK2_GRP_M               8                   ; u32 (1..8)
%define IK2_GRP_B_IDX           16                  ; u8[8]
%define IK2_GRP_WEIGHT          32                  ; f32[8]
%define IK2_GRP_SIZE            64

; Per-thread TLS layout (zero false sharing, 64B aligned)
%define IK2_TLS_Y_STRIDE        73728               ; 8 * 2304 * 4 bytes
%define IK2_TLS_SCR_STRIDE      112640              ; g[8][1152] + u[8][1152] + h[8][1152] + xsum[8][36] + pad
%define IK2_SCR_G_OFF           0                   ; 8 * 4608 = 36864
%define IK2_SCR_U_OFF           36864               ; 8 * 4608 = 36864
%define IK2_SCR_H_OFF           73728               ; 8 * 4608 = 36864
%define IK2_SCR_XSUM_OFF        110592              ; 8 * 144  = 1152

section .text

global ik2_cpu_pool_init
global ik2_cpu_pool_free
global ik2_cpu_moe_run_misses
global ik2_cpu_bf16_embed_lookup

; ============================================================================
; int64 ik2_cpu_pool_init(uint64 n_threads)
; rdi = requested threads (0 = auto-detect, clamped to [1, 4]).
; Spawns (n_threads - 1) worker threads via Linux clone() + futex().
; Returns 0 on success.
; ============================================================================
ik2_cpu_pool_init:
    push    rbx
    push    r12
    push    r13

    mov     r12, rdi

    ; If already initialized, cleanly shut down existing pool first
    cmp     qword [rel ik2_tp_n_threads], 1
    jle     .determine_n
    call    ik2_cpu_pool_free

.determine_n:
    test    r12, r12
    jnz     .clamp_n

    ; Auto-detect available CPUs via SYS_sched_getaffinity
    sub     rsp, 128
    xor     edi, edi                    ; pid = 0 (self)
    mov     esi, 128
    mov     rdx, rsp
    mov     eax, SYS_sched_getaffinity
    syscall
    test    rax, rax
    jle     .auto_fallback
    ; Count set bits across returned bytes (no popcnt required, pure x86-64)
    xor     r12d, r12d
    xor     ecx, ecx
.cnt_bytes:
    cmp     rcx, rax
    jae     .auto_done
    movzx   edx, byte [rsp + rcx]
.cnt_bits:
    test    edx, edx
    jz      .next_byte
    lea     r8d, [edx - 1]
    and     edx, r8d
    inc     r12d
    jmp     .cnt_bits
.next_byte:
    inc     rcx
    jmp     .cnt_bytes
.auto_fallback:
    mov     r12d, 1
.auto_done:
    add     rsp, 128

.clamp_n:
    cmp     r12, 1
    jge     .chk_max
    mov     r12, 1
.chk_max:
    cmp     r12, IK2_CPU_MAX_THREADS
    jle     .init_state
    mov     r12, IK2_CPU_MAX_THREADS

.init_state:
    mov     [rel ik2_tp_n_threads], r12
    mov     dword [rel ik2_tp_gen], 0
    mov     dword [rel ik2_tp_stop], 0
    mov     dword [rel ik2_tp_waiters], 0

    ; Clear per-worker completion slots, ctid slots, and stack pointers
    lea     rax, [rel ik2_tp_done_arr]
    lea     rcx, [rel ik2_tp_ctid]
    lea     rdx, [rel ik2_tp_stacks]
    xor     r8d, r8d
.clr_lp:
    cmp     r8, IK2_CPU_MAX_THREADS
    jae     .clr_done
    mov     r9, r8
    shl     r9, 6
    mov     dword [rax + r9], 0
    mov     dword [rcx + r8*4], 0
    mov     qword [rdx + r8*8], 0
    inc     r8
    jmp     .clr_lp
.clr_done:

    cmp     r12, 1
    jle     .ret_ok

    mov     rbx, 1                      ; worker tid = 1 .. n_threads - 1
.spawn_lp:
    cmp     rbx, r12
    jae     .ret_ok

    ; Allocate private worker stack via SYS_mmap
    xor     edi, edi                    ; addr = NULL
    mov     esi, WORKER_STACK_SIZE      ; 65536 bytes
    mov     edx, PROT_RW                ; PROT_READ | PROT_WRITE
    mov     r10d, MAP_PRIV_ANON         ; MAP_PRIVATE | MAP_ANONYMOUS
    mov     r8, -1                      ; fd = -1
    xor     r9d, r9d                    ; offset = 0
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4096
    ja      .spawn_fail

    lea     rcx, [rel ik2_tp_stacks]
    mov     [rcx + rbx*8], rax

    lea     rsi, [rax + WORKER_STACK_SIZE - 16]
    mov     [rsi], rbx                  ; pass tid on worker's own stack

    lea     r10, [rel ik2_tp_ctid]
    lea     r10, [r10 + rbx*4]          ; child_tid ptr (kernel sets TID & clears on exit)
    mov     edi, IK2_CLONE_FLAGS
    xor     edx, edx                    ; parent_tid = NULL
    xor     r8d, r8d                    ; tls = NULL
    mov     eax, SYS_clone
    syscall

    test    rax, rax
    jz      .worker_entry
    js      .spawn_fail_unmap

    inc     rbx
    jmp     .spawn_lp

.spawn_fail_unmap:
    lea     rcx, [rel ik2_tp_stacks]
    mov     rdi, [rcx + rbx*8]
    mov     qword [rcx + rbx*8], 0
    mov     esi, WORKER_STACK_SIZE
    mov     eax, SYS_munmap
    syscall
.spawn_fail:
    mov     [rel ik2_tp_n_threads], rbx
.ret_ok:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Worker thread entrypoint (runs on its own private mmap stack)
; ----------------------------------------------------------------------------
.worker_entry:
    pop     r12                         ; r12 = worker tid (1 .. n_threads-1)
    and     rsp, -16
    xor     r13d, r13d                  ; r13d = my_gen = 0

.worker_wait:
    mov     ecx, IK2_SPIN_WORKER
.spin_lp:
    mov     eax, [rel ik2_tp_gen]
    cmp     eax, r13d
    jne     .got_job
    pause
    dec     ecx
    jnz     .spin_lp

    ; Enter futex sleep
    lock inc dword [rel ik2_tp_waiters]
    mov     eax, [rel ik2_tp_gen]
    cmp     eax, r13d
    jne     .unwait

    lea     rdi, [rel ik2_tp_gen]
    mov     esi, FUTEX_WAIT_PRIVATE
    mov     edx, r13d
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.unwait:
    lock dec dword [rel ik2_tp_waiters]
    jmp     .worker_wait

.got_job:
    cmp     dword [rel ik2_tp_stop], 0
    jne     .worker_exit
    mov     r13d, eax                   ; latch new generation

    ; Run assigned work slice for tid = r12
    mov     rdi, r12
    call    ik2_run_worker_slice

    ; Lock-free TSO release store to worker's private 64B cache line
    lea     rax, [rel ik2_tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6
    mov     [rax + rcx], r13d
    jmp     .worker_wait

.worker_exit:
    vzeroupper
    xor     edi, edi
    mov     eax, SYS_exit
    syscall
    hlt

; ============================================================================
; void ik2_cpu_pool_free(void)
; Signals all workers to exit, waits via CLONE_CHILD_CLEARTID futex until
; each worker has terminated, and unmaps their private stacks.
; ============================================================================
ik2_cpu_pool_free:
    push    rbx
    push    r12
    sub     rsp, 8

    mov     r12, [rel ik2_tp_n_threads]
    cmp     r12, 1
    jle     .reset_n

    mov     dword [rel ik2_tp_stop], 1
    lock inc dword [rel ik2_tp_gen]

    lea     rdi, [rel ik2_tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

    ; Wait for each worker's ctid to be cleared to 0 by the kernel on exit,
    ; then unmap its stack.
    mov     rbx, 1
.join_lp:
    cmp     rbx, r12
    jae     .reset_n
    lea     rdi, [rel ik2_tp_ctid]
    lea     rdi, [rdi + rbx*4]
.wait_ctid:
    mov     edx, [rdi]
    test    edx, edx
    jz      .unmap_stack
    xor     esi, esi                    ; FUTEX_WAIT (0): kernel CLONE_CHILD_CLEARTID wakes shared futex
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
    jmp     .wait_ctid

.unmap_stack:
    lea     rax, [rel ik2_tp_stacks]
    mov     rdi, [rax + rbx*8]
    test    rdi, rdi
    jz      .next_join
    mov     qword [rax + rbx*8], 0
    mov     esi, WORKER_STACK_SIZE
    mov     eax, SYS_munmap
    syscall

.next_join:
    inc     rbx
    jmp     .join_lp

.reset_n:
    mov     qword [rel ik2_tp_n_threads], 1
    mov     dword [rel ik2_tp_stop], 0
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 ik2_cpu_moe_run_misses(
;     rdi = ptr_jobs,           (const Ik2MissJob *, 32 B each)
;     rsi = n_misses,           (uint64)
;     rdx = ptr_moe_experts_base,
;     rcx = ptr_x_in_batch,     (const float [B][2304])
;     r8  = ptr_y_out_batch,    (float [B][2304])
;     r9  = B                   (uint64, 1..8)
; )
; Zeroes ptr_y_out_batch[0..B*2304-1]. If n_misses == 0 or B == 0, returns 0.
; Deduplicates misses by expert_byte_offset into groups (m=1..8) and executes
; either group-parallel (n_groups >= n_threads, dynamic lock xadd sorted by m)
; or row-parallel (n_groups < n_threads, both m==1 and m>=2).
; ============================================================================
ik2_cpu_moe_run_misses:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    ; Clamp B to IK2_MAX_BATCH (8)
    test    r9, r9
    jz      .ret_zero
    cmp     r9, IK2_MAX_BATCH
    jbe     .b_ok
    mov     r9, IK2_MAX_BATCH
.b_ok:
    ; Zero ptr_y_out_batch[0 .. B*2304 - 1]
    imul    rax, r9, IK2_DIM_BYTES      ; total bytes = B * 9216 (multiple of 128)
    vxorps  ymm0, ymm0, ymm0
    xor     r10d, r10d
.zero_y:
    cmp     r10, rax
    jae     .zero_y_done
    vmovups [r8 + r10], ymm0
    vmovups [r8 + r10 + 32], ymm0
    vmovups [r8 + r10 + 64], ymm0
    vmovups [r8 + r10 + 96], ymm0
    add     r10, 128
    jmp     .zero_y
.zero_y_done:

    test    rsi, rsi
    jz      .ret_zero

    ; Copy x_in_batch (B * 9216 B) into 64B-aligned cached RAM buffer ik2_x_cached
    lea     r11, [rel ik2_x_cached]
    xor     r10d, r10d
.copy_x_cached:
    cmp     r10, rax
    jae     .copy_x_done
    vmovups ymm0, [rcx + r10]
    vmovups ymm1, [rcx + r10 + 32]
    vmovups ymm2, [rcx + r10 + 64]
    vmovups ymm3, [rcx + r10 + 96]
    vmovaps [r11 + r10], ymm0
    vmovaps [r11 + r10 + 32], ymm1
    vmovaps [r11 + r10 + 64], ymm2
    vmovaps [r11 + r10 + 96], ymm3
    add     r10, 128
    jmp     .copy_x_cached
.copy_x_done:
    vzeroupper

    ; Store dispatch parameters for all threads
    mov     [rel ik2_job_ptr], rdi
    mov     [rel ik2_job_count], rsi
    mov     [rel ik2_job_exp_base], rdx
    mov     [rel ik2_job_x_in], r11
    mov     [rel ik2_job_y_out], r8
    mov     [rel ik2_job_B], r9

    ; ------------------------------------------------------------------------
    ; Group / deduplicate jobs by expert_byte_offset into ik2_groups[0..n_grp-1]
    ; ------------------------------------------------------------------------
    lea     r12, [rel ik2_groups]
    xor     r13d, r13d                  ; r13 = n_groups = 0
    xor     r14d, r14d                  ; r14 = j = 0
.grp_job_lp:
    cmp     r14, rsi
    jae     .grp_build_done

    mov     rax, r14
    shl     rax, 5                      ; j * 32
    add     rax, rdi                    ; &jobs[j]

    mov     ebx, [rax + IK2_JOB_B_IDX]
    cmp     rbx, r9                     ; b_idx >= B?
    jae     .grp_next_job

    mov     rcx, [rax + IK2_JOB_EXP_OFF]
    mov     edx, [rax + IK2_JOB_WEIGHT]

    ; Scan existing groups 0 .. r13 - 1 for matching exp_off with m < 8
    xor     r10d, r10d
.grp_scan_lp:
    cmp     r10, r13
    jae     .grp_new
    mov     r11, r10
    shl     r11, 6
    cmp     [r12 + r11 + IK2_GRP_EXP_OFF], rcx
    jne     .grp_scan_next
    mov     r15d, [r12 + r11 + IK2_GRP_M]
    cmp     r15d, IK2_MAX_BATCH
    jae     .grp_scan_next
    ; Append to existing group r10 at slot r15d
    add     r11, r12
    mov     byte [r11 + IK2_GRP_B_IDX + r15], bl
    mov     dword [r11 + IK2_GRP_WEIGHT + r15*4], edx
    inc     r15d
    mov     dword [r11 + IK2_GRP_M], r15d
    jmp     .grp_next_job
.grp_scan_next:
    inc     r10
    jmp     .grp_scan_lp

.grp_new:
    cmp     r13, IK2_MAX_GROUPS
    jae     .grp_next_job
    mov     r11, r13
    shl     r11, 6
    mov     [r12 + r11 + IK2_GRP_EXP_OFF], rcx
    mov     dword [r12 + r11 + IK2_GRP_M], 1
    mov     byte [r12 + r11 + IK2_GRP_B_IDX], bl
    mov     dword [r12 + r11 + IK2_GRP_WEIGHT], edx
    inc     r13

.grp_next_job:
    inc     r14
    jmp     .grp_job_lp

.grp_build_done:
    test    r13, r13
    jz      .ret_zero
    mov     [rel ik2_grp_count], r13

    mov     rbx, [rel ik2_tp_n_threads]
    cmp     rbx, 1
    jle     .single_thread
    cmp     r13, rbx
    jb      .row_parallel_loop

    ; Sort ik2_groups[0..r13-1] by m descending (insertion sort, 64B per group)
    ; so large-m groups launch first under dynamic lock-xadd scheduling.
    mov     r14, 1
.sort_outer:
    cmp     r14, r13
    jae     .sort_done
    mov     rax, r14
    shl     rax, 6
    vmovaps ymm0, [r12 + rax]
    vmovaps ymm1, [r12 + rax + 32]
    mov     ecx, [r12 + rax + IK2_GRP_M] ; key_m
    mov     r15, r14
.sort_inner:
    test    r15, r15
    jz      .sort_place
    lea     r10, [r15 - 1]
    shl     r10, 6
    cmp     dword [r12 + r10 + IK2_GRP_M], ecx
    jae     .sort_place
    vmovaps ymm2, [r12 + r10]
    vmovaps ymm3, [r12 + r10 + 32]
    vmovaps [r12 + r10 + 64], ymm2
    vmovaps [r12 + r10 + 96], ymm3
    dec     r15
    jmp     .sort_inner
.sort_place:
    shl     r15, 6
    vmovaps [r12 + r15], ymm0
    vmovaps [r12 + r15 + 32], ymm1
    inc     r14
    jmp     .sort_outer
.sort_done:
    vzeroupper

    ; Group-parallel dispatch (n_groups >= n_threads) via atomic group counter
    mov     dword [rel ik2_grp_next], 0
    mov     dword [rel ik2_tp_mode], 0
    call    ik2_tp_dispatch_wait
    jmp     .reduce_tls

; ----------------------------------------------------------------------------
; Row-parallel dispatch (n_threads > 1 && n_groups < n_threads)
; Handles both m == 1 (fast 1-vec path) and m >= 2 (grouped row-parallel path)
; ----------------------------------------------------------------------------
.row_parallel_loop:
    xor     r14d, r14d                  ; g = 0
    mov     r15, [rel ik2_grp_count]    ; n_groups
.rp_grp_lp:
    cmp     r14, r15
    jae     .ret_zero

    mov     rax, r14
    shl     rax, 6
    lea     r12, [rel ik2_groups]
    add     r12, rax                    ; r12 = &ik2_groups[g]

    mov     rcx, [r12 + IK2_GRP_EXP_OFF]
    add     rcx, [rel ik2_job_exp_base]
    mov     [rel ik2_rp_exp_ptr], rcx
    mov     [rel ik2_rp_grp_ptr], r12

    mov     eax, [r12 + IK2_GRP_M]
    cmp     eax, 1
    jg      .rp_grp_multi

    ; --- Row-parallel m == 1 ---
    movzx   edi, byte [r12 + IK2_GRP_B_IDX]
    mov     ecx, [r12 + IK2_GRP_WEIGHT]
    mov     [rel ik2_rp_weight], ecx

    imul    rdx, rdi, IK2_DIM_BYTES
    mov     rcx, [rel ik2_job_x_in]
    add     rcx, rdx
    mov     [rel ik2_rp_x_ptr], rcx

    mov     rcx, [rel ik2_job_y_out]
    add     rcx, rdx
    mov     [rel ik2_rp_y_ptr], rcx

    ; Phase 1: precompute xsum -> parallel gate_up + SiTU
    mov     rdi, [rel ik2_rp_x_ptr]
    lea     rsi, [rel ik2_tls_scr + IK2_SCR_XSUM_OFF]
    mov     edx, IK2_GU_NB
    call    ik2_precompute_blk_sum1p5

    mov     dword [rel ik2_tp_mode], 1
    call    ik2_tp_dispatch_wait

    ; Phase 2: precompute hsum -> parallel down + weighted accum directly into y_out
    lea     rdi, [rel ik2_tls_scr + IK2_SCR_H_OFF]
    lea     rsi, [rel ik2_tls_scr + IK2_SCR_XSUM_OFF]
    mov     edx, IK2_DN_NB
    call    ik2_precompute_blk_sum1p5

    mov     dword [rel ik2_tp_mode], 2
    call    ik2_tp_dispatch_wait
    jmp     .rp_next_grp

.rp_grp_multi:
    ; --- Row-parallel m >= 2 ---
    ; Precompute xsum[k][0..35] for k = 0 .. m - 1 in shared ik2_tls_scr[0]
    xor     r13d, r13d                  ; k = 0
.rp_xsum_lp:
    cmp     r13d, [r12 + IK2_GRP_M]
    jae     .rp_xsum_done
    movzx   eax, byte [r12 + IK2_GRP_B_IDX + r13]
    imul    rax, rax, IK2_DIM_BYTES
    add     rax, [rel ik2_job_x_in]
    mov     rdi, rax
    imul    rsi, r13, IK2_XSUM_STRIDE
    lea     rdx, [rel ik2_tls_scr + IK2_SCR_XSUM_OFF]
    add     rsi, rdx
    mov     edx, IK2_GU_NB
    call    ik2_precompute_blk_sum1p5
    inc     r13d
    jmp     .rp_xsum_lp
.rp_xsum_done:

    ; Phase 1 (mode 3): parallel grouped gate_up + SiTU across threads
    mov     dword [rel ik2_tp_mode], 3
    call    ik2_tp_dispatch_wait

    ; Precompute hsum[k][0..17] for k = 0 .. m - 1
    xor     r13d, r13d                  ; k = 0
.rp_hsum_lp:
    cmp     r13d, [r12 + IK2_GRP_M]
    jae     .rp_hsum_done
    imul    rdi, r13, IK2_FFN_BYTES
    lea     rax, [rel ik2_tls_scr + IK2_SCR_H_OFF]
    add     rdi, rax
    imul    rsi, r13, IK2_XSUM_STRIDE
    lea     rax, [rel ik2_tls_scr + IK2_SCR_XSUM_OFF]
    add     rsi, rax
    mov     edx, IK2_DN_NB
    call    ik2_precompute_blk_sum1p5
    inc     r13d
    jmp     .rp_hsum_lp
.rp_hsum_done:

    ; Phase 2 (mode 4): parallel grouped down + weighted accum directly into y_out
    mov     dword [rel ik2_tp_mode], 4
    call    ik2_tp_dispatch_wait

.rp_next_grp:
    inc     r14
    jmp     .rp_grp_lp

.single_thread:
    mov     dword [rel ik2_grp_next], 0
    mov     dword [rel ik2_tp_mode], 0
    xor     edi, edi
    call    ik2_run_worker_slice
    mov     rbx, 1
    jmp     .reduce_tls

.reduce_tls:
    ; Sum all active thread-local buffers ik2_tls_y[tid] into ptr_y_out_batch
    mov     r12, [rel ik2_job_y_out]
    mov     r13, [rel ik2_job_B]
    imul    r13, r13, IK2_DIM_BYTES     ; total bytes to reduce (multiple of 128)
    lea     r14, [rel ik2_tls_y]
    lea     r15, [rel ik2_tls_used]
    xor     ecx, ecx                    ; tid = 0 .. rbx - 1
.red_tid:
    cmp     rcx, rbx
    jae     .ret_zero
    mov     rax, rcx
    shl     rax, 6
    cmp     dword [r15 + rax], 0
    je      .red_next
    imul    rdx, rcx, IK2_TLS_Y_STRIDE
    lea     rsi, [r14 + rdx]            ; src = &ik2_tls_y[tid][0][0]
    xor     eax, eax
.red_vec:
    cmp     rax, r13
    jae     .red_next
    vmovups ymm0, [r12 + rax]
    vmovups ymm1, [r12 + rax + 32]
    vmovups ymm2, [r12 + rax + 64]
    vmovups ymm3, [r12 + rax + 96]
    vaddps  ymm0, ymm0, [rsi + rax]
    vaddps  ymm1, ymm1, [rsi + rax + 32]
    vaddps  ymm2, ymm2, [rsi + rax + 64]
    vaddps  ymm3, ymm3, [rsi + rax + 96]
    vmovups [r12 + rax], ymm0
    vmovups [r12 + rax + 32], ymm1
    vmovups [r12 + rax + 64], ymm2
    vmovups [r12 + rax + 96], ymm3
    add     rax, 128
    jmp     .red_vec
.red_next:
    inc     rcx
    jmp     .red_tid

.ret_zero:
    vzeroupper
    xor     eax, eax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: ik2_tp_dispatch_wait()
; ============================================================================
ik2_tp_dispatch_wait:
    push    rbx
    push    r12
    sub     rsp, 8

    mov     rbx, [rel ik2_tp_n_threads]
    mov     r12d, 1
    lock xadd dword [rel ik2_tp_gen], r12d
    inc     r12d                        ; r12d = new_gen

    cmp     dword [rel ik2_tp_waiters], 0
    je      .dw_run_main
    lea     rdi, [rel ik2_tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.dw_run_main:
    xor     edi, edi                    ; tid = 0
    call    ik2_run_worker_slice

    lea     rdi, [rel ik2_tp_done_arr]
    mov     r8, 1
    mov     r9d, IK2_SPIN_WAIT
.dw_wait_tid:
    cmp     r8, rbx
    jae     .dw_done
    mov     rdx, r8
    shl     rdx, 6
.dw_spin_tid:
    cmp     dword [rdi + rdx], r12d
    je      .dw_next_tid
    test    r9d, r9d
    jz      .dw_yield
    pause
    dec     r9d
    jmp     .dw_spin_tid
.dw_yield:
    mov     eax, SYS_sched_yield
    syscall
    mov     r9d, IK2_SPIN_RETRY
    jmp     .dw_spin_tid
.dw_next_tid:
    inc     r8
    jmp     .dw_wait_tid

.dw_done:
    lfence
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: ik2_run_worker_slice(rdi = tid)
; Modes:
;   0 = group-parallel dynamic scheduling via lock xadd on ik2_grp_next
;   1 = row-parallel m==1 Phase 1 (gate_up + SiTU)
;   2 = row-parallel m==1 Phase 2 (down + weighted accum)
;   3 = row-parallel m>=2 Phase 1 (grouped gate_up + SiTU)
;   4 = row-parallel m>=2 Phase 2 (grouped down + weighted accum)
; ============================================================================
ik2_run_worker_slice:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12, rdi                    ; tid
    mov     eax, [rel ik2_tp_mode]
    cmp     eax, 1
    je      ik2_rp_phase1_gu
    cmp     eax, 2
    je      ik2_rp_phase2_dn
    cmp     eax, 3
    je      ik2_rp_phase3_gu_grp
    cmp     eax, 4
    je      ik2_rp_phase4_dn_grp

    ; --- Mode 0: Group-parallel dynamic scheduling ---
    lea     rax, [rel ik2_tls_used]
    mov     rcx, r12
    shl     rcx, 6
    mov     dword [rax + rcx], 0        ; not used yet

    ; Compute thread-local output and scratch bases
    imul    rbx, r12, IK2_TLS_Y_STRIDE
    lea     rax, [rel ik2_tls_y]
    add     rbx, rax                    ; rbx = &ik2_tls_y[tid][0][0]

    imul    r13, r12, IK2_TLS_SCR_STRIDE
    lea     rax, [rel ik2_tls_scr]
    add     r13, rax                    ; r13 = scratch base for tid

    mov     r15, [rel ik2_grp_count]    ; n_groups
    xor     r14d, r14d                  ; r14d = zeroed_tls_flag (0 = not yet zeroed)

.grp_dyn_lp:
    mov     eax, 1
    lock xadd dword [rel ik2_grp_next], eax
    cmp     rax, r15
    jae     ik2_rws_done

    ; Lazy-zero ik2_tls_y[tid] only on first claimed group
    test    r14d, r14d
    jnz     .grp_tls_ready
    mov     r14d, 1
    lea     rdx, [rel ik2_tls_used]
    mov     rcx, r12
    shl     rcx, 6
    mov     dword [rdx + rcx], 1

    mov     rcx, [rel ik2_job_B]
    imul    rcx, rcx, IK2_DIM_BYTES
    vxorps  ymm0, ymm0, ymm0
    xor     edx, edx
.zero_tls:
    cmp     rdx, rcx
    jae     .grp_tls_ready
    vmovaps [rbx + rdx], ymm0
    vmovaps [rbx + rdx + 32], ymm0
    vmovaps [rbx + rdx + 64], ymm0
    vmovaps [rbx + rdx + 96], ymm0
    add     rdx, 128
    jmp     .zero_tls

.grp_tls_ready:
    shl     rax, 6
    lea     rsi, [rel ik2_groups]
    add     rsi, rax                    ; rsi = &ik2_groups[g]

    mov     rdi, [rsi + IK2_GRP_EXP_OFF]
    add     rdi, [rel ik2_job_exp_base] ; rdi = expert_ptr

    cmp     dword [rsi + IK2_GRP_M], 1
    jg      .run_grp_multi

    ; m == 1 fast path
    movzx   eax, byte [rsi + IK2_GRP_B_IDX]
    vmovss  xmm0, [rsi + IK2_GRP_WEIGHT]
    imul    rdx, rax, IK2_DIM_BYTES
    mov     rsi, [rel ik2_job_x_in]
    add     rsi, rdx                    ; rsi = x_ptr
    lea     rdx, [rbx + rdx]            ; rdx = y_tls_ptr
    mov     rcx, r13                    ; rcx = scratch_ptr
    call    ik2_run_single_expert
    jmp     .grp_dyn_lp

.run_grp_multi:
    ; m >= 2 grouped path: rdi = expert_ptr, rsi = grp_ptr, rdx = tls_y_base, rcx = scratch_ptr
    mov     rdx, rbx
    mov     rcx, r13
    call    ik2_run_grouped_expert
    jmp     .grp_dyn_lp

ik2_rws_done:
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; --- Row-parallel m == 1 Phase 1 & 2 ---
ik2_rp_phase1_gu:
    mov     eax, IK2_GU_N
    xor     edx, edx
    div     qword [rel ik2_tp_n_threads] ; rax = chunk
    mov     r14, rax
    imul    r14, r12                    ; r0 = tid * chunk
    lea     r15, [r14 + rax]            ; r1 = r0 + chunk
    mov     rbx, rax                    ; save chunk

    mov     rdi, [rel ik2_rp_exp_ptr]
    mov     rsi, [rel ik2_rp_x_ptr]
    lea     rdx, [rel ik2_tls_scr]
    mov     rcx, r14                    ; r0
    mov     r8,  r15                    ; r1
    call    ik2_gu_range

    lea     rdi, [rel ik2_tls_scr + IK2_SCR_G_OFF]
    lea     rsi, [rel ik2_tls_scr + IK2_SCR_U_OFF]
    lea     rdx, [rel ik2_tls_scr + IK2_SCR_H_OFF]
    lea     rdi, [rdi + r14 * 4]
    lea     rsi, [rsi + r14 * 4]
    lea     rdx, [rdx + r14 * 4]
    mov     ecx, ebx                    ; chunk
    call    ik2_situ_vec_avx1
    jmp     ik2_rws_done

ik2_rp_phase2_dn:
    mov     eax, IK2_DN_N
    xor     edx, edx
    div     qword [rel ik2_tp_n_threads] ; rax = chunk
    mov     r14, rax
    imul    r14, r12                    ; r0 = tid * chunk
    lea     r15, [r14 + rax]            ; r1 = r0 + chunk

    mov     rdi, [rel ik2_rp_exp_ptr]
    lea     rsi, [rel ik2_tls_scr]
    mov     rdx, [rel ik2_rp_y_ptr]
    vmovss  xmm0, [rel ik2_rp_weight]
    mov     rcx, r14                    ; r0
    mov     r8,  r15                    ; r1
    call    ik2_dn_range
    jmp     ik2_rws_done

; --- Row-parallel m >= 2 Phase 3 (grouped gate_up + SiTU) & Phase 4 (grouped down) ---
ik2_rp_phase3_gu_grp:
    mov     eax, IK2_GU_N
    xor     edx, edx
    div     qword [rel ik2_tp_n_threads] ; rax = chunk (multiple of 8)
    mov     r14, rax
    imul    r14, r12                    ; r0 = tid * chunk
    lea     r15, [r14 + rax]            ; r1 = r0 + chunk
    mov     rbx, rax                    ; rbx = chunk

    mov     rdi, [rel ik2_rp_exp_ptr]
    mov     rsi, [rel ik2_rp_grp_ptr]
    mov     rdx, [rel ik2_job_x_in]
    lea     rcx, [rel ik2_tls_scr]
    mov     r8,  r14                    ; r0
    mov     r9,  r15                    ; r1
    call    ik2_gu_range_grp

    ; Apply SiTU on [r0..r1) for each k = 0 .. m - 1
    mov     r12, [rel ik2_rp_grp_ptr]
    xor     r13d, r13d                  ; k = 0
.rp3_situ_lp:
    cmp     r13d, [r12 + IK2_GRP_M]
    jae     ik2_rws_done
    imul    rax, r13, IK2_FFN_BYTES
    lea     rcx, [rax + r14*4]
    lea     rdi, [rel ik2_tls_scr + IK2_SCR_G_OFF]
    lea     rsi, [rel ik2_tls_scr + IK2_SCR_U_OFF]
    lea     rdx, [rel ik2_tls_scr + IK2_SCR_H_OFF]
    add     rdi, rcx
    add     rsi, rcx
    add     rdx, rcx
    mov     ecx, ebx                    ; chunk
    call    ik2_situ_vec_avx1
    inc     r13d
    jmp     .rp3_situ_lp

ik2_rp_phase4_dn_grp:
    mov     eax, IK2_DN_N
    xor     edx, edx
    div     qword [rel ik2_tp_n_threads] ; rax = chunk
    mov     r14, rax
    imul    r14, r12                    ; r0 = tid * chunk
    lea     r15, [r14 + rax]            ; r1 = r0 + chunk

    mov     rdi, [rel ik2_rp_exp_ptr]
    mov     rsi, [rel ik2_rp_grp_ptr]
    lea     rdx, [rel ik2_tls_scr]
    mov     rcx, [rel ik2_job_y_out]
    mov     r8,  r14                    ; r0
    mov     r9,  r15                    ; r1
    call    ik2_dn_range_grp
    jmp     ik2_rws_done

; ============================================================================
; Internal: ik2_run_single_expert(
;     rdi = expert_ptr,    (+0: gate_up, +1492992: down)
;     rsi = x_ptr,         (const float[2304])
;     rdx = y_tls_ptr,     (float[2304], accumulated += weight * out)
;     rcx = scratch_ptr,   (g_buf, u_buf, h_buf, xsum)
;     xmm0 = weight        (float32)
; )
; ============================================================================
ik2_run_single_expert:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 16B aligned (6 pushes = 48 + 40 = 88 + 8 ret = 96)

    mov     [rsp + 0],  rdi             ; expert_ptr
    mov     [rsp + 8],  rsi             ; x_ptr
    mov     [rsp + 16], rdx             ; y_tls_ptr
    mov     [rsp + 24], rcx             ; scratch_ptr
    vmovss  [rsp + 32], xmm0            ; weight

    ; --- Step 1: Precompute xsum[0..35] = 1.5f * sum_{i=0..63} x[bi*64 + i] ---
    mov     rdi, rsi                    ; x_ptr
    lea     rsi, [rcx + IK2_SCR_XSUM_OFF]
    mov     edx, IK2_GU_NB              ; 36 blocks
    call    ik2_precompute_blk_sum1p5

    ; --- Step 2: Fused gate_up Q2_0 matvec [0..1152) ---
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp + 24]
    xor     ecx, ecx
    mov     r8d, IK2_GU_N
    call    ik2_gu_range

    ; --- Step 3: Vectorized AVX1 SiTU(g_buf, u_buf) -> h_buf[1152] ---
    mov     r15, [rsp + 24]
    lea     rdi, [r15 + IK2_SCR_G_OFF]
    lea     rsi, [r15 + IK2_SCR_U_OFF]
    lea     rdx, [r15 + IK2_SCR_H_OFF]
    mov     ecx, IK2_GU_N
    call    ik2_situ_vec_avx1

    ; --- Step 4: Precompute hsum[0..17] = 1.5f * sum_{i=0..63} h[bi*64 + i] ---
    lea     rdi, [r15 + IK2_SCR_H_OFF]
    lea     rsi, [r15 + IK2_SCR_XSUM_OFF]
    mov     edx, IK2_DN_NB
    call    ik2_precompute_blk_sum1p5

    ; --- Step 5: Q2_0 down projection [0..2304) + weighted accum ---
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 24]
    mov     rdx, [rsp + 16]
    vmovss  xmm0, [rsp + 32]
    xor     ecx, ecx
    mov     r8d, IK2_DN_N
    call    ik2_dn_range

    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: ik2_run_grouped_expert(
;     rdi = expert_ptr,    (+0: gate_up, +1492992: down)
;     rsi = grp_ptr,       (const Ik2MissGroup *, m >= 2)
;     rdx = tls_y_base,    (float[8][2304])
;     rcx = scratch_ptr    (per-thread scratch)
; )
; ============================================================================
ik2_run_grouped_expert:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 16B aligned

    mov     r12, rdi                    ; expert_ptr
    mov     r13, rsi                    ; grp_ptr
    mov     r14, rdx                    ; tls_y_base
    mov     r15, rcx                    ; scratch_ptr
    mov     ebp, [r13 + IK2_GRP_M]      ; m (2..8)

    ; --- Step 1: Precompute xsum[k][0..35] for k = 0 .. m - 1 ---
    xor     ebx, ebx
.ge_xsum_lp:
    cmp     ebx, ebp
    jae     .ge_xsum_done
    movzx   eax, byte [r13 + IK2_GRP_B_IDX + rbx]
    imul    rax, rax, IK2_DIM_BYTES
    add     rax, [rel ik2_job_x_in]
    mov     rdi, rax
    imul    rsi, rbx, IK2_XSUM_STRIDE
    lea     rsi, [r15 + rsi + IK2_SCR_XSUM_OFF]
    mov     edx, IK2_GU_NB
    call    ik2_precompute_blk_sum1p5
    inc     ebx
    jmp     .ge_xsum_lp
.ge_xsum_done:

    ; --- Step 2: Grouped gate_up [0..1152) reading each weight row ONCE ---
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, [rel ik2_job_x_in]
    mov     rcx, r15
    xor     r8d, r8d
    mov     r9d, IK2_GU_N
    call    ik2_gu_range_grp

    ; --- Step 3: SiTU(g_buf[k], u_buf[k]) -> h_buf[k] for k = 0 .. m - 1 ---
    xor     ebx, ebx
.ge_situ_lp:
    cmp     ebx, ebp
    jae     .ge_situ_done
    imul    rax, rbx, IK2_FFN_BYTES
    lea     rdi, [r15 + rax + IK2_SCR_G_OFF]
    lea     rsi, [r15 + rax + IK2_SCR_U_OFF]
    lea     rdx, [r15 + rax + IK2_SCR_H_OFF]
    mov     ecx, IK2_GU_N
    call    ik2_situ_vec_avx1
    inc     ebx
    jmp     .ge_situ_lp
.ge_situ_done:

    ; --- Step 4: Precompute hsum[k][0..17] for k = 0 .. m - 1 ---
    xor     ebx, ebx
.ge_hsum_lp:
    cmp     ebx, ebp
    jae     .ge_hsum_done
    imul    rdi, rbx, IK2_FFN_BYTES
    lea     rdi, [r15 + rdi + IK2_SCR_H_OFF]
    imul    rsi, rbx, IK2_XSUM_STRIDE
    lea     rsi, [r15 + rsi + IK2_SCR_XSUM_OFF]
    mov     edx, IK2_DN_NB
    call    ik2_precompute_blk_sum1p5
    inc     ebx
    jmp     .ge_hsum_lp
.ge_hsum_done:

    ; --- Step 5: Grouped down [0..2304) reading each weight row ONCE ---
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r15
    mov     rcx, r14
    xor     r8d, r8d
    mov     r9d, IK2_DN_N
    call    ik2_dn_range_grp

    vzeroupper
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: ik2_q2_row_dot4(
;     rdi = row_ptr,          (Q2_0 row: qbytes quants + n_blocks fp16 scales)
;     rsi = x_ptrs,           (const float *[4])
;     rdx = xsum_ptrs,        (const float *[4])
;     ecx = n_blocks,         (36 for gate_up, 18 for down)
;     r8d = qbytes,           (576 for gate_up, 288 for down)
;     r9  = prefetch_row_ptr  (next Q2_0 row to prefetcht0)
; ) -> xmm0 = [dot0, dot1, dot2, dot3]
;
; Unpacks each 8-weight Q2_0 chunk ONCE into ymm0 and multiplies-accumulates
; against 4 input vectors in ymm2..ymm5 with ZERO register spills.
; Converts each block's fp16 scale ONCE and applies to all 4 vectors packed.
; ============================================================================
ik2_q2_row_dot4:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    vmovdqa xmm10, [rel shuf_b0]
    vmovdqa xmm11, [rel shuf_b1]
    vmovdqa xmm12, [rel w_shift_mul]
    vmovdqa xmm13, [rel i_mask3]

    lea     rbx, [rdi + r8]             ; rbx = scale_ptr (row_ptr + qbytes)
    mov     rbp, rdx                    ; rbp = xsum_ptrs
    mov     r15, r9                     ; r15 = prefetch_row_ptr
    mov     r9d, ecx                    ; r9  = n_blocks

    ; Prefetch next row's scale block(s)
    prefetcht0 [r15 + r8]
    prefetcht0 [r15 + r8 + 64]

    mov     r11, [rsi + 0]              ; x0
    mov     r12, [rsi + 8]              ; x1
    mov     r13, [rsi + 16]             ; x2
    mov     r14, [rsi + 24]             ; x3

    vxorps  xmm7, xmm7, xmm7            ; row_acc[0..3] packed in xmm7
    xor     r8d, r8d                    ; bi = 0 .. n_blocks - 1

.d4_blk_lp:
    cmp     r8, r9
    jae     .d4_done

    ; Prefetch 1 cache line of next row every 4 blocks (4 * 16B = 64B)
    test    r8d, 3
    jnz     .d4_no_pf
    mov     rax, r8
    shl     rax, 4
    prefetcht0 [r15 + rax]
.d4_no_pf:

    vmovdqu xmm6, [rdi]                 ; 16 B quants (64 weights)
    vxorps  ymm2, ymm2, ymm2            ; blk_acc_0
    vxorps  ymm3, ymm3, ymm3            ; blk_acc_1
    vxorps  ymm4, ymm4, ymm4            ; blk_acc_2
    vxorps  ymm5, ymm5, ymm5            ; blk_acc_3

%assign __k 0
%rep 8
    vpshufb     xmm0, xmm6, xmm10
    vpshufb     xmm1, xmm6, xmm11
    vpmullw     xmm0, xmm0, xmm12
    vpmullw     xmm1, xmm1, xmm12
    vpsrld      xmm0, xmm0, 6
    vpsrld      xmm1, xmm1, 6
    vpand       xmm0, xmm0, xmm13
    vpand       xmm1, xmm1, xmm13
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0              ; ymm0 = 8 unpacked float weights (0..3)

    vmulps      ymm1, ymm0, [r11 + __k*32]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + __k*32]
    vaddps      ymm3, ymm3, ymm1
    vmulps      ymm1, ymm0, [r13 + __k*32]
    vaddps      ymm4, ymm4, ymm1
    vmulps      ymm1, ymm0, [r14 + __k*32]
    vaddps      ymm5, ymm5, ymm1
%if __k < 7
    vpsrldq     xmm6, xmm6, 2
%endif
%assign __k __k + 1
%endrep

    ; Packed horizontal sum of ymm2..ymm5 -> xmm2 = [s0, s1, s2, s3]
    vextractf128 xmm0, ymm2, 1
    vaddps      xmm2, xmm2, xmm0
    vextractf128 xmm0, ymm3, 1
    vaddps      xmm3, xmm3, xmm0
    vextractf128 xmm0, ymm4, 1
    vaddps      xmm4, xmm4, xmm0
    vextractf128 xmm0, ymm5, 1
    vaddps      xmm5, xmm5, xmm0
    vhaddps     xmm2, xmm2, xmm3
    vhaddps     xmm4, xmm4, xmm5
    vhaddps     xmm2, xmm2, xmm4        ; xmm2 = [sum0, sum1, sum2, sum3]

    ; Convert fp16 block scale ONCE and broadcast to all 4 lanes of xmm15
    movzx       eax, word [rbx + r8*2]
    call        ik2_fp16_to_f32         ; xmm0 = d (clobbers eax, ecx, edx, r10d, xmm0)
    vshufps     xmm15, xmm0, xmm0, 0

    ; Gather [xsum0[bi], xsum1[bi], xsum2[bi], xsum3[bi]] into xmm0
    mov         rax, [rbp + 0]
    vmovss      xmm0, [rax + r8*4]
    mov         rax, [rbp + 8]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x10
    mov         rax, [rbp + 16]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x20
    mov         rax, [rbp + 24]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x30

    vsubps      xmm2, xmm2, xmm0
    vmulps      xmm2, xmm2, xmm15
    vaddps      xmm7, xmm7, xmm2

    add         rdi, 16
    add         r11, 256
    add         r12, 256
    add         r13, 256
    add         r14, 256
    inc         r8
    jmp         .d4_blk_lp

.d4_done:
    vmovaps     xmm0, xmm7
    pop         r15
    pop         r14
    pop         r13
    pop         r12
    pop         rbp
    pop         rbx
    ret

; ============================================================================
; Internal: ik2_q2_row_dot2(
;     rdi = row_ptr,
;     rsi = x_ptrs,           (const float *[2])
;     rdx = xsum_ptrs,        (const float *[2])
;     ecx = n_blocks,
;     r8d = qbytes,
;     r9  = prefetch_row_ptr
; ) -> xmm0 = [dot0, dot1, ?, ?]
; ============================================================================
ik2_q2_row_dot2:
    push    rbx
    push    rbp
    push    r12
    push    r15

    vmovdqa xmm10, [rel shuf_b0]
    vmovdqa xmm11, [rel shuf_b1]
    vmovdqa xmm12, [rel w_shift_mul]
    vmovdqa xmm13, [rel i_mask3]

    lea     rbx, [rdi + r8]             ; scale_ptr
    mov     rbp, rdx                    ; xsum_ptrs
    mov     r15, r9                     ; prefetch_row_ptr
    mov     r9d, ecx                    ; n_blocks

    prefetcht0 [r15 + r8]
    prefetcht0 [r15 + r8 + 64]

    mov     r11, [rsi + 0]              ; x0
    mov     r12, [rsi + 8]              ; x1

    vxorps  xmm7, xmm7, xmm7            ; row_acc[0..1]
    xor     r8d, r8d                    ; bi = 0

.d2_blk_lp:
    cmp     r8, r9
    jae     .d2_done

    test    r8d, 3
    jnz     .d2_no_pf
    mov     rax, r8
    shl     rax, 4
    prefetcht0 [r15 + rax]
.d2_no_pf:

    vmovdqu xmm6, [rdi]
    vxorps  ymm2, ymm2, ymm2            ; blk_acc_0
    vxorps  ymm3, ymm3, ymm3            ; blk_acc_1

%assign __k 0
%rep 8
    vpshufb     xmm0, xmm6, xmm10
    vpshufb     xmm1, xmm6, xmm11
    vpmullw     xmm0, xmm0, xmm12
    vpmullw     xmm1, xmm1, xmm12
    vpsrld      xmm0, xmm0, 6
    vpsrld      xmm1, xmm1, 6
    vpand       xmm0, xmm0, xmm13
    vpand       xmm1, xmm1, xmm13
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0

    vmulps      ymm1, ymm0, [r11 + __k*32]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + __k*32]
    vaddps      ymm3, ymm3, ymm1
%if __k < 7
    vpsrldq     xmm6, xmm6, 2
%endif
%assign __k __k + 1
%endrep

    vextractf128 xmm0, ymm2, 1
    vaddps      xmm2, xmm2, xmm0
    vextractf128 xmm0, ymm3, 1
    vaddps      xmm3, xmm3, xmm0
    vhaddps     xmm2, xmm2, xmm3
    vhaddps     xmm2, xmm2, xmm2        ; [sum0, sum1, sum0, sum1]

    movzx       eax, word [rbx + r8*2]
    call        ik2_fp16_to_f32
    vshufps     xmm15, xmm0, xmm0, 0

    mov         rax, [rbp + 0]
    vmovss      xmm0, [rax + r8*4]
    mov         rax, [rbp + 8]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x10

    vsubps      xmm2, xmm2, xmm0
    vmulps      xmm2, xmm2, xmm15
    vaddps      xmm7, xmm7, xmm2

    add         rdi, 16
    add         r11, 256
    add         r12, 256
    inc         r8
    jmp         .d2_blk_lp

.d2_done:
    vmovaps     xmm0, xmm7
    pop         r15
    pop         r12
    pop         rbp
    pop         rbx
    ret

; ============================================================================
; Internal: ik2_gu_range_grp(
;     rdi = expert_ptr,
;     rsi = grp_ptr,
;     rdx = x_in_batch,
;     rcx = scratch_ptr,
;     r8  = r0,
;     r9  = r1
; )
; Reads each gate row and each up row ONCE from RAM and evaluates all m
; vectors in tiles of up to 4 (2nd tile for m=5..8 hits L1d cache).
; ============================================================================
ik2_gu_range_grp:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack frame (168 B -> 6*8 + 168 + 8 = 224, 16B aligned):
    ;   [rsp +   0 ..  63] : x_ptrs[8]
    ;   [rsp +  64 .. 127] : xsum_ptrs[8]
    ;   [rsp + 128]        : r1
    ;   [rsp + 136]        : m (u64)
    ;   [rsp + 144]        : scratch_ptr
    sub     rsp, 168

    mov     [rsp + 128], r9             ; r1
    mov     eax, [rsi + IK2_GRP_M]
    mov     [rsp + 136], rax            ; m
    mov     [rsp + 144], rcx            ; scratch_ptr

    ; Build x_ptrs[0..7] and xsum_ptrs[0..7] (pad unused lanes with lane 0)
    xor     r10d, r10d
.gug_prep_lp:
    cmp     r10, 8
    jae     .gug_prep_done
    mov     r11, r10
    cmp     r11, [rsp + 136]
    jb      .gug_valid_k
    xor     r11d, r11d                  ; pad with k = 0
.gug_valid_k:
    movzx   eax, byte [rsi + IK2_GRP_B_IDX + r11]
    imul    rax, rax, IK2_DIM_BYTES
    add     rax, rdx
    mov     [rsp + r10*8], rax
    imul    rax, r11, IK2_XSUM_STRIDE
    lea     rax, [rcx + rax + IK2_SCR_XSUM_OFF]
    mov     [rsp + 64 + r10*8], rax
    inc     r10
    jmp     .gug_prep_lp
.gug_prep_done:

    imul    rax, r8, IK2_GU_ROW_B
    lea     r12, [rdi + rax]            ; g_row_ptr = expert_ptr + r0 * 648
    lea     r13, [r12 + IK2_GU_HALF_B]  ; u_row_ptr = g_row_ptr + 1152 * 648
    mov     rbx, r8                     ; r = r0 .. r1 - 1
    mov     r15, [rsp + 144]            ; scratch_ptr

.gug_row_lp:
    cmp     rbx, [rsp + 128]
    jae     .gug_done

    ; Compute prefetch pointer for next g_row / u_row (clamp at last row)
    lea     r14, [rbx + 1]
    xor     ebp, ebp
    cmp     r14, [rsp + 128]
    jae     .gug_pf_zero
    mov     ebp, IK2_GU_ROW_B
.gug_pf_zero:
    ; --- Gate row: tile 0 (k = 0..min(m,4)-1) ---
    mov     rdi, r12
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 64]
    mov     ecx, IK2_GU_NB
    mov     r8d, IK2_GU_QBYTES
    lea     r9,  [r12 + rbp]
    mov     r14, [rsp + 136]            ; m
    cmp     r14, 2
    jbe     .gug_g0_dot2
    call    ik2_q2_row_dot4
    jmp     .gug_g0_store
.gug_g0_dot2:
    call    ik2_q2_row_dot2
.gug_g0_store:
    ; Store min(m, 4) lanes into g_buf[0..rem-1][r]
    lea     rax, [r15 + IK2_SCR_G_OFF + rbx*4]
    vmovss  [rax], xmm0
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + IK2_FFN_BYTES], xmm1
    cmp     r14, 3
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + IK2_FFN_BYTES*2], xmm1
    cmp     r14, 4
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + IK2_FFN_BYTES*3], xmm1

    ; --- Gate row: tile 1 (k = 4..m-1, only if m > 4; g_row is hot in L1d!) ---
    cmp     r14, 4
    jbe     .gug_g_done
    mov     rdi, r12
    lea     rsi, [rsp + 32]
    lea     rdx, [rsp + 96]
    mov     ecx, IK2_GU_NB
    mov     r8d, IK2_GU_QBYTES
    lea     r9,  [r12 + rbp]
    cmp     r14, 6
    jbe     .gug_g1_dot2
    call    ik2_q2_row_dot4
    jmp     .gug_g1_store
.gug_g1_dot2:
    call    ik2_q2_row_dot2
.gug_g1_store:
    lea     rax, [r15 + IK2_SCR_G_OFF + IK2_FFN_BYTES*4 + rbx*4]
    vmovss  [rax], xmm0
    cmp     r14, 6
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + IK2_FFN_BYTES], xmm1
    cmp     r14, 7
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + IK2_FFN_BYTES*2], xmm1
    cmp     r14, 8
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + IK2_FFN_BYTES*3], xmm1
.gug_g_done:

    ; --- Up row: tile 0 (k = 0..min(m,4)-1) ---
    mov     rdi, r13
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 64]
    mov     ecx, IK2_GU_NB
    mov     r8d, IK2_GU_QBYTES
    lea     r9,  [r13 + rbp]
    cmp     r14, 2
    jbe     .gug_u0_dot2
    call    ik2_q2_row_dot4
    jmp     .gug_u0_store
.gug_u0_dot2:
    call    ik2_q2_row_dot2
.gug_u0_store:
    lea     rax, [r15 + IK2_SCR_U_OFF + rbx*4]
    vmovss  [rax], xmm0
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + IK2_FFN_BYTES], xmm1
    cmp     r14, 3
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + IK2_FFN_BYTES*2], xmm1
    cmp     r14, 4
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + IK2_FFN_BYTES*3], xmm1

    ; --- Up row: tile 1 (k = 4..m-1, only if m > 4; u_row is hot in L1d!) ---
    cmp     r14, 4
    jbe     .gug_u_done
    mov     rdi, r13
    lea     rsi, [rsp + 32]
    lea     rdx, [rsp + 96]
    mov     ecx, IK2_GU_NB
    mov     r8d, IK2_GU_QBYTES
    lea     r9,  [r13 + rbp]
    cmp     r14, 6
    jbe     .gug_u1_dot2
    call    ik2_q2_row_dot4
    jmp     .gug_u1_store
.gug_u1_dot2:
    call    ik2_q2_row_dot2
.gug_u1_store:
    lea     rax, [r15 + IK2_SCR_U_OFF + IK2_FFN_BYTES*4 + rbx*4]
    vmovss  [rax], xmm0
    cmp     r14, 6
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + IK2_FFN_BYTES], xmm1
    cmp     r14, 7
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + IK2_FFN_BYTES*2], xmm1
    cmp     r14, 8
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + IK2_FFN_BYTES*3], xmm1
.gug_u_done:

    add     r12, IK2_GU_ROW_B
    add     r13, IK2_GU_ROW_B
    inc     rbx
    jmp     .gug_row_lp

.gug_done:
    vzeroupper
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: ik2_dn_range_grp(
;     rdi = expert_ptr,
;     rsi = grp_ptr,
;     rdx = scratch_ptr,
;     rcx = y_base_ptr,
;     r8  = r0,
;     r9  = r1
; )
; Reads each down row ONCE from RAM, evaluates all m vectors in tiles of up
; to 4, scales by grp.weight[k], and accumulates into y_base_ptr[b_idx[k]][r].
; ============================================================================
ik2_dn_range_grp:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack frame (232 B -> 6*8 + 232 + 8 = 288, 16B aligned):
    ;   [rsp +   0 ..  63] : h_ptrs[8]
    ;   [rsp +  64 .. 127] : hsum_ptrs[8]
    ;   [rsp + 128 .. 191] : y_ptrs[8]
    ;   [rsp + 192]        : r1
    ;   [rsp + 200]        : m (u64)
    ;   [rsp + 208]        : grp_ptr
    sub     rsp, 232

    mov     [rsp + 192], r9             ; r1
    mov     eax, [rsi + IK2_GRP_M]
    mov     [rsp + 200], rax            ; m
    mov     [rsp + 208], rsi            ; grp_ptr

    ; Build h_ptrs[0..7], hsum_ptrs[0..7], y_ptrs[0..7]
    xor     r10d, r10d
.dng_prep_lp:
    cmp     r10, 8
    jae     .dng_prep_done
    mov     r11, r10
    cmp     r11, [rsp + 200]
    jb      .dng_valid_k
    xor     r11d, r11d
.dng_valid_k:
    imul    rax, r11, IK2_FFN_BYTES
    lea     rax, [rdx + rax + IK2_SCR_H_OFF]
    mov     [rsp + r10*8], rax
    imul    rax, r11, IK2_XSUM_STRIDE
    lea     rax, [rdx + rax + IK2_SCR_XSUM_OFF]
    mov     [rsp + 64 + r10*8], rax
    movzx   eax, byte [rsi + IK2_GRP_B_IDX + r11]
    imul    rax, rax, IK2_DIM_BYTES
    add     rax, rcx
    mov     [rsp + 128 + r10*8], rax
    inc     r10
    jmp     .dng_prep_lp
.dng_prep_done:

    imul    rax, r8, IK2_DN_ROW_B
    lea     r12, [rdi + IK2_EXP_GATE_UP_B]
    add     r12, rax                    ; dn_row_ptr = down + r0 * 324
    mov     r13, [rsp + 208]            ; grp_ptr (for weights)
    mov     r14, [rsp + 200]            ; m
    mov     rbx, r8                     ; r = r0 .. r1 - 1

.dng_row_lp:
    cmp     rbx, [rsp + 192]
    jae     .dng_done

    lea     rax, [rbx + 1]
    xor     ebp, ebp
    cmp     rax, [rsp + 192]
    jae     .dng_pf_zero
    mov     ebp, IK2_DN_ROW_B
.dng_pf_zero:
    ; --- Down row: tile 0 (k = 0..min(m,4)-1) ---
    mov     rdi, r12
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 64]
    mov     ecx, IK2_DN_NB
    mov     r8d, IK2_DN_QBYTES
    lea     r9,  [r12 + rbp]
    cmp     r14, 2
    jbe     .dng_t0_dot2
    call    ik2_q2_row_dot4
    jmp     .dng_t0_accum
.dng_t0_dot2:
    call    ik2_q2_row_dot2
.dng_t0_accum:
    vmulps  xmm0, xmm0, [r13 + IK2_GRP_WEIGHT]
    mov     rax, [rsp + 128]
    vaddss  xmm1, xmm0, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    vshufps xmm2, xmm0, xmm0, 1
    mov     rax, [rsp + 136]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    cmp     r14, 3
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 2
    mov     rax, [rsp + 144]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    cmp     r14, 4
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 3
    mov     rax, [rsp + 152]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    ; --- Down row: tile 1 (k = 4..m-1, only if m > 4; dn_row is hot in L1d!) ---
    cmp     r14, 4
    jbe     .dng_next_row
    mov     rdi, r12
    lea     rsi, [rsp + 32]
    lea     rdx, [rsp + 96]
    mov     ecx, IK2_DN_NB
    mov     r8d, IK2_DN_QBYTES
    lea     r9,  [r12 + rbp]
    cmp     r14, 6
    jbe     .dng_t1_dot2
    call    ik2_q2_row_dot4
    jmp     .dng_t1_accum
.dng_t1_dot2:
    call    ik2_q2_row_dot2
.dng_t1_accum:
    vmulps  xmm0, xmm0, [r13 + IK2_GRP_WEIGHT + 16]
    mov     rax, [rsp + 160]
    vaddss  xmm1, xmm0, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    cmp     r14, 6
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 1
    mov     rax, [rsp + 168]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    cmp     r14, 7
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 2
    mov     rax, [rsp + 176]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    cmp     r14, 8
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 3
    mov     rax, [rsp + 184]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

.dng_next_row:
    add     r12, IK2_DN_ROW_B
    inc     rbx
    jmp     .dng_row_lp

.dng_done:
    vzeroupper
    add     rsp, 232
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: ik2_gu_range(rdi=expert_ptr, rsi=x_ptr, rdx=scratch_ptr, rcx=r0, r8=r1)
; Fast m==1 fused gate_up kernel with prefetcht0 lookahead for next Q2_0 rows.
; ============================================================================
ik2_gu_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; [rsp+0] = r1
    mov     [rsp + 0], r8

    vmovdqa xmm10, [rel shuf_b0]
    vmovdqa xmm11, [rel shuf_b1]
    vmovdqa xmm12, [rel w_shift_mul]
    vmovdqa xmm13, [rel i_mask3]

    imul    rax, rcx, IK2_GU_ROW_B
    lea     r12, [rdi + rax]            ; g_row_ptr = expert_ptr + r0 * 648
    lea     r13, [r12 + IK2_GU_HALF_B]  ; u_row_ptr = g_row_ptr + 1152 * 648
    mov     r14, rsi                    ; x_ptr
    mov     r15, rdx                    ; scratch_ptr
    lea     rbp, [r15 + IK2_SCR_XSUM_OFF] ; xsum_ptr
    mov     rbx, rcx                    ; r = r0 .. r1 - 1

.gu_row_lp:
    cmp     rbx, [rsp + 0]
    jae     .gu_done

    ; Prefetch next row's scale lines (g and u)
    prefetcht0 [r12 + IK2_GU_ROW_B + IK2_GU_QBYTES]
    prefetcht0 [r13 + IK2_GU_ROW_B + IK2_GU_QBYTES]

    vxorps  xmm14, xmm14, xmm14         ; row_acc_g = 0.0
    vxorps  xmm15, xmm15, xmm15         ; row_acc_u = 0.0
    xor     r8d, r8d                    ; bi = 0 .. 35

.gu_blk_lp:
    cmp     r8d, IK2_GU_NB
    jae     .gu_row_store

    mov     r9, r8
    shl     r9, 4                       ; bi * 16 (quant byte offset)
    test    r8d, 3
    jnz     .gu_no_pf
    prefetcht0 [r12 + r9 + IK2_GU_ROW_B]
    prefetcht0 [r13 + r9 + IK2_GU_ROW_B]
.gu_no_pf:
    vmovdqu xmm6, [r12 + r9]            ; 16 B quants for g (64 weights)
    vmovdqu xmm7, [r13 + r9]            ; 16 B quants for u (64 weights)

    mov     r9, r8
    shl     r9, 8                       ; bi * 256 (64 floats in x)
    lea     r11, [r14 + r9]             ; &x[bi*64]

    vxorps  ymm8, ymm8, ymm8            ; blk_acc_g
    vxorps  ymm9, ymm9, ymm9            ; blk_acc_u

    ; Unroll 8 chunks of 8 weights (= 64 weights)
%assign __k 0
%rep 8
    vmovups     ymm5, [r11 + __k*32]

    vpshufb     xmm0, xmm6, xmm10
    vpshufb     xmm1, xmm6, xmm11
    vpshufb     xmm2, xmm7, xmm10
    vpshufb     xmm3, xmm7, xmm11

    vpmullw     xmm0, xmm0, xmm12
    vpmullw     xmm1, xmm1, xmm12
    vpmullw     xmm2, xmm2, xmm12
    vpmullw     xmm3, xmm3, xmm12

    vpsrld      xmm0, xmm0, 6
    vpsrld      xmm1, xmm1, 6
    vpsrld      xmm2, xmm2, 6
    vpsrld      xmm3, xmm3, 6

    vpand       xmm0, xmm0, xmm13
    vpand       xmm1, xmm1, xmm13
    vpand       xmm2, xmm2, xmm13
    vpand       xmm3, xmm3, xmm13

    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2

    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2
%if __k < 7
    vpsrldq     xmm6, xmm6, 2
    vpsrldq     xmm7, xmm7, 2
%endif
%assign __k __k + 1
%endrep

    ; Horizontal sum blk_acc_g (ymm8) -> xmm4
    vextractf128 xmm0, ymm8, 1
    vaddps      xmm4, xmm8, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r12 + IK2_GU_QBYTES + r8*2]
    call        ik2_fp16_to_f32         ; xmm0 = d_g (clobbers eax, ecx, edx, r10d, xmm0)
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm14, xmm14, xmm4

    ; Horizontal sum blk_acc_u (ymm9) -> xmm4
    vextractf128 xmm0, ymm9, 1
    vaddps      xmm4, xmm9, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r13 + IK2_GU_QBYTES + r8*2]
    call        ik2_fp16_to_f32         ; xmm0 = d_u
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm15, xmm15, xmm4

    inc         r8d
    jmp         .gu_blk_lp

.gu_row_store:
    vmovss      [r15 + IK2_SCR_G_OFF + rbx*4], xmm14
    vmovss      [r15 + IK2_SCR_U_OFF + rbx*4], xmm15
    add         r12, IK2_GU_ROW_B
    add         r13, IK2_GU_ROW_B
    inc         rbx
    jmp         .gu_row_lp

.gu_done:
    vzeroupper
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: ik2_dn_range(rdi=expert_ptr, rsi=scratch_ptr, rdx=y_ptr,
;                        xmm0=weight, rcx=r0, r8=r1)
; Fast m==1 2-row down kernel with prefetcht0 lookahead for next Q2_0 rows.
; ============================================================================
ik2_dn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; [rsp+32] = weight, [rsp+0] = r1
    mov     [rsp + 0], r8
    vmovss  [rsp + 32], xmm0

    vmovdqa xmm10, [rel shuf_b0]
    vmovdqa xmm11, [rel shuf_b1]
    vmovdqa xmm12, [rel w_shift_mul]
    vmovdqa xmm13, [rel i_mask3]

    imul    rax, rcx, IK2_DN_ROW_B
    lea     r12, [rdi + IK2_EXP_GATE_UP_B]
    add     r12, rax                    ; down_ptr (row r0)
    lea     r13, [r12 + IK2_DN_ROW_B]   ; down_ptr (row r0 + 1)
    lea     r14, [rsi + IK2_SCR_H_OFF]  ; h_buf
    lea     rbp, [rsi + IK2_SCR_XSUM_OFF] ; hsum_ptr
    mov     r15, rdx                    ; y_ptr
    mov     rbx, rcx                    ; r = r0, r0+2, ..., r1 - 2

.dn_row_lp:
    cmp     rbx, [rsp + 0]
    jae     .dn_done

    prefetcht0 [r12 + IK2_DN_ROW_B*2 + IK2_DN_QBYTES]
    prefetcht0 [r13 + IK2_DN_ROW_B*2 + IK2_DN_QBYTES]

    vxorps      xmm14, xmm14, xmm14     ; row_acc_0 = 0.0
    vxorps      xmm15, xmm15, xmm15     ; row_acc_1 = 0.0
    xor         r8d, r8d                ; bi = 0 .. 17

.dn_blk_lp:
    cmp         r8d, IK2_DN_NB
    jae         .dn_row_store

    mov         r9, r8
    shl         r9, 4                   ; bi * 16
    test        r8d, 3
    jnz         .dn_no_pf
    prefetcht0  [r12 + r9 + IK2_DN_ROW_B*2]
    prefetcht0  [r13 + r9 + IK2_DN_ROW_B*2]
.dn_no_pf:
    vmovdqu     xmm6, [r12 + r9]        ; 16 B quants for row r
    vmovdqu     xmm7, [r13 + r9]        ; 16 B quants for row r + 1

    mov         r9, r8
    shl         r9, 8                   ; bi * 256
    lea         r11, [r14 + r9]         ; &h[bi*64]

    vxorps      ymm8, ymm8, ymm8        ; blk_acc_0
    vxorps      ymm9, ymm9, ymm9        ; blk_acc_1

%assign __k 0
%rep 8
    vmovups     ymm5, [r11 + __k*32]

    vpshufb     xmm0, xmm6, xmm10
    vpshufb     xmm1, xmm6, xmm11
    vpshufb     xmm2, xmm7, xmm10
    vpshufb     xmm3, xmm7, xmm11

    vpmullw     xmm0, xmm0, xmm12
    vpmullw     xmm1, xmm1, xmm12
    vpmullw     xmm2, xmm2, xmm12
    vpmullw     xmm3, xmm3, xmm12

    vpsrld      xmm0, xmm0, 6
    vpsrld      xmm1, xmm1, 6
    vpsrld      xmm2, xmm2, 6
    vpsrld      xmm3, xmm3, 6

    vpand       xmm0, xmm0, xmm13
    vpand       xmm1, xmm1, xmm13
    vpand       xmm2, xmm2, xmm13
    vpand       xmm3, xmm3, xmm13

    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2

    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2
%if __k < 7
    vpsrldq     xmm6, xmm6, 2
    vpsrldq     xmm7, xmm7, 2
%endif
%assign __k __k + 1
%endrep

    ; Horizontal sum blk_acc_0 -> xmm4
    vextractf128 xmm0, ymm8, 1
    vaddps      xmm4, xmm8, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r12 + IK2_DN_QBYTES + r8*2]
    call        ik2_fp16_to_f32
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm14, xmm14, xmm4

    ; Horizontal sum blk_acc_1 -> xmm4
    vextractf128 xmm0, ymm9, 1
    vaddps      xmm4, xmm9, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r13 + IK2_DN_QBYTES + r8*2]
    call        ik2_fp16_to_f32
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm15, xmm15, xmm4

    inc         r8d
    jmp         .dn_blk_lp

.dn_row_store:
    vmovss      xmm0, [rsp + 32]        ; weight
    vmulss      xmm14, xmm14, xmm0
    vmulss      xmm15, xmm15, xmm0
    vaddss      xmm14, xmm14, [r15 + rbx*4]
    vaddss      xmm15, xmm15, [r15 + rbx*4 + 4]
    vmovss      [r15 + rbx*4], xmm14
    vmovss      [r15 + rbx*4 + 4], xmm15

    add         r12, IK2_DN_ROW_B * 2
    add         r13, IK2_DN_ROW_B * 2
    add         rbx, 2
    jmp         .dn_row_lp

.dn_done:
    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: ik2_precompute_blk_sum1p5(rdi = x_ptr, rsi = out_sum, edx = n_blocks)
; For each block bi = 0..n_blocks-1, computes:
;   out_sum[bi] = 1.5f * sum_{i=0..63} x_ptr[bi*64 + i]
; ============================================================================
ik2_precompute_blk_sum1p5:
    vmovss      xmm4, [rel f_1p5]
    xor         ecx, ecx
.blk_lp:
    cmp         ecx, edx
    jae         .done
    mov         rax, rcx
    shl         rax, 8                  ; bi * 256 bytes (64 floats)
    vmovups     ymm0, [rdi + rax]
    vmovups     ymm1, [rdi + rax + 32]
    vaddps      ymm0, ymm0, [rdi + rax + 64]
    vaddps      ymm1, ymm1, [rdi + rax + 96]
    vaddps      ymm0, ymm0, [rdi + rax + 128]
    vaddps      ymm1, ymm1, [rdi + rax + 160]
    vaddps      ymm0, ymm0, [rdi + rax + 192]
    vaddps      ymm1, ymm1, [rdi + rax + 224]
    vaddps      ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vmulss      xmm0, xmm0, xmm4
    vmovss      [rsi + rcx*4], xmm0
    inc         ecx
    jmp         .blk_lp
.done:
    ret

; ============================================================================
; Internal: ik2_fp16_to_f32(eax = uint16 h) -> xmm0 = float32 (lane 0)
; Pure scalar x86-64 IEEE-754 binary16 -> binary32 conversion (zero F16C, zero LUTs).
; Exact for normals, subnormals, signed zeros, Inf, and NaN.
; Clobbers ONLY eax, ecx, edx, r10d, xmm0.
; ============================================================================
ik2_fp16_to_f32:
    mov         r10d, eax
    and         r10d, 0x8000
    shl         r10d, 16                ; sign bit -> bit 31
    and         eax, 0x7FFF             ; abs_h
    jz          .is_zero
    mov         edx, eax
    shr         edx, 10                 ; exp (0..31)
    and         eax, 0x03FF             ; mant (0..1023)
    test        edx, edx
    jz          .is_subnorm
    cmp         edx, 31
    je          .is_inf_nan
    add         edx, 112                ; exp_f32 = exp - 15 + 127
    shl         edx, 23
    shl         eax, 13
    or          eax, edx
    or          eax, r10d
    vmovd       xmm0, eax
    ret
.is_zero:
    vmovd       xmm0, r10d
    ret
.is_subnorm:
    bsr         edx, eax                ; k in 0..9
    mov         ecx, 23
    sub         ecx, edx                ; cl = 23 - k
    shl         eax, cl
    and         eax, 0x007FFFFF         ; strip implicit 1
    add         edx, 103                ; exp_f32 = 103 + k
    shl         edx, 23
    or          eax, edx
    or          eax, r10d
    vmovd       xmm0, eax
    ret
.is_inf_nan:
    shl         eax, 13
    or          eax, 0x7F800000
    or          eax, r10d
    vmovd       xmm0, eax
    ret

; ============================================================================
; Internal: ymm0 = ik2_expf_avx1(ymm0)
; Strictly AVX1 8-wide float32 exp(x) (~2e-7 rel error, overflow/underflow safe).
; Clobbers ONLY ymm0..ymm5 (ymm6..ymm15 preserved).
; ============================================================================
ik2_expf_avx1:
    vbroadcastss ymm4, [rel f_exp_lo]
    vcmpps      ymm5, ymm0, ymm4, 13    ; _CMP_GE_OS: mask = (x >= exp_lo)
    vmaxps      ymm0, ymm0, ymm4
    vbroadcastss ymm4, [rel f_exp_hi]
    vminps      ymm0, ymm0, ymm4

    vbroadcastss ymm4, [rel f_log2e]
    vmulps      ymm1, ymm0, ymm4
    vroundps    ymm1, ymm1, 0           ; k_f = round_nearest_even(x * log2e)
    vcvtps2dq   ymm2, ymm1              ; k_i = (int32)k_f

    ; Cody-Waite range reduction: r = (x - k_f*ln2_hi) - k_f*ln2_lo
    vbroadcastss ymm4, [rel f_ln2_hi]
    vmulps      ymm3, ymm1, ymm4
    vsubps      ymm0, ymm0, ymm3
    vbroadcastss ymm4, [rel f_ln2_lo]
    vmulps      ymm3, ymm1, ymm4
    vsubps      ymm0, ymm0, ymm3

    ; Horner degree-6: 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*(c5 + r*c6)))))
    vbroadcastss ymm3, [rel f_exp_c6]
    vbroadcastss ymm4, [rel f_exp_c5]
    vmulps      ymm3, ymm3, ymm0
    vaddps      ymm3, ymm3, ymm4
    vbroadcastss ymm4, [rel f_exp_c4]
    vmulps      ymm3, ymm3, ymm0
    vaddps      ymm3, ymm3, ymm4
    vbroadcastss ymm4, [rel f_exp_c3]
    vmulps      ymm3, ymm3, ymm0
    vaddps      ymm3, ymm3, ymm4
    vbroadcastss ymm4, [rel f_exp_c2]
    vmulps      ymm3, ymm3, ymm0
    vaddps      ymm3, ymm3, ymm4
    vbroadcastss ymm4, [rel f_one]
    vmulps      ymm3, ymm3, ymm0
    vaddps      ymm3, ymm3, ymm4
    vmulps      ymm3, ymm3, ymm0
    vaddps      ymm3, ymm3, ymm4

    ; 2^k via 128-bit integer ops (strictly AVX1)
    vmovdqa     xmm4, [rel i_127x4]
    vextractf128 xmm1, ymm2, 1
    vpaddd      xmm2, xmm2, xmm4
    vpaddd      xmm1, xmm1, xmm4
    vpslld      xmm2, xmm2, 23
    vpslld      xmm1, xmm1, 23
    vinsertf128 ymm2, ymm2, xmm1, 1

    vmulps      ymm0, ymm3, ymm2
    vandps      ymm0, ymm0, ymm5        ; flush underflowed lanes to 0.0
    ret

; ============================================================================
; Internal: ymm0 = ik2_safe_tanh_avx1(ymm0)
; Computes tanh(clamp(x, -20.0, 20.0)) strictly in AVX1.
; Clobbers ONLY ymm0..ymm7 (ymm8..ymm15 preserved).
; ============================================================================
ik2_safe_tanh_avx1:
    vbroadcastss ymm6, [rel i_abs_mask]
    vbroadcastss ymm7, [rel i_sign_mask]
    vandps      ymm7, ymm0, ymm7        ; sign_x
    vandps      ymm6, ymm0, ymm6        ; |x|
    vbroadcastss ymm1, [rel f_20p0]
    vminps      ymm6, ymm6, ymm1        ; abs_x = min(|x|, 20.0)

    vbroadcastss ymm1, [rel f_neg2]
    vmulps      ymm0, ymm6, ymm1        ; -2.0 * abs_x
    call        ik2_expf_avx1           ; ymm0 = e = exp(-2 * abs_x) in (0, 1]

    vbroadcastss ymm1, [rel f_one]
    vsubps      ymm2, ymm1, ymm0        ; 1 - e
    vaddps      ymm3, ymm1, ymm0        ; 1 + e
    vdivps      ymm0, ymm2, ymm3        ; |tanh| via exp

    ; Small-x blend (abs_x < 0.03125): abs_x * (1 - abs_x^2 / 3)
    vmulps      ymm2, ymm6, ymm6        ; abs_x^2
    vbroadcastss ymm3, [rel f_neg_third]
    vmulps      ymm2, ymm2, ymm3
    vaddps      ymm2, ymm2, ymm1        ; 1 - abs_x^2 / 3
    vmulps      ymm2, ymm2, ymm6        ; abs_x * (1 - abs_x^2 / 3)

    vbroadcastss ymm3, [rel f_tanh_thresh]
    vcmpps      ymm4, ymm6, ymm3, 1     ; _CMP_LT_OS: abs_x < 0.03125
    vblendvps   ymm0, ymm0, ymm2, ymm4
    vorps       ymm0, ymm0, ymm7        ; restore sign
    ret

; ============================================================================
; Internal: ik2_situ_vec_avx1(rdi = g_buf, rsi = u_buf, rdx = h_buf, ecx = n)
; n must be a multiple of 8 (1152).
; SiTU(g, u) = (4.0 * safe_tanh(g * 0.25) * sigmoid(g)) * (25.0 * safe_tanh(u * 0.04))
; ============================================================================
ik2_situ_vec_avx1:
    push        rbx
    push        r12
    push        r13
    push        r14
    sub         rsp, 8                  ; 16B aligned before calls

    mov         r12, rdi                ; g_buf
    mov         r13, rsi                ; u_buf
    mov         r14, rdx                ; h_buf
    mov         ebx, ecx
    shl         rbx, 2                  ; n_bytes

    vbroadcastss ymm11, [rel i_abs_mask]
    vbroadcastss ymm12, [rel i_sign_mask]
    vbroadcastss ymm13, [rel f_one]
    vbroadcastss ymm14, [rel f_0p25]
    vbroadcastss ymm15, [rel f_0p04]

    xor         ecx, ecx
.lp:
    cmp         rcx, rbx
    jae         .done

    vmovups     ymm8, [r12 + rcx]       ; g
    vmovups     ymm9, [r13 + rcx]       ; u

    ; sig_g = 1 / (1 + exp(-g)) via overflow-free e = exp(-|g|)
    vandps      ymm0, ymm8, ymm11       ; |g|
    vxorps      ymm0, ymm0, ymm12       ; -|g|
    call        ik2_expf_avx1           ; ymm0 = e = exp(-|g|)
    vblendvps   ymm1, ymm13, ymm0, ymm8 ; num = (g < 0) ? e : 1.0
    vaddps      ymm0, ymm0, ymm13       ; 1.0 + e
    vdivps      ymm10, ymm1, ymm0       ; ymm10 = sig_g

    ; gate_a = 4.0 * safe_tanh(g * 0.25) * sig_g
    vmulps      ymm0, ymm8, ymm14
    call        ik2_safe_tanh_avx1
    vbroadcastss ymm1, [rel f_4p0]
    vmulps      ymm0, ymm0, ymm1
    vmulps      ymm10, ymm10, ymm0      ; ymm10 = gate_a

    ; up_a = 25.0 * safe_tanh(u * 0.04)
    vmulps      ymm0, ymm9, ymm15
    call        ik2_safe_tanh_avx1
    vbroadcastss ymm1, [rel f_25p0]
    vmulps      ymm0, ymm0, ymm1        ; ymm0 = up_a

    ; h = gate_a * up_a
    vmulps      ymm0, ymm10, ymm0
    vmovups     [r14 + rcx], ymm0

    add         rcx, 32
    jmp         .lp

.done:
    add         rsp, 8
    pop         r14
    pop         r13
    pop         r12
    pop         rbx
    ret

; ============================================================================
; void ik2_cpu_bf16_embed_lookup(
;     rdi = ptr_token_embd_bf16,
;     rsi = ptr_tok_ids_u32,
;     rdx = B,
;     rcx = ptr_out_f32
; )
; For b = 0..B-1:
;   tok = ptr_tok_ids_u32[b]
;   src = ptr_token_embd_bf16 + tok * 4608
;   converts 2304 BF16 -> F32 (uint32(bf16) << 16) into ptr_out_f32[b*2304..]
; ============================================================================
ik2_cpu_bf16_embed_lookup:
    test        rdx, rdx
    jz          .done

    xor         r8d, r8d                ; b = 0
.batch_lp:
    cmp         r8, rdx
    jae         .done

    mov         eax, [rsi + r8*4]       ; tok_id (zero-extended to rax)
    imul        rax, rax, IK2_EMBD_ROW_B ; tok * 4608
    lea         r9,  [rdi + rax]        ; src row ptr (4608 B = 2304 BF16)

    imul        r10, r8, IK2_DIM_BYTES  ; b * 9216
    lea         r10, [rcx + r10]        ; dst row ptr (9216 B = 2304 F32)

    xor         eax, eax                ; byte offset into BF16 row (0..4608)
.row_lp:
    cmp         eax, IK2_EMBD_ROW_B
    jae         .next_b

    ; 16 BF16 -> 16 F32 per iteration using strictly VEX-128 AVX1 ops
    vpmovzxwd   xmm0, qword [r9 + rax]
    vpmovzxwd   xmm1, qword [r9 + rax + 8]
    vpmovzxwd   xmm2, qword [r9 + rax + 16]
    vpmovzxwd   xmm3, qword [r9 + rax + 24]
    vpslld      xmm0, xmm0, 16
    vpslld      xmm1, xmm1, 16
    vpslld      xmm2, xmm2, 16
    vpslld      xmm3, xmm3, 16
    vmovups     [r10 + rax*2],      xmm0
    vmovups     [r10 + rax*2 + 16], xmm1
    vmovups     [r10 + rax*2 + 32], xmm2
    vmovups     [r10 + rax*2 + 48], xmm3

    add         eax, 32
    jmp         .row_lp

.next_b:
    inc         r8
    jmp         .batch_lp

.done:
    vzeroupper
    ret

; ============================================================================
; Read-only constants (16B aligned)
; ============================================================================
section .rodata
align 16
shuf_b0:        db 0, -1, -1, -1,  0, -1, -1, -1,  0, -1, -1, -1,  0, -1, -1, -1
shuf_b1:        db 1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1
w_shift_mul:    dd 64, 16, 4, 1
i_mask3:        dd 3, 3, 3, 3
i_127x4:        dd 127, 127, 127, 127

align 4
f_one:          dd 1.0
f_1p5:          dd 1.5
f_0p25:         dd 0.25
f_0p04:         dd 0.04
f_4p0:          dd 4.0
f_25p0:         dd 25.0
f_20p0:         dd 20.0
f_neg2:         dd -2.0
f_neg_third:    dd -0.3333333432674408
f_tanh_thresh:  dd 0.03125
f_exp_hi:       dd 88.3762626647949
f_exp_lo:       dd -87.3365447504000
f_log2e:        dd 1.4426950408889634
f_ln2_hi:       dd 0.693359375
f_ln2_lo:       dd -0.000212194440
f_exp_c2:       dd 0.5
f_exp_c3:       dd 0.1666666716337204
f_exp_c4:       dd 0.0416666679084301
f_exp_c5:       dd 0.008333333767950535
f_exp_c6:       dd 0.0013888889225199819
i_abs_mask:     dd 0x7FFFFFFF
i_sign_mask:    dd 0x80000000

; ============================================================================
; BSS state (cache-line aligned, zero-initialized)
; ============================================================================
section .bss
alignb 64
ik2_tp_gen:         resd 1
ik2_tp_stop:        resd 1
ik2_tp_n_threads:   resq 1
ik2_job_ptr:        resq 1
ik2_job_count:      resq 1
ik2_job_exp_base:   resq 1
ik2_job_x_in:       resq 1
ik2_job_y_out:      resq 1
ik2_job_B:          resq 1
ik2_grp_count:      resq 1

alignb 64
ik2_grp_next:       resd 1
                    resb 60

alignb 64
ik2_tp_waiters:     resd 1
                    resb 60

alignb 64
ik2_tp_ctid:        resd IK2_CPU_MAX_THREADS
alignb 64
ik2_tp_stacks:      resq IK2_CPU_MAX_THREADS

alignb 64
; 64-byte isolated completion slot per thread
ik2_tp_done_arr:    resb IK2_CPU_MAX_THREADS * 64

alignb 64
; 64-byte isolated flag indicating whether thread tid ran >= 1 group
ik2_tls_used:       resb IK2_CPU_MAX_THREADS * 64

alignb 64
; Deduplicated expert groups: 64 * 64 B = 4,096 B
ik2_groups:         resb IK2_MAX_GROUPS * IK2_GRP_SIZE

alignb 64
; Thread-local output accumulators: float[4][8][2304] = 294,912 bytes
ik2_tls_y:          resb IK2_CPU_MAX_THREADS * IK2_TLS_Y_STRIDE

alignb 64
; Thread-local per-group scratch (g[8][1152], u[8][1152], h[8][1152], xsum[8][36])
; 4 * 112,640 = 450,560 bytes
ik2_tls_scr:        resb IK2_CPU_MAX_THREADS * IK2_TLS_SCR_STRIDE

alignb 64
ik2_x_cached:       resb IK2_TLS_Y_STRIDE

alignb 8
ik2_tp_mode:        resd 1
ik2_rp_weight:      resd 1
ik2_rp_exp_ptr:     resq 1
ik2_rp_grp_ptr:     resq 1
ik2_rp_x_ptr:       resq 1
ik2_rp_y_ptr:       resq 1

section .note.GNU-stack noalloc noexec nowrite progbits
