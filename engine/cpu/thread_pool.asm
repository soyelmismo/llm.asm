; ============================================================================
; thread_pool.asm — Pure x86-64 NASM Linux clone()/futex() Thread Pool
; Hybrid spin-wait (ENG_SPIN_WORKER = 4000, R15 lost-wakeup-free protocol)
; Parameterizable by worker callback: eng_tp_dispatch_wait(worker_fn [rdi])
; Strictly AVX1-safe (zero AVX2, zero FMA, zero F16C, zero libc)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cpu_common.inc"

global eng_cpu_pool_init
global eng_cpu_pool_free
global eng_tp_dispatch_wait
global eng_tp_get_n_threads

section .text

; ============================================================================
; uint64 eng_tp_get_n_threads(void)
; ============================================================================
eng_tp_get_n_threads:
    mov     rax, [rel eng_tp_n_threads]
    test    rax, rax
    jnz     .ok
    mov     eax, 1
.ok:
    ret

; ============================================================================
; int64 eng_cpu_pool_init(uint64 n_threads [rdi])
; rdi = requested threads (0 = auto-detect via sched_getaffinity, clamped [1, 4]).
; ============================================================================
eng_cpu_pool_init:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi

    cmp     qword [rel eng_tp_n_threads], 1
    jle     .determine_n
    call    eng_cpu_pool_free

.determine_n:
    test    r12, r12
    jnz     .clamp_n

    ; Auto-detect online CPUs via sched_getaffinity(0, 128, mask)
    sub     rsp, 136
    xor     eax, eax
    xor     ecx, ecx
.zero_mask:
    cmp     ecx, 128
    jae     .zero_done
    mov     [rsp + rcx], rax
    add     ecx, 8
    jmp     .zero_mask
.zero_done:
    xor     edi, edi
    mov     esi, 128
    mov     rdx, rsp
    mov     eax, SYS_sched_getaffinity
    syscall
    test    rax, rax
    jle     .auto_fallback

    mov     r13, rax
    cmp     r13, 128
    jbe     .aff_len_ok
    mov     r13, 128
.aff_len_ok:
    xor     r12d, r12d
    xor     ecx, ecx
.popcnt_lp:
    cmp     rcx, r13
    jae     .auto_done
    mov     rax, [rsp + rcx]
.bit_lp:
    test    rax, rax
    jz      .next_qw
    lea     rdx, [rax - 1]
    and     rax, rdx
    inc     r12
    jmp     .bit_lp
.next_qw:
    add     rcx, 8
    jmp     .popcnt_lp
.auto_fallback:
    mov     r12, 4
.auto_done:
    add     rsp, 136

.clamp_n:
    cmp     r12, 1
    jge     .chk_max
    mov     r12, 1
.chk_max:
    cmp     r12, ENG_CPU_MAX_THREADS
    jle     .init_state
    mov     r12, ENG_CPU_MAX_THREADS

.init_state:
    mov     [rel eng_tp_n_threads], r12
    mov     dword [rel eng_tp_gen], 0
    mov     dword [rel eng_tp_stop], 0
    mov     dword [rel eng_tp_waiters], 0
    mov     qword [rel eng_tp_worker_fn], 0

    lea     rax, [rel eng_tp_done_arr]
    lea     rcx, [rel eng_tp_ctid]
    lea     rdx, [rel eng_tp_stacks]
    xor     r8d, r8d
.clr_lp:
    cmp     r8, ENG_CPU_MAX_THREADS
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

    ; Spawn workers tid = 1 .. n_threads - 1
    mov     rbx, 1
.spawn_lp:
    cmp     rbx, r12
    jae     .ret_ok

    xor     edi, edi
    mov     esi, WORKER_STACK_SIZE
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4096
    ja      .spawn_fail

    lea     rcx, [rel eng_tp_stacks]
    mov     [rcx + rbx*8], rax

    lea     rsi, [rax + WORKER_STACK_SIZE - 16]
    mov     [rsi], rbx                  ; pass tid on worker's own stack

    lea     r10, [rel eng_tp_ctid]
    lea     r10, [r10 + rbx*4]
    mov     edi, ENG_CLONE_FLAGS
    mov     rdx, r10                    ; parent_tid = &eng_tp_ctid[rbx] (CLONE_PARENT_SETTID)
    xor     r8d, r8d
    mov     eax, SYS_clone
    syscall

    test    rax, rax
    jz      .worker_entry
    js      .spawn_fail_unmap

    inc     rbx
    jmp     .spawn_lp

.spawn_fail_unmap:
    lea     rcx, [rel eng_tp_stacks]
    mov     rdi, [rcx + rbx*8]
    mov     qword [rcx + rbx*8], 0
    mov     esi, WORKER_STACK_SIZE
    mov     eax, SYS_munmap
    syscall
.spawn_fail:
    mov     [rel eng_tp_n_threads], rbx
.ret_ok:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; --- Worker thread main loop ---
.worker_entry:
    mov     r12, [rsp]                  ; r12 = tid (1..3)
    and     rsp, -16
    xor     r13d, r13d                  ; r13d = my_gen = 0

.worker_wait:
    mov     ecx, ENG_SPIN_WORKER
.spin_lp:
    mov     eax, [rel eng_tp_gen]
    cmp     eax, r13d
    jne     .got_job
    pause
    dec     ecx
    jnz     .spin_lp

    ; Enter futex sleep (R15 lost-wakeup-free protocol)
    lock inc dword [rel eng_tp_waiters]
    mov     eax, [rel eng_tp_gen]
    cmp     eax, r13d
    jne     .unwait

    lea     rdi, [rel eng_tp_gen]
    mov     esi, FUTEX_WAIT_PRIVATE
    mov     edx, r13d
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.unwait:
    lock dec dword [rel eng_tp_waiters]
    jmp     .worker_wait

.got_job:
    cmp     dword [rel eng_tp_stop], 0
    jne     .worker_exit
    mov     r13d, eax                   ; latch new generation

    ; Invoke registered worker callback(tid = r12)
    mov     rdi, r12
    mov     rax, [rel eng_tp_worker_fn]
    call    rax

    ; Lock-free TSO release store to worker's private 64B cache line
    lea     rax, [rel eng_tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6
    mov     [rax + rcx], r13d
    jmp     .worker_wait

.worker_exit:
    xor     edi, edi
    mov     eax, SYS_exit
    syscall
    hlt

; ============================================================================
; void eng_cpu_pool_free(void)
; ============================================================================
eng_cpu_pool_free:
    push    rbx
    push    r12
    sub     rsp, 8

    mov     r12, [rel eng_tp_n_threads]
    cmp     r12, 1
    jle     .reset_n

    mov     dword [rel eng_tp_stop], 1
    lock inc dword [rel eng_tp_gen]

    lea     rdi, [rel eng_tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

    mov     rbx, 1
.join_lp:
    cmp     rbx, r12
    jae     .reset_n
    lea     rdi, [rel eng_tp_ctid]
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
    lea     rax, [rel eng_tp_stacks]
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
    mov     qword [rel eng_tp_n_threads], 1
    mov     dword [rel eng_tp_stop], 0
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; void eng_tp_dispatch_wait(void (*worker_fn)(uint64 tid) [rdi])
; Dispatches worker_fn across all threads (tid=0 on caller, 1..N-1 on workers)
; and waits for all workers to complete.
; ============================================================================
eng_tp_dispatch_wait:
    push    rbx
    push    r12
    push    r13
    mov     r13, rdi                    ; worker_fn
    mov     [rel eng_tp_worker_fn], r13

    mov     rbx, [rel eng_tp_n_threads]
    cmp     rbx, 1
    jle     .single_only

    mov     r12d, 1
    lock xadd dword [rel eng_tp_gen], r12d
    inc     r12d                        ; r12d = new_gen

    cmp     dword [rel eng_tp_waiters], 0
    je      .dw_run_main
    lea     rdi, [rel eng_tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.dw_run_main:
    xor     edi, edi                    ; tid = 0
    call    r13

    lea     rdi, [rel eng_tp_done_arr]
    mov     r8, 1
    mov     r9d, ENG_SPIN_WAIT
.dw_wait_tid:
    cmp     r8, rbx
    jae     .dw_done
    mov     r10, r8
    shl     r10, 6
.dw_spin_tid:
    cmp     [rdi + r10], r12d
    je      .dw_next_tid
    pause
    dec     r9d
    jnz     .dw_spin_tid
    mov     eax, SYS_sched_yield
    syscall
    mov     r9d, ENG_SPIN_RETRY
    jmp     .dw_spin_tid
.dw_next_tid:
    inc     r8
    jmp     .dw_wait_tid

.single_only:
    xor     edi, edi
    call    r13

.dw_done:
    pop     r13
    pop     r12
    pop     rbx
    ret

section .bss
alignb 64
eng_tp_gen:         resd 1
eng_tp_stop:        resd 1
eng_tp_n_threads:   resq 1
eng_tp_worker_fn:   resq 1

alignb 64
eng_tp_waiters:     resd 1

alignb 64
eng_tp_ctid:        resd ENG_CPU_MAX_THREADS
alignb 32
eng_tp_stacks:      resq ENG_CPU_MAX_THREADS

alignb 64
eng_tp_done_arr:    resb ENG_CPU_MAX_THREADS * 64

section .note.GNU-stack noalloc noexec nowrite progbits
