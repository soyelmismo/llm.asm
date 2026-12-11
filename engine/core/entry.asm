; ============================================================================
; entry.asm — Unified Single-Binary Entry Point & Auto-Magic Dispatcher
; Pure x86-64 NASM assembly (zero libc, strictly AVX1-safe, 16B stack aligned)
;
; Auto-detects model architecture by 4-byte LE magic header:
;   GEM4 (0x344D4547) -> g4_main    (Gemma 4)
;   MC5B (0x4235434D) -> mc5_main   (MiniCPM5)
;   IK2B (0x42324B49) -> ik2_main   (Inkling-2)
;   LFM3 (0x334D464C) -> lfm3_main  (LFM3)
;   ASML (0x4C4D5341) -> qwen3_main (Qwen3)
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern sys_check_cpu_isa
extern sys_openat_ro
extern sys_close
extern sys_exit_group
extern write_cstr
extern str_eq

extern g4_main
extern mc5_main
extern ik2_main
extern lfm3_main
extern qwen3_main
extern qw4_main
extern q35_main
extern nb4_main

global _start
global g_ctx

MAGIC_GEM4              equ 0x344D4547  ; "GEM4"
MAGIC_MC5B              equ 0x4235434D  ; "MC5B"
MAGIC_IK2B              equ 0x42324B49  ; "IK2B"
MAGIC_LFM3              equ 0x334D464C  ; "LFM3"
MAGIC_ASML              equ 0x4C4D5341  ; "ASML"
MAGIC_QW4B              equ 0x42345751  ; "QW4B"
MAGIC_Q35P              equ 0x50353351  ; "Q35P"
MAGIC_NB43              equ 0x3334424E  ; "NB43"

section .text

_start:
    mov     r12, [rsp]                  ; r12 = argc
    lea     r13, [rsp + 8]              ; r13 = argv
    and     rsp, -16
    sub     rsp, 32                     ; 16B aligned local scratch ([rsp+0..3] = magic)

    ; 1. Verify CPU supports required ISA (AVX1 / AVX2)
    call    sys_check_cpu_isa
    test    eax, eax
    jnz     .err_isa

    ; 2. Scan argv[1..argc-1] for -h/--help and -m/--model <path>
    xor     r14d, r14d                  ; r14 = model_path (NULL until found)
    mov     rbx, 1
.arg_lp:
    cmp     rbx, r12
    jge     .args_done
    mov     r15, [r13 + rbx * 8]

    mov     rdi, r15
    lea     rsi, [rel s_flag_h]
    call    str_eq
    test    eax, eax
    jnz     .print_help_ok

    mov     rdi, r15
    lea     rsi, [rel s_flag_help]
    call    str_eq
    test    eax, eax
    jnz     .print_help_ok

    mov     rdi, r15
    lea     rsi, [rel s_flag_m]
    call    str_eq
    test    eax, eax
    jnz     .got_m

    mov     rdi, r15
    lea     rsi, [rel s_flag_model]
    call    str_eq
    test    eax, eax
    jz      .arg_next

    ; Normalize --model -> -m in argv so downstream graphs parse uniformly
    lea     rax, [rel s_flag_m]
    mov     [r13 + rbx * 8], rax
.got_m:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     r14, [r13 + rbx * 8]
.arg_next:
    inc     rbx
    jmp     .arg_lp

.args_done:
    test    r14, r14
    jz      .print_help_err

    ; 3. Open model file and read 4-byte LE magic
    mov     rdi, r14
    call    sys_openat_ro
    test    rax, rax
    js      .err_open
    mov     r15, rax                    ; fd

    xor     ebp, ebp                    ; bytes_read = 0
.rd_magic:
    cmp     ebp, 4
    jae     .rd_done
    mov     edi, r15d
    lea     rsi, [rsp + rbp]
    mov     edx, 4
    sub     edx, ebp
    mov     eax, SYS_read
    syscall
    cmp     rax, -EINTR
    je      .rd_magic
    test    rax, rax
    jle     .rd_done
    add     ebp, eax
    jmp     .rd_magic

.rd_done:
    mov     edi, r15d
    call    sys_close

    cmp     ebp, 4
    jne     .err_read

    ; 4. Dispatch by 4-byte LE magic with (rdi = argc, rsi = argv)
    mov     eax, [rsp]
    mov     rdi, r12
    mov     rsi, r13

    cmp     eax, MAGIC_GEM4
    je      .run_g4
    cmp     eax, MAGIC_MC5B
    je      .run_mc5
    cmp     eax, MAGIC_IK2B
    je      .run_ik2
    cmp     eax, MAGIC_LFM3
    je      .run_lfm3
    cmp     eax, MAGIC_ASML
    je      .run_qwen3
    cmp     eax, MAGIC_QW4B
    je      .run_qw4
    cmp     eax, MAGIC_Q35P
    je      .run_q35
    cmp     eax, MAGIC_NB43
    je      .run_nb4
    jmp     .err_magic

.run_g4:
    call    g4_main
    jmp     .exit_code
.run_mc5:
    call    mc5_main
    jmp     .exit_code
.run_ik2:
    call    ik2_main
    jmp     .exit_code
.run_lfm3:
    call    lfm3_main
    jmp     .exit_code
.run_qwen3:
    call    qwen3_main
    jmp     .exit_code
.run_qw4:
    call    qw4_main
    jmp     .exit_code
.run_q35:
    call    q35_main
    jmp     .exit_code
.run_nb4:
    call    nb4_main
.exit_code:
    mov     edi, eax
    call    sys_exit_group

.print_help_ok:
    mov     edi, 2
    lea     rsi, [rel s_usage]
    call    write_cstr
    xor     edi, edi
    call    sys_exit_group

.print_help_err:
    mov     edi, 2
    lea     rsi, [rel s_usage]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.err_isa:
    mov     edi, 2
    lea     rsi, [rel s_err_isa]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.err_open:
    mov     edi, 2
    lea     rsi, [rel s_err_open]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r14
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel s_nl]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.err_read:
    mov     edi, 2
    lea     rsi, [rel s_err_read]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.err_magic:
    mov     edi, 2
    lea     rsi, [rel s_err_magic]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

section .rodata
s_flag_h:       db "-h", 0
s_flag_help:    db "--help", 0
s_flag_m:       db "-m", 0
s_flag_model:   db "--model", 0
s_nl:           db 10, 0

s_usage:        db "Usage: llm-asm -m <model.{g4bin,mc5bin,ik2bin,lfm3bin,asmbin,qw4bin,q35bin,nb4bin}> [options]", 10
                db "  Supported architectures (auto-detected): Gemma 4, MiniCPM5, Inkling-2, LFM3, Qwen3, Qwen4-35B-A3B, Qwen3.5-4B, Nanbeige4.3-3B", 10
                db "  Common options: --serve [PORT], --port PORT, --conc N, -p PROMPT, -n MAX_TOKENS, --bench, --chat, --spec, --serve-stdio", 10, 0

s_err_isa:      db "[llm-asm] error: CPU lacks required AVX1/SSE4.1/OSXSAVE support", 10, 0
s_err_open:     db "[llm-asm] error: cannot open model: ", 0
s_err_read:     db "[llm-asm] error: failed to read 4-byte model magic header", 10, 0
s_err_magic:    db "[llm-asm] error: unknown model format (expected GEM4/MC5B/IK2B/LFM3/ASML/QW4B/Q35P/NB43)", 10, 0

section .bss
alignb 64
g_ctx:          resb CTX_SIZE

section .note.GNU-stack noalloc noexec nowrite progbits
