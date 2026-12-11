; ============================================================================
; syscalls.asm — Raw Linux x86-64 syscall wrappers & tiny formatting helpers
; Zero libc, zero external libraries.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "isa.inc"

; CPUID.1:ECX bits the build needs; OSXSAVE(27) and AVX(28) in both builds
%if AVX1
%if F16C
CPU_NEED_ECX equ 0x38080200             ; SSSE3(9) | SSE4.1(19) | OSXSAVE(27) | AVX(28) | F16C(29)
%else
CPU_NEED_ECX equ 0x18080200             ; SSSE3(9) | SSE4.1(19) | OSXSAVE(27) | AVX(28)
%endif
%else
CPU_NEED_ECX equ 0x38001000             ; FMA(12) | OSXSAVE(27) | AVX(28) | F16C(29)
%endif

section .text

global sys_openat_ro
global sys_pread64
global sys_openat_wr
global sys_close
global sys_fstat
global sys_mmap_file
global sys_mmap_anon
global sys_munmap
global sys_write_all
global sys_clock_ns
global sys_exit_group
%ifndef BARE_METAL
global sys_detect_cpus
%endif
global str_len
global str_eq
global parse_u64
global parse_f32
global write_cstr
global write_u64
global write_f64_2dp
global sys_print_rate_line
global sys_read_stdin_line
global sys_write_file_all
global sys_check_cpu_isa
global sys_ignore_sigpipe
global sys_socket_listen
global sys_accept_nb
global sys_poll
global sys_read_nb
global sys_write_nb
global sys_time_sec

; ----------------------------------------------------------------------------
; int64 sys_openat_ro(const char *path)
; rdi = path -> rax = fd (or negative errno)
; ----------------------------------------------------------------------------

; int64 sys_pread64(int fd [edi], void *buf [rsi], uint64 count [rdx], int64 offset [rcx])
sys_pread64:
    mov     r10, rcx
.retry:
    mov     eax, SYS_pread64
    syscall
    cmp     rax, -EINTR
    je      .retry
    ret

sys_openat_ro:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    xor     edx, edx            ; O_RDONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_openat_wr(const char *path)
; rdi = path -> rax = fd (or negative errno)
; ----------------------------------------------------------------------------
sys_openat_wr:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    mov     edx, O_WRONLY_CREAT_TR
    mov     r10d, MODE_0644
    mov     eax, SYS_openat
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_close(int fd)
; ----------------------------------------------------------------------------
sys_close:
    mov     eax, SYS_close
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_fstat(int fd, void *statbuf)
; ----------------------------------------------------------------------------
sys_fstat:
    mov     eax, SYS_fstat
    syscall
    ret

; ----------------------------------------------------------------------------
; void *sys_mmap_file(uint64 size, int fd)
; rdi = size, rsi = fd -> rax = mapped addr (or negative errno)
; ----------------------------------------------------------------------------
sys_mmap_file:
    mov     r8, rsi             ; fd
    mov     rsi, rdi            ; length
    xor     edi, edi            ; addr = NULL
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    xor     r9d, r9d            ; offset = 0
    mov     eax, SYS_mmap
    syscall
    ret

; ----------------------------------------------------------------------------
; void *sys_mmap_anon(uint64 size)
; rdi = size -> rax = mapped addr (zeroed, page-aligned)
; ----------------------------------------------------------------------------
sys_mmap_anon:
    mov     rsi, rdi            ; length
    xor     edi, edi            ; addr = NULL
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1              ; fd = -1
    xor     r9d, r9d            ; offset = 0
    mov     eax, SYS_mmap
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_munmap(void *addr, uint64 size)
; ----------------------------------------------------------------------------
sys_munmap:
    mov     eax, SYS_munmap
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_write_all(int fd, const void *buf, uint64 len)
; Handles partial writes reliably. Returns 0 on success, <0 on error.
; ----------------------------------------------------------------------------
sys_write_all:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi            ; fd
    mov     r12, rsi            ; buf
    mov     r13, rdx            ; remaining
.loop:
    test    r13, r13
    jz      .done
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    mov     eax, SYS_write
    syscall
    cmp     rax, -4             ; EINTR
    je      .loop
    test    rax, rax
    jle     .err
    add     r12, rax
    sub     r13, rax
    jmp     .loop
.done:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.err:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 sys_clock_ns(void)
; Returns CLOCK_MONOTONIC time in nanoseconds.
; ----------------------------------------------------------------------------
sys_clock_ns:
    sub     rsp, 24             ; struct timespec { int64 tv_sec; int64 tv_nsec; }
    mov     edi, CLOCK_MONOTONIC
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [rsp]          ; tv_sec
    imul    rax, rax, 1000000000
    add     rax, [rsp + 8]      ; + tv_nsec
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; void sys_exit_group(int code)
; ----------------------------------------------------------------------------
sys_exit_group:
    mov     eax, SYS_exit_group
    syscall
    hlt

%ifndef BARE_METAL
; ----------------------------------------------------------------------------
; uint64 sys_detect_cpus(void)
; Queries Linux sched_getaffinity(0, 128, buf) and counts allowed CPUs.
; Returns >= 1 in rax (falls back to 1 on error).
; ----------------------------------------------------------------------------
sys_detect_cpus:
    sub     rsp, 136                    ; 128B cpumask + 8B align (16B aligned)
    xor     edi, edi                    ; pid = 0 (calling thread)
    mov     esi, 128                    ; cpusetsize = 128 bytes
    mov     rdx, rsp
    mov     eax, SYS_sched_getaffinity
    syscall
    test    rax, rax
    jle     .fallback

    cmp     rax, 128
    jle     .len_ok
    mov     eax, 128
.len_ok:
    xor     ecx, ecx                    ; cpu count
    xor     r8d, r8d                    ; byte index
.byte_lp:
    cmp     r8, rax
    jae     .cnt_done
    movzx   edx, byte [rsp + r8]
.bit_lp:
    test    edx, edx
    jz      .bit_next
    lea     r9d, [edx - 1]
    and     edx, r9d
    inc     ecx
    jmp     .bit_lp
.bit_next:
    inc     r8
    jmp     .byte_lp

.cnt_done:
    test    ecx, ecx
    jz      .fallback
    mov     eax, ecx
    add     rsp, 136
    ret

.fallback:
    mov     eax, 1
    add     rsp, 136
    ret
%endif

; ----------------------------------------------------------------------------
; uint64 str_len(const char *s)
; ----------------------------------------------------------------------------
str_len:
    xor     eax, eax
.lp:
    cmp     byte [rdi + rax], 0
    je      .ret
    inc     rax
    jmp     .lp
.ret:
    ret

; ----------------------------------------------------------------------------
; int str_eq(const char *a, const char *b) -> 1 if equal, 0 otherwise
; ----------------------------------------------------------------------------
str_eq:
.lp:
    movzx   eax, byte [rdi]
    movzx   edx, byte [rsi]
    cmp     al, dl
    jne     .ne
    test    al, al
    jz      .eq
    inc     rdi
    inc     rsi
    jmp     .lp
.eq:
    mov     eax, 1
    ret
.ne:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; uint64 parse_u64(const char *s)
; Parses unsigned decimal integer until non-digit.
; ----------------------------------------------------------------------------
parse_u64:
    xor     eax, eax
.lp:
    movzx   edx, byte [rdi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .done
    imul    rax, rax, 10
    add     rax, rdx
    inc     rdi
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; float parse_f32(const char *s) -> xmm0
; Parses simple decimal float like "0.0", "0.6", "0.95", "1.25".
; ----------------------------------------------------------------------------
parse_f32:
    vxorps  xmm0, xmm0, xmm0    ; integer + frac accumulator (in double)
    vmovsd  xmm1, [rel d_ten]
    xor     ecx, ecx            ; sign flag
    cmp     byte [rdi], '-'
    jne     .int_lp
    mov     ecx, 1
    inc     rdi
.int_lp:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .check_dot
    vmulsd  xmm0, xmm0, xmm1
    vcvtsi2sd xmm2, xmm2, eax
    vaddsd  xmm0, xmm0, xmm2
    inc     rdi
    jmp     .int_lp
.check_dot:
    cmp     byte [rdi], '.'
    jne     .finish
    inc     rdi
    vmovsd  xmm3, [rel d_tenth] ; weight = 0.1
.frac_lp:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .finish
    vcvtsi2sd xmm2, xmm2, eax
    vmulsd  xmm2, xmm2, xmm3
    vaddsd  xmm0, xmm0, xmm2
    vmulsd  xmm3, xmm3, [rel d_tenth]
    inc     rdi
    jmp     .frac_lp
.finish:
    test    ecx, ecx
    jz      .to_f32
    vxorpd  xmm0, xmm0, [rel d_signbit]
.to_f32:
    vcvtsd2ss xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void write_cstr(int fd, const char *s)
; ----------------------------------------------------------------------------
write_cstr:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 16B stack alignment before calls
    mov     ebx, edi
    mov     r12, rsi
    mov     rdi, rsi
    call    str_len
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, rax
    call    sys_write_all
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void write_u64(int fd, uint64 val)
; ----------------------------------------------------------------------------
write_u64:
    push    rbx
    sub     rsp, 32
    mov     ebx, edi            ; fd
    mov     rax, rsi            ; val
    lea     rcx, [rsp + 31]     ; write backwards
    mov     r8, rcx             ; end ptr
    mov     r9d, 10
    test    rax, rax
    jnz     .lp
    dec     rcx
    mov     byte [rcx], '0'
    jmp     .emit
.lp:
    xor     edx, edx
    div     r9
    add     dl, '0'
    dec     rcx
    mov     [rcx], dl
    test    rax, rax
    jnz     .lp
.emit:
    mov     edi, ebx
    mov     rsi, rcx
    mov     rdx, r8
    sub     rdx, rcx
    call    sys_write_all
    add     rsp, 32
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void write_f64_2dp(int fd, double val)
; Formats non-negative double with 2 decimal places (e.g., "123.45").
; ----------------------------------------------------------------------------
write_f64_2dp:
    push    rbx
    push    r12
    sub     rsp, 24
    mov     ebx, edi
    vxorpd  xmm1, xmm1, xmm1
    vmaxsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, [rel d_100]
    vaddsd  xmm0, xmm0, [rel d_half]
    vcvttsd2si rax, xmm0        ; scaled integer (val * 100)
    test    rax, rax
    jns     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     rcx, 100
    div     rcx                 ; rax = int part, rdx = frac (0..99)
    mov     r12, rdx            ; save frac
    mov     edi, ebx
    mov     rsi, rax
    call    write_u64
    ; Write ".XX"
    mov     byte [rsp], '.'
    mov     rax, r12
    xor     edx, edx
    mov     rcx, 10
    div     rcx                 ; rax = tens, rdx = ones
    add     al, '0'
    add     dl, '0'
    mov     [rsp + 1], al
    mov     [rsp + 2], dl
    mov     edi, ebx
    mov     rsi, rsp
    mov     edx, 3
    call    sys_write_all
    add     rsp, 24
    pop     r12
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; double sys_print_rate_line(const char *prefix [rdi], uint64 toks [rsi],
;                            uint64 ns [rdx], const char *in_lbl [rcx],
;                            const char *ms_lbl [r8], const char *end_lbl [r9])
; Prints to stderr: prefix + toks + in_lbl + (ns/1e6) + ms_lbl + tok_s + end_lbl
; where tok_s = toks * 1e9 / max(ns, 1). Returns tok_s in xmm0.
; ----------------------------------------------------------------------------
sys_print_rate_line:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes (48) + 24 + ret(8) = 80 -> 16B aligned

    mov     rbx, rdi                    ; prefix
    mov     r12, rsi                    ; toks
    mov     r13, rdx                    ; ns
    mov     rbp, rcx                    ; in_lbl
    mov     r14, r8                     ; ms_lbl
    mov     r15, r9                     ; end_lbl

    test    rbx, rbx
    jz      .no_prefix
    mov     edi, 2
    mov     rsi, rbx
    call    write_cstr
.no_prefix:
    mov     edi, 2
    mov     rsi, r12
    call    write_u64

    test    rbp, rbp
    jz      .no_in_lbl
    mov     edi, 2
    mov     rsi, rbp
    call    write_cstr
.no_in_lbl:
    vcvtsi2sd xmm0, xmm0, r13
    vdivsd  xmm0, xmm0, [rel d_1e6]
    mov     edi, 2
    call    write_f64_2dp

    test    r14, r14
    jz      .no_ms_lbl
    mov     edi, 2
    mov     rsi, r14
    call    write_cstr
.no_ms_lbl:
    mov     rax, 1
    test    r13, r13
    cmovnz  rax, r13                    ; max(ns, 1)
    vcvtsi2sd xmm0, xmm0, r12
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm0, xmm1            ; tok/s
    vmovsd  [rsp], xmm0
    mov     edi, 2
    call    write_f64_2dp

    test    r15, r15
    jz      .no_end_lbl
    mov     edi, 2
    mov     rsi, r15
    call    write_cstr
.no_end_lbl:
    vmovsd  xmm0, [rsp]                 ; restore tok/s return value
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 sys_read_stdin_line(char *buf [rdi], uint64 cap [rsi]) -> int64 len [rax]
; EINTR-safe raw Linux SYS_read(0, ...) line reader.
; Strips '\r' and '\n', NUL-terminates buf. Returns len >= 0, or -1 on EOF with 0 bytes.
; ----------------------------------------------------------------------------
sys_read_stdin_line:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; 3 pushes (24) + 16 + ret(8) = 48 -> 16B aligned
    test    rsi, rsi
    jz      .rd_eof_empty
    mov     r12, rdi
    lea     r13, [rsi - 1]
    xor     ebx, ebx
.rd_lp:
    xor     edi, edi                    ; fd = 0 (stdin)
    mov     rsi, rsp
    mov     edx, 1
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .rd_lp
    test    rax, rax
    jle     .rd_eof
    movzx   eax, byte [rsp]
    cmp     al, 10                      ; '\n'
    je      .rd_done
    cmp     al, 13                      ; '\r'
    je      .rd_lp
    cmp     rbx, r13
    jae     .rd_lp
    mov     [r12 + rbx], al
    inc     rbx
    jmp     .rd_lp
.rd_eof:
    test    rbx, rbx
    jnz     .rd_done
.rd_eof_empty:
    mov     rax, -1
    jmp     .rd_ret
.rd_done:
    mov     byte [r12 + rbx], 0
    mov     rax, rbx
.rd_ret:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 sys_write_file_all(const char *path [rdi], const void *ptr [rsi],
;                          uint64 bytes [rdx]) -> int64 rc [rax]
; Opens path for writing (O_WRONLY|O_CREAT|O_TRUNC, 0644), writes all bytes,
; closes fd. Returns 0 on success, or negative errno on failure.
; ----------------------------------------------------------------------------
sys_write_file_all:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes (24) + ret(8) = 32 -> 16B aligned
    mov     r12, rsi
    mov     r13, rdx

    call    sys_openat_wr
    test    rax, rax
    js      .ret
    mov     rbx, rax                    ; fd

    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    call    sys_write_all
    mov     r12, rax

    mov     rdi, rbx
    call    sys_close

    mov     rax, r12
    test    rax, rax
    js      .ret
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int32 sys_check_cpu_isa(void) -> int32 rc [eax]
; Verifies CPUID + XGETBV match the build ISA (AVX1/F16C/AVX2).
; Returns 0 if supported, -1 if unsupported.
; ----------------------------------------------------------------------------
sys_check_cpu_isa:
    push    rbx
    xor     eax, eax
    cpuid
%if AVX1
    test    eax, eax                    ; leaf 1 needed
    jz      .fail
%else
    cmp     eax, 7                      ; leaf 7 needed for AVX2
    jb      .fail
%endif
    mov     eax, 1
    cpuid
    and     ecx, CPU_NEED_ECX
    cmp     ecx, CPU_NEED_ECX
    jne     .fail
    xor     ecx, ecx
    xgetbv                              ; XCR0: SSE(1) | AVX(2) state
    and     eax, 6
    cmp     eax, 6
    jne     .fail
%if AVX1 == 0
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, 0x20                   ; AVX2(5)
    jz      .fail
%endif
    xor     eax, eax
    pop     rbx
    ret
.fail:
    mov     eax, -1
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void sys_ignore_sigpipe(void)
; Installs SIG_IGN for SIGPIPE via SYS_rt_sigaction(SIGPIPE, &sa, NULL, 8).
; ----------------------------------------------------------------------------
sys_ignore_sigpipe:
    sub     rsp, 40                     ; 32B kernel sigaction + 8B align (16B aligned)
    mov     qword [rsp + 0], 1          ; sa_handler = SIG_IGN
    mov     qword [rsp + 8], 0x04000000 ; sa_flags = SA_RESTORER
    mov     qword [rsp + 16], 0         ; sa_restorer = NULL
    mov     qword [rsp + 24], 0         ; sa_mask = 0
    mov     edi, SIGPIPE
    mov     rsi, rsp
    xor     edx, edx                    ; oldact = NULL
    mov     r10d, 8                     ; sigsetsize = 8
    mov     eax, SYS_rt_sigaction
    syscall
    add     rsp, 40
    ret

; ----------------------------------------------------------------------------
; int64 sys_socket_listen(uint32 port [edi]) -> rax = listen_fd (>=0) or <0
; Creates non-blocking CLOEXEC IPv4 TCP socket, sets SO_REUSEADDR, binds
; INADDR_ANY:port, and listens with backlog 64. Closes fd on any failure.
; ----------------------------------------------------------------------------
sys_socket_listen:
    test    edi, edi
    jz      .err_inval
    cmp     edi, 65535
    ja      .err_inval

    push    rbx
    push    r12
    sub     rsp, 40                     ; 2 pushes (16) + 40 + ret(8) = 64 -> 16B aligned
    mov     r12d, edi                   ; save port

    ; --- Attempt 1: Dual-stack IPv6+IPv4 (AF_INET6 + IPV6_V6ONLY=0) ---
    mov     edi, AF_INET6
    mov     esi, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC
    xor     edx, edx
    mov     eax, SYS_socket
    syscall
    test    rax, rax
    js      .try_ipv4
    mov     rbx, rax                    ; listen_fd (IPv6)

    ; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &1, 4)
    mov     dword [rsp], 1
    mov     edi, ebx
    mov     esi, SOL_SOCKET
    mov     edx, SO_REUSEADDR
    mov     r10, rsp
    mov     r8d, 4
    mov     eax, SYS_setsockopt
    syscall
    test    rax, rax
    js      .v6_close_fallback

    ; setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &0, 4) -> accept IPv4-mapped clients too
    mov     dword [rsp], 0
    mov     edi, ebx
    mov     esi, IPPROTO_IPV6
    mov     edx, IPV6_V6ONLY
    mov     r10, rsp
    mov     r8d, 4
    mov     eax, SYS_setsockopt
    syscall
    test    rax, rax
    js      .v6_close_fallback

    ; sockaddr_in6 (28 bytes): family=AF_INET6, port=htons(port), flowinfo=0, in6addr_any=0, scope_id=0
    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], 0
    mov     qword [rsp + 16], 0
    mov     qword [rsp + 24], 0
    mov     word [rsp + 0], AF_INET6
    mov     eax, r12d
    xchg    al, ah                      ; htons(port)
    mov     [rsp + 2], ax
    mov     edi, ebx
    mov     rsi, rsp
    mov     edx, 28
    mov     eax, SYS_bind
    syscall
    test    rax, rax
    js      .v6_close_fallback

    ; listen(fd, 64)
    mov     edi, ebx
    mov     esi, 64
    mov     eax, SYS_listen
    syscall
    test    rax, rax
    js      .fail_close

    mov     rax, rbx
    jmp     .ret

.v6_close_fallback:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall

.try_ipv4:
    ; --- Fallback: IPv4-only (AF_INET, INADDR_ANY) ---
    mov     edi, AF_INET
    mov     esi, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC
    xor     edx, edx
    mov     eax, SYS_socket
    syscall
    test    rax, rax
    js      .ret
    mov     rbx, rax                    ; listen_fd (IPv4)

    ; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, 4)
    mov     dword [rsp], 1
    mov     edi, ebx
    mov     esi, SOL_SOCKET
    mov     edx, SO_REUSEADDR
    mov     r10, rsp
    mov     r8d, 4
    mov     eax, SYS_setsockopt
    syscall
    test    rax, rax
    js      .fail_close

    ; bind(fd, &sockaddr_in{AF_INET, htons(port), INADDR_ANY=0}, 16)
    mov     qword [rsp], 0
    mov     qword [rsp + 8], 0
    mov     word [rsp + 0], AF_INET
    mov     eax, r12d
    xchg    al, ah                      ; htons(port)
    mov     [rsp + 2], ax
    mov     edi, ebx
    mov     rsi, rsp
    mov     edx, 16
    mov     eax, SYS_bind
    syscall
    test    rax, rax
    js      .fail_close

    ; listen(fd, 64)
    mov     edi, ebx
    mov     esi, 64
    mov     eax, SYS_listen
    syscall
    test    rax, rax
    js      .fail_close

    mov     rax, rbx
    jmp     .ret

.fail_close:
    mov     r12, rax                    ; preserve negative errno
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    mov     rax, r12
.ret:
    add     rsp, 40
    pop     r12
    pop     rbx
    ret
.err_inval:
    mov     rax, -EINVAL
    ret

; ----------------------------------------------------------------------------
; int64 sys_accept_nb(int listen_fd [edi]) -> rax = client_fd (>=0) or <0
; Non-blocking accept4(fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC) with EINTR retry.
; ----------------------------------------------------------------------------
sys_accept_nb:
    xor     esi, esi
    xor     edx, edx
    mov     r10d, SOCK_NONBLOCK | SOCK_CLOEXEC
.retry:
    mov     eax, SYS_accept4
    syscall
    cmp     rax, -EINTR
    je      .retry
    ret

; ----------------------------------------------------------------------------
; int64 sys_poll(struct pollfd *fds [rdi], uint64 nfds [rsi], int timeout_ms [edx]) -> rax
; Raw SYS_poll with EINTR retry.
; ----------------------------------------------------------------------------
sys_poll:
.retry:
    mov     eax, SYS_poll
    syscall
    cmp     rax, -EINTR
    je      .retry
    ret

; ----------------------------------------------------------------------------
; int64 sys_read_nb(int fd [edi], void *buf [rsi], uint64 len [rdx]) -> rax
; Non-blocking SYS_read with EINTR retry (returns -EAGAIN directly).
; ----------------------------------------------------------------------------
sys_read_nb:
.retry:
    mov     eax, SYS_read
    syscall
    cmp     rax, -EINTR
    je      .retry
    ret

; ----------------------------------------------------------------------------
; int64 sys_write_nb(int fd [edi], const void *buf [rsi], uint64 len [rdx]) -> rax
; Non-blocking SYS_write with EINTR retry (returns -EAGAIN directly).
; ----------------------------------------------------------------------------
sys_write_nb:
.retry:
    mov     eax, SYS_write
    syscall
    cmp     rax, -EINTR
    je      .retry
    ret

; ----------------------------------------------------------------------------
; uint64 sys_time_sec(void) -> rax = tv_sec (CLOCK_REALTIME)
; ----------------------------------------------------------------------------
sys_time_sec:
    sub     rsp, 24                     ; struct timespec + 8B align (16B aligned)
    mov     edi, CLOCK_REALTIME
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [rsp]                  ; tv_sec
    add     rsp, 24
    ret

section .rodata
align 16
d_ten:      dq 10.0
d_tenth:    dq 0.1
d_100:      dq 100.0
d_half:     dq 0.5
d_1e6:      dq 1000000.0
d_1e9:      dq 1000000000.0
d_signbit:  dq 0x8000000000000000, 0
