; ============================================================================
; json_chat.asm — Zero-libc JSON Lexer/Escaper, Chat Template Formatter &
;                 OpenAI Assistant Message / Tool-Call Builder
; Pure x86-64 NASM assembly (AVX1-safe, 16B stack aligned, zero libc)
; ============================================================================

bits 64
default rel

%include "serve_http.inc"

section .text

global buf_append_bytes
global buf_append_cstr
global buf_append_u64
global json_escape_append
global serve_parse_chat_json
global serve_parse_cmpl_json
global serve_build_assistant_msg_json

; ============================================================================
; uint64 buf_append_bytes(char *dst [rdi], uint64 pos [rsi], uint64 cap [rdx],
;                         const char *src [rcx], uint64 len [r8]) -> rax = new_pos
; ============================================================================
buf_append_bytes:
    cmp     rsi, rdx
    jae     .full
    mov     rax, rdx
    sub     rax, rsi                    ; avail = cap - pos
    cmp     r8, rax
    jbe     .len_ok
    mov     r8, rax
.len_ok:
    xor     r9d, r9d
.lp:
    cmp     r9, r8
    jae     .done
    movzx   eax, byte [rcx + r9]
    mov     [rdi + rsi], al
    inc     rsi
    inc     r9
    jmp     .lp
.done:
    mov     rax, rsi
    ret
.full:
    mov     rax, rsi
    ret

; ============================================================================
; uint64 buf_append_cstr(char *dst [rdi], uint64 pos [rsi], uint64 cap [rdx],
;                        const char *cstr [rcx]) -> rax = new_pos
; ============================================================================
buf_append_cstr:
    test    rcx, rcx
    jz      .done
.lp:
    cmp     rsi, rdx
    jae     .done
    movzx   eax, byte [rcx]
    test    al, al
    jz      .done
    mov     [rdi + rsi], al
    inc     rsi
    inc     rcx
    jmp     .lp
.done:
    mov     rax, rsi
    ret

; ============================================================================
; uint64 buf_append_u64(char *dst [rdi], uint64 pos [rsi], uint64 cap [rdx],
;                       uint64 val [rcx]) -> rax = new_pos
; ============================================================================
buf_append_u64:
    sub     rsp, 40                     ; 32B scratch + 8B align -> 16B aligned
    mov     rax, rcx                    ; val
    lea     r8, [rsp + 31]              ; end ptr
    mov     r9, r8                      ; write cursor
    mov     r10d, 10
    test    rax, rax
    jnz     .div_lp
    dec     r9
    mov     byte [r9], '0'
    jmp     .copy
.div_lp:
    xor     r11d, r11d
    ; rdx holds cap -> save it across div
    mov     [rsp + 32], rdx
.div_step:
    xor     edx, edx
    div     r10
    add     dl, '0'
    dec     r9
    mov     [r9], dl
    test    rax, rax
    jnz     .div_step
    mov     rdx, [rsp + 32]
.copy:
    mov     rcx, r9                     ; src
    sub     r8, r9                      ; len
    call    buf_append_bytes
    add     rsp, 40
    ret

; ============================================================================
; uint64 json_escape_append(char *dst [rdi], uint64 pos [rsi], uint64 cap [rdx],
;                           const char *src [rcx], uint64 len [r8]) -> rax = new_pos
; Escapes ", \, \n, \r, \t, \b, \f, and control chars < 0x20 as \u00XX.
; Strictly respects cap (never emits partial escape sequences).
; ============================================================================
json_escape_append:
    push    rbx
    push    r12
    lea     r12, [rel hex_digits]
    xor     r9d, r9d                    ; i = 0
.lp:
    cmp     r9, r8
    jae     .done
    movzx   eax, byte [rcx + r9]
    cmp     al, '"'
    je      .esc_quote
    cmp     al, '\'
    je      .esc_bs
    cmp     al, 10                      ; '\n'
    je      .esc_n
    cmp     al, 13                      ; '\r'
    je      .esc_r
    cmp     al, 9                       ; '\t'
    je      .esc_t
    cmp     al, 8                       ; '\b'
    je      .esc_b
    cmp     al, 12                      ; '\f'
    je      .esc_f
    cmp     al, 0x20
    jb      .esc_ctrl

    ; Normal byte (0x20..0xFF, including raw UTF-8)
    cmp     rsi, rdx
    jae     .done
    mov     [rdi + rsi], al
    inc     rsi
    inc     r9
    jmp     .lp

.esc_quote:
    mov     bl, '"'
    jmp     .emit_esc2
.esc_bs:
    mov     bl, '\'
    jmp     .emit_esc2
.esc_n:
    mov     bl, 'n'
    jmp     .emit_esc2
.esc_r:
    mov     bl, 'r'
    jmp     .emit_esc2
.esc_t:
    mov     bl, 't'
    jmp     .emit_esc2
.esc_b:
    mov     bl, 'b'
    jmp     .emit_esc2
.esc_f:
    mov     bl, 'f'
.emit_esc2:
    lea     r10, [rsi + 2]
    cmp     r10, rdx
    ja      .done
    mov     byte [rdi + rsi], '\'
    mov     [rdi + rsi + 1], bl
    mov     rsi, r10
    inc     r9
    jmp     .lp

.esc_ctrl:
    lea     r10, [rsi + 6]
    cmp     r10, rdx
    ja      .done
    mov     byte [rdi + rsi + 0], '\'
    mov     byte [rdi + rsi + 1], 'u'
    mov     byte [rdi + rsi + 2], '0'
    mov     byte [rdi + rsi + 3], '0'
    mov     r11d, eax
    shr     r11d, 4
    and     r11d, 0x0F
    mov     bl, [r12 + r11]
    mov     [rdi + rsi + 4], bl
    and     eax, 0x0F
    mov     bl, [r12 + rax]
    mov     [rdi + rsi + 5], bl
    mov     rsi, r10
    inc     r9
    jmp     .lp

.done:
    mov     rax, rsi
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal JSON Lexer & Unescape Helpers
; ============================================================================

; const char *j_skip_ws(const char *p [rdi], const char *end [rsi]) -> rax
j_skip_ws:
    mov     rax, rdi
.lp:
    cmp     rax, rsi
    jae     .done
    movzx   ecx, byte [rax]
    cmp     cl, ' '
    je      .adv
    cmp     cl, 9
    je      .adv
    cmp     cl, 10
    je      .adv
    cmp     cl, 13
    je      .adv
    jmp     .done
.adv:
    inc     rax
    jmp     .lp
.done:
    ret

; const char *j_parse_str_span(const char *p [rdi], const char *end [rsi])
; -> rax = ptr after closing '"' (or 0 on error), rdx = inner_start, rcx = inner_len
j_parse_str_span:
    cmp     rdi, rsi
    jae     .err
    cmp     byte [rdi], '"'
    jne     .err
    lea     rdx, [rdi + 1]              ; inner_start
    mov     rax, rdx
.lp:
    cmp     rax, rsi
    jae     .err
    movzx   r8d, byte [rax]
    cmp     r8b, '"'
    je      .found
    cmp     r8b, '\'
    jne     .next
    inc     rax
    cmp     rax, rsi
    jae     .err
.next:
    inc     rax
    jmp     .lp
.found:
    mov     rcx, rax
    sub     rcx, rdx                    ; inner_len
    inc     rax                         ; past closing '"'
    ret
.err:
    xor     eax, eax
    xor     edx, edx
    xor     ecx, ecx
    ret

; const char *j_skip_value(const char *p [rdi], const char *end [rsi])
; -> rax = ptr after JSON value (or 0 on malformed)
j_skip_value:
    push    rbx
    call    j_skip_ws
    cmp     rax, rsi
    jae     .err
    movzx   ecx, byte [rax]
    cmp     cl, '"'
    je      .str
    cmp     cl, '{'
    je      .container
    cmp     cl, '['
    je      .container
    cmp     cl, 't'
    je      .lit_true
    cmp     cl, 'f'
    je      .lit_false
    cmp     cl, 'n'
    je      .lit_null
    cmp     cl, '-'
    je      .num
    sub     ecx, '0'
    cmp     ecx, 9
    jbe     .num
    jmp     .err

.str:
    mov     rdi, rax
    call    j_parse_str_span
    test    rax, rax
    jz      .err
    pop     rbx
    ret

.container:
    ; Iterative nesting scan (respects strings & escapes)
    mov     ebx, 1                      ; depth = 1
    inc     rax
.c_lp:
    cmp     rax, rsi
    jae     .err
    movzx   ecx, byte [rax]
    cmp     cl, '"'
    je      .c_str
    cmp     cl, '{'
    je      .c_push
    cmp     cl, '['
    je      .c_push
    cmp     cl, '}'
    je      .c_pop
    cmp     cl, ']'
    je      .c_pop
    inc     rax
    jmp     .c_lp
.c_str:
    mov     rdi, rax
    call    j_parse_str_span
    test    rax, rax
    jz      .err
    jmp     .c_lp
.c_push:
    inc     ebx
    inc     rax
    jmp     .c_lp
.c_pop:
    inc     rax
    dec     ebx
    jnz     .c_lp
    pop     rbx
    ret

.lit_true:
    lea     rdx, [rax + 4]
    cmp     rdx, rsi
    ja      .err
    cmp     dword [rax], 0x65757274     ; "true"
    jne     .err
    mov     rax, rdx
    pop     rbx
    ret

.lit_false:
    lea     rdx, [rax + 5]
    cmp     rdx, rsi
    ja      .err
    cmp     dword [rax], 0x736C6166     ; "fals"
    jne     .err
    cmp     byte [rax + 4], 'e'
    jne     .err
    mov     rax, rdx
    pop     rbx
    ret

.lit_null:
    lea     rdx, [rax + 4]
    cmp     rdx, rsi
    ja      .err
    cmp     dword [rax], 0x6C6C756E     ; "null"
    jne     .err
    mov     rax, rdx
    pop     rbx
    ret

.num:
    inc     rax
.num_lp:
    cmp     rax, rsi
    jae     .num_done
    movzx   ecx, byte [rax]
    cmp     cl, '0'
    jb      .num_chk_punct
    cmp     cl, '9'
    jbe     .num_adv
.num_chk_punct:
    cmp     cl, '.'
    je      .num_adv
    cmp     cl, 'e'
    je      .num_adv
    cmp     cl, 'E'
    je      .num_adv
    cmp     cl, '+'
    je      .num_adv
    cmp     cl, '-'
    je      .num_adv
    jmp     .num_done
.num_adv:
    inc     rax
    jmp     .num_lp
.num_done:
    pop     rbx
    ret

.err:
    xor     eax, eax
    pop     rbx
    ret

; int j_key_eq(const char *span [rdi], uint64 len [rsi], const char *lit [rdx]) -> eax (1/0)
j_key_eq:
    xor     ecx, ecx
.lp:
    cmp     rcx, rsi
    jae     .chk_end
    movzx   eax, byte [rdx + rcx]
    test    al, al
    jz      .ne
    cmp     al, [rdi + rcx]
    jne     .ne
    inc     rcx
    jmp     .lp
.chk_end:
    cmp     byte [rdx + rcx], 0
    jne     .ne
    mov     eax, 1
    ret
.ne:
    xor     eax, eax
    ret

; const char *j_find_obj_key(const char *obj_p [rdi], const char *end [rsi],
;                            const char *key [rdx]) -> rax = val_ptr (or 0)
j_find_obj_key:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                      ; 4 pushes + 8B -> 16B aligned

    mov     r12, rsi                    ; end
    mov     r13, rdx                    ; key
    call    j_skip_ws
    cmp     rax, r12
    jae     .not_found
    cmp     byte [rax], '{'
    jne     .not_found
    lea     rbx, [rax + 1]              ; cursor inside '{'

.field_lp:
    mov     rdi, rbx
    mov     rsi, r12
    call    j_skip_ws
    mov     rbx, rax
    cmp     rbx, r12
    jae     .not_found
    cmp     byte [rbx], '}'
    je      .not_found

    ; Parse key string
    mov     rdi, rbx
    mov     rsi, r12
    call    j_parse_str_span
    test    rax, rax
    jz      .not_found
    mov     rbx, rax                    ; after key '"'
    mov     r14, rdx                    ; key_start
    mov     [rsp], rcx                  ; key_len

    ; Expect ':'
    mov     rdi, rbx
    mov     rsi, r12
    call    j_skip_ws
    cmp     rax, r12
    jae     .not_found
    cmp     byte [rax], ':'
    jne     .not_found
    lea     rdi, [rax + 1]
    mov     rsi, r12
    call    j_skip_ws
    mov     rbx, rax                    ; value start
    cmp     rbx, r12
    jae     .not_found

    ; Compare key
    mov     rdi, r14
    mov     rsi, [rsp]
    mov     rdx, r13
    call    j_key_eq
    test    eax, eax
    jnz     .found

    ; Skip value
    mov     rdi, rbx
    mov     rsi, r12
    call    j_skip_value
    test    rax, rax
    jz      .not_found
    mov     rdi, rax
    mov     rsi, r12
    call    j_skip_ws
    mov     rbx, rax
    cmp     rbx, r12
    jae     .not_found
    cmp     byte [rbx], ','
    jne     .not_found
    inc     rbx
    jmp     .field_lp

.found:
    mov     rax, rbx
    jmp     .ret
.not_found:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; int j_hex_val(uint8 c [edi]) -> eax = 0..15 or -1
j_hex_val:
    lea     eax, [edi - '0']
    cmp     eax, 9
    jbe     .ok
    lea     eax, [edi - 'a']
    cmp     eax, 5
    ja      .upper
    add     eax, 10
    ret
.upper:
    lea     eax, [edi - 'A']
    cmp     eax, 5
    ja      .bad
    add     eax, 10
.ok:
    ret
.bad:
    mov     eax, -1
    ret

; uint64 j_unescape_append(char *dst [rdi], uint64 pos [rsi], uint64 cap [rdx],
;                          const char *src [rcx], uint64 len [r8]) -> rax = new_pos
j_unescape_append:
    push    rbx
    push    r12
    push    r13
    xor     r9d, r9d                    ; i = 0
.lp:
    cmp     r9, r8
    jae     .done
    cmp     rsi, rdx
    jae     .done
    movzx   eax, byte [rcx + r9]
    cmp     al, '\'
    jne     .emit1
    inc     r9
    cmp     r9, r8
    jae     .done
    movzx   eax, byte [rcx + r9]
    cmp     al, '"'
    je      .emit1
    cmp     al, '\'
    je      .emit1
    cmp     al, '/'
    je      .emit1
    cmp     al, 'n'
    je      .e_n
    cmp     al, 'r'
    je      .e_r
    cmp     al, 't'
    je      .e_t
    cmp     al, 'b'
    je      .e_b
    cmp     al, 'f'
    je      .e_f
    cmp     al, 'u'
    je      .e_u
    jmp     .emit1

.e_n:
    mov     al, 10
    jmp     .emit1
.e_r:
    mov     al, 13
    jmp     .emit1
.e_t:
    mov     al, 9
    jmp     .emit1
.e_b:
    mov     al, 8
    jmp     .emit1
.e_f:
    mov     al, 12
.emit1:
    mov     [rdi + rsi], al
    inc     rsi
    inc     r9
    jmp     .lp

.e_u:
    ; Need 4 hex digits after 'u'
    lea     r10, [r9 + 4]
    cmp     r10, r8
    jae     .done
    xor     r12d, r12d                  ; codepoint accumulator
    mov     r13d, 1
.hex_lp:
    lea     r10, [r9 + r13]
    movzx   ebx, byte [rcx + r10]
    sub     rsp, 16
    mov     [rsp], rdi
    mov     edi, ebx
    call    j_hex_val
    mov     rdi, [rsp]
    add     rsp, 16
    test    eax, eax
    js      .u_fallback
    shl     r12d, 4
    or      r12d, eax
    inc     r13d
    cmp     r13d, 5
    jb      .hex_lp
    add     r9, 5                       ; past 'uXXXX'
    ; Encode codepoint r12d as UTF-8
    cmp     r12d, 0x80
    jae     .u_utf8_2
    mov     [rdi + rsi], r12b
    inc     rsi
    jmp     .lp
.u_utf8_2:
    cmp     r12d, 0x800
    jae     .u_utf8_3
    lea     r10, [rsi + 2]
    cmp     r10, rdx
    ja      .done
    mov     eax, r12d
    shr     eax, 6
    or      eax, 0xC0
    mov     [rdi + rsi], al
    mov     eax, r12d
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi + rsi + 1], al
    mov     rsi, r10
    jmp     .lp
.u_utf8_3:
    lea     r10, [rsi + 3]
    cmp     r10, rdx
    ja      .done
    mov     eax, r12d
    shr     eax, 12
    or      eax, 0xE0
    mov     [rdi + rsi], al
    mov     eax, r12d
    shr     eax, 6
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi + rsi + 1], al
    mov     eax, r12d
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi + rsi + 2], al
    mov     rsi, r10
    jmp     .lp
.u_fallback:
    inc     r9
    jmp     .lp

.done:
    mov     rax, rsi
    pop     r13
    pop     r12
    pop     rbx
    ret

; uint64 j_parse_u64_span(const char *p [rdi], const char *end [rsi])
; -> rax = value, rdx = 1 if valid digit found else 0
j_parse_u64_span:
    xor     eax, eax
    xor     edx, edx
.lp:
    cmp     rdi, rsi
    jae     .done
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .done
    mov     edx, 1
    cmp     rax, 1000000                ; cap well above 4096 to avoid overflow
    jae     .adv
    imul    rax, rax, 10
    add     rax, rcx
.adv:
    inc     rdi
    jmp     .lp
.done:
    ret

; uint64 j_parse_u64_full(const char *p [rdi], const char *end [rsi])
; Parses an unsigned 64-bit decimal integer (no 1e6 cap, for "seed").
; -> rax = value, edx = 1 if valid digit found else 0
j_parse_u64_full:
    xor     eax, eax
    xor     edx, edx
.lp:
    cmp     rdi, rsi
    jae     .done
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .done
    mov     edx, 1
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .lp
.done:
    ret

; float32 j_parse_f32(const char *p [rdi], const char *end [rsi])
; Parses a JSON number (optional sign, integer, optional fractional, optional exponent).
; Pure SSE2 scalar (AVX1-safe).
; -> xmm0 = float32 value, edx = 1 if >= 1 digit parsed else 0
j_parse_f32:
    xorpd   xmm0, xmm0                  ; acc = 0.0
    xor     edx, edx                    ; valid = 0
    xor     r8d, r8d                    ; neg = 0
    cmp     rdi, rsi
    jae     .done
    movzx   eax, byte [rdi]
    cmp     al, '-'
    jne     .chk_plus
    mov     r8d, 1
    inc     rdi
    jmp     .int_lp
.chk_plus:
    cmp     al, '+'
    jne     .int_lp
    inc     rdi
.int_lp:
    cmp     rdi, rsi
    jae     .apply_sign
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .chk_dot
    mov     edx, 1
    mulsd   xmm0, [rel f64_10]
    cvtsi2sd xmm1, ecx
    addsd   xmm0, xmm1
    inc     rdi
    jmp     .int_lp
.chk_dot:
    cmp     byte [rdi], '.'
    jne     .chk_exp
    inc     rdi
    movsd   xmm2, [rel f64_0_1]         ; scale = 0.1
.frac_lp:
    cmp     rdi, rsi
    jae     .apply_sign
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .chk_exp
    mov     edx, 1
    cvtsi2sd xmm1, ecx
    mulsd   xmm1, xmm2
    addsd   xmm0, xmm1
    mulsd   xmm2, [rel f64_0_1]
    inc     rdi
    jmp     .frac_lp
.chk_exp:
    test    edx, edx
    jz      .done
    cmp     rdi, rsi
    jae     .apply_sign
    movzx   eax, byte [rdi]
    cmp     al, 'e'
    je      .do_exp
    cmp     al, 'E'
    jne     .apply_sign
.do_exp:
    inc     rdi
    xor     r9d, r9d                    ; exp_neg = 0
    cmp     rdi, rsi
    jae     .apply_sign
    movzx   eax, byte [rdi]
    cmp     al, '-'
    jne     .exp_chk_plus
    mov     r9d, 1
    inc     rdi
    jmp     .exp_digits
.exp_chk_plus:
    cmp     al, '+'
    jne     .exp_digits
    inc     rdi
.exp_digits:
    xor     r10d, r10d                  ; exp_val = 0
.exp_lp:
    cmp     rdi, rsi
    jae     .exp_apply
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .exp_apply
    cmp     r10d, 38
    jae     .exp_adv
    imul    r10d, r10d, 10
    add     r10d, ecx
.exp_adv:
    inc     rdi
    jmp     .exp_lp
.exp_apply:
    test    r10d, r10d
    jz      .apply_sign
    movsd   xmm2, [rel f64_10]
    test    r9d, r9d
    jz      .exp_mul_lp
    movsd   xmm2, [rel f64_0_1]
.exp_mul_lp:
    mulsd   xmm0, xmm2
    dec     r10d
    jnz     .exp_mul_lp
.apply_sign:
    test    edx, edx
    jz      .done
    test    r8d, r8d
    jz      .to_f32
    xorpd   xmm0, [rel f64_sign_mask]
.to_f32:
    cvtsd2ss xmm0, xmm0
.done:
    ret

; void j_parse_common_opts(const char *body [rdi], const char *end [rsi],
;                          ServeParsedReq *req [rdx])
; Parses stream, max_completion_tokens / max_tokens (clamp 1..4096),
; sampling params (temperature, top_p, top_k, repetition_penalty/repeat_penalty, seed),
; and stop (str or array<=4).
j_parse_common_opts:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8B -> 16B aligned

    mov     r12, rdi                    ; body
    mov     r13, rsi                    ; end
    mov     r14, rdx                    ; req

    ; Initialize sampling defaults
    mov     dword [r14 + SREQ_TEMPERATURE], 0x00000000  ; 0.0f
    mov     dword [r14 + SREQ_TOP_P],       0x3F733333  ; 0.95f
    mov     dword [r14 + SREQ_REP_PENALTY], 0x3F800000  ; 1.0f
    mov     dword [r14 + SREQ_TOP_K],       0
    mov     qword [r14 + SREQ_SEED],        0
    mov     dword [r14 + SREQ_HAS_SEED],    0

    ; 1. "stream"
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_stream]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_max_tok
    cmp     byte [rax], 't'
    jne     .chk_max_tok
    mov     dword [r14 + SREQ_STREAM], 1

.chk_max_tok:
    ; 2. "max_completion_tokens" (fallback "max_tokens")
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_max_cmpl_tok]
    call    j_find_obj_key
    test    rax, rax
    jnz     .have_max_tok
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_max_tok]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_temp
.have_max_tok:
    mov     rdi, rax
    mov     rsi, r13
    call    j_parse_u64_span
    test    edx, edx
    jz      .chk_temp
    cmp     rax, 1
    jae     .mt_min_ok
    mov     rax, 1
.mt_min_ok:
    cmp     rax, 4096
    jbe     .mt_max_ok
    mov     rax, 4096
.mt_max_ok:
    mov     [r14 + SREQ_MAX_TOKENS], eax

.chk_temp:
    ; 3. "temperature" (linear map [0.0, 1.0] -> [0.1, 0.5]; default 0.0f if omitted)
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_temperature]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_top_p
    mov     rdi, rax
    mov     rsi, r13
    call    j_parse_f32
    test    edx, edx
    jz      .chk_top_p
    maxss   xmm0, [rel f32_0]
    minss   xmm0, [rel f32_1]
    mulss   xmm0, [rel f32_0_4]
    addss   xmm0, [rel f32_0_1]
    movss   [r14 + SREQ_TEMPERATURE], xmm0

.chk_top_p:
    ; 4. "top_p" (clamp 0.01 .. 1.0)
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_top_p]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_top_k
    mov     rdi, rax
    mov     rsi, r13
    call    j_parse_f32
    test    edx, edx
    jz      .chk_top_k
    maxss   xmm0, [rel f32_0_01]
    minss   xmm0, [rel f32_1]
    movss   [r14 + SREQ_TOP_P], xmm0

.chk_top_k:
    ; 5. "top_k" (uint32 >= 0)
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_top_k]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_rep_pen
    mov     rdi, rax
    mov     rsi, r13
    call    j_parse_u64_span
    test    edx, edx
    jz      .chk_rep_pen
    mov     [r14 + SREQ_TOP_K], eax

.chk_rep_pen:
    ; 6. "repetition_penalty" (fallback alias "repeat_penalty", clamp 1.0 .. 2.0)
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_rep_penalty]
    call    j_find_obj_key
    test    rax, rax
    jnz     .have_rep_pen
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_repeat_penalty]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_seed
.have_rep_pen:
    mov     rdi, rax
    mov     rsi, r13
    call    j_parse_f32
    test    edx, edx
    jz      .chk_seed
    maxss   xmm0, [rel f32_1]
    minss   xmm0, [rel f32_2]
    movss   [r14 + SREQ_REP_PENALTY], xmm0

.chk_seed:
    ; 7. "seed" (uint64 -> sets SREQ_HAS_SEED = 1)
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_seed]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_stop
    mov     rdi, rax
    mov     rsi, r13
    call    j_parse_u64_full
    test    edx, edx
    jz      .chk_stop
    mov     [r14 + SREQ_SEED], rax
    mov     dword [r14 + SREQ_HAS_SEED], 1

.chk_stop:
    ; 3. "stop" (string or array of up to 4 strings)
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_stop]
    call    j_find_obj_key
    test    rax, rax
    jz      .done
    mov     rbx, rax
    cmp     byte [rbx], '"'
    je      .stop_single
    cmp     byte [rbx], '['
    jne     .done

    ; Array of stop strings
    inc     rbx
    xor     ebp, ebp                    ; idx = 0..3
.stop_arr_lp:
    cmp     ebp, 4
    jae     .done
    mov     rdi, rbx
    mov     rsi, r13
    call    j_skip_ws
    mov     rbx, rax
    cmp     rbx, r13
    jae     .done
    cmp     byte [rbx], ']'
    je      .done
    cmp     byte [rbx], '"'
    jne     .done
    mov     rdi, rbx
    mov     rsi, r13
    call    j_parse_str_span
    test    rax, rax
    jz      .done
    mov     rbx, rax                    ; after '"'
    ; Unescape into req + SREQ_STOP_BUFS + ebp*32 (cap 31)
    mov     r15d, ebp
    shl     r15d, 5
    lea     rdi, [r14 + SREQ_STOP_BUFS + r15]
    xor     esi, esi
    push    rdx
    mov     r8, rcx                     ; raw len
    pop     rcx                         ; raw start
    mov     edx, 31
    call    j_unescape_append
    test    rax, rax
    jz      .stop_arr_next
    lea     rdi, [r14 + SREQ_STOP_BUFS + r15]
    mov     byte [rdi + rax], 0
    mov     [r14 + SREQ_STOP_LENS + rbp * 4], eax
    inc     ebp
    mov     [r14 + SREQ_N_STOPS], ebp
.stop_arr_next:
    mov     rdi, rbx
    mov     rsi, r13
    call    j_skip_ws
    mov     rbx, rax
    cmp     rbx, r13
    jae     .done
    cmp     byte [rbx], ','
    jne     .done
    inc     rbx
    jmp     .stop_arr_lp

.stop_single:
    mov     rdi, rbx
    mov     rsi, r13
    call    j_parse_str_span
    test    rax, rax
    jz      .done
    lea     rdi, [r14 + SREQ_STOP_BUFS]
    xor     esi, esi
    mov     r8, rcx                     ; raw len
    mov     rcx, rdx                    ; raw start
    mov     edx, 31
    call    j_unescape_append
    test    rax, rax
    jz      .done
    mov     byte [r14 + SREQ_STOP_BUFS + rax], 0
    mov     [r14 + SREQ_STOP_LENS], eax
    mov     dword [r14 + SREQ_N_STOPS], 1

.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; uint64 append_tools_block(char *dst [rdi], uint64 pos [rsi], uint64 cap [rdx],
;                           const char *tools_json [rcx], uint64 tools_len [r8]) -> rax = new_pos
append_tools_block:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned
    mov     rbx, rdi                    ; dst
    mov     r12, rdx                    ; cap
    mov     r13, rcx                    ; tools_json
    mov     r14, r8                     ; tools_len

    lea     rcx, [rel str_tools_pre]
    call    buf_append_cstr
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    mov     rcx, r13
    mov     r8, r14
    call    buf_append_bytes
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    lea     rcx, [rel str_tools_post]
    call    buf_append_cstr

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; uint64 append_turn_open(char *dst [rdi], uint64 pos [rsi], uint64 cap [rdx],
;                         uint32 fmt [ecx], const char *role [r8], uint64 role_len [r9]) -> rax
append_turn_open:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned
    mov     rbx, rdi                    ; dst
    mov     r12, rdx                    ; cap
    mov     r13d, ecx                   ; fmt
    mov     r14, r8                     ; role
    mov     r15, r9                     ; role_len

    ; For Gemma4 & Inkling2, map "assistant" -> "model"
    test    r13d, r13d
    jz      .fmt_chatml
    sub     rsp, 16
    mov     [rsp], rsi
    mov     rdi, r14
    mov     rsi, r15
    lea     rdx, [rel str_assistant]
    call    j_key_eq
    mov     rsi, [rsp]
    add     rsp, 16
    test    eax, eax
    jz      .role_mapped
    lea     r14, [rel str_model]
    mov     r15d, 5
.role_mapped:
    cmp     r13d, CHAT_FMT_GEMMA4
    je      .fmt_gemma4

    ; CHAT_FMT_INKLING2: "<|message_" + role + "|>"
    mov     rdi, rbx
    mov     rdx, r12
    lea     rcx, [rel str_ik2_open]
    call    buf_append_cstr
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    mov     rcx, r14
    mov     r8, r15
    call    buf_append_bytes
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    lea     rcx, [rel str_ik2_open_end]
    call    buf_append_cstr
    jmp     .done

.fmt_gemma4:
    ; CHAT_FMT_GEMMA4: "<|turn>" + role + "\n"
    mov     rdi, rbx
    mov     rdx, r12
    lea     rcx, [rel str_g4_open]
    call    buf_append_cstr
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    mov     rcx, r14
    mov     r8, r15
    call    buf_append_bytes
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    lea     rcx, [rel str_nl]
    call    buf_append_cstr
    jmp     .done

.fmt_chatml:
    ; CHAT_FMT_CHATML: "<|im_start|>" + role + "\n"
    mov     rdi, rbx
    mov     rdx, r12
    lea     rcx, [rel str_cm_open]
    call    buf_append_cstr
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    mov     rcx, r14
    mov     r8, r15
    call    buf_append_bytes
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    lea     rcx, [rel str_nl]
    call    buf_append_cstr

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; uint64 append_turn_close(char *dst [rdi], uint64 pos [rsi], uint64 cap [rdx],
;                          uint32 fmt [ecx]) -> rax
append_turn_close:
    cmp     ecx, CHAT_FMT_GEMMA4
    je      .g4
    cmp     ecx, CHAT_FMT_INKLING2
    je      .ik2
    lea     rcx, [rel str_cm_close]
    jmp     buf_append_cstr
.g4:
    lea     rcx, [rel str_g4_close]
    jmp     buf_append_cstr
.ik2:
    lea     rcx, [rel str_ik2_close]
    jmp     buf_append_cstr

; uint64 append_msg_tool_calls(const char *arr [rdi], const char *end [rsi],
;                              char *dst [rdx], uint64 pos [rcx], uint64 cap [r8]) -> rax = new_pos
; Iterates OpenAI message.tool_calls[] array and appends:
;   <tool_call>\n{"name": "<name>", "arguments": <args>}\n</tool_call>
append_msg_tool_calls:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                     ; 6 pushes (48) + 72 + ret(8) = 128 -> 16B aligned

    ; [rsp +  0] = end
    ; [rsp +  8] = dst
    ; [rsp + 16] = cap
    ; [rsp + 24] = elem_end
    ; [rsp + 32] = fn_obj
    ; [rsp + 40] = fn_end
    ; [rsp + 48] = name_ptr
    ; [rsp + 56] = name_len

    mov     [rsp + 0], rsi
    mov     [rsp + 8], rdx
    mov     [rsp + 16], r8
    mov     r15, rcx                    ; pos

    cmp     rdi, rsi
    jae     .done
    cmp     byte [rdi], '['
    jne     .done
    lea     rbx, [rdi + 1]              ; cursor inside '['

.elem_lp:
    mov     rdi, rbx
    mov     rsi, [rsp + 0]
    call    j_skip_ws
    mov     rbx, rax
    cmp     rbx, [rsp + 0]
    jae     .done
    cmp     byte [rbx], ']'
    je      .done
    cmp     byte [rbx], '{'
    jne     .done

    mov     rdi, rbx
    mov     rsi, [rsp + 0]
    call    j_skip_value
    test    rax, rax
    jz      .done
    mov     [rsp + 24], rax             ; elem_end

    ; Locate "function" object (fallback to elem itself)
    mov     rdi, rbx
    mov     rsi, rax
    lea     rdx, [rel k_function]
    call    j_find_obj_key
    test    rax, rax
    jz      .use_elem
    cmp     byte [rax], '{'
    jne     .use_elem
    mov     [rsp + 32], rax
    mov     rdi, rax
    mov     rsi, [rsp + 24]
    call    j_skip_value
    test    rax, rax
    jz      .next_elem
    mov     [rsp + 40], rax
    jmp     .parse_fn
.use_elem:
    mov     [rsp + 32], rbx
    mov     rax, [rsp + 24]
    mov     [rsp + 40], rax

.parse_fn:
    ; Extract "name" string
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    lea     rdx, [rel k_name]
    call    j_find_obj_key
    test    rax, rax
    jz      .next_elem
    mov     rdi, rax
    mov     rsi, [rsp + 40]
    call    j_parse_str_span
    test    rax, rax
    jz      .next_elem
    test    rcx, rcx
    jz      .next_elem
    mov     [rsp + 48], rdx             ; name_ptr
    mov     [rsp + 56], rcx             ; name_len

    ; Append: <tool_call>\n{"name": "<name>", "arguments": 
    mov     rdi, [rsp + 8]
    mov     rsi, r15
    mov     rdx, [rsp + 16]
    lea     rcx, [rel str_mtc_open]
    call    buf_append_cstr
    mov     rdi, [rsp + 8]
    mov     rsi, rax
    mov     rdx, [rsp + 16]
    mov     rcx, [rsp + 48]
    mov     r8, [rsp + 56]
    call    buf_append_bytes
    mov     rdi, [rsp + 8]
    mov     rsi, rax
    mov     rdx, [rsp + 16]
    lea     rcx, [rel str_mtc_mid]
    call    buf_append_cstr
    mov     r15, rax

    ; Extract "arguments" (unescape if JSON string, copy raw if JSON object/value)
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    lea     rdx, [rel k_arguments]
    call    j_find_obj_key
    test    rax, rax
    jz      .empty_args
    cmp     byte [rax], '"'
    je      .args_is_str
    mov     r12, rax                    ; raw value start
    mov     rdi, r12
    mov     rsi, [rsp + 40]
    call    j_skip_value
    test    rax, rax
    jz      .empty_args
    sub     rax, r12
    mov     rdi, [rsp + 8]
    mov     rsi, r15
    mov     rdx, [rsp + 16]
    mov     rcx, r12
    mov     r8, rax
    call    buf_append_bytes
    mov     r15, rax
    jmp     .close_tc

.args_is_str:
    mov     rdi, rax
    mov     rsi, [rsp + 40]
    call    j_parse_str_span
    test    rax, rax
    jz      .empty_args
    mov     rdi, [rsp + 8]
    mov     rsi, r15
    mov     r8, rcx
    mov     rcx, rdx
    mov     rdx, [rsp + 16]
    call    j_unescape_append
    mov     r15, rax
    jmp     .close_tc

.empty_args:
    mov     rdi, [rsp + 8]
    mov     rsi, r15
    mov     rdx, [rsp + 16]
    lea     rcx, [rel str_empty_obj]
    call    buf_append_cstr
    mov     r15, rax

.close_tc:
    mov     rdi, [rsp + 8]
    mov     rsi, r15
    mov     rdx, [rsp + 16]
    lea     rcx, [rel str_mtc_close]
    call    buf_append_cstr
    mov     r15, rax

.next_elem:
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp + 0]
    call    j_skip_ws
    mov     rbx, rax
    cmp     rbx, [rsp + 0]
    jae     .done
    cmp     byte [rbx], ','
    jne     .done
    inc     rbx
    jmp     .elem_lp

.done:
    mov     rax, r15
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 serve_parse_chat_json(const char *body [rdi], uint64 body_len [rsi],
;                             const EngServeOps *ops [rdx], ServeParsedReq *req [rcx],
;                             char *prompt_buf [r8], uint64 prompt_cap [r9])
; Returns 0 on success, -1 on 400 Bad Request.
; ============================================================================
serve_parse_chat_json:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 104                    ; 6 pushes (48) + 104 + ret(8) = 160 -> 16B aligned

    ; Local frame layout:
    ; [rsp +  0] = body
    ; [rsp +  8] = end (body + body_len)
    ; [rsp + 16] = ops
    ; [rsp + 24] = req
    ; [rsp + 32] = prompt_buf
    ; [rsp + 40] = prompt_cap
    ; [rsp + 48] = tools_ptr
    ; [rsp + 56] = tools_len
    ; [rsp + 64] = msg_cursor
    ; [rsp + 72] = n_msgs
    ; [rsp + 80] = injected_tools (0/1)
    ; [rsp + 88] = role_ptr
    ; [rsp + 96] = role_len

    test    rdi, rdi
    jz      .fail
    test    rcx, rcx
    jz      .fail
    test    rdx, rdx
    jz      .fail

    mov     [rsp + 0], rdi
    lea     rax, [rdi + rsi]
    mov     [rsp + 8], rax
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx
    mov     [rsp + 32], r8
    mov     [rsp + 40], r9
    mov     qword [rsp + 48], 0
    mov     qword [rsp + 56], 0
    mov     qword [rsp + 72], 0
    mov     qword [rsp + 80], 0

    ; Zero ServeParsedReq (256 bytes = 32 qwords)
    mov     r14, rcx
    xor     eax, eax
    mov     r10d, SREQ_SIZE / 8
.zero_req:
    mov     [r14 + r10 * 8 - 8], rax
    dec     r10d
    jnz     .zero_req

    ; Set defaults
    mov     dword [r14 + SREQ_MAX_TOKENS], 512
    mov     dword [r14 + SREQ_ENABLE_THINK], 1

    ; Validate top-level JSON object '{...}'
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    call    j_skip_ws
    cmp     rax, [rsp + 8]
    jae     .fail
    cmp     byte [rax], '{'
    jne     .fail
    mov     [rsp + 0], rax              ; normalize body start to '{'
    mov     rdi, rax
    mov     rsi, [rsp + 8]
    call    j_skip_value
    test    rax, rax
    jz      .fail

    ; Parse common options (stream, max_completion_tokens/max_tokens, stop)
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     rdx, r14
    call    j_parse_common_opts

    ; Parse "enable_thinking"
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    lea     rdx, [rel k_enable_think]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_tools
    cmp     byte [rax], 'f'
    jne     .chk_tools
    mov     dword [r14 + SREQ_ENABLE_THINK], 0

.chk_tools:
    ; Parse "tools" (non-empty array)
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    lea     rdx, [rel k_tools]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_tool_choice
    cmp     byte [rax], '['
    jne     .chk_tool_choice
    mov     r12, rax                    ; tools start '['
    lea     rdi, [rax + 1]
    mov     rsi, [rsp + 8]
    call    j_skip_ws
    cmp     rax, [rsp + 8]
    jae     .chk_tool_choice
    cmp     byte [rax], ']'
    je      .chk_tool_choice            ; empty tools array
    mov     rdi, r12
    mov     rsi, [rsp + 8]
    call    j_skip_value
    test    rax, rax
    jz      .fail
    sub     rax, r12                    ; tools_len
    mov     [rsp + 48], r12
    mov     [rsp + 56], rax
    mov     dword [r14 + SREQ_HAS_TOOLS], 1

.chk_tool_choice:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    lea     rdx, [rel k_tool_choice]
    call    j_find_obj_key
    test    rax, rax
    jz      .find_messages
    cmp     byte [rax], '"'
    jne     .find_messages
    mov     rdi, rax
    mov     rsi, [rsp + 8]
    call    j_parse_str_span
    test    rax, rax
    jz      .find_messages
    mov     rdi, rdx
    mov     rsi, rcx
    lea     rdx, [rel str_none]
    call    j_key_eq
    test    eax, eax
    jz      .find_messages
    mov     dword [r14 + SREQ_HAS_TOOLS], 0

.find_messages:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    lea     rdx, [rel k_messages]
    call    j_find_obj_key
    test    rax, rax
    jz      .fail
    cmp     byte [rax], '['
    jne     .fail
    inc     rax
    mov     [rsp + 64], rax             ; msg_cursor

    xor     r15d, r15d                  ; r15 = prompt_pos
    mov     rax, [rsp + 16]
    mov     ebp, [rax + SERVE_OPS_CHAT_FMT]

.msg_lp:
    mov     rdi, [rsp + 64]
    mov     rsi, [rsp + 8]
    call    j_skip_ws
    mov     rbx, rax
    cmp     rbx, [rsp + 8]
    jae     .fail
    cmp     byte [rbx], ']'
    je      .msgs_done
    cmp     byte [rbx], '{'
    jne     .fail

    ; Find end of this message object
    mov     rdi, rbx
    mov     rsi, [rsp + 8]
    call    j_skip_value
    test    rax, rax
    jz      .fail
    mov     r12, rax                    ; msg_obj_end

    ; Extract "role" (required string)
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [rel k_role]
    call    j_find_obj_key
    test    rax, rax
    jz      .fail
    mov     rdi, rax
    mov     rsi, r12
    call    j_parse_str_span
    test    rax, rax
    jz      .fail
    mov     [rsp + 88], rdx             ; role_ptr
    mov     [rsp + 96], rcx             ; role_len

    ; If first message & has_tools==1 & role != "system", inject synthetic system turn
    cmp     qword [rsp + 72], 0
    jne     .open_msg_turn
    cmp     dword [r14 + SREQ_HAS_TOOLS], 0
    je      .open_msg_turn
    mov     rdi, rdx
    mov     rsi, rcx
    lea     rdx, [rel str_system]
    call    j_key_eq
    test    eax, eax
    jnz     .open_msg_turn

    ; Emit synthetic system turn with tools instructions
    mov     rdi, [rsp + 32]
    mov     rsi, r15
    mov     rdx, [rsp + 40]
    mov     ecx, ebp
    lea     r8, [rel str_system]
    mov     r9d, 6
    call    append_turn_open
    mov     rdi, [rsp + 32]
    mov     rsi, rax
    mov     rdx, [rsp + 40]
    mov     rcx, [rsp + 48]
    mov     r8, [rsp + 56]
    call    append_tools_block
    mov     rdi, [rsp + 32]
    mov     rsi, rax
    mov     rdx, [rsp + 40]
    mov     ecx, ebp
    call    append_turn_close
    mov     r15, rax
    mov     qword [rsp + 80], 1

.open_msg_turn:
    mov     rdi, [rsp + 32]
    mov     rsi, r15
    mov     rdx, [rsp + 40]
    mov     ecx, ebp
    mov     r8, [rsp + 88]
    mov     r9, [rsp + 96]
    call    append_turn_open
    mov     r15, rax

    ; Extract optional "content" (string; null/absent -> empty)
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [rel k_content]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_msg_tool_calls
    cmp     byte [rax], '"'
    jne     .chk_msg_tool_calls
    mov     rdi, rax
    mov     rsi, r12
    call    j_parse_str_span
    test    rax, rax
    jz      .chk_msg_tool_calls
    mov     rdi, [rsp + 32]
    mov     rsi, r15
    mov     r8, rcx                     ; raw content len
    mov     rcx, rdx                    ; raw content ptr
    mov     rdx, [rsp + 40]
    call    j_unescape_append
    mov     r15, rax

.chk_msg_tool_calls:
    ; Check optional "tool_calls" array on history messages (e.g., assistant turns)
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [rel k_tool_calls]
    call    j_find_obj_key
    test    rax, rax
    jz      .chk_sys_tools
    cmp     byte [rax], '['
    jne     .chk_sys_tools
    mov     rdi, rax
    mov     rsi, r12
    mov     rdx, [rsp + 32]
    mov     rcx, r15
    mov     r8, [rsp + 40]
    call    append_msg_tool_calls
    mov     r15, rax

.chk_sys_tools:
    ; If has_tools==1 and not yet injected (meaning first msg was "system"), append tools now
    cmp     dword [r14 + SREQ_HAS_TOOLS], 0
    je      .close_msg_turn
    cmp     qword [rsp + 80], 0
    jne     .close_msg_turn
    mov     rdi, [rsp + 32]
    mov     rsi, r15
    mov     rdx, [rsp + 40]
    mov     rcx, [rsp + 48]
    mov     r8, [rsp + 56]
    call    append_tools_block
    mov     r15, rax
    mov     qword [rsp + 80], 1

.close_msg_turn:
    mov     rdi, [rsp + 32]
    mov     rsi, r15
    mov     rdx, [rsp + 40]
    mov     ecx, ebp
    call    append_turn_close
    mov     r15, rax
    inc     qword [rsp + 72]

    ; Advance msg_cursor past ',' or to ']'
    mov     rdi, r12
    mov     rsi, [rsp + 8]
    call    j_skip_ws
    cmp     rax, [rsp + 8]
    jae     .fail
    cmp     byte [rax], ','
    je      .msg_comma
    cmp     byte [rax], ']'
    jne     .fail
    mov     [rsp + 64], rax
    jmp     .msg_lp
.msg_comma:
    inc     rax
    mov     [rsp + 64], rax
    jmp     .msg_lp

.msgs_done:
    cmp     qword [rsp + 72], 0
    je      .fail                       ; empty messages array -> 400 Bad Request

    ; Append assistant/model generation prompt suffix
    mov     rdi, [rsp + 32]
    mov     rsi, r15
    mov     rdx, [rsp + 40]
    mov     ecx, ebp
    lea     r8, [rel str_assistant]
    mov     r9d, 9
    call    append_turn_open
    cmp     ebp, CHAT_FMT_CHATML
    jne     .save_prompt_len
    cmp     dword [r14 + SREQ_ENABLE_THINK], 0
    jne     .save_prompt_len
    mov     rdi, [rsp + 32]
    mov     rsi, rax
    mov     rdx, [rsp + 40]
    lea     rcx, [rel str_no_think_suffix]
    call    buf_append_cstr
.save_prompt_len:
    mov     [r14 + SREQ_PROMPT_LEN], rax

    xor     eax, eax
    jmp     .ret

.fail:
    mov     rax, -1
.ret:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 serve_parse_cmpl_json(const char *body [rdi], uint64 body_len [rsi],
;                             ServeParsedReq *req [rdx], char *prompt_buf [rcx],
;                             uint64 prompt_cap [r8]) -> rax = 0 or -1
; ============================================================================
serve_parse_cmpl_json:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned

    test    rdi, rdi
    jz      .fail
    test    rdx, rdx
    jz      .fail

    mov     r12, rdi                    ; body
    lea     r13, [rdi + rsi]            ; end
    mov     r14, rdx                    ; req
    mov     r15, rcx                    ; prompt_buf
    mov     rbx, r8                     ; prompt_cap

    ; Zero ServeParsedReq (256 bytes)
    xor     eax, eax
    mov     r10d, SREQ_SIZE / 8
.zero_req:
    mov     [r14 + r10 * 8 - 8], rax
    dec     r10d
    jnz     .zero_req

    mov     dword [r14 + SREQ_MAX_TOKENS], 512
    mov     dword [r14 + SREQ_ENABLE_THINK], 1
    mov     dword [r14 + SREQ_IS_COMPLETIONS], 1

    ; Validate top-level '{...}'
    mov     rdi, r12
    mov     rsi, r13
    call    j_skip_ws
    cmp     rax, r13
    jae     .fail
    cmp     byte [rax], '{'
    jne     .fail
    mov     r12, rax
    mov     rdi, r12
    mov     rsi, r13
    call    j_skip_value
    test    rax, rax
    jz      .fail

    ; Extract required "prompt" string
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel k_prompt]
    call    j_find_obj_key
    test    rax, rax
    jz      .fail
    mov     rdi, rax
    mov     rsi, r13
    call    j_parse_str_span
    test    rax, rax
    jz      .fail

    mov     rdi, r15
    xor     esi, esi
    mov     r8, rcx                     ; raw len
    mov     rcx, rdx                    ; raw ptr
    mov     rdx, rbx                    ; prompt_cap
    call    j_unescape_append
    mov     [r14 + SREQ_PROMPT_LEN], rax

    ; Parse common options (stream, max_tokens, stop)
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    call    j_parse_common_opts

    xor     eax, eax
    jmp     .ret

.fail:
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal substring search:
; const char *j_find_substr(const char *hay [rdi], const char *hay_end [rsi],
;                           const char *needle [rdx], uint64 nlen [rcx]) -> rax (ptr or 0)
; ============================================================================
j_find_substr:
    test    rcx, rcx
    jz      .nf
    mov     rax, rsi
    sub     rax, rdi
    cmp     rax, rcx
    jb      .nf
    sub     rsi, rcx                    ; last valid start ptr (inclusive)
    mov     rax, rdi
.outer:
    cmp     rax, rsi
    ja      .nf
    xor     r8d, r8d
.inner:
    cmp     r8, rcx
    jae     .found
    mov     r9b, [rax + r8]
    cmp     r9b, [rdx + r8]
    jne     .next
    inc     r8
    jmp     .inner
.next:
    inc     rax
    jmp     .outer
.found:
    ret
.nf:
    xor     eax, eax
    ret

; ============================================================================
; Internal: find next valid tool_call block in [cur, end)
; Searches for "<tool_call>...</tool_call>" or "<|tool_call>...</tool_call|>"
; whose inner JSON is a valid object containing a "name" string.
;
; int j_find_next_tool_call(const char *cur [rdi], const char *end [rsi],
;                           uint64 *out_info [rdx]) -> eax (1 if found, 0 if none)
; out_info[0] = tag_start
; out_info[1] = tag_end (past closing tag)
; out_info[2] = name_ptr (inner JSON string slice)
; out_info[3] = name_len
; out_info[4] = args_ptr (raw JSON value slice, or 0 if absent)
; out_info[5] = args_len
; out_info[6] = args_is_str (1 if args was a JSON string, 0 if object/other)
; ============================================================================
j_find_next_tool_call:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes + 40B -> 16B aligned

    mov     r12, rdi                    ; cur
    mov     r13, rsi                    ; end
    mov     r14, rdx                    ; out_info

.search_lp:
    cmp     r12, r13
    jae     .none

    ; Find earliest of "<tool_call>" (11B) and "<|tool_call>" (12B)
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel tag_tc_open]
    mov     ecx, 11
    call    j_find_substr
    mov     [rsp + 0], rax              ; p1

    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel tag_tc2_open]
    mov     ecx, 12
    call    j_find_substr
    mov     [rsp + 8], rax              ; p2

    mov     rbx, [rsp + 0]
    test    rbx, rbx
    jz      .only_p2
    test    rax, rax
    jz      .pick_p1
    cmp     rax, rbx
    jb      .pick_p2
.pick_p1:
    ; "<tool_call>" ... "</tool_call>"
    lea     rbp, [rbx + 11]             ; inner_start
    mov     rdi, rbp
    mov     rsi, r13
    lea     rdx, [rel tag_tc_close]
    mov     ecx, 12
    call    j_find_substr
    test    rax, rax
    jz      .unclosed                   ; unclosed tag -> advance past open tag and keep scanning
    mov     r15, rax                    ; inner_end
    lea     rax, [rax + 12]             ; tag_end
    mov     [rsp + 16], rax
    jmp     .validate_inner

.only_p2:
    test    rax, rax
    jz      .none
.pick_p2:
    ; "<|tool_call>" ... "</tool_call|>"
    mov     rbx, rax
    lea     rbp, [rbx + 12]
    mov     rdi, rbp
    mov     rsi, r13
    lea     rdx, [rel tag_tc2_close]
    mov     ecx, 13
    call    j_find_substr
    test    rax, rax
    jz      .unclosed
    mov     r15, rax                    ; inner_end
    lea     rax, [rax + 13]             ; tag_end
    mov     [rsp + 16], rax

.validate_inner:
    ; Validate inner JSON is '{...}' with string "name"
    mov     rdi, rbp
    mov     rsi, r15
    call    j_skip_ws
    cmp     rax, r15
    jae     .skip_bad
    cmp     byte [rax], '{'
    jne     .skip_bad
    mov     rbp, rax
    mov     rdi, rbp
    mov     rsi, r15
    call    j_skip_value
    test    rax, rax
    jz      .skip_bad
    mov     [rsp + 24], rax             ; obj_end

    ; Find "name"
    mov     rdi, rbp
    mov     rsi, [rsp + 24]
    lea     rdx, [rel k_name]
    call    j_find_obj_key
    test    rax, rax
    jz      .skip_bad
    mov     rdi, rax
    mov     rsi, [rsp + 24]
    call    j_parse_str_span
    test    rax, rax
    jz      .skip_bad
    test    rcx, rcx
    jz      .skip_bad

    ; Valid tool call found! Fill out_info
    mov     [r14 + 0], rbx              ; tag_start
    mov     rax, [rsp + 16]
    mov     [r14 + 8], rax              ; tag_end
    mov     [r14 + 16], rdx             ; name_ptr
    mov     [r14 + 24], rcx             ; name_len
    mov     qword [r14 + 32], 0         ; args_ptr
    mov     qword [r14 + 40], 0         ; args_len
    mov     qword [r14 + 48], 0         ; args_is_str

    ; Find optional "arguments"
    mov     rdi, rbp
    mov     rsi, [rsp + 24]
    lea     rdx, [rel k_arguments]
    call    j_find_obj_key
    test    rax, rax
    jz      .found_ok
    cmp     byte [rax], '"'
    je      .args_str
    mov     rbx, rax                    ; raw args value start
    mov     rdi, rbx
    mov     rsi, [rsp + 24]
    call    j_skip_value
    test    rax, rax
    jz      .found_ok
    sub     rax, rbx
    mov     [r14 + 32], rbx
    mov     [r14 + 40], rax
    jmp     .found_ok

.args_str:
    mov     rdi, rax
    mov     rsi, [rsp + 24]
    call    j_parse_str_span
    test    rax, rax
    jz      .found_ok
    mov     [r14 + 32], rdx
    mov     [r14 + 40], rcx
    mov     qword [r14 + 48], 1

.found_ok:
    mov     eax, 1
    jmp     .ret

.unclosed:
    mov     r12, rbp                    ; advance past unclosed opening tag
    jmp     .search_lp

.skip_bad:
    ; Advance past malformed tag and keep scanning
    mov     r12, [rsp + 16]
    jmp     .search_lp

.none:
    xor     eax, eax
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; (uint64 new_pos [rax], uint64 has_tool_calls [rdx])
; serve_build_assistant_msg_json(const char *raw [rdi], uint64 raw_len [rsi],
;                                int has_tools [edx], char *out [rcx],
;                                uint64 out_pos [r8], uint64 out_cap [r9])
; Emits: "role":"assistant"[,"reasoning_content":"..."],"content":("..."|null)[,"tool_calls":[...]]
; ============================================================================
serve_build_assistant_msg_json:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136                    ; 6 pushes (48) + 136 + ret(8) = 192 -> 16B aligned

    ; Local frame:
    ; [rsp +  0] = raw_start / body_start
    ; [rsp +  8] = raw_end / body_end
    ; [rsp + 16] = has_tools (int)
    ; [rsp + 24] = out
    ; [rsp + 32] = out_cap
    ; [rsp + 40] = reasoning_ptr
    ; [rsp + 48] = reasoning_len
    ; [rsp + 56] = n_valid_calls
    ; [rsp + 64] = has_nonws_text
    ; [rsp + 72..127] = tc_info[7] (56 bytes)

    mov     [rsp + 0], rdi
    lea     rax, [rdi + rsi]
    mov     [rsp + 8], rax
    mov     [rsp + 16], edx
    mov     [rsp + 24], rcx
    mov     [rsp + 32], r9
    mov     r15, r8                     ; r15 = out_pos
    mov     qword [rsp + 40], 0
    mov     qword [rsp + 48], 0
    mov     qword [rsp + 56], 0
    mov     qword [rsp + 64], 0

    ; 1. Extract <think>...</think> if present
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    lea     rdx, [rel tag_think_open]
    mov     ecx, 7
    call    j_find_substr
    test    rax, rax
    jz      .pass1_tools
    lea     rbx, [rax + 7]              ; reasoning start
    mov     rdi, rbx
    mov     rsi, [rsp + 8]
    lea     rdx, [rel tag_think_close]
    mov     ecx, 8
    call    j_find_substr
    test    rax, rax
    jz      .pass1_tools
    mov     [rsp + 40], rbx
    mov     rcx, rax
    sub     rcx, rbx
    mov     [rsp + 48], rcx
    lea     rax, [rax + 8]              ; body_start = after </think>
    ; Trim leading \r/\n immediately after </think>
.trim_nl:
    cmp     rax, [rsp + 8]
    jae     .trim_done
    movzx   ecx, byte [rax]
    cmp     cl, 10
    je      .trim_adv
    cmp     cl, 13
    jne     .trim_done
.trim_adv:
    inc     rax
    jmp     .trim_nl
.trim_done:
    mov     [rsp + 0], rax

.pass1_tools:
    ; 2. Pass 1: if has_tools != 0, count valid tool_calls and check for normal text
    cmp     dword [rsp + 16], 0
    je      .emit_role

    mov     r12, [rsp + 0]              ; cur
    mov     r13, [rsp + 8]              ; end
.p1_lp:
    cmp     r12, r13
    jae     .emit_role
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rsp + 72]
    call    j_find_next_tool_call
    test    eax, eax
    jz      .p1_tail_text

    ; Check non-whitespace text in [r12, tc_info[0])
    mov     rdi, r12
    mov     rsi, [rsp + 72]
    call    j_skip_ws
    cmp     rax, [rsp + 72]
    jae     .p1_cnt
    mov     qword [rsp + 64], 1
.p1_cnt:
    inc     qword [rsp + 56]
    mov     r12, [rsp + 80]             ; tag_end
    jmp     .p1_lp

.p1_tail_text:
    mov     rdi, r12
    mov     rsi, r13
    call    j_skip_ws
    cmp     rax, r13
    jae     .emit_role
    mov     qword [rsp + 64], 1

.emit_role:
    ; 3. Emit "role":"assistant"
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_role_asst]
    call    buf_append_cstr
    mov     r15, rax

    ; 4. Emit optional ,"reasoning_content":"..."
    cmp     qword [rsp + 48], 0
    je      .emit_content
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_reasoning_k]
    call    buf_append_cstr
    mov     rdi, [rsp + 24]
    mov     rsi, rax
    mov     rdx, [rsp + 32]
    mov     rcx, [rsp + 40]
    mov     r8, [rsp + 48]
    call    json_escape_append
    mov     rdi, [rsp + 24]
    mov     rsi, rax
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_quote]
    call    buf_append_cstr
    mov     r15, rax

.emit_content:
    ; 5. Emit ,"content":(null | "...")
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_content_k]
    call    buf_append_cstr
    mov     r15, rax

    cmp     qword [rsp + 56], 0
    je      .emit_content_full
    cmp     qword [rsp + 64], 0
    jne     .emit_content_filtered

    ; Valid tool_calls and no normal text -> "content":null
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_null]
    call    buf_append_cstr
    mov     r15, rax
    jmp     .emit_tool_calls

.emit_content_full:
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_quote]
    call    buf_append_cstr
    mov     rdi, [rsp + 24]
    mov     rsi, rax
    mov     rdx, [rsp + 32]
    mov     rcx, [rsp + 0]
    mov     r8, [rsp + 8]
    sub     r8, rcx
    call    json_escape_append
    mov     rdi, [rsp + 24]
    mov     rsi, rax
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_quote]
    call    buf_append_cstr
    mov     r15, rax
    jmp     .done

.emit_content_filtered:
    ; Emit normal text segments skipping valid tool_call blocks
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_quote]
    call    buf_append_cstr
    mov     r15, rax

    mov     r12, [rsp + 0]
    mov     r13, [rsp + 8]
.cf_lp:
    cmp     r12, r13
    jae     .cf_end
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rsp + 72]
    call    j_find_next_tool_call
    test    eax, eax
    jz      .cf_tail
    mov     r8, [rsp + 72]
    sub     r8, r12
    test    r8, r8
    jz      .cf_skip
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    mov     rcx, r12
    call    json_escape_append
    mov     r15, rax
.cf_skip:
    mov     r12, [rsp + 80]
    jmp     .cf_lp
.cf_tail:
    mov     r8, r13
    sub     r8, r12
    test    r8, r8
    jz      .cf_end
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    mov     rcx, r12
    call    json_escape_append
    mov     r15, rax
.cf_end:
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_quote]
    call    buf_append_cstr
    mov     r15, rax

.emit_tool_calls:
    ; 6. Pass 2: emit ,"tool_calls":[...]
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_tc_arr_open]
    call    buf_append_cstr
    mov     r15, rax

    mov     r12, [rsp + 0]              ; cur
    mov     r13, [rsp + 8]              ; end
    xor     ebp, ebp                    ; call_idx = 0
.tc_lp:
    cmp     r12, r13
    jae     .tc_close
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rsp + 72]
    call    j_find_next_tool_call
    test    eax, eax
    jz      .tc_close

    test    ebp, ebp
    jz      .tc_no_comma
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_comma]
    call    buf_append_cstr
    mov     r15, rax
.tc_no_comma:
    ; {"id":"call_N","type":"function","function":{"name":"
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_tc_id_pre]
    call    buf_append_cstr
    mov     rdi, [rsp + 24]
    mov     rsi, rax
    mov     rdx, [rsp + 32]
    mov     rcx, rbp
    call    buf_append_u64
    mov     rdi, [rsp + 24]
    mov     rsi, rax
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_tc_fn_pre]
    call    buf_append_cstr
    ; Append name (already valid JSON string inner bytes)
    mov     rdi, [rsp + 24]
    mov     rsi, rax
    mov     rdx, [rsp + 32]
    mov     rcx, [rsp + 88]             ; name_ptr
    mov     r8, [rsp + 96]              ; name_len
    call    buf_append_bytes
    ; ","arguments":"
    mov     rdi, [rsp + 24]
    mov     rsi, rax
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_tc_args_pre]
    call    buf_append_cstr
    mov     r15, rax

    ; Append arguments as JSON-escaped string
    cmp     qword [rsp + 104], 0        ; args_ptr == 0?
    je      .tc_empty_args
    cmp     qword [rsp + 120], 0        ; args_is_str?
    jne     .tc_args_already_str
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    mov     rcx, [rsp + 104]            ; raw JSON object slice
    mov     r8, [rsp + 112]             ; args_len
    call    json_escape_append
    mov     r15, rax
    jmp     .tc_entry_end
.tc_args_already_str:
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    mov     rcx, [rsp + 104]
    mov     r8, [rsp + 112]
    call    buf_append_bytes
    mov     r15, rax
    jmp     .tc_entry_end
.tc_empty_args:
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_empty_obj]
    call    buf_append_cstr
    mov     r15, rax

.tc_entry_end:
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_tc_entry_end]
    call    buf_append_cstr
    mov     r15, rax

    inc     ebp
    mov     r12, [rsp + 80]             ; tag_end
    jmp     .tc_lp

.tc_close:
    mov     rdi, [rsp + 24]
    mov     rsi, r15
    mov     rdx, [rsp + 32]
    lea     rcx, [rel str_rbracket]
    call    buf_append_cstr
    mov     r15, rax

.done:
    mov     rax, r15
    xor     edx, edx
    cmp     qword [rsp + 56], 0
    setne   dl

    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
hex_digits:         db "0123456789abcdef"

k_stream:           db "stream", 0
k_max_cmpl_tok:     db "max_completion_tokens", 0
k_max_tok:          db "max_tokens", 0
k_temperature:      db "temperature", 0
k_top_p:            db "top_p", 0
k_top_k:            db "top_k", 0
k_rep_penalty:      db "repetition_penalty", 0
k_repeat_penalty:   db "repeat_penalty", 0
k_seed:             db "seed", 0
k_stop:             db "stop", 0

align 16
f64_sign_mask:      dq 0x8000000000000000, 0
f64_10:             dq 0x4024000000000000   ; 10.0
f64_0_1:            dq 0x3FB999999999999A   ; 0.1
align 4
f32_0:              dd 0x00000000           ; 0.0f
f32_0_01:           dd 0x3C23D70A           ; 0.01f
f32_0_1:            dd 0x3DCCCCCD           ; 0.1f
f32_0_4:            dd 0x3ECCCCCD           ; 0.4f
f32_1:              dd 0x3F800000           ; 1.0f
f32_2:              dd 0x40000000           ; 2.0f
f32_5:              dd 0x40A00000           ; 5.0f
k_tools:            db "tools", 0
k_tool_choice:      db "tool_choice", 0
k_enable_think:     db "enable_thinking", 0
k_messages:         db "messages", 0
k_role:             db "role", 0
k_content:          db "content", 0
k_prompt:           db "prompt", 0
k_name:             db "name", 0
k_arguments:        db "arguments", 0
k_tool_calls:       db "tool_calls", 0
k_function:         db "function", 0

str_system:         db "system", 0
str_assistant:      db "assistant", 0
str_model:          db "model", 0
str_none:           db "none", 0
str_nl:             db 10, 0

str_cm_open:        db "<|im_start|>", 0
str_cm_close:       db "<|im_end|>", 10, 0
str_no_think_suffix: db "<think>", 10, 10, "</think>", 10, 10, 0
str_g4_open:        db "<|turn>", 0
str_g4_close:       db "<turn|>", 10, 0
str_ik2_open:       db "<|message_", 0
str_ik2_open_end:   db "|>", 0
str_ik2_close:      db "<|end_message|>", 0

str_tools_pre:      db 10, "# Tools", 10, 10
                    db "You may call one or more functions to assist with the user query.", 10, 10
                    db "You are provided with function signatures within <tools></tools> XML tags:", 10
                    db "<tools>", 10, 0
str_tools_post:     db 10, "</tools>", 10, 10
                    db "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:", 10
                    db "<tool_call>", 10
                    db '{"name": <function-name>, "arguments": <args-json-object>}', 10
                    db "</tool_call>", 0

tag_think_open:     db "<think>"
tag_think_close:    db "</think>"
tag_tc_open:        db "<tool_call>"
tag_tc_close:       db "</tool_call>"
tag_tc2_open:       db "<|tool_call>"
tag_tc2_close:      db "</tool_call|>"

str_role_asst:      db '"role":"assistant"', 0
str_reasoning_k:    db ',"reasoning_content":"', 0
str_content_k:      db ',"content":', 0
str_null:           db "null", 0
str_quote:          db '"', 0
str_comma:          db ",", 0
str_rbracket:       db "]", 0
str_empty_obj:      db "{}", 0
str_tc_arr_open:    db ',"tool_calls":[', 0
str_tc_id_pre:      db '{"id":"call_', 0
str_tc_fn_pre:      db '","type":"function","function":{"name":"', 0
str_tc_args_pre:    db '","arguments":"', 0
str_tc_entry_end:   db '"}}', 0
str_mtc_open:       db '<tool_call>', 10, '{"name": "', 0
str_mtc_mid:        db '", "arguments": ', 0
str_mtc_close:      db '}', 10, '</tool_call>', 0

section .note.GNU-stack noalloc noexec nowrite progbits
