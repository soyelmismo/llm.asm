; ============================================================================
; http_server.asm — Shared HTTP/1.1 + SSE + Continuous Batching (C=8) +
;                   Multi-Session KV Prefix Cache Server
; Pure x86-64 NASM assembly (zero libc, strictly AVX1-safe, 16B stack aligned)
;
; Exported symbol:
;   int64 eng_http_serve(const EngServeOps *ops [rdi], uint32 port [esi]) -> rax
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "serve_http.inc"

; --- External syscalls.asm ---
extern sys_ignore_sigpipe
extern sys_socket_listen
extern sys_accept_nb
extern sys_poll
extern sys_read_nb
extern sys_write_nb
extern sys_close
extern sys_mmap_anon
extern sys_munmap
extern sys_time_sec
extern str_len
extern write_cstr
extern write_u64

; --- External tokenizer.asm ---
extern tok_encode_bpe
extern tok_encode_bpe_v2
extern tok_lookup_bytes
extern tok_find_exact

; --- External json_chat.asm ---
extern buf_append_bytes
extern buf_append_cstr
extern buf_append_u64
extern json_escape_append
extern serve_parse_chat_json
extern serve_parse_cmpl_json
extern serve_build_assistant_msg_json

; --- External math.asm ---
extern apply_rep_penalty_f32
extern sample_top_p

global eng_http_serve

; ============================================================================
; Internal Constants & Struct Layouts
; ============================================================================
CONN_FREE               equ 0
CONN_READING            equ 1
CONN_QUEUED             equ 2
CONN_ACTIVE             equ 3
CONN_WRITING            equ 4

FIN_NONE                equ 0
FIN_STOP                equ 1
FIN_LENGTH              equ 2
FIN_TOOL_CALLS          equ 3

ROUTE_CHAT              equ 0
ROUTE_CMPL              equ 1

SERVE_RAW_GEN_CAP       equ 65536       ; 64 KiB raw generated text per conn
SERVE_BODY_SCR_CAP      equ 2097152     ; 1 MiB scratch buffer for JSON body

; Conn struct (512 bytes, power-of-2 stride)
CONN_FD                 equ 0           ; int32 (-1 if free)
CONN_STATE              equ 4           ; uint32 (CONN_*)
CONN_REQ_LEN            equ 8           ; uint64
CONN_HEADER_END         equ 16          ; uint64
CONN_CONTENT_LEN        equ 24          ; uint64
CONN_IS_CHUNKED         equ 32          ; uint32 (0/1)
CONN_CLOSE_AFTER_WR     equ 36          ; uint32 (0/1)
CONN_RESP_LEN           equ 40          ; uint64
CONN_RESP_SENT          equ 48          ; uint64
CONN_RAW_GEN_LEN        equ 56          ; uint64
CONN_REQ_ID             equ 64          ; uint64
CONN_PROMPT_TOK_LEN     equ 72          ; uint64
CONN_SLOT_ID            equ 80          ; int32 (-1 if none)
CONN_ROUTE              equ 84          ; uint32 (ROUTE_CHAT / ROUTE_CMPL)
CONN_CREATED_SEC        equ 88          ; uint64
CONN_REQ_BUF            equ 96          ; char* (256 KiB)
CONN_RESP_BUF           equ 104         ; char* (256 KiB)
CONN_PROMPT_BUF         equ 112         ; char* (256 KiB)
CONN_RAW_GEN_BUF        equ 120         ; char* (64 KiB)
CONN_PROMPT_TOKS        equ 128         ; uint32* (max_seq * 4)
CONN_HAS_CLEN           equ 136         ; uint32 (0/1)
CONN_PARSED             equ 144         ; ServeParsedReq (256 B: 144..399)
CONN_SIZE               equ CONN_STRUCT_SIZE

; KvSlot struct (128 bytes, power-of-2 stride)
SLOT_BUSY               equ 0           ; uint32 (0/1)
SLOT_CONN_IDX           equ 4           ; int32 (-1 if idle)
SLOT_LAST_TICK          equ 8           ; uint64
SLOT_KV_LEN             equ 16          ; uint64
SLOT_KV_TOKS            equ 24          ; uint32* (max_seq * 4)
SLOT_PROMPT_POS         equ 32          ; uint64
SLOT_GEN_COUNT          equ 40          ; uint64
SLOT_CACHED_TOKENS      equ 48          ; uint64
SLOT_NEXT_TOK           equ 56          ; uint32
SLOT_FINISH_REASON      equ 60          ; uint32 (FIN_*)
SLOT_SAVED_TOKS         equ 64          ; uint64 (tokens already exported to RAM pool, mult of 64)
SLOT_SIZE               equ SLOT_STRUCT_SIZE

; KVHawk 64-Token Paged RAM Prefix-Cache Pool constants
KV_PAGE_TOKS            equ 64
KV_POOL_DEFAULT_BYTES   equ 1073741824  ; 1 GiB
KV_HT_BUCKETS           equ 8192        ; power of 2
KV_HT_MASK              equ 8191
KV_HT_EMPTY             equ -1
KV_MAX_PAGES_CAP        equ 4096        ; <= 50% load factor in 8192-bucket HT
KV_MAX_WALK_BLOCKS      equ 4096        ; up to 65536 tokens prefix walk

; KVPageMeta struct (320 bytes, 64B aligned)
KVP_HASH                equ 0           ; uint64 (chained FNV-1a 64-bit hash)
KVP_PARENT_HASH         equ 8           ; uint64 (prev block hash, or FNV_OFFSET_BASIS)
KVP_LAST_TICK           equ 16          ; uint64 (LRU timestamp)
KVP_DATA_PTR            equ 24          ; void*  (RAM KV data pointer)
KVP_VALID               equ 32          ; uint32 (0/1)
KVP_BLOCK_IDX           equ 36          ; uint32 (pos / 64)
KVP_TOKS                equ 64          ; uint32[64] (256 bytes: 64..319)
KVP_META_SIZE           equ 320

; struct pollfd (8 bytes): { int32 fd (+0), int16 events (+4), int16 revents (+6) }
PFD_FD                  equ 0
PFD_EVENTS              equ 4
PFD_REVENTS             equ 6
PFD_SIZE                equ 8

section .text

; ============================================================================
; int64 eng_http_serve(const EngServeOps *ops [rdi], uint32 port [esi]) -> rax
; ============================================================================
eng_http_serve:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes (48) + 40 + ret(8) = 96 -> 16B aligned

    test    rdi, rdi
    jz      .err_ret

    mov     [rel g_srv_ops], rdi
    test    esi, esi
    jnz     .port_ok
    mov     esi, SERVE_DEFAULT_PORT
.port_ok:
    mov     [rel g_srv_port], esi

    ; Clamp max_slots to [1, SERVE_MAX_SLOTS]
    mov     rax, [rdi + SERVE_OPS_MAX_SLOTS]
    test    rax, rax
    jnz     .slots_nz
    mov     eax, 1
.slots_nz:
    cmp     rax, SERVE_MAX_SLOTS
    jbe     .slots_ok
    mov     eax, SERVE_MAX_SLOTS
.slots_ok:
    mov     [rel g_srv_max_slots], rax

    mov     rax, [rdi + SERVE_OPS_MAX_SEQ]
    mov     [rel g_srv_max_seq], rax

    call    sys_ignore_sigpipe

    mov     edi, [rel g_srv_port]
    call    sys_socket_listen
    test    rax, rax
    jns     .listen_ok

    mov     edi, 2
    lea     rsi, [rel s_err_listen]
    call    write_cstr
    jmp     .err_ret

.listen_ok:
    mov     [rel g_srv_listen_fd], eax

    ; Compute single contiguous mmap size
    ;   conns[32] (16384) + slots[8] (1024) + pollfds[33] (pad 4096) + body_scratch (256K)
    ;   + 32 * (256K + 256K + 256K + 64K + tok_stride) + 8 * tok_stride
    mov     r12, [rel g_srv_max_seq]
    shl     r12, 2                      ; max_seq * 4 bytes
    add     r12, 63
    and     r12, -64                    ; r12 = tok_stride (64B aligned)

    mov     rax, SERVE_REQ_BUF_CAP + SERVE_RESP_BUF_CAP + SERVE_PROMPT_BUF_CAP + SERVE_RAW_GEN_CAP
    add     rax, r12
    imul    rax, SERVE_MAX_CONNS
    mov     rcx, r12
    imul    rcx, SERVE_MAX_SLOTS
    add     rax, rcx
    add     rax, (SERVE_MAX_CONNS * CONN_SIZE) + (SERVE_MAX_SLOTS * SLOT_SIZE) + 4096 + SERVE_BODY_SCR_CAP
    add     rax, 4095
    and     rax, -4096                  ; page-aligned total size

    mov     rdi, rax
    call    sys_mmap_anon
    test    rax, rax
    js      .err_close_listen

    ; Carve pointers from contiguous mmap block (rax = cursor)
    mov     [rel g_srv_conns], rax
    add     rax, SERVE_MAX_CONNS * CONN_SIZE
    mov     [rel g_srv_slots], rax
    add     rax, SERVE_MAX_SLOTS * SLOT_SIZE
    mov     [rel g_srv_pollfds], rax
    add     rax, 4096
    mov     [rel g_srv_body_scratch], rax
    add     rax, SERVE_BODY_SCR_CAP

    ; Initialize 32 Conn structs
    mov     rbx, [rel g_srv_conns]
    xor     ecx, ecx
.init_conns:
    cmp     ecx, SERVE_MAX_CONNS
    jae     .init_conns_done
    mov     dword [rbx + CONN_FD], -1
    mov     dword [rbx + CONN_STATE], CONN_FREE
    mov     dword [rbx + CONN_SLOT_ID], -1
    mov     [rbx + CONN_REQ_BUF], rax
    add     rax, SERVE_REQ_BUF_CAP
    mov     [rbx + CONN_RESP_BUF], rax
    add     rax, SERVE_RESP_BUF_CAP
    mov     [rbx + CONN_PROMPT_BUF], rax
    add     rax, SERVE_PROMPT_BUF_CAP
    mov     [rbx + CONN_RAW_GEN_BUF], rax
    add     rax, SERVE_RAW_GEN_CAP
    mov     [rbx + CONN_PROMPT_TOKS], rax
    add     rax, r12
    add     rbx, CONN_SIZE
    inc     ecx
    jmp     .init_conns
.init_conns_done:

    ; Initialize 8 KvSlot structs
    mov     rbx, [rel g_srv_slots]
    xor     ecx, ecx
.init_slots:
    cmp     ecx, SERVE_MAX_SLOTS
    jae     .init_slots_done
    mov     dword [rbx + SLOT_BUSY], 0
    mov     dword [rbx + SLOT_CONN_IDX], -1
    mov     [rbx + SLOT_KV_TOKS], rax
    add     rax, r12
    add     rbx, SLOT_SIZE
    inc     ecx
    jmp     .init_slots
.init_slots_done:

    mov     qword [rel g_srv_tick], 1
    mov     qword [rel g_srv_next_req_id], 0
    mov     dword [rel g_srv_pf_rr_cursor], 0
    mov     dword [rel g_srv_phase], 0
    mov     dword [rel g_kv_pool_enabled], 0
    mov     qword [rel g_srv_probs_buf], 0
    mov     qword [rel g_srv_probs_bytes], 0
    mov     rax, [rel g_srv_ops]
    cmp     qword [rax + SERVE_OPS_FN_GET_LOGITS], 0
    je      .no_probs_buf
    mov     rdi, [rax + SERVE_OPS_VOCAB_SIZE]
    shl     rdi, 2                      ; vocab_size * 4 bytes
    add     rdi, 4095
    and     rdi, -4096
    mov     [rel g_srv_probs_bytes], rdi
    call    sys_mmap_anon
    test    rax, rax
    js      .probs_alloc_fail
    mov     [rel g_srv_probs_buf], rax
    jmp     .no_probs_buf
.probs_alloc_fail:
    mov     qword [rel g_srv_probs_bytes], 0
.no_probs_buf:
    call    srv_init_special_tokens
    call    srv_kv_pool_init

    ; Print banner to stderr:
    ; [http] listening on 0.0.0.0:<port> model=<name> slots=<max_slots> max_seq=<max_seq>\n
    mov     edi, 2
    lea     rsi, [rel s_banner_1]
    call    write_cstr
    mov     edi, 2
    mov     esi, [rel g_srv_port]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel s_banner_2]
    call    write_cstr
    mov     rax, [rel g_srv_ops]
    mov     rsi, [rax + SERVE_OPS_MODEL_NAME]
    mov     edi, 2
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel s_banner_3]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel g_srv_max_slots]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel s_banner_4]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel g_srv_max_seq]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel s_nl]
    call    write_cstr

    ; ========================================================================
    ; Main Event Loop: poll -> I/O -> schedule QUEUED -> step batch
    ; ========================================================================
.main_loop:
    ; 1. Build pollfds array and determine timeout (0 if any slot busy, else 50ms)
    mov     r12, [rel g_srv_pollfds]
    lea     r13, [rel g_srv_poll_map]
    mov     eax, [rel g_srv_listen_fd]
    mov     [r12 + PFD_FD], eax
    mov     word [r12 + PFD_EVENTS], POLLIN
    mov     word [r12 + PFD_REVENTS], 0
    mov     dword [r13], -1
    mov     r14d, 1                     ; nfds = 1

    mov     rbx, [rel g_srv_conns]
    xor     ecx, ecx
.build_pfd_lp:
    cmp     ecx, SERVE_MAX_CONNS
    jae     .build_pfd_done
    mov     eax, [rbx + CONN_STATE]
    cmp     eax, CONN_FREE
    je      .build_pfd_next
    xor     edx, edx                    ; events
    cmp     eax, CONN_READING
    jne     .chk_active_ev
    or      edx, POLLIN
    jmp     .chk_wr_ev
.chk_active_ev:
    ; QUEUED, ACTIVE, WRITING: do not set POLLIN (half-close SHUT_WR is valid);
    ; Linux poll() always reports POLLERR|POLLHUP in revents, and write() catches EPIPE/ECONNRESET.
.chk_wr_ev:
    mov     rsi, [rbx + CONN_RESP_SENT]
    cmp     rsi, [rbx + CONN_RESP_LEN]
    jae     .emit_pfd
    or      edx, POLLOUT
.emit_pfd:
    mov     esi, [rbx + CONN_FD]
    mov     [r12 + r14 * 8 + PFD_FD], esi
    mov     [r12 + r14 * 8 + PFD_EVENTS], dx
    mov     word [r12 + r14 * 8 + PFD_REVENTS], 0
    mov     [r13 + r14 * 4], ecx
    inc     r14d
.build_pfd_next:
    add     rbx, CONN_SIZE
    inc     ecx
    jmp     .build_pfd_lp
.build_pfd_done:

    ; Determine poll timeout: 0 if any slot busy or any conn queued, else 50 ms
    mov     edx, 50
    mov     rbx, [rel g_srv_slots]
    mov     rcx, [rel g_srv_max_slots]
.chk_busy_lp:
    test    rcx, rcx
    jz      .do_poll
    cmp     dword [rbx + SLOT_BUSY], 0
    jne     .timeout_zero
    add     rbx, SLOT_SIZE
    dec     rcx
    jmp     .chk_busy_lp
.timeout_zero:
    xor     edx, edx
.do_poll:
    mov     rdi, r12
    mov     rsi, r14
    call    sys_poll

    ; 2a. Accept new connections if listen_fd readable
    test    word [r12 + PFD_REVENTS], POLLIN
    jz      .io_conns
.accept_lp:
    mov     edi, [rel g_srv_listen_fd]
    call    sys_accept_nb
    test    rax, rax
    js      .io_conns
    mov     edi, eax
    call    srv_alloc_conn
    jmp     .accept_lp

    ; 2b. Service polled client connections
.io_conns:
    mov     r15d, 1                     ; pfd idx = 1..nfds-1
.io_lp:
    cmp     r15d, r14d
    jae     .io_done
    movzx   ebp, word [r12 + r15 * 8 + PFD_REVENTS]
    test    ebp, ebp
    jz      .io_next

    mov     eax, [r13 + r15 * 4]        ; conn_idx
    mov     edi, eax
    shl     rax, 9                      ; * CONN_SIZE (512)
    add     rax, [rel g_srv_conns]      ; rax = Conn*
    mov     rbx, rax

    ; Handle write first if POLLOUT
    test    ebp, POLLOUT
    jz      .io_chk_err
    mov     rdi, rbx
    call    srv_flush_conn
    cmp     dword [rbx + CONN_STATE], CONN_FREE
    je      .io_next

.io_chk_err:
    test    ebp, POLLERR | POLLHUP
    jz      .io_chk_in
    ; If writing and still has bytes, POLLERR/HUP means peer dropped
    mov     rdi, rbx
    call    srv_close_conn
    jmp     .io_next

.io_chk_in:
    test    ebp, POLLIN
    jz      .io_next
    cmp     dword [rbx + CONN_STATE], CONN_READING
    jne     .io_chk_peer_close
    mov     rdi, rbx
    call    srv_read_conn
    jmp     .io_next

.io_chk_peer_close:
    ; Drain/detect EOF on QUEUED/ACTIVE connection
    sub     rsp, 16
    mov     edi, [rbx + CONN_FD]
    mov     rsi, rsp
    mov     edx, 16
    call    sys_read_nb
    add     rsp, 16
    test    rax, rax
    jz      .io_drop
    cmp     rax, -EAGAIN
    je      .io_next
    test    rax, rax
    jns     .io_next
.io_drop:
    mov     rdi, rbx
    call    srv_close_conn

.io_next:
    inc     r15d
    jmp     .io_lp
.io_done:

    ; 3. Promote QUEUED connections into idle KV slots (with LCP prefix reuse)
    call    srv_schedule_queued

    ; 4. Run one continuous batching step across all busy slots
    call    srv_step_active_batch

    jmp     .main_loop

.err_close_listen:
    mov     rdi, [rel g_srv_probs_buf]
    test    rdi, rdi
    jz      .err_no_probs
    mov     rsi, [rel g_srv_probs_bytes]
    call    sys_munmap
    mov     qword [rel g_srv_probs_buf], 0
.err_no_probs:
    mov     edi, [rel g_srv_listen_fd]
    call    sys_close
.err_ret:
    mov     rax, -1
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: void srv_alloc_conn(int fd [edi])
; Finds a FREE connection slot and initializes it to CONN_READING.
; If all 32 slots are busy, closes fd immediately.
; ============================================================================
srv_alloc_conn:
    mov     rax, [rel g_srv_conns]
    xor     ecx, ecx
.lp:
    cmp     ecx, SERVE_MAX_CONNS
    jae     .full
    cmp     dword [rax + CONN_STATE], CONN_FREE
    je      .found
    add     rax, CONN_SIZE
    inc     ecx
    jmp     .lp
.found:
    mov     [rax + CONN_FD], edi
    mov     dword [rax + CONN_STATE], CONN_READING
    mov     qword [rax + CONN_REQ_LEN], 0
    mov     qword [rax + CONN_HEADER_END], 0
    mov     qword [rax + CONN_CONTENT_LEN], 0
    mov     dword [rax + CONN_IS_CHUNKED], 0
    mov     dword [rax + CONN_HAS_CLEN], 0
    mov     dword [rax + CONN_CLOSE_AFTER_WR], 0
    mov     qword [rax + CONN_RESP_LEN], 0
    mov     qword [rax + CONN_RESP_SENT], 0
    mov     qword [rax + CONN_RAW_GEN_LEN], 0
    mov     qword [rax + CONN_PROMPT_TOK_LEN], 0
    mov     dword [rax + CONN_SLOT_ID], -1
    mov     dword [rax + CONN_UTF8_LEN], 0
    mov     dword [rax + CONN_TSTREAM_STATE], 0
    mov     qword [rax + CONN_TSTREAM_POS], 0
    mov     qword [rax + CONN_TSTREAM_TC_OFF], 0
    ret
.full:
    jmp     sys_close

; ============================================================================
; Internal: void srv_close_conn(Conn *c [rdi])
; Closes fd, releases active KV slot (preserving KV prefix), marks CONN_FREE.
; ============================================================================
srv_close_conn:
    push    rbx
    mov     rbx, rdi
    mov     eax, [rbx + CONN_SLOT_ID]
    test    eax, eax
    js      .no_slot
    shl     rax, 9                      ; * SLOT_SIZE (512)
    add     rax, [rel g_srv_slots]
    mov     dword [rax + SLOT_BUSY], 0
    mov     dword [rax + SLOT_CONN_IDX], -1
    mov     dword [rbx + CONN_SLOT_ID], -1
.no_slot:
    mov     edi, [rbx + CONN_FD]
    test    edi, edi
    js      .done
    call    sys_close
    mov     dword [rbx + CONN_FD], -1
.done:
    mov     dword [rbx + CONN_STATE], CONN_FREE
    mov     qword [rbx + CONN_RESP_LEN], 0
    mov     qword [rbx + CONN_RESP_SENT], 0
    mov     dword [rbx + CONN_UTF8_LEN], 0
    mov     dword [rbx + CONN_TSTREAM_STATE], 0
    mov     qword [rbx + CONN_TSTREAM_POS], 0
    mov     qword [rbx + CONN_TSTREAM_TC_OFF], 0
    pop     rbx
    ret

; ============================================================================
; Internal: void srv_flush_conn(Conn *c [rdi])
; Writes pending bytes from resp_buf via sys_write_nb. Closes conn on fatal
; error or when all bytes are sent and close_after_write == 1.
; ============================================================================
srv_flush_conn:
    push    rbx
    mov     rbx, rdi
.lp:
    mov     rcx, [rbx + CONN_RESP_SENT]
    mov     rdx, [rbx + CONN_RESP_LEN]
    sub     rdx, rcx
    jbe     .all_sent
    mov     edi, [rbx + CONN_FD]
    mov     rsi, [rbx + CONN_RESP_BUF]
    add     rsi, rcx
    call    sys_write_nb
    test    rax, rax
    jg      .wrote
    cmp     rax, -EAGAIN
    je      .compact_eagain
    ; Fatal write error -> close
    mov     rdi, rbx
    call    srv_close_conn
    jmp     .done
.compact_eagain:
    mov     rsi, [rbx + CONN_RESP_SENT]
    test    rsi, rsi
    jz      .done
    mov     rcx, [rbx + CONN_RESP_LEN]
    sub     rcx, rsi                    ; rem = len - sent
    jbe     .all_sent
    mov     rdi, [rbx + CONN_RESP_BUF]
    add     rsi, rdi                    ; src = buf + sent
    mov     rdx, rcx                    ; save rem
    cld
    rep     movsb
    mov     [rbx + CONN_RESP_LEN], rdx
    mov     qword [rbx + CONN_RESP_SENT], 0
    jmp     .done
.wrote:
    add     [rbx + CONN_RESP_SENT], rax
    jmp     .lp
.all_sent:
    mov     qword [rbx + CONN_RESP_LEN], 0
    mov     qword [rbx + CONN_RESP_SENT], 0
    cmp     dword [rbx + CONN_CLOSE_AFTER_WR], 0
    je      .done
    mov     rdi, rbx
    call    srv_close_conn
.done:
    pop     rbx
    ret

; ============================================================================
; Internal: void srv_send_http_json(Conn *c [rdi], const char *status_line [rsi],
;                                   const char *body [rdx], uint64 body_len [rcx])
; Writes HTTP/1.1 response with CORS + Content-Length + Connection: close into
; c->resp_buf, sets CONN_WRITING & close_after_write=1, and flushes immediately.
; ============================================================================
srv_send_http_json:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes (40) + ret(8) = 48 -> 16B aligned

    mov     rbx, rdi                    ; Conn*
    mov     r12, rsi                    ; status_line
    mov     r13, rdx                    ; body
    mov     r14, rcx                    ; body_len
    mov     r15, [rbx + CONN_RESP_BUF]

    xor     esi, esi                    ; pos = 0
    mov     rdi, r15
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, r12
    call    buf_append_cstr
    mov     rsi, rax

    mov     rdi, r15
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_hdr_json_cors]
    call    buf_append_cstr
    mov     rsi, rax

    mov     rdi, r15
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, r14
    call    buf_append_u64
    mov     rsi, rax

    mov     rdi, r15
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_hdr_end_close]
    call    buf_append_cstr
    mov     rsi, rax

    test    r14, r14
    jz      .no_body
    mov     rdi, r15
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, r13
    mov     r8, r14
    call    buf_append_bytes
    mov     rsi, rax
.no_body:
    mov     [rbx + CONN_RESP_LEN], rsi
    mov     qword [rbx + CONN_RESP_SENT], 0
    mov     dword [rbx + CONN_STATE], CONN_WRITING
    mov     dword [rbx + CONN_CLOSE_AFTER_WR], 1

    mov     rdi, rbx
    call    srv_flush_conn

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: int ci_starts_with(const char *p [rdi], uint64 len [rsi],
;                              const char *lit_lower [rdx]) -> eax (1/0)
; Case-insensitive prefix match against lowercase NUL-terminated literal.
; ============================================================================
ci_starts_with:
    xor     ecx, ecx
.lp:
    movzx   eax, byte [rdx + rcx]
    test    al, al
    jz      .yes
    cmp     rcx, rsi
    jae     .no
    movzx   r8d, byte [rdi + rcx]
    cmp     r8b, 'A'
    jb      .cmp_ch
    cmp     r8b, 'Z'
    ja      .cmp_ch
    add     r8b, 32
.cmp_ch:
    cmp     r8b, al
    jne     .no
    inc     rcx
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ============================================================================
; Internal: int path_eq(const char *p [rdi], uint64 len [rsi],
;                       const char *lit [rdx]) -> eax (1/0)
; Exact match between slice (p, len) and NUL-terminated lit.
; ============================================================================
path_eq:
    xor     ecx, ecx
.lp:
    movzx   eax, byte [rdx + rcx]
    test    al, al
    jz      .chk_end
    cmp     rcx, rsi
    jae     .no
    cmp     byte [rdi + rcx], al
    jne     .no
    inc     rcx
    jmp     .lp
.chk_end:
    cmp     rcx, rsi
    jne     .no
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ============================================================================
; Internal: int64 http_chunked_decode(char *buf [rdi], uint64 len [rsi],
;                                     int do_decode [edx]) -> rax
; If do_decode == 0: returns 1 if complete chunked body, 0 if incomplete, -1 if malformed.
; If do_decode == 1: decodes chunks in-place and returns decoded byte length (or -1).
; ============================================================================
http_chunked_decode:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; base
    mov     r13, rsi                    ; total len
    mov     r14d, edx                   ; do_decode
    xor     ebx, ebx                    ; read_pos = 0
    xor     r15d, r15d                  ; write_pos = 0

.chunk_lp:
    ; Parse hex chunk size until \r\n
    xor     eax, eax                    ; chunk_size = 0
    xor     ecx, ecx                    ; digits = 0
.hex_lp:
    cmp     rbx, r13
    jae     .incomplete
    movzx   edx, byte [r12 + rbx]
    cmp     dl, ';'
    je      .skip_ext
    cmp     dl, 13                      ; '\r'
    je      .got_cr
    cmp     dl, '0'
    jb      .bad
    cmp     dl, '9'
    jbe     .hex_09
    cmp     dl, 'a'
    jb      .chk_AF
    cmp     dl, 'f'
    jbe     .hex_af
    jmp     .bad
.chk_AF:
    cmp     dl, 'A'
    jb      .bad
    cmp     dl, 'F'
    ja      .bad
    sub     edx, 'A' - 10
    jmp     .hex_acc
.hex_af:
    sub     edx, 'a' - 10
    jmp     .hex_acc
.hex_09:
    sub     edx, '0'
.hex_acc:
    shl     rax, 4
    or      rax, rdx
    cmp     rax, SERVE_REQ_BUF_CAP
    ja      .bad
    inc     ecx
    inc     rbx
    jmp     .hex_lp

.skip_ext:
    cmp     rbx, r13
    jae     .incomplete
    cmp     byte [r12 + rbx], 13
    je      .got_cr
    inc     rbx
    jmp     .skip_ext

.got_cr:
    test    ecx, ecx
    jz      .bad
    inc     rbx
    cmp     rbx, r13
    jae     .incomplete
    cmp     byte [r12 + rbx], 10        ; '\n'
    jne     .bad
    inc     rbx

    test    rax, rax
    jz      .last_chunk

    ; Need chunk_size + 2 bytes (\r\n)
    lea     rdx, [rbx + rax + 2]
    cmp     rdx, r13
    ja      .incomplete
    lea     rdx, [r12 + rbx]
    cmp     byte [rdx + rax], 13
    jne     .bad
    cmp     byte [rdx + rax + 1], 10
    jne     .bad

    test    r14d, r14d
    jz      .skip_copy
    ; Copy rax bytes from r12+rbx to r12+r15 (r15 <= rbx always)
    lea     rsi, [r12 + rbx]
    lea     rdi, [r12 + r15]
    mov     rcx, rax
    rep     movsb
    add     r15, rax
.skip_copy:
    lea     rbx, [rbx + rax + 2]
    jmp     .chunk_lp

.last_chunk:
    ; Expect trailing \r\n (or trailers ending in \r\n\r\n)
    lea     rdx, [rbx + 2]
    cmp     rdx, r13
    ja      .incomplete
    cmp     byte [r12 + rbx], 13
    jne     .trailer_lp
    cmp     byte [r12 + rbx + 1], 10
    je      .ok
.trailer_lp:
    lea     rdx, [rbx + 4]
    cmp     rdx, r13
    ja      .incomplete
    cmp     dword [r12 + rbx], 0x0A0D0A0D
    je      .ok
    inc     rbx
    jmp     .trailer_lp

.ok:
    mov     eax, 1
    test    r14d, r14d
    jz      .ret
    mov     rax, r15
    jmp     .ret
.incomplete:
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: void srv_read_conn(Conn *c [rdi])
; Reads incoming HTTP bytes, parses request line + headers, handles GET/OPTIONS
; immediately, and parses+tokenizes POST body into CONN_QUEUED.
; ============================================================================
srv_read_conn:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes (48) + 40 + ret(8) = 96 -> 16B aligned

    mov     rbx, rdi                    ; Conn*
    mov     dword [rsp + 0], 0          ; eof_flag = 0
.rd_lp:
    mov     rcx, [rbx + CONN_REQ_LEN]
    mov     rdx, SERVE_REQ_BUF_CAP
    sub     rdx, rcx
    jbe     .send_413
    mov     edi, [rbx + CONN_FD]
    mov     rsi, [rbx + CONN_REQ_BUF]
    add     rsi, rcx
    call    sys_read_nb
    test    rax, rax
    jg      .got_bytes
    jz      .got_eof
    cmp     rax, -EAGAIN
    je      .try_parse
    ; Fatal read error
    mov     rdi, rbx
    call    srv_close_conn
    jmp     .ret
.got_eof:
    cmp     qword [rbx + CONN_REQ_LEN], 0
    je      .eof_close
    mov     dword [rsp + 0], 1
    jmp     .try_parse
.eof_close:
    mov     rdi, rbx
    call    srv_close_conn
    jmp     .ret
.got_bytes:
    add     [rbx + CONN_REQ_LEN], rax
    jmp     .rd_lp

.try_parse:
    mov     r12, [rbx + CONN_REQ_BUF]
    mov     r13, [rbx + CONN_REQ_LEN]
    cmp     qword [rbx + CONN_HEADER_END], 0
    jne     .check_body

    ; Search for \r\n\r\n
    cmp     r13, 4
    jb      .done
    xor     ecx, ecx
    lea     rdx, [r13 - 3]
.find_hdr:
    cmp     rcx, rdx
    jae     .done
    cmp     dword [r12 + rcx], 0x0A0D0A0D
    je      .found_hdr
    inc     rcx
    jmp     .find_hdr

.found_hdr:
    lea     rax, [rcx + 4]
    mov     [rbx + CONN_HEADER_END], rax

    ; Parse request line: METHOD SP PATH SP ...
    xor     r14d, r14d                  ; method_len
.m_lp:
    cmp     r14, rcx
    jae     .send_400
    cmp     byte [r12 + r14], ' '
    je      .m_done
    inc     r14
    jmp     .m_lp
.m_done:
    lea     r15, [r14 + 1]              ; path_start
    mov     rbp, r15                    ; path_end
.p_lp:
    cmp     rbp, rcx
    jae     .p_done
    movzx   eax, byte [r12 + rbp]
    cmp     al, ' '
    je      .p_done
    cmp     al, '?'
    je      .p_done
    cmp     al, 13
    je      .p_done
    inc     rbp
    jmp     .p_lp
.p_done:
    sub     rbp, r15                    ; rbp = path_len
    add     r15, r12                    ; r15 = path_ptr

    ; Check OPTIONS *
    mov     rdi, r12
    mov     rsi, r14
    lea     rdx, [rel s_meth_options]
    call    path_eq
    test    eax, eax
    jnz     .handle_options

    ; Check GET
    mov     rdi, r12
    mov     rsi, r14
    lea     rdx, [rel s_meth_get]
    call    path_eq
    test    eax, eax
    jnz     .handle_get

    ; Check POST
    mov     rdi, r12
    mov     rsi, r14
    lea     rdx, [rel s_meth_post]
    call    path_eq
    test    eax, eax
    jz      .send_404

    ; Match POST routes
    mov     rdi, r15
    mov     rsi, rbp
    lea     rdx, [rel s_path_v1_chat]
    call    path_eq
    test    eax, eax
    jnz     .post_chat
    mov     rdi, r15
    mov     rsi, rbp
    lea     rdx, [rel s_path_chat]
    call    path_eq
    test    eax, eax
    jnz     .post_chat

    mov     rdi, r15
    mov     rsi, rbp
    lea     rdx, [rel s_path_v1_cmpl]
    call    path_eq
    test    eax, eax
    jnz     .post_cmpl
    mov     rdi, r15
    mov     rsi, rbp
    lea     rdx, [rel s_path_cmpl]
    call    path_eq
    test    eax, eax
    jz      .send_404

.post_cmpl:
    mov     dword [rbx + CONN_ROUTE], ROUTE_CMPL
    jmp     .parse_headers
.post_chat:
    mov     dword [rbx + CONN_ROUTE], ROUTE_CHAT

.parse_headers:
    ; Scan headers for Content-Length and Transfer-Encoding: chunked
    mov     r14, [rbx + CONN_HEADER_END]
    xor     r15d, r15d
    ; Advance past request line (\r\n)
.skip_rl:
    cmp     r15, r14
    jae     .check_body
    cmp     word [r12 + r15], 0x0A0D
    je      .hdr_next_line
    inc     r15
    jmp     .skip_rl
.hdr_next_line:
    add     r15, 2
    cmp     r15, r14
    jae     .check_body
    cmp     word [r12 + r15], 0x0A0D
    je      .check_body

    ; Find end of this header line
    mov     rbp, r15
.hdr_eol:
    cmp     rbp, r14
    jae     .hdr_have_line
    cmp     word [r12 + rbp], 0x0A0D
    je      .hdr_have_line
    inc     rbp
    jmp     .hdr_eol
.hdr_have_line:
    mov     rax, rbp
    sub     rax, r15                    ; line_len

    ; Check "content-length:"
    lea     rdi, [r12 + r15]
    mov     rsi, rax
    lea     rdx, [rel s_hdr_clen]
    call    ci_starts_with
    test    eax, eax
    jz      .chk_te

    ; Parse decimal Content-Length after 15 bytes
    lea     rdi, [r12 + r15 + 15]
    lea     rsi, [r12 + rbp]
    xor     eax, eax                    ; value = 0
    xor     ecx, ecx                    ; digit count = 0
.cl_ws:
    cmp     rdi, rsi
    jae     .cl_check_digits
    cmp     byte [rdi], ' '
    je      .cl_ws_inc
    cmp     byte [rdi], 9
    jne     .cl_dig
.cl_ws_inc:
    inc     rdi
    jmp     .cl_ws
.cl_dig:
    cmp     rdi, rsi
    jae     .cl_check_digits
    movzx   edx, byte [rdi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .cl_trail_ws
    imul    rax, rax, 10
    add     rax, rdx
    cmp     rax, SERVE_REQ_BUF_CAP
    ja      .send_413
    inc     ecx
    inc     rdi
    jmp     .cl_dig
.cl_trail_ws:
    cmp     rdi, rsi
    jae     .cl_check_digits
    cmp     byte [rdi], ' '
    je      .cl_trail_inc
    cmp     byte [rdi], 9
    jne     .send_400
.cl_trail_inc:
    inc     rdi
    jmp     .cl_trail_ws
.cl_check_digits:
    test    ecx, ecx
    jz      .send_400
.cl_parsed:
    mov     [rbx + CONN_CONTENT_LEN], rax
    mov     dword [rbx + CONN_HAS_CLEN], 1
    add     rax, [rbx + CONN_HEADER_END]
    cmp     rax, SERVE_REQ_BUF_CAP
    ja      .send_413
    mov     r15, rbp
    jmp     .hdr_next_line

.chk_te:
    lea     rdi, [r12 + r15]
    mov     rsi, rbp
    sub     rsi, r15
    lea     rdx, [rel s_hdr_te]
    call    ci_starts_with
    test    eax, eax
    jz      .hdr_advance
    ; Search for "chunked" in value (r9 preserved across ci_starts_with)
    lea     r9, [r15 + 18]
.te_scan:
    lea     rax, [r9 + 7]
    cmp     rax, rbp
    ja      .hdr_advance
    lea     rdi, [r12 + r9]
    mov     rsi, rbp
    sub     rsi, r9
    lea     rdx, [rel s_chunked]
    call    ci_starts_with
    test    eax, eax
    jnz     .set_chunked
    inc     r9
    jmp     .te_scan
.set_chunked:
    mov     dword [rbx + CONN_IS_CHUNKED], 1
.hdr_advance:
    mov     r15, rbp
    jmp     .hdr_next_line

.check_body:
    mov     r14, [rbx + CONN_HEADER_END]
    mov     r15, r13
    sub     r15, r14                    ; avail_body_len
    lea     rbp, [r12 + r14]            ; body_ptr

    cmp     dword [rbx + CONN_IS_CHUNKED], 0
    je      .not_chunked
    ; Check if chunked body is complete
    mov     rdi, rbp
    mov     rsi, r15
    xor     edx, edx
    call    http_chunked_decode
    test    rax, rax
    jz      .done                       ; wait for more bytes
    js      .send_400
    ; Decode in place
    mov     rdi, rbp
    mov     rsi, r15
    mov     edx, 1
    call    http_chunked_decode
    test    rax, rax
    js      .send_400
    mov     r15, rax                    ; decoded body_len
    jmp     .parse_post_json

.not_chunked:
    mov     rax, [rbx + CONN_CONTENT_LEN]
    cmp     r15, rax
    jb      .done                       ; wait for more bytes
    mov     r15, rax                    ; exact Content-Length

.parse_post_json:
    cmp     dword [rbx + CONN_ROUTE], ROUTE_CMPL
    je      .do_parse_cmpl

    ; serve_parse_chat_json(body, body_len, ops, &c->parsed, c->prompt_buf, SERVE_PROMPT_BUF_CAP)
    mov     rdi, rbp
    mov     rsi, r15
    mov     rdx, [rel g_srv_ops]
    lea     rcx, [rbx + CONN_PARSED]
    mov     r8,  [rbx + CONN_PROMPT_BUF]
    mov     r9d, SERVE_PROMPT_BUF_CAP
    call    serve_parse_chat_json
    test    rax, rax
    js      .send_400
    jmp     .tokenize_prompt

.do_parse_cmpl:
    ; serve_parse_cmpl_json(body, body_len, &c->parsed, c->prompt_buf, SERVE_PROMPT_BUF_CAP)
    mov     rdi, rbp
    mov     rsi, r15
    lea     rdx, [rbx + CONN_PARSED]
    mov     rcx, [rbx + CONN_PROMPT_BUF]
    mov     r8d, SERVE_PROMPT_BUF_CAP
    call    serve_parse_cmpl_json
    test    rax, rax
    js      .send_400

.tokenize_prompt:
    mov     r12, [rel g_srv_ops]
    mov     r13, [rbx + CONN_PROMPT_TOKS]
    mov     r14, [rel g_srv_max_seq]
    xor     r15d, r15d                  ; bos_added = 0

    mov     eax, [r12 + SERVE_OPS_BOS_ID]
    cmp     eax, 0xFFFFFFFF
    je      .no_bos
    cmp     r14, 2
    jb      .send_ctx_exceeded
    mov     [r13], eax
    add     r13, 4
    dec     r14
    mov     r15d, 1
.no_bos:
    mov     rdi, [rbx + CONN_PROMPT_BUF]
    mov     rsi, [rbx + CONN_PARSED + SREQ_PROMPT_LEN]
    mov     rdx, r13
    mov     rcx, r14
    mov     rax, [r12 + SERVE_OPS_FN_ENCODE]
    test    rax, rax
    jz      .tok_default
    call    rax
    jmp     .tok_done
.tok_default:
    ; Both ROUTE_CHAT (/v1/chat/completions) and ROUTE_CMPL (/v1/completions)
    ; honor registered special tokens when present in the active vocabulary.
    cmp     qword [rel g_srv_spec_count], 0
    je      .tok_plain
    call    srv_encode_with_specials
    jmp     .tok_done
.tok_plain:
    cmp     dword [r12 + SERVE_OPS_TOK_MODE], SERVE_TOK_V2
    je      .tok_v2
    call    tok_encode_bpe
    jmp     .tok_done
.tok_v2:
    mov     r8d, [r12 + SERVE_OPS_HT_SHIFT]
    call    tok_encode_bpe_v2
.tok_done:
    add     rax, r15                    ; total prompt_tok_len
    test    rax, rax
    jz      .send_ctx_exceeded
    cmp     rax, [rel g_srv_max_seq]
    jae     .send_ctx_exceeded

    mov     [rbx + CONN_PROMPT_TOK_LEN], rax
    mov     qword [rbx + CONN_RAW_GEN_LEN], 0
    mov     dword [rbx + CONN_TSTREAM_STATE], 0
    mov     qword [rbx + CONN_TSTREAM_POS], 0
    mov     qword [rbx + CONN_TSTREAM_TC_OFF], 0
    inc     qword [rel g_srv_next_req_id]
    mov     rax, [rel g_srv_next_req_id]
    mov     [rbx + CONN_REQ_ID], rax
    call    sys_time_sec
    mov     [rbx + CONN_CREATED_SEC], rax
    mov     dword [rbx + CONN_STATE], CONN_QUEUED
    jmp     .done

; --- OPTIONS * -> 204 No Content with CORS ---
.handle_options:
    mov     r15, [rbx + CONN_RESP_BUF]
    mov     rdi, r15
    xor     esi, esi
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_resp_204_cors]
    call    buf_append_cstr
    mov     [rbx + CONN_RESP_LEN], rax
    mov     qword [rbx + CONN_RESP_SENT], 0
    mov     dword [rbx + CONN_STATE], CONN_WRITING
    mov     dword [rbx + CONN_CLOSE_AFTER_WR], 1
    mov     rdi, rbx
    call    srv_flush_conn
    jmp     .done

; --- GET /health, /v1/health, /models, /v1/models ---
.handle_get:
    mov     rdi, r15
    mov     rsi, rbp
    lea     rdx, [rel s_path_health]
    call    path_eq
    test    eax, eax
    jnz     .get_health
    mov     rdi, r15
    mov     rsi, rbp
    lea     rdx, [rel s_path_v1_health]
    call    path_eq
    test    eax, eax
    jnz     .get_health

    mov     rdi, r15
    mov     rsi, rbp
    lea     rdx, [rel s_path_models]
    call    path_eq
    test    eax, eax
    jnz     .get_models
    mov     rdi, r15
    mov     rsi, rbp
    lea     rdx, [rel s_path_v1_models]
    call    path_eq
    test    eax, eax
    jz      .send_404

.get_models:
    mov     r12, [rel g_srv_body_scratch]
    xor     esi, esi
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_models_1]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rax, [rel g_srv_ops]
    mov     rcx, [rax + SERVE_OPS_MODEL_NAME]
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_models_2]
    call    buf_append_cstr
    mov     rdi, rbx
    lea     rsi, [rel s_status_200]
    mov     rdx, r12
    mov     rcx, rax
    call    srv_send_http_json
    jmp     .done

.get_health:
    ; Count active sessions (busy slots)
    mov     rax, [rel g_srv_slots]
    mov     rcx, [rel g_srv_max_slots]
    xor     r13d, r13d
.cnt_act:
    test    rcx, rcx
    jz      .cnt_act_done
    cmp     dword [rax + SLOT_BUSY], 0
    je      .cnt_act_next
    inc     r13d
.cnt_act_next:
    add     rax, SLOT_SIZE
    dec     rcx
    jmp     .cnt_act
.cnt_act_done:
    mov     r12, [rel g_srv_body_scratch]
    xor     esi, esi
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_health_1]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rax, [rel g_srv_ops]
    mov     rcx, [rax + SERVE_OPS_MODEL_NAME]
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_health_2]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    mov     rcx, [rel g_srv_max_slots]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_health_3]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    mov     rcx, r13
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_health_4]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    mov     rcx, [rel g_srv_max_seq]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r12
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_rbrace]
    call    buf_append_cstr
    mov     rdi, rbx
    lea     rsi, [rel s_status_200]
    mov     rdx, r12
    mov     rcx, rax
    call    srv_send_http_json
    jmp     .done

.send_400:
    mov     rdi, rbx
    lea     rsi, [rel s_status_400]
    lea     rdx, [rel s_err_400_body]
    mov     ecx, s_err_400_body_end - s_err_400_body
    call    srv_send_http_json
    jmp     .done

.send_ctx_exceeded:
    mov     rdi, rbx
    lea     rsi, [rel s_status_400]
    lea     rdx, [rel s_err_ctx_body]
    mov     ecx, s_err_ctx_body_end - s_err_ctx_body
    call    srv_send_http_json
    jmp     .done

.send_404:
    mov     rdi, rbx
    lea     rsi, [rel s_status_404]
    lea     rdx, [rel s_err_404_body]
    mov     ecx, s_err_404_body_end - s_err_404_body
    call    srv_send_http_json
    jmp     .done

.send_413:
    mov     rdi, rbx
    lea     rsi, [rel s_status_413]
    lea     rdx, [rel s_err_413_body]
    mov     ecx, s_err_413_body_end - s_err_413_body
    call    srv_send_http_json

.done:
    cmp     dword [rsp + 0], 0
    je      .ret
    cmp     dword [rbx + CONN_STATE], CONN_READING
    jne     .ret
    mov     rdi, rbx
    call    srv_close_conn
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
; Internal: void srv_schedule_queued(void)
; Assigns idle KV slots to QUEUED connections with LCP prefix reuse (or LRU).
; ============================================================================
srv_schedule_queued:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 88                     ; 6 pushes (48) + 88 + ret(8) = 144 -> 16B aligned
    ; Stack layout:
    ;   [rsp +  0]: best_idle_slot (int32)
    ;   [rsp +  4]: lru_slot       (int32)
    ;   [rsp +  8]: best_idle_lcp  (uint64)
    ;   [rsp + 16]: lru_tick       (uint64)
    ;   [rsp + 24]: best_busy_slot (int32)
    ;   [rsp + 28]: chosen_slot    (int32)
    ;   [rsp + 32]: best_busy_lcp  (uint64)
    ;   [rsp + 40]: ram_blocks     (uint64)
    ;   [rsp + 48]: ram_lcp        (uint64)
    ;   [rsp + 56]: tmp_blk        (uint64)

    xor     r12d, r12d                  ; conn_idx = 0..31
.conn_lp:
    cmp     r12d, SERVE_MAX_CONNS
    jae     .done
    mov     rbx, r12
    shl     rbx, 9
    add     rbx, [rel g_srv_conns]
    cmp     dword [rbx + CONN_STATE], CONN_QUEUED
    jne     .conn_next

    ; Init Tier 1 (idle VRAM), Tier 1b (busy VRAM CoW), Tier 2 (RAM Pool) candidates
    mov     dword [rsp + 0], -1         ; best_idle_slot
    mov     dword [rsp + 4], -1         ; lru_slot
    mov     qword [rsp + 8], 0          ; best_idle_lcp
    mov     qword [rsp + 16], -1        ; lru_tick = UINT64_MAX
    mov     dword [rsp + 24], -1        ; best_busy_slot
    mov     qword [rsp + 32], 0         ; best_busy_lcp
    mov     qword [rsp + 40], 0         ; ram_blocks
    mov     qword [rsp + 48], 0         ; ram_lcp

    mov     r14, [rbx + CONN_PROMPT_TOKS]
    mov     r15, [rbx + CONN_PROMPT_TOK_LEN]
    dec     r15                         ; max_lcp = prompt_tok_len - 1

    xor     ecx, ecx                    ; s = 0..max_slots-1
.slot_scan:
    cmp     rcx, [rel g_srv_max_slots]
    jae     .slot_scan_done
    mov     rbp, rcx
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]

    cmp     dword [rbp + SLOT_BUSY], 0
    jne     .scan_busy_slot

    ; Idle slot: update LRU candidate
    mov     rax, [rbp + SLOT_LAST_TICK]
    cmp     rax, [rsp + 16]
    jae     .chk_idle_lcp
    mov     [rsp + 16], rax
    mov     [rsp + 4], ecx

.chk_idle_lcp:
    ; Compute LCP of slot.kv_toks[0..kv_len-1] and conn.prompt_toks[0..max_lcp-1]
    mov     rdx, [rbp + SLOT_KV_LEN]
    cmp     rdx, r15
    jbe     .idle_lcp_lim
    mov     rdx, r15
.idle_lcp_lim:
    mov     rsi, [rbp + SLOT_KV_TOKS]
    xor     r8d, r8d
.idle_lcp_lp:
    cmp     r8, rdx
    jae     .idle_lcp_done
    mov     eax, [rsi + r8 * 4]
    cmp     eax, [r14 + r8 * 4]
    jne     .idle_lcp_done
    inc     r8
    jmp     .idle_lcp_lp
.idle_lcp_done:
    cmp     r8, [rsp + 8]
    jbe     .slot_scan_next
    mov     [rsp + 8], r8
    mov     [rsp + 0], ecx
    jmp     .slot_scan_next

.scan_busy_slot:
    ; Tier 1b: scan active (BUSY==1) slots if FN_COPY_KV_SLOT != 0
    mov     rax, [rel g_srv_ops]
    cmp     qword [rax + SERVE_OPS_FN_COPY_KV_SLOT], 0
    je      .slot_scan_next
    mov     rdx, [rbp + SLOT_KV_LEN]
    cmp     rdx, r15
    jbe     .busy_lcp_lim
    mov     rdx, r15
.busy_lcp_lim:
    mov     rsi, [rbp + SLOT_KV_TOKS]
    xor     r8d, r8d
.busy_lcp_lp:
    cmp     r8, rdx
    jae     .busy_lcp_done
    mov     eax, [rsi + r8 * 4]
    cmp     eax, [r14 + r8 * 4]
    jne     .busy_lcp_done
    inc     r8
    jmp     .busy_lcp_lp
.busy_lcp_done:
    cmp     r8, [rsp + 32]
    jbe     .slot_scan_next
    mov     [rsp + 32], r8
    mov     [rsp + 24], ecx

.slot_scan_next:
    inc     rcx
    jmp     .slot_scan

.slot_scan_done:
    ; No idle slot available -> stop scheduling
    cmp     dword [rsp + 4], -1
    je      .done

    ; Tier 2: RAM Page Pool prefix walk (O(1) per 64-tok block)
    cmp     dword [rel g_kv_pool_enabled], 0
    je      .pick_winner
    cmp     r15, KV_PAGE_TOKS
    jb      .pick_winner
    mov     rdi, r14
    mov     rsi, r15
    lea     rdx, [rel g_srv_ram_pages]
    call    srv_kv_pool_walk_prefix
    mov     [rsp + 40], rax             ; ram_blocks
    shl     rax, 6                      ; * 64
    mov     [rsp + 48], rax             ; ram_lcp

.pick_winner:
    ; Tier 1 wins if best_idle_lcp > 0 && best_idle_lcp >= best_busy_lcp && best_idle_lcp >= ram_lcp
    mov     r13, [rsp + 8]              ; best_idle_lcp
    test    r13, r13
    jz      .use_lru_target
    cmp     r13, [rsp + 32]
    jb      .use_lru_target
    cmp     r13, [rsp + 48]
    jb      .use_lru_target

    ; Tier 1: reuse idle VRAM slot directly (0 ms)
    mov     eax, [rsp + 0]              ; best_idle_slot
    mov     rbp, rax
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]
    ; Clamp SLOT_SAVED_TOKS <= (best_idle_lcp & ~63)
    mov     rdx, r13
    and     rdx, -64
    cmp     [rbp + SLOT_SAVED_TOKS], rdx
    jbe     .bind_slot
    mov     [rbp + SLOT_SAVED_TOKS], rdx
    jmp     .bind_slot

.use_lru_target:
    ; Overwriting lru_slot -> first export its unsaved 64-tok pages to RAM pool
    mov     eax, [rsp + 4]              ; lru_slot
    mov     [rsp + 28], eax             ; chosen_slot = lru_slot
    cmp     dword [rel g_kv_pool_enabled], 0
    je      .cmp_t1b_t2
    mov     edi, eax
    call    srv_kv_pool_export_slot

.cmp_t1b_t2:
    ; Compare Tier 1b (best_busy_lcp) vs Tier 2 (ram_lcp)
    mov     r13, [rsp + 32]             ; best_busy_lcp
    test    r13, r13
    jz      .try_tier2
    cmp     r13, [rsp + 48]
    jb      .try_tier2

    ; Tier 1b: VRAM -> VRAM CoW copy from best_busy_slot into lru_slot
    mov     rax, [rel g_srv_ops]
    mov     edi, [rsp + 28]             ; dst_seq = lru_slot
    mov     esi, [rsp + 24]             ; src_seq = best_busy_slot
    mov     edx, r13d                   ; n_toks = best_busy_lcp
    call    qword [rax + SERVE_OPS_FN_COPY_KV_SLOT]
    test    rax, rax
    js      .try_tier2                  ; fallback to Tier 2 or cold reset on error

    ; Copy kv_toks[0..r13-1] from best_busy_slot to lru_slot
    mov     eax, [rsp + 24]
    shl     rax, 9
    add     rax, [rel g_srv_slots]
    mov     rsi, [rax + SLOT_KV_TOKS]
    mov     eax, [rsp + 28]
    shl     rax, 9
    add     rax, [rel g_srv_slots]
    mov     rdi, [rax + SLOT_KV_TOKS]
    mov     qword [rax + SLOT_SAVED_TOKS], 0
    xor     ecx, ecx
.cow_tok_cp:
    cmp     rcx, r13
    jae     .cow_done
    mov     edx, [rsi + rcx * 4]
    mov     [rdi + rcx * 4], edx
    inc     rcx
    jmp     .cow_tok_cp
.cow_done:
    mov     eax, [rsp + 28]
    jmp     .bind_slot

.try_tier2:
    cmp     qword [rsp + 48], 0
    je      .cold_reset

    ; Re-walk RAM pool after lru_slot export to ensure page indices are 100% fresh
    mov     rdi, r14
    mov     rsi, r15
    lea     rdx, [rel g_srv_ram_pages]
    call    srv_kv_pool_walk_prefix
    mov     [rsp + 40], rax             ; ram_blocks
    test    rax, rax
    jz      .cold_reset

    ; Reset lru_slot before importing RAM blocks
    mov     rdx, [rel g_srv_ops]
    mov     rcx, [rdx + SERVE_OPS_FN_RESET_SLOT]
    test    rcx, rcx
    jz      .t2_import_start
    mov     edi, [rsp + 28]
    call    rcx

.t2_import_start:
    mov     qword [rsp + 56], 0         ; blk = 0
.t2_import_lp:
    mov     rcx, [rsp + 56]
    cmp     rcx, [rsp + 40]
    jae     .t2_import_done
    lea     rax, [rel g_srv_ram_pages]
    mov     eax, [rax + rcx * 4]        ; page_idx
    imul    rax, KVP_META_SIZE
    add     rax, [rel g_kv_meta]
    mov     rdx, [rax + KVP_DATA_PTR]   ; src_ram
    mov     rdi, [rel g_srv_ops]
    mov     r8, [rdi + SERVE_OPS_FN_IMPORT_KV]
    mov     edi, [rsp + 28]             ; seq_id = lru_slot
    mov     esi, ecx
    shl     esi, 6                      ; pos_start = blk * 64
    mov     rcx, rdx                    ; src_ram
    mov     edx, KV_PAGE_TOKS           ; n_toks = 64
    call    r8
    test    rax, rax
    js      .t2_import_done
    inc     qword [rsp + 56]
    jmp     .t2_import_lp

.t2_import_done:
    mov     r13, [rsp + 56]
    shl     r13, 6                      ; actual_lcp = imported_blocks * 64
    mov     eax, [rsp + 28]
    mov     rbp, rax
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]
    mov     [rbp + SLOT_SAVED_TOKS], r13
    test    r13, r13
    jz      .bind_slot
    ; Copy prompt_toks[0..r13-1] into slot.kv_toks
    mov     rdi, [rbp + SLOT_KV_TOKS]
    xor     ecx, ecx
.t2_tok_cp:
    cmp     rcx, r13
    jae     .t2_tok_done
    mov     edx, [r14 + rcx * 4]
    mov     [rdi + rcx * 4], edx
    inc     rcx
    jmp     .t2_tok_cp
.t2_tok_done:
    mov     eax, [rsp + 28]
    jmp     .bind_slot

.cold_reset:
    mov     eax, [rsp + 28]             ; lru_slot
    mov     rdx, [rel g_srv_ops]
    mov     rcx, [rdx + SERVE_OPS_FN_RESET_SLOT]
    test    rcx, rcx
    jz      .after_reset
    mov     edi, eax
    call    rcx
.after_reset:
    mov     eax, [rsp + 28]
    mov     rbp, rax
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]
    mov     qword [rbp + SLOT_SAVED_TOKS], 0
    xor     r13d, r13d                  ; lcp = 0

.bind_slot:
    ; eax = slot_id, r13 = lcp (0 or >0)
    mov     [rbx + CONN_SLOT_ID], eax
    mov     dword [rbx + CONN_STATE], CONN_ACTIVE
    mov     qword [rbx + CONN_RESP_LEN], 0
    mov     qword [rbx + CONN_RESP_SENT], 0
    mov     dword [rbx + CONN_CLOSE_AFTER_WR], 0

    mov     rbp, rax
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]
    mov     dword [rbp + SLOT_BUSY], 1
    mov     [rbp + SLOT_CONN_IDX], r12d
    inc     qword [rel g_srv_tick]
    mov     rax, [rel g_srv_tick]
    mov     [rbp + SLOT_LAST_TICK], rax
    mov     [rbp + SLOT_KV_LEN], r13
    mov     [rbp + SLOT_PROMPT_POS], r13
    mov     [rbp + SLOT_CACHED_TOKENS], r13
    mov     qword [rbp + SLOT_GEN_COUNT], 0
    mov     dword [rbp + SLOT_FINISH_REASON], FIN_NONE
    mov     dword [rbx + CONN_UTF8_LEN], 0
    mov     dword [rbp + SLOT_RECENT_CNT], 0
    mov     dword [rbp + SLOT_RECENT_POS], 0

    ; Initialize per-slot xorshift64* RNG state (seed if provided, else rdtsc ^ slot_id)
    cmp     dword [rbx + CONN_PARSED + SREQ_HAS_SEED], 0
    je      .rng_rdtsc
    mov     rax, [rbx + CONN_PARSED + SREQ_SEED]
    test    rax, rax
    jnz     .rng_store
    mov     rax, 0x9E3779B97F4A7C15
    jmp     .rng_store
.rng_rdtsc:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     ecx, [rbx + CONN_SLOT_ID]
    mov     rdx, 0x9E3779B97F4A7C15
    imul    rcx, rdx
    xor     rax, rcx
    or      rax, 1
.rng_store:
    mov     [rbp + SLOT_RNG_STATE], rax

    ; If stream == 1, emit SSE HTTP headers (+ initial assistant role chunk for chat)
    cmp     dword [rbx + CONN_PARSED + SREQ_STREAM], 0
    je      .conn_next

    mov     r14, [rbx + CONN_RESP_BUF]
    mov     rdi, r14
    xor     esi, esi
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_sse_headers]
    call    buf_append_cstr
    mov     [rbx + CONN_RESP_LEN], rax

    cmp     dword [rbx + CONN_PARSED + SREQ_IS_COMPLETIONS], 0
    jne     .flush_sse_hdr

    ; Emit initial chat chunk with {"role":"assistant"}
    mov     rdi, rbx
    lea     rsi, [rel s_delta_role]
    mov     edx, s_delta_role_end - s_delta_role
    xor     ecx, ecx
    call    srv_emit_sse_raw_delta

.flush_sse_hdr:
    mov     rdi, rbx
    call    srv_flush_conn

.conn_next:
    inc     r12d
    jmp     .conn_lp

.done:
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: uint64 srv_append_usage_json(char *dst [rdi], uint64 pos [rsi],
;                                        uint64 cap [rdx], Conn *c [rcx],
;                                        KvSlot *slot [r8]) -> rax = new_pos
; Appends: ,"usage":{"prompt_tokens":P,"completion_tokens":G,"total_tokens":P+G
;          [,"prompt_tokens_details":{"cached_tokens":C}]}
; ============================================================================
srv_append_usage_json:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14                         ; 5 pushes (40) + ret(8) = 48 -> 16B aligned
    mov     r12, rdi                    ; dst
    mov     r13, rdx                    ; cap
    mov     rbx, rcx                    ; Conn*
    mov     rbp, r8                     ; KvSlot*

    lea     rcx, [rel s_usage_1]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, [rbx + CONN_PROMPT_TOK_LEN]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    lea     rcx, [rel s_usage_2]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, [rbp + SLOT_GEN_COUNT]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    lea     rcx, [rel s_usage_3]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, [rbx + CONN_PROMPT_TOK_LEN]
    add     rcx, [rbp + SLOT_GEN_COUNT]
    call    buf_append_u64
    mov     rsi, rax

    mov     r14, [rbp + SLOT_CACHED_TOKENS]
    test    r14, r14
    jz      .close_usage
    mov     rdi, r12
    mov     rdx, r13
    lea     rcx, [rel s_usage_cached]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, r14
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    lea     rcx, [rel s_rbrace]
    call    buf_append_cstr
    mov     rsi, rax
.close_usage:
    mov     rdi, r12
    mov     rdx, r13
    lea     rcx, [rel s_rbrace]
    call    buf_append_cstr

    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: uint64 srv_append_chunk_prefix(char *dst [rdi], uint64 pos [rsi],
;                                          uint64 cap [rdx], Conn *c [rcx]) -> rax
; Appends: data: {"id":"chatcmpl-<id>","object":"chat.completion.chunk",
;                 "created":<sec>,"model":"<name>","choices":[{"index":0,
; (or cmpl-<id> / text_completion for completions).
; ============================================================================
srv_append_chunk_prefix:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes (24) + ret(8) = 32 -> 16B aligned
    mov     r12, rdi
    mov     r13, rdx
    mov     rbx, rcx

    cmp     dword [rbx + CONN_PARSED + SREQ_IS_COMPLETIONS], 0
    jne     .cmpl_pre
    lea     rcx, [rel s_sse_chat_1]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, [rbx + CONN_REQ_ID]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    lea     rcx, [rel s_sse_chat_2]
    call    buf_append_cstr
    jmp     .common
.cmpl_pre:
    lea     rcx, [rel s_sse_cmpl_1]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, [rbx + CONN_REQ_ID]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    lea     rcx, [rel s_sse_cmpl_2]
    call    buf_append_cstr
.common:
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, [rbx + CONN_CREATED_SEC]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    lea     rcx, [rel s_obj_model]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rax, [rel g_srv_ops]
    mov     rcx, [rax + SERVE_OPS_MODEL_NAME]
    mov     rdi, r12
    mov     rdx, r13
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    lea     rcx, [rel s_choices_open]
    call    buf_append_cstr
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: void srv_emit_sse_raw_delta(Conn *c [rdi], const char *inner_json [rsi],
;                                       uint64 inner_len [rdx])
; Appends an SSE chat chunk with "delta":{<inner_json>},"finish_reason":null}]}\n\n
; ============================================================================
srv_emit_sse_raw_delta:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, [rbx + CONN_RESP_BUF]
    mov     rsi, [rbx + CONN_RESP_LEN]

    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, rbx
    call    srv_append_chunk_prefix
    mov     rsi, rax

    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_delta_open]
    call    buf_append_cstr
    mov     rsi, rax

    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, r12
    mov     r8, r13
    call    buf_append_bytes
    mov     rsi, rax

    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_sse_null_end]
    call    buf_append_cstr
    mov     [rbx + CONN_RESP_LEN], rax

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: uint64 utf8_trim_incomplete_tail(const char *buf [rdi], uint64 len [rsi]) -> rax
; Returns clean_len <= len with any trailing incomplete/invalid UTF-8 sequence trimmed.
; ============================================================================
utf8_trim_incomplete_tail:
    test    rsi, rsi
    jz      .ret_zero
    lea     rcx, [rsi - 1]              ; i = len - 1
    xor     edx, edx                    ; cont_cnt = 0
.walk_back:
    movzx   eax, byte [rdi + rcx]
    mov     r8d, eax
    and     r8d, 0xC0
    cmp     r8d, 0x80
    jne     .check_lead
    test    rcx, rcx
    jz      .ret_zero                   ; orphan continuation at index 0
    inc     edx
    dec     rcx
    cmp     edx, 3
    jb      .walk_back
    movzx   eax, byte [rdi + rcx]       ; byte before 3 continuation bytes
.check_lead:
    ; eax = candidate leader byte at rcx, r8 = avail = len - rcx
    mov     r8, rsi
    sub     r8, rcx
    cmp     eax, 0x80
    jb      .is_ascii
    cmp     eax, 0xC2
    jb      .ret_i                      ; invalid leader or orphan continuation (0x80..0xC1)
    cmp     eax, 0xDF
    jbe     .need_2
    cmp     eax, 0xEF
    jbe     .need_3
    cmp     eax, 0xF4
    jbe     .need_4
    jmp     .ret_i                      ; invalid leader (>= 0xF5)
.is_ascii:
    test    edx, edx
    jz      .ret_len                    ; trailing byte is complete ASCII
    lea     rax, [rcx + 1]              ; ASCII followed by orphan continuation bytes
    ret
.need_2:
    mov     r9d, 2
    jmp     .cmp_need
.need_3:
    mov     r9d, 3
    jmp     .cmp_need
.need_4:
    mov     r9d, 4
.cmp_need:
    cmp     r8, r9
    jb      .ret_i                      ; incomplete multibyte sequence
    je      .ret_len                    ; complete multibyte sequence
    lea     rax, [rcx + r9]             ; complete sequence + trailing orphan cont bytes
    ret
.ret_i:
    mov     rax, rcx
    ret
.ret_len:
    mov     rax, rsi
    ret
.ret_zero:
    xor     eax, eax
    ret

; ============================================================================
; Internal: void srv_emit_sse_text_token(Conn *c [rdi], const char *txt [rsi],
;                                        uint64 len [rdx])
; Prepends pending CONN_UTF8_BUF carry bytes, trims trailing incomplete UTF-8
; into CONN_UTF8_BUF/CONN_UTF8_LEN, and emits an SSE delta chunk if clean_len > 0.
; ============================================================================
srv_emit_sse_text_token:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 512                    ; 5 pushes(40) + 512 + ret(8) = 560 -> 16B aligned

    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx

    ; Copy pending UTF-8 carry bytes [0..carry_len) into stack buffer [rsp]
    mov     ecx, [rbx + CONN_UTF8_LEN]
    cmp     ecx, 3
    jbe     .carry_ok
    xor     ecx, ecx
.carry_ok:
    xor     eax, eax
.cp_carry:
    cmp     eax, ecx
    jae     .cp_carry_done
    movzx   edx, byte [rbx + CONN_UTF8_BUF + rax]
    mov     [rsp + rax], dl
    inc     eax
    jmp     .cp_carry
.cp_carry_done:
    ; Append incoming token bytes clamped to 512 - carry_len
    mov     r15d, 512
    sub     r15d, ecx                   ; max_copy = 512 - carry_len
    cmp     r13, r15
    jbe     .len_clamped
    mov     r13, r15
.len_clamped:
    xor     eax, eax
.cp_tok:
    cmp     rax, r13
    jae     .cp_tok_done
    movzx   edx, byte [r12 + rax]
    mov     [rsp + rcx], dl
    inc     rcx
    inc     rax
    jmp     .cp_tok
.cp_tok_done:
    mov     r15, rcx                    ; r15 = total_len

    ; Trim incomplete UTF-8 tail and save remainder (0..3 bytes) into CONN_UTF8_BUF
    mov     rdi, rsp
    mov     rsi, r15
    call    utf8_trim_incomplete_tail   ; rax = clean_len
    mov     r13, rax                    ; r13 = clean_len
    mov     rcx, r15
    sub     rcx, r13                    ; rcx = rem_len
    cmp     rcx, 3
    jbe     .save_carry
    xor     ecx, ecx                    ; discard invalid >3B tail defensively
.save_carry:
    mov     [rbx + CONN_UTF8_LEN], ecx
    lea     rsi, [rsp + r13]
    xor     eax, eax
.cp_rem:
    cmp     eax, ecx
    jae     .cp_rem_done
    movzx   edx, byte [rsi + rax]
    mov     [rbx + CONN_UTF8_BUF + rax], dl
    inc     eax
    jmp     .cp_rem
.cp_rem_done:
    test    r13, r13
    jz      .ret_sse                    ; wait for remaining UTF-8 bytes

    mov     r12, rsp                    ; r12 = clean UTF-8 buffer
    mov     r14, [rbx + CONN_RESP_BUF]
    mov     rsi, [rbx + CONN_RESP_LEN]

    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, rbx
    call    srv_append_chunk_prefix
    mov     rsi, rax

    cmp     dword [rbx + CONN_PARSED + SREQ_IS_COMPLETIONS], 0
    jne     .cmpl_tok
    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_delta_content]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, r12
    mov     r8, r13
    call    json_escape_append
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_sse_quote_null_end]
    call    buf_append_cstr
    jmp     .store
.cmpl_tok:
    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_cmpl_text_open]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, r12
    mov     r8, r13
    call    json_escape_append
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_sse_cmpl_null_end]
    call    buf_append_cstr
.store:
    mov     [rbx + CONN_RESP_LEN], rax
    mov     rdi, rbx
    call    srv_flush_conn
.ret_sse:
    add     rsp, 512
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: void srv_emit_sse_keepalive(Conn *c [rdi])
; Emits a valid OpenAI SSE data: heartbeat chunk and flushes the socket
; (no-op if CONN_FREE or CONN_RESP_BUF == NULL).
;   - Backpressure guard: if CONN_RESP_LEN >= SERVE_RESP_BUF_CAP / 2, skips
;     appending and flushes directly to avoid saturating the response buffer.
;   - Chat completions: data: {...,"choices":[{"index":0,"delta":{},"finish_reason":null}]}\n\n
;   - Legacy completions: data: {...,"choices":[{"index":0,"text":"","finish_reason":null}]}\n\n
; Resets upstream proxy idle_chunk timers that ignore SSE ":" comments.
; ============================================================================
srv_emit_sse_keepalive:
    push    rbx                         ; 1 push (8) + ret (8) = 16 -> 16B aligned
    mov     rbx, rdi
    cmp     dword [rbx + CONN_STATE], CONN_FREE
    je      .ka_done

    mov     rdi, [rbx + CONN_RESP_BUF]
    test    rdi, rdi
    jz      .ka_done

    ; Backpressure guard: avoid growing response buffer past half capacity
    mov     rsi, [rbx + CONN_RESP_LEN]
    cmp     rsi, SERVE_RESP_BUF_CAP / 2
    jae     .ka_flush

    cmp     dword [rbx + CONN_PARSED + SREQ_IS_COMPLETIONS], 0
    jne     .ka_cmpl

    ; Chat completions: emit empty-delta OpenAI SSE data chunk
    mov     rdi, rbx
    lea     rsi, [rel s_sse_keepalive]  ; valid pointer with len = 0
    xor     edx, edx
    call    srv_emit_sse_raw_delta
    jmp     .ka_flush

.ka_cmpl:
    ; Legacy completions: emit empty-text OpenAI SSE data chunk
    ; rdi = CONN_RESP_BUF, rsi = CONN_RESP_LEN already loaded
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, rbx
    call    srv_append_chunk_prefix
    mov     rsi, rax

    mov     rdi, [rbx + CONN_RESP_BUF]
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_cmpl_text_open]
    call    buf_append_cstr
    mov     rsi, rax

    mov     rdi, [rbx + CONN_RESP_BUF]
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_sse_cmpl_null_end]
    call    buf_append_cstr
    mov     [rbx + CONN_RESP_LEN], rax

.ka_flush:
    mov     rdi, rbx
    call    srv_flush_conn
.ka_done:
    pop     rbx
    ret

; ============================================================================
; Internal: void srv_emit_sse_chat_field(Conn *c [rdi], const char *bytes [rsi],
;                                        uint64 len [rdx], uint32 is_reasoning [ecx])
; Emits bytes[0..len) as OpenAI SSE chat.completion.chunk deltas in <=256B
; chunks with UTF-8 carry (CONN_UTF8_BUF/LEN). Uses reasoning_content if
; is_reasoning != 0, otherwise content. Flushes socket after each chunk and
; stops immediately if CONN_STATE becomes CONN_FREE.
; ============================================================================
srv_emit_sse_chat_field:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 520                    ; 6 pushes (48) + 520 + ret (8) = 576 -> 16B aligned

    mov     rbx, rdi                    ; Conn*
    mov     r12, rsi                    ; cur_ptr
    mov     r13, rdx                    ; rem_len
    mov     ebp, ecx                    ; is_reasoning

.cf_loop:
    test    r13, r13
    jz      .cf_done
    cmp     dword [rbx + CONN_STATE], CONN_FREE
    je      .cf_done

    ; Clamp chunk_len to 256 bytes (256 + <=3 carry <= 512B stack buffer)
    mov     r15, r13
    cmp     r15, 256
    jbe     .cf_chunk_ok
    mov     r15, 256
.cf_chunk_ok:
    ; Copy pending UTF-8 carry bytes [0..carry_len) into [rsp]
    mov     ecx, [rbx + CONN_UTF8_LEN]
    cmp     ecx, 3
    jbe     .cf_carry_ok
    xor     ecx, ecx
.cf_carry_ok:
    xor     eax, eax
.cf_cp_carry:
    cmp     eax, ecx
    jae     .cf_cp_carry_done
    movzx   edx, byte [rbx + CONN_UTF8_BUF + rax]
    mov     [rsp + rax], dl
    inc     eax
    jmp     .cf_cp_carry
.cf_cp_carry_done:
    ; Append chunk_len bytes from r12 into [rsp + rcx]
    xor     eax, eax
.cf_cp_chunk:
    cmp     rax, r15
    jae     .cf_cp_chunk_done
    movzx   edx, byte [r12 + rax]
    mov     [rsp + rcx], dl
    inc     rcx
    inc     rax
    jmp     .cf_cp_chunk
.cf_cp_chunk_done:
    add     r12, r15
    sub     r13, r15
    mov     r15, rcx                    ; r15 = total_len

    ; Trim incomplete UTF-8 tail and save remainder (0..3 bytes) into CONN_UTF8_BUF
    mov     rdi, rsp
    mov     rsi, r15
    call    utf8_trim_incomplete_tail   ; rax = clean_len
    mov     r14, rax                    ; r14 = clean_len
    mov     rcx, r15
    sub     rcx, r14                    ; rcx = rem_carry
    cmp     rcx, 3
    jbe     .cf_save_carry
    xor     ecx, ecx
.cf_save_carry:
    mov     [rbx + CONN_UTF8_LEN], ecx
    lea     rsi, [rsp + r14]
    xor     eax, eax
.cf_cp_rem:
    cmp     eax, ecx
    jae     .cf_cp_rem_done
    movzx   edx, byte [rsi + rax]
    mov     [rbx + CONN_UTF8_BUF + rax], dl
    inc     eax
    jmp     .cf_cp_rem
.cf_cp_rem_done:
    test    r14, r14
    jz      .cf_loop

    mov     r15, [rbx + CONN_RESP_BUF]
    test    r15, r15
    jz      .cf_done
    mov     rsi, [rbx + CONN_RESP_LEN]

    mov     rdi, r15
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, rbx
    call    srv_append_chunk_prefix
    mov     rsi, rax

    mov     rdi, r15
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_delta_content]
    test    ebp, ebp
    jz      .cf_field_open
    lea     rcx, [rel s_delta_reasoning]
.cf_field_open:
    call    buf_append_cstr
    mov     rsi, rax

    mov     rdi, r15
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, rsp
    mov     r8, r14
    call    json_escape_append
    mov     rsi, rax

    mov     rdi, r15
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_sse_quote_null_end]
    call    buf_append_cstr
    mov     [rbx + CONN_RESP_LEN], rax

    mov     rdi, rbx
    call    srv_flush_conn
    jmp     .cf_loop

.cf_done:
    add     rsp, 520
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: void srv_stream_tools_step(Conn *c [rdi], KvSlot *slot [rsi])
; Incremental streaming state machine for chat completions with has_tools != 0.
; Streams <think>...</think> as delta.reasoning_content and normal text as
; delta.content; switches to TOOL_BUF upon <tool_call> or <|tool_call>.
; States: 0=INIT, 1=THINK, 2=TRIM_NL, 3=CONTENT, 4=TOOL_BUF.
; ============================================================================
srv_stream_tools_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes (48) + 8 + ret (8) = 64 -> 16B aligned

    mov     rbx, rdi                    ; Conn*
    mov     rbp, rsi                    ; KvSlot*
    mov     r12, [rbx + CONN_RAW_GEN_BUF]
    test    r12, r12
    jz      .ts_ret
    mov     r13, [rbx + CONN_RAW_GEN_LEN]
    mov     r14, [rbx + CONN_TSTREAM_POS]
    mov     r15d, [rbx + CONN_TSTREAM_STATE]

.ts_loop:
    cmp     dword [rbx + CONN_STATE], CONN_FREE
    je      .ts_ret
    cmp     r15d, 4
    je      .ts_state_tool_buf

    cmp     r14, r13
    jae     .ts_ret

    test    r15d, r15d
    jz      .ts_state_init
    cmp     r15d, 1
    je      .ts_state_think
    cmp     r15d, 2
    je      .ts_state_trim_nl
    cmp     r15d, 3
    je      .ts_state_content
    jmp     .ts_ret

; --- STATE 0: INIT (detect leading "<think>", 7B) ---
.ts_state_init:
    mov     rax, r13
    sub     rax, r14                    ; rem = len - pos
    mov     rdx, rax
    cmp     rdx, 7
    jbe     .ts_init_clamped
    mov     rdx, 7
.ts_init_clamped:
    lea     rsi, [rel s_tag_think_open]
    lea     rdi, [r12 + r14]
    xor     ecx, ecx
.ts_init_cmp:
    cmp     rcx, rdx
    jae     .ts_init_matched
    movzx   r8d, byte [rdi + rcx]
    cmp     r8b, byte [rsi + rcx]
    jne     .ts_init_to_content
    inc     rcx
    jmp     .ts_init_cmp
.ts_init_matched:
    cmp     rax, 7
    jb      .ts_ret                     ; prefix of <think>, wait for more bytes
    add     r14, 7
    mov     [rbx + CONN_TSTREAM_POS], r14
    mov     r15d, 1
    mov     dword [rbx + CONN_TSTREAM_STATE], 1
    jmp     .ts_loop
.ts_init_to_content:
    mov     r15d, 3
    mov     dword [rbx + CONN_TSTREAM_STATE], 3
    jmp     .ts_loop

; --- STATE 1: THINK (emit reasoning_content until "</think>", 8B) ---
.ts_state_think:
    mov     rax, r14
.ts_think_scan:
    cmp     rax, r13
    jae     .ts_think_scan_done
    cmp     byte [r12 + rax], '<'
    je      .ts_think_scan_done
    inc     rax
    jmp     .ts_think_scan
.ts_think_scan_done:
    cmp     rax, r14
    je      .ts_think_at_lt
    ; Emit [r14..rax) as reasoning_content
    lea     rsi, [r12 + r14]
    mov     rdx, rax
    sub     rdx, r14
    mov     r14, rax
    mov     [rbx + CONN_TSTREAM_POS], r14
    mov     rdi, rbx
    mov     ecx, 1
    call    srv_emit_sse_chat_field
    jmp     .ts_loop

.ts_think_at_lt:
    mov     rax, r13
    sub     rax, r14                    ; rem = len - pos
    mov     rdx, rax
    cmp     rdx, 8
    jbe     .ts_think_clamped
    mov     rdx, 8
.ts_think_clamped:
    lea     rsi, [rel s_tag_think_close]
    lea     rdi, [r12 + r14]
    xor     ecx, ecx
.ts_think_cmp:
    cmp     rcx, rdx
    jae     .ts_think_matched
    movzx   r8d, byte [rdi + rcx]
    cmp     r8b, byte [rsi + rcx]
    jne     .ts_think_emit_lt
    inc     rcx
    jmp     .ts_think_cmp
.ts_think_matched:
    cmp     rax, 8
    jb      .ts_ret                     ; prefix of </think>, wait for more bytes
    add     r14, 8
    mov     [rbx + CONN_TSTREAM_POS], r14
    mov     dword [rbx + CONN_UTF8_LEN], 0
    mov     r15d, 2
    mov     dword [rbx + CONN_TSTREAM_STATE], 2
    jmp     .ts_loop
.ts_think_emit_lt:
    lea     rsi, [r12 + r14]
    inc     r14
    mov     [rbx + CONN_TSTREAM_POS], r14
    mov     rdi, rbx
    mov     edx, 1
    mov     ecx, 1
    call    srv_emit_sse_chat_field
    jmp     .ts_loop

; --- STATE 2: TRIM_NL (skip '\r' and '\n' after </think>) ---
.ts_state_trim_nl:
.ts_trim_loop:
    cmp     r14, r13
    jae     .ts_trim_wait
    movzx   eax, byte [r12 + r14]
    cmp     al, 10
    je      .ts_trim_adv
    cmp     al, 13
    je      .ts_trim_adv
    mov     [rbx + CONN_TSTREAM_POS], r14
    mov     r15d, 3
    mov     dword [rbx + CONN_TSTREAM_STATE], 3
    jmp     .ts_loop
.ts_trim_adv:
    inc     r14
    jmp     .ts_trim_loop
.ts_trim_wait:
    mov     [rbx + CONN_TSTREAM_POS], r14
    jmp     .ts_ret

; --- STATE 3: CONTENT (emit content until "<tool_call>" 11B or "<|tool_call>" 12B) ---
.ts_state_content:
    mov     rax, r14
.ts_cont_scan:
    cmp     rax, r13
    jae     .ts_cont_scan_done
    cmp     byte [r12 + rax], '<'
    je      .ts_cont_scan_done
    inc     rax
    jmp     .ts_cont_scan
.ts_cont_scan_done:
    cmp     rax, r14
    je      .ts_cont_at_lt
    ; Emit [r14..rax) as content
    lea     rsi, [r12 + r14]
    mov     rdx, rax
    sub     rdx, r14
    mov     r14, rax
    mov     [rbx + CONN_TSTREAM_POS], r14
    mov     rdi, rbx
    xor     ecx, ecx
    call    srv_emit_sse_chat_field
    jmp     .ts_loop

.ts_cont_at_lt:
    mov     rax, r13
    sub     rax, r14                    ; rem = len - pos
    lea     rdi, [r12 + r14]

    ; Check "<tool_call>" (11B)
    mov     rdx, rax
    cmp     rdx, 11
    jbe     .ts_tc1_clamped
    mov     rdx, 11
.ts_tc1_clamped:
    lea     rsi, [rel s_tag_tc_open1]
    xor     ecx, ecx
.ts_tc1_cmp:
    cmp     rcx, rdx
    jae     .ts_tc1_matched
    movzx   r8d, byte [rdi + rcx]
    cmp     r8b, byte [rsi + rcx]
    jne     .ts_chk_tc2
    inc     rcx
    jmp     .ts_tc1_cmp
.ts_tc1_matched:
    cmp     rax, 11
    jb      .ts_ret                     ; prefix of <tool_call>, wait for more bytes
    jmp     .ts_enter_tool_buf

.ts_chk_tc2:
    ; Check "<|tool_call>" (12B)
    mov     rdx, rax
    cmp     rdx, 12
    jbe     .ts_tc2_clamped
    mov     rdx, 12
.ts_tc2_clamped:
    lea     rsi, [rel s_tag_tc_open2]
    xor     ecx, ecx
.ts_tc2_cmp:
    cmp     rcx, rdx
    jae     .ts_tc2_matched
    movzx   r8d, byte [rdi + rcx]
    cmp     r8b, byte [rsi + rcx]
    jne     .ts_cont_emit_lt
    inc     rcx
    jmp     .ts_tc2_cmp
.ts_tc2_matched:
    cmp     rax, 12
    jb      .ts_ret                     ; prefix of <|tool_call>, wait for more bytes

.ts_enter_tool_buf:
    mov     [rbx + CONN_TSTREAM_TC_OFF], r14
    mov     dword [rbx + CONN_UTF8_LEN], 0
    mov     dword [rbx + CONN_TSTREAM_STATE], 4
    jmp     .ts_ret

.ts_cont_emit_lt:
    lea     rsi, [r12 + r14]
    inc     r14
    mov     [rbx + CONN_TSTREAM_POS], r14
    mov     rdi, rbx
    mov     edx, 1
    xor     ecx, ecx
    call    srv_emit_sse_chat_field
    jmp     .ts_loop

; --- STATE 4: TOOL_BUF (buffer tool call JSON, emit keepalive every 16 tokens) ---
.ts_state_tool_buf:
    test    qword [rbp + SLOT_GEN_COUNT], 15
    jnz     .ts_ret
    mov     rdi, rbx
    call    srv_emit_sse_keepalive

.ts_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: const char *srv_finish_reason_cstr(uint32 reason [edi]) -> rax
; ============================================================================
srv_finish_reason_cstr:
    cmp     edi, FIN_LENGTH
    je      .len
    cmp     edi, FIN_TOOL_CALLS
    je      .tc
    lea     rax, [rel s_fin_stop]
    ret
.len:
    lea     rax, [rel s_fin_length]
    ret
.tc:
    lea     rax, [rel s_fin_tool_calls]
    ret

; ============================================================================
; Internal: void srv_finish_slot(KvSlot *slot [rdi], Conn *c [rsi], uint32 reason [edx])
; Finalizes SSE stream or builds complete non-streaming JSON response,
; releases slot (preserving warm KV prefix), and transitions conn to WRITING.
; ============================================================================
srv_finish_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes (48) + 24 + ret(8) = 80 -> 16B aligned

    mov     rbp, rdi                    ; KvSlot*
    mov     rbx, rsi                    ; Conn*
    mov     r12d, edx                   ; finish_reason
    mov     [rbp + SLOT_FINISH_REASON], edx

    ; Export newly completed 64-token KV pages to RAM Prefix-Cache Pool
    cmp     dword [rel g_kv_pool_enabled], 0
    je      .fin_after_export
    mov     rax, rbp
    sub     rax, [rel g_srv_slots]
    shr     rax, 9                      ; slot_id
    mov     edi, eax
    call    srv_kv_pool_export_slot
.fin_after_export:
    mov     rdi, [rbx + CONN_RAW_GEN_BUF]
    mov     rsi, [rbx + CONN_RAW_GEN_LEN]
    call    utf8_trim_incomplete_tail
    mov     [rbx + CONN_RAW_GEN_LEN], rax

    cmp     dword [rbx + CONN_PARSED + SREQ_STREAM], 0
    je      .non_stream

    ; --- Streaming completion ---
    cmp     dword [rbx + CONN_PARSED + SREQ_IS_COMPLETIONS], 0
    jne     .sse_final_chunk
    cmp     dword [rbx + CONN_PARSED + SREQ_HAS_TOOLS], 0
    je      .sse_final_chunk

    ; has_tools == 1: finalize according to incremental tool-streaming state
    mov     eax, [rbx + CONN_TSTREAM_STATE]
    cmp     eax, 4                      ; TOOL_BUF
    je      .sse_fin_tool_buf
    cmp     eax, 2                      ; TRIM_NL
    je      .sse_final_chunk

    ; Flush any remaining buffered tail in INIT (0), THINK (1), or CONTENT (3)
    mov     rcx, [rbx + CONN_TSTREAM_POS]
    mov     rdx, [rbx + CONN_RAW_GEN_LEN]
    cmp     rcx, rdx
    jae     .sse_final_chunk
    sub     rdx, rcx
    mov     rsi, [rbx + CONN_RAW_GEN_BUF]
    add     rsi, rcx
    xor     ecx, ecx                    ; is_reasoning = 0 (INIT / CONTENT)
    cmp     eax, 1                      ; THINK?
    jne     .sse_fin_flush_field
    mov     ecx, 1                      ; is_reasoning = 1
.sse_fin_flush_field:
    mov     rdi, rbx
    call    srv_emit_sse_chat_field
    cmp     dword [rbx + CONN_STATE], CONN_FREE
    je      .sse_release_closed
    jmp     .sse_final_chunk

.sse_fin_tool_buf:
    ; Parse & emit only the tail starting at CONN_TSTREAM_TC_OFF
    mov     rax, [rbx + CONN_TSTREAM_TC_OFF]
    mov     rsi, [rbx + CONN_RAW_GEN_LEN]
    cmp     rax, rsi
    jae     .sse_final_chunk
    sub     rsi, rax
    mov     rdi, [rbx + CONN_RAW_GEN_BUF]
    add     rdi, rax
    mov     edx, 1
    mov     rcx, [rel g_srv_body_scratch]
    xor     r8d, r8d
    mov     r9d, SERVE_BODY_SCR_CAP
    call    serve_build_assistant_msg_json
    test    rdx, rdx
    jz      .sse_emit_tools_delta
    mov     r12d, FIN_TOOL_CALLS
.sse_emit_tools_delta:
    mov     rdi, rbx
    mov     rsi, [rel g_srv_body_scratch]
    mov     rdx, rax
    call    srv_emit_sse_raw_delta

.sse_final_chunk:
    mov     dword [rbx + CONN_UTF8_LEN], 0
    mov     r14, [rbx + CONN_RESP_BUF]
    mov     rsi, [rbx + CONN_RESP_LEN]
    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, rbx
    call    srv_append_chunk_prefix
    mov     rsi, rax

    cmp     dword [rbx + CONN_PARSED + SREQ_IS_COMPLETIONS], 0
    jne     .sse_fin_cmpl
    lea     rcx, [rel s_sse_fin_chat]
    jmp     .sse_fin_mid
.sse_fin_cmpl:
    lea     rcx, [rel s_sse_fin_cmpl]
.sse_fin_mid:
    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    call    buf_append_cstr
    mov     rsi, rax

    mov     edi, r12d
    call    srv_finish_reason_cstr
    mov     rcx, rax
    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    call    buf_append_cstr
    mov     rsi, rax

    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_choices_close]
    call    buf_append_cstr
    mov     rsi, rax

    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    mov     rcx, rbx
    mov     r8, rbp
    call    srv_append_usage_json
    mov     rsi, rax

    mov     rdi, r14
    mov     edx, SERVE_RESP_BUF_CAP
    lea     rcx, [rel s_sse_done]
    call    buf_append_cstr
    mov     [rbx + CONN_RESP_LEN], rax

    ; Release slot (keep KV warm) and transition to WRITING
    mov     dword [rbp + SLOT_BUSY], 0
    mov     dword [rbp + SLOT_CONN_IDX], -1
    mov     dword [rbx + CONN_SLOT_ID], -1
    mov     dword [rbx + CONN_STATE], CONN_WRITING
    mov     dword [rbx + CONN_CLOSE_AFTER_WR], 1
    mov     rdi, rbx
    call    srv_flush_conn
    jmp     .done

.sse_release_closed:
    mov     dword [rbp + SLOT_BUSY], 0
    mov     dword [rbp + SLOT_CONN_IDX], -1
    mov     dword [rbx + CONN_SLOT_ID], -1
    jmp     .done

.non_stream:
    mov     dword [rbx + CONN_UTF8_LEN], 0
    mov     r14, [rel g_srv_body_scratch]
    xor     esi, esi
    cmp     dword [rbx + CONN_PARSED + SREQ_IS_COMPLETIONS], 0
    jne     .ns_cmpl

    ; Chat completion JSON
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_chat_1]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    mov     rcx, [rbx + CONN_REQ_ID]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_chat_2]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    mov     rcx, [rbx + CONN_CREATED_SEC]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_obj_model]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rax, [rel g_srv_ops]
    mov     rcx, [rax + SERVE_OPS_MODEL_NAME]
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_chat_msg_open]
    call    buf_append_cstr
    mov     r8, rax

    mov     rdi, [rbx + CONN_RAW_GEN_BUF]
    mov     rsi, [rbx + CONN_RAW_GEN_LEN]
    mov     edx, [rbx + CONN_PARSED + SREQ_HAS_TOOLS]
    mov     rcx, r14
    mov     r9d, SERVE_BODY_SCR_CAP
    call    serve_build_assistant_msg_json
    test    rdx, rdx
    jz      .ns_chat_fin
    mov     r12d, FIN_TOOL_CALLS
.ns_chat_fin:
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_chat_msg_close]
    call    buf_append_cstr
    mov     rsi, rax
    jmp     .ns_common_tail

.ns_cmpl:
    ; Text completion JSON
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_cmpl_1]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    mov     rcx, [rbx + CONN_REQ_ID]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_cmpl_2]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    mov     rcx, [rbx + CONN_CREATED_SEC]
    call    buf_append_u64
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_obj_model]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rax, [rel g_srv_ops]
    mov     rcx, [rax + SERVE_OPS_MODEL_NAME]
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_cmpl_choice_open]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    mov     rcx, [rbx + CONN_RAW_GEN_BUF]
    mov     r8,  [rbx + CONN_RAW_GEN_LEN]
    call    json_escape_append
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_cmpl_choice_close]
    call    buf_append_cstr
    mov     rsi, rax

.ns_common_tail:
    mov     edi, r12d
    call    srv_finish_reason_cstr
    mov     rcx, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_choices_close]
    call    buf_append_cstr
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    mov     rcx, rbx
    mov     r8, rbp
    call    srv_append_usage_json
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, SERVE_BODY_SCR_CAP
    lea     rcx, [rel s_rbrace]
    call    buf_append_cstr
    mov     r15, rax                    ; body_len

    ; Release slot (keep KV warm) BEFORE sending response
    mov     dword [rbp + SLOT_BUSY], 0
    mov     dword [rbp + SLOT_CONN_IDX], -1
    mov     dword [rbx + CONN_SLOT_ID], -1

    mov     rdi, rbx
    lea     rsi, [rel s_status_200]
    mov     rdx, r14
    mov     rcx, r15
    call    srv_send_http_json

.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: int srv_check_stop_strings(Conn *c [rdi]) -> eax (1 if matched, 0 else)
; Checks if any stop string in c->parsed.stop_bufs[0..n_stops-1] appears at
; the end of c->raw_gen_buf[0..raw_gen_len]. If matched, trims raw_gen_len.
; ============================================================================
srv_check_stop_strings:
    push    rbx
    mov     r8d, [rdi + CONN_PARSED + SREQ_N_STOPS]
    test    r8d, r8d
    jz      .no
    mov     r9,  [rdi + CONN_RAW_GEN_BUF]
    mov     r10, [rdi + CONN_RAW_GEN_LEN]
    xor     ecx, ecx                    ; i = 0..n_stops-1
.lp:
    cmp     ecx, r8d
    jae     .no
    mov     eax, [rdi + CONN_PARSED + SREQ_STOP_LENS + rcx * 4]
    test    eax, eax
    jz      .next
    cmp     r10, rax
    jb      .next
    ; Compare last rax bytes of raw_gen_buf with stop_bufs[i]
    mov     rdx, rcx
    shl     rdx, 5                      ; * 32
    lea     rsi, [rdi + CONN_PARSED + SREQ_STOP_BUFS + rdx]
    mov     r11, r10
    sub     r11, rax
    lea     r11, [r9 + r11]
    xor     edx, edx
.cmp_lp:
    cmp     rdx, rax
    jae     .matched
    mov     bl, [r11 + rdx]
    cmp     bl, [rsi + rdx]
    jne     .next
    inc     rdx
    jmp     .cmp_lp
.matched:
    sub     r10, rax
    mov     [rdi + CONN_RAW_GEN_LEN], r10
    mov     eax, 1
    pop     rbx
    ret
.next:
    inc     ecx
    jmp     .lp
.no:
    xor     eax, eax
    pop     rbx
    ret

; ============================================================================
; Internal: void srv_step_active_batch(void)
; Gathers all busy KV slots (1..max_slots), invokes ops->FN_STEP_BATCH once,
; updates KV histories, streams tokens, checks EOS/stop/length, finishes done slots.
; ============================================================================
srv_step_active_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes (48) + 40 + ret(8) = 96 -> 16B aligned
    ; [rsp +  0]: tok_ptr (in decode proc) / saved start_pos (in chunk prefill)
    ; [rsp +  8]: tok_len (in decode proc) / saved chunk C (in chunk prefill)
    ; [rsp + 16]: n_prefill (uint32)
    ; [rsp + 20]: pf_slot   (int32)
    ; [rsp + 24]: need_last_logits (uint32)

    mov     rax, [rel g_srv_ops]
    cmp     qword [rax + SERVE_OPS_FN_PREFILL_CHUNK], 0
    je      .legacy_gather

    ; --- Chunked Prefill Scheduler (zero decode starvation) ---
    ; Scan active slots in round-robin order starting from g_srv_pf_rr_cursor
    xor     r12d, r12d                  ; n_decode (B) = 0
    mov     dword [rsp + 16], 0         ; n_prefill = 0
    mov     dword [rsp + 20], -1        ; pf_slot = -1
    mov     r14, [rel g_srv_max_slots]
    mov     r15d, [rel g_srv_pf_rr_cursor]
    cmp     r15, r14
    jb      .cp_rr_ok
    xor     r15d, r15d
.cp_rr_ok:
    xor     ecx, ecx                    ; k = 0 .. max_slots - 1
.cp_scan_lp:
    cmp     rcx, r14
    jae     .cp_scan_done
    mov     eax, r15d
    add     eax, ecx
    cmp     rax, r14
    jb      .cp_sid_ok
    sub     rax, r14
.cp_sid_ok:
    ; eax = slot_id s
    mov     rbp, rax
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]
    cmp     dword [rbp + SLOT_BUSY], 0
    je      .cp_scan_next

    mov     edx, [rbp + SLOT_CONN_IDX]
    shl     rdx, 9
    add     rdx, [rel g_srv_conns]      ; rdx = Conn*
    cmp     qword [rdx + CONN_RESP_LEN], SERVE_RESP_BUF_CAP - 4096
    ja      .cp_scan_next

    mov     rsi, [rbp + SLOT_PROMPT_POS]
    cmp     rsi, [rdx + CONN_PROMPT_TOK_LEN]
    jae     .cp_is_decode

    ; Prefill slot
    inc     dword [rsp + 16]
    cmp     dword [rsp + 20], -1
    jne     .cp_scan_next
    mov     [rsp + 20], eax             ; first RR prefill slot -> pf_slot
    jmp     .cp_scan_next

.cp_is_decode:
    ; Gather decode slot into batch arrays
    mov     r9d, [rbp + SLOT_NEXT_TOK]
    lea     r8, [rel g_srv_batch_toks]
    mov     [r8 + r12 * 4], r9d
    lea     r8, [rel g_srv_batch_seqs]
    mov     [r8 + r12 * 4], eax
    lea     r8, [rel g_srv_batch_poss]
    mov     [r8 + r12 * 4], esi
    lea     r8, [rel g_srv_batch_sids]
    mov     [r8 + r12 * 4], eax
    inc     r12d

.cp_scan_next:
    inc     rcx
    jmp     .cp_scan_lp

.cp_scan_done:
    mov     eax, [rsp + 16]             ; n_prefill
    test    eax, eax
    jnz     .cp_has_prefill
    ; n_prefill == 0: decode-only path (100% identical to legacy)
    test    r12d, r12d
    jz      .done
    mov     r13d, 1                     ; need_logits = 1
    jmp     .call_step_batch

.cp_has_prefill:
    ; Check if decode slots are also active -> 1:1 alternation
    test    r12d, r12d
    jz      .cp_prefill_only

    ; Mixed prefill + decode: toggle g_srv_phase (0 = decode, 1 = bounded prefill C_mix <= 128)
    xor     dword [rel g_srv_phase], 1
    cmp     dword [rel g_srv_phase], 0
    jne     .cp_prefill_mixed
    mov     r13d, 1                     ; need_logits = 1
    jmp     .call_step_batch

.cp_prefill_mixed:
    mov     rax, [rel g_srv_ops]
    mov     r13d, [rax + SERVE_OPS_PREFILL_MAX_CHUNK]
    test    r13d, r13d
    jnz     .cp_mix_cap
    mov     r13d, 64
.cp_mix_cap:
    cmp     r13d, 128
    jbe     .cp_run_chunk
    mov     r13d, 128                   ; C_mix cap = 128 (keeps B128 >= 65 kernels active with anti-TDR flushes every 4 layers)
    jmp     .cp_run_chunk

.cp_prefill_only:
    mov     rax, [rel g_srv_ops]
    mov     r13d, [rax + SERVE_OPS_PREFILL_MAX_CHUNK]
    test    r13d, r13d
    jnz     .cp_run_chunk
    mov     r13d, 64                    ; default max_chunk = 64

.cp_run_chunk:
    ; Execute 1 chunk of size C = min(rem, r13d) on pf_slot
    mov     eax, [rsp + 20]             ; pf_slot
    ; Advance RR cursor = (pf_slot + 1) % max_slots
    lea     edx, [eax + 1]
    cmp     rdx, [rel g_srv_max_slots]
    jb      .cp_cur_ok
    xor     edx, edx
.cp_cur_ok:
    mov     [rel g_srv_pf_rr_cursor], edx

    mov     rbp, rax
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]      ; rbp = KvSlot*
    mov     edx, [rbp + SLOT_CONN_IDX]
    shl     rdx, 9
    add     rdx, [rel g_srv_conns]
    mov     rbx, rdx                    ; rbx = Conn*

    mov     rsi, [rbp + SLOT_PROMPT_POS] ; start_pos
    mov     rcx, [rbx + CONN_PROMPT_TOK_LEN]
    sub     rcx, rsi                    ; rem = prompt_tok_len - start_pos
    cmp     rcx, r13
    jbe     .cp_c_ok
    mov     rcx, r13                    ; C = min(rem, max_c)
.cp_c_ok:
    mov     [rsp + 0], rsi              ; save start_pos
    mov     [rsp + 8], rcx              ; save C

    ; need_last_logits: 0 mid-prefill, 1 greedy final chunk, 2 sampling final chunk
    xor     r8d, r8d
    lea     rdx, [rsi + rcx]
    cmp     rdx, [rbx + CONN_PROMPT_TOK_LEN]
    jne     .cp_call_fn
    mov     r8d, 1
    mov     rax, [rel g_srv_ops]
    cmp     qword [rax + SERVE_OPS_FN_GET_LOGITS], 0
    je      .cp_call_fn
    cmp     qword [rel g_srv_probs_buf], 0
    je      .cp_call_fn
    movss   xmm0, [rbx + CONN_PARSED + SREQ_TEMPERATURE]
    ucomiss xmm0, [rel f32_srv_zero]
    ja      .cp_need_full
    movss   xmm0, [rbx + CONN_PARSED + SREQ_REP_PENALTY]
    ucomiss xmm0, [rel f32_srv_one]
    jbe     .cp_call_fn
.cp_need_full:
    mov     r8d, 2
.cp_call_fn:
    mov     [rsp + 24], r8d             ; save need_last_logits
    mov     edi, [rsp + 20]             ; seq_id = pf_slot
    mov     edx, esi                    ; start_pos (u32)
    mov     r10, [rbx + CONN_PROMPT_TOKS]
    lea     rsi, [r10 + rsi * 4]        ; &prompt_toks[start_pos]
    ; ecx = C, r8d = need_last_logits
    lea     r9, [rel g_srv_batch_out]   ; &out_tok
    mov     rax, [rel g_srv_ops]
    call    qword [rax + SERVE_OPS_FN_PREFILL_CHUNK]
    test    rax, rax
    js      .cp_chunk_err

    ; Record C tokens into slot.kv_toks[start_pos .. start_pos+C-1]
    mov     rsi, [rsp + 0]              ; start_pos
    mov     rcx, [rsp + 8]              ; C
    mov     r8, [rbx + CONN_PROMPT_TOKS]
    mov     r9, [rbp + SLOT_KV_TOKS]
    xor     edx, edx
.cp_rec_lp:
    cmp     rdx, rcx
    jae     .cp_rec_done
    lea     rax, [rsi + rdx]
    mov     r10d, [r8 + rax * 4]
    mov     [r9 + rax * 4], r10d
    inc     rdx
    jmp     .cp_rec_lp
.cp_rec_done:
    add     rsi, rcx                    ; new_pos = start_pos + C
    mov     [rbp + SLOT_KV_LEN], rsi
    mov     [rbp + SLOT_PROMPT_POS], rsi
    inc     qword [rel g_srv_tick]
    mov     rax, [rel g_srv_tick]
    mov     [rbp + SLOT_LAST_TICK], rax

    cmp     dword [rsp + 24], 0         ; was this the final prefill chunk?
    jne     .cp_final_chunk
    cmp     dword [rbx + CONN_PARSED + SREQ_STREAM], 0
    je      .done
    mov     rdi, rbx
    call    srv_emit_sse_keepalive
    jmp     .done

.cp_final_chunk:
    cmp     dword [rsp + 24], 2
    jne     .cp_tok0_ready

    ; Sample token #0 on CPU from FP32 logits
    mov     rax, [rel g_srv_ops]
    call    qword [rax + SERVE_OPS_FN_GET_LOGITS]
    test    rax, rax
    jz      .cp_tok0_null
    mov     r15, rax                    ; r15 = float *logits

    movss   xmm0, [rbx + CONN_PARSED + SREQ_REP_PENALTY]
    ucomiss xmm0, [rel f32_srv_one]
    jbe     .cp_tok0_sample
    mov     ecx, [rbp + SLOT_RECENT_CNT]
    test    ecx, ecx
    jz      .cp_tok0_sample
    mov     rdi, r15
    mov     rax, [rel g_srv_ops]
    mov     rsi, [rax + SERVE_OPS_VOCAB_SIZE]
    lea     rdx, [rbp + SLOT_RECENT_TOKS]
    call    apply_rep_penalty_f32

.cp_tok0_sample:
    mov     rdi, r15                    ; logits
    mov     rsi, [rel g_srv_probs_buf]  ; probs scratch
    mov     rax, [rel g_srv_ops]
    mov     rdx, [rax + SERVE_OPS_VOCAB_SIZE]
    movss   xmm0, [rbx + CONN_PARSED + SREQ_TEMPERATURE]
    movss   xmm1, [rbx + CONN_PARSED + SREQ_TOP_P]
    lea     rcx, [rbp + SLOT_RNG_STATE]
    call    sample_top_p                ; calls argmax_f32 internally if temp <= 0.0f
    mov     [rel g_srv_batch_out], eax
    jmp     .cp_tok0_ready

.cp_tok0_null:
    mov     dword [rel g_srv_batch_out], 0

.cp_tok0_ready:
    ; Final chunk produced first decode token in g_srv_batch_out[0]
    xor     r14d, r14d
    mov     r12d, 1
    jmp     .proc_decode_tok

.cp_chunk_err:
    mov     qword [rbp + SLOT_KV_LEN], 0
    mov     qword [rbp + SLOT_SAVED_TOKS], 0
    mov     rdi, rbx
    call    srv_close_conn
    jmp     .done

.legacy_gather:
    ; 1. Gather all busy slots into batch arrays
    xor     r12d, r12d                  ; B = 0
    xor     r13d, r13d                  ; need_logits = 0
    xor     ecx, ecx                    ; s = 0..max_slots-1
.gather_lp:
    cmp     rcx, [rel g_srv_max_slots]
    jae     .gather_done
    mov     rbp, rcx
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]
    cmp     dword [rbp + SLOT_BUSY], 0
    je      .gather_next

    mov     eax, [rbp + SLOT_CONN_IDX]
    shl     rax, 9
    add     rax, [rel g_srv_conns]      ; rax = Conn*
    cmp     qword [rax + CONN_RESP_LEN], SERVE_RESP_BUF_CAP - 4096
    ja      .gather_next
    mov     rdx, [rbp + SLOT_PROMPT_POS]
    mov     rsi, [rax + CONN_PROMPT_TOK_LEN]

    cmp     rdx, rsi
    jae     .use_decode_tok
    mov     r8, [rax + CONN_PROMPT_TOKS]
    mov     r9d, [r8 + rdx * 4]         ; prompt token
    jmp     .have_tok
.use_decode_tok:
    mov     r9d, [rbp + SLOT_NEXT_TOK]
.have_tok:
    lea     r8, [rel g_srv_batch_toks]
    mov     [r8 + r12 * 4], r9d
    lea     r8, [rel g_srv_batch_seqs]
    mov     [r8 + r12 * 4], ecx
    lea     r8, [rel g_srv_batch_poss]
    mov     [r8 + r12 * 4], edx
    lea     r8, [rel g_srv_batch_sids]
    mov     [r8 + r12 * 4], ecx

    dec     rsi                         ; prompt_tok_len - 1
    cmp     rdx, rsi
    jb      .not_last_prefill
    mov     r13d, 1                     ; need_logits = 1
.not_last_prefill:
    inc     r12d
.gather_next:
    inc     rcx
    jmp     .gather_lp
.gather_done:
    test    r12d, r12d
    jz      .done

    ; Auto-chunked prefill via FN_STEP_BATCH for multi-slot models without FN_PREFILL_CHUNK:
    ; When 1 active slot is in prefill (n_prefill == 1 && n_decode == 0) with rem >= 2
    ; and g_srv_max_slots > 1, pack up to min(rem, g_srv_max_slots) consecutive tokens
    ; of the same seq_id into g_srv_batch_{toks,seqs,poss,sids} in one FN_STEP_BATCH call.
    mov     rax, [rel g_srv_ops]
    cmp     qword [rax + SERVE_OPS_FN_STEP_BATCH], 0
    je      .done
    cmp     r12d, 1
    jne     .call_step_batch
    mov     r10, [rel g_srv_max_slots]
    cmp     r10, 1
    jbe     .call_step_batch

    lea     rax, [rel g_srv_batch_sids]
    mov     r11d, [rax]                 ; sid (= seq_id)
    mov     rbp, r11
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]      ; rbp = KvSlot*
    mov     eax, [rbp + SLOT_CONN_IDX]
    shl     rax, 9
    add     rax, [rel g_srv_conns]      ; rax = Conn*
    mov     rdx, [rbp + SLOT_PROMPT_POS] ; start_pos
    mov     rsi, [rax + CONN_PROMPT_TOK_LEN]
    cmp     rdx, rsi
    jae     .call_step_batch            ; decode slot, not prefill
    mov     rcx, rsi
    sub     rcx, rdx                    ; rem = prompt_tok_len - start_pos
    cmp     rcx, 2
    jb      .call_step_batch            ; rem < 2 -> single token already packed at [0]
    cmp     rcx, r10
    jbe     .auto_pf_cap_ok
    mov     rcx, r10                    ; C = min(rem, g_srv_max_slots)
.auto_pf_cap_ok:
    mov     r8, [rax + CONN_PROMPT_TOKS]
    mov     r12d, 1                     ; k = 1 .. C-1 (index 0 already packed)
.auto_pf_pack_lp:
    cmp     r12, rcx
    jae     .auto_pf_pack_done
    lea     r9, [rdx + r12]             ; pos_k = start_pos + k
    mov     edi, [r8 + r9 * 4]          ; prompt_toks[pos_k]
    lea     rbx, [rel g_srv_batch_toks]
    mov     [rbx + r12 * 4], edi
    lea     rbx, [rel g_srv_batch_seqs]
    mov     [rbx + r12 * 4], r11d
    lea     rbx, [rel g_srv_batch_poss]
    mov     [rbx + r12 * 4], r9d
    lea     rbx, [rel g_srv_batch_sids]
    mov     [rbx + r12 * 4], r11d
    inc     r12d
    jmp     .auto_pf_pack_lp
.auto_pf_pack_done:
    ; r12d = C; need_logits = 1 iff last token of chunk is last token of prompt
    xor     r13d, r13d
    lea     r9, [rdx + rcx]
    cmp     r9, rsi
    jne     .call_step_batch
    mov     r13d, 1

.call_step_batch:
    ; 2. Check whether any active slot requests sampling (temp > 0 or rep_penalty > 1)
    test    r13d, r13d
    jz      .fast_step_batch
    mov     rax, [rel g_srv_ops]
    cmp     qword [rax + SERVE_OPS_FN_GET_LOGITS], 0
    je      .fast_step_batch
    cmp     qword [rel g_srv_probs_buf], 0
    je      .fast_step_batch

    xor     ecx, ecx
.chk_samp_lp:
    cmp     ecx, r12d
    jae     .fast_step_batch
    lea     rdx, [rel g_srv_batch_sids]
    mov     eax, [rdx + rcx * 4]
    shl     rax, 9
    add     rax, [rel g_srv_slots]
    mov     edx, [rax + SLOT_CONN_IDX]
    shl     rdx, 9
    add     rdx, [rel g_srv_conns]
    movss   xmm0, [rdx + CONN_PARSED + SREQ_TEMPERATURE]
    ucomiss xmm0, [rel f32_srv_zero]
    ja      .do_sampling_batch
    movss   xmm0, [rdx + CONN_PARSED + SREQ_REP_PENALTY]
    ucomiss xmm0, [rel f32_srv_one]
    ja      .do_sampling_batch
    inc     ecx
    jmp     .chk_samp_lp

.fast_step_batch:
    ; Greedy fast-path: single batched FN_STEP_BATCH call (0 overhead)
    mov     rax, [rel g_srv_ops]
    lea     rdi, [rel g_srv_batch_toks]
    lea     rsi, [rel g_srv_batch_seqs]
    lea     rdx, [rel g_srv_batch_poss]
    mov     ecx, r12d
    mov     r8d, r13d
    lea     r9,  [rel g_srv_batch_out]
    call    qword [rax + SERVE_OPS_FN_STEP_BATCH]
    test    rax, rax
    js      .step_err
    jmp     .after_step_batch

.do_sampling_batch:
    ; Single batched GPU step with need_logits = 2 (FP32 logits for all B slots)
    mov     rax, [rel g_srv_ops]
    lea     rdi, [rel g_srv_batch_toks]
    lea     rsi, [rel g_srv_batch_seqs]
    lea     rdx, [rel g_srv_batch_poss]
    mov     ecx, r12d                   ; B
    mov     r8d, 2                      ; need_logits = 2 (batched FP32 readback)
    lea     r9,  [rel g_srv_batch_out]
    call    qword [rax + SERVE_OPS_FN_STEP_BATCH]
    test    rax, rax
    js      .step_err

    ; Fetch base pointer to contiguous B * vocab FP32 logits buffer once
    mov     rax, [rel g_srv_ops]
    call    qword [rax + SERVE_OPS_FN_GET_LOGITS]
    test    rax, rax
    jnz     .samp_have_logits

    ; Defensive fallback if backend returned NULL: zero out g_srv_batch_out[0..B-1]
    xor     ecx, ecx
    lea     rdx, [rel g_srv_batch_out]
.samp_null_lp:
    cmp     ecx, r12d
    jae     .after_step_batch
    mov     dword [rdx + rcx * 4], 0
    inc     ecx
    jmp     .samp_null_lp

.samp_have_logits:
    mov     r15, rax                    ; r15 = float *logits_base
    xor     r14d, r14d
.samp_lp:
    cmp     r14d, r12d
    jae     .after_step_batch

    lea     rax, [rel g_srv_batch_sids]
    mov     eax, [rax + r14 * 4]
    mov     rbp, rax
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]      ; rbp = KvSlot*
    mov     eax, [rbp + SLOT_CONN_IDX]
    shl     rax, 9
    add     rax, [rel g_srv_conns]
    mov     rbx, rax                    ; rbx = Conn*

    ; Skip legacy mid-prefill entries (pos + 1 < prompt_tok_len)
    lea     rax, [rel g_srv_batch_poss]
    mov     eax, [rax + r14 * 4]
    inc     rax
    cmp     rax, [rbx + CONN_PROMPT_TOK_LEN]
    jb      .samp_next

    ; Compute logits_i = logits_base + r14 * vocab * 4
    mov     rax, [rel g_srv_ops]
    mov     rsi, [rax + SERVE_OPS_VOCAB_SIZE]
    mov     rax, r14
    imul    rax, rsi
    shl     rax, 2
    add     rax, r15                    ; rax = float *logits_i
    mov     [rsp + 24], rax             ; save logits_i across apply_rep_penalty_f32

    ; Apply repetition_penalty if rep_pen > 1.0f and SLOT_RECENT_CNT > 0
    movss   xmm0, [rbx + CONN_PARSED + SREQ_REP_PENALTY]
    ucomiss xmm0, [rel f32_srv_one]
    jbe     .samp_top_p
    mov     ecx, [rbp + SLOT_RECENT_CNT]
    test    ecx, ecx
    jz      .samp_top_p
    mov     rdi, rax                    ; logits_i
    ; rsi = vocab (already loaded above)
    lea     rdx, [rbp + SLOT_RECENT_TOKS]
    call    apply_rep_penalty_f32

.samp_top_p:
    mov     rdi, [rsp + 24]             ; logits_i
    mov     rsi, [rel g_srv_probs_buf]  ; probs scratch
    mov     rax, [rel g_srv_ops]
    mov     rdx, [rax + SERVE_OPS_VOCAB_SIZE]
    movss   xmm0, [rbx + CONN_PARSED + SREQ_TEMPERATURE]
    movss   xmm1, [rbx + CONN_PARSED + SREQ_TOP_P]
    lea     rcx, [rbp + SLOT_RNG_STATE]
    call    sample_top_p                ; delegates to argmax_f32 if temp <= 0.0f
    lea     rdx, [rel g_srv_batch_out]
    mov     [rdx + r14 * 4], eax

.samp_next:
    inc     r14d
    jmp     .samp_lp

.after_step_batch:

    ; 3. Process each stepped slot b = 0..B-1
    xor     r14d, r14d
.proc_lp:
    cmp     r14d, r12d
    jae     .done

    lea     rax, [rel g_srv_batch_sids]
    mov     eax, [rax + r14 * 4]        ; slot_id
    mov     rbp, rax
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]      ; rbp = KvSlot*

    mov     eax, [rbp + SLOT_CONN_IDX]
    shl     rax, 9
    add     rax, [rel g_srv_conns]
    mov     rbx, rax                    ; rbx = Conn*

    ; Record stepped token into slot.kv_toks[pos]
    lea     rax, [rel g_srv_batch_poss]
    mov     ecx, [rax + r14 * 4]        ; pos
    lea     rax, [rel g_srv_batch_toks]
    mov     edx, [rax + r14 * 4]        ; tok_in
    mov     rsi, [rbp + SLOT_KV_TOKS]
    mov     [rsi + rcx * 4], edx
    inc     rcx                         ; pos + 1
    mov     [rbp + SLOT_KV_LEN], rcx
    mov     [rbp + SLOT_PROMPT_POS], rcx
    inc     qword [rel g_srv_tick]
    mov     rax, [rel g_srv_tick]
    mov     [rbp + SLOT_LAST_TICK], rax

    ; Still in prefill? (pos + 1 < prompt_tok_len)
    cmp     rcx, [rbx + CONN_PROMPT_TOK_LEN]
    jb      .proc_next

.proc_decode_tok:
    ; Decode output token
    lea     rax, [rel g_srv_batch_out]
    mov     r15d, [rax + r14 * 4]       ; out_tok

    ; Check EOS1 / EOS2
    mov     rax, [rel g_srv_ops]
    cmp     r15d, [rax + SERVE_OPS_EOS1_ID]
    je      .fin_stop
    mov     edx, [rax + SERVE_OPS_EOS2_ID]
    cmp     edx, 0xFFFFFFFF
    je      .not_eos
    cmp     r15d, edx
    je      .fin_stop
.not_eos:
    mov     [rbp + SLOT_NEXT_TOK], r15d
    inc     qword [rbp + SLOT_GEN_COUNT]
    mov     ecx, [rbp + SLOT_RECENT_POS]
    mov     [rbp + SLOT_RECENT_TOKS + rcx * 4], r15d
    inc     ecx
    and     ecx, SLOT_RECENT_CAP - 1
    mov     [rbp + SLOT_RECENT_POS], ecx
    mov     eax, [rbp + SLOT_RECENT_CNT]
    cmp     eax, SLOT_RECENT_CAP
    jae     .rec_cnt_ok
    inc     eax
    mov     [rbp + SLOT_RECENT_CNT], eax
.rec_cnt_ok:

    ; Lookup token UTF-8 bytes
    mov     edi, r15d
    call    tok_lookup_bytes            ; rax = ptr, rdx = len
    mov     [rsp + 0], rax              ; save tok_ptr
    mov     [rsp + 8], rdx              ; save tok_len

    test    rax, rax
    jz      .chk_stop
    test    rdx, rdx
    jz      .chk_stop

    ; Append to conn.raw_gen_buf
    mov     rdi, [rbx + CONN_RAW_GEN_BUF]
    mov     rsi, [rbx + CONN_RAW_GEN_LEN]
    mov     rcx, rax
    mov     r8, rdx
    mov     edx, SERVE_RAW_GEN_CAP
    call    buf_append_bytes
    mov     [rbx + CONN_RAW_GEN_LEN], rax

.chk_stop:
    mov     rdi, rbx
    call    srv_check_stop_strings
    test    eax, eax
    jnz     .fin_stop

    ; Stream token immediately if stream == 1 and has_tools == 0
    ; (if stream == 1 and has_tools != 0, emit SSE keepalive every 16 tokens)
    cmp     dword [rbx + CONN_PARSED + SREQ_STREAM], 0
    je      .chk_len
    cmp     dword [rbx + CONN_PARSED + SREQ_HAS_TOOLS], 0
    jne     .chk_tools_keepalive
    mov     rsi, [rsp + 0]
    mov     rdx, [rsp + 8]
    test    rsi, rsi
    jz      .chk_len
    test    rdx, rdx
    jz      .chk_len
    mov     rdi, rbx
    call    srv_emit_sse_text_token
    cmp     dword [rbx + CONN_STATE], CONN_FREE
    je      .proc_next
    jmp     .chk_len

.chk_tools_keepalive:
    cmp     dword [rbx + CONN_PARSED + SREQ_IS_COMPLETIONS], 0
    jne     .chk_tools_ka_legacy
    mov     rdi, rbx
    mov     rsi, rbp
    call    srv_stream_tools_step
    cmp     dword [rbx + CONN_STATE], CONN_FREE
    je      .proc_next
    jmp     .chk_len

.chk_tools_ka_legacy:
    test    qword [rbp + SLOT_GEN_COUNT], 15
    jnz     .chk_len
    mov     rdi, rbx
    call    srv_emit_sse_keepalive
    cmp     dword [rbx + CONN_STATE], CONN_FREE
    je      .proc_next

.chk_len:
    mov     eax, [rbx + CONN_PARSED + SREQ_MAX_TOKENS]
    cmp     [rbp + SLOT_GEN_COUNT], rax
    jae     .fin_length
    mov     rax, [rbp + SLOT_PROMPT_POS]
    cmp     rax, [rel g_srv_max_seq]
    jae     .fin_length
    jmp     .proc_next

.fin_stop:
    mov     rdi, rbp
    mov     rsi, rbx
    mov     edx, FIN_STOP
    call    srv_finish_slot
    jmp     .proc_next

.fin_length:
    mov     rdi, rbp
    mov     rsi, rbx
    mov     edx, FIN_LENGTH
    call    srv_finish_slot

.proc_next:
    inc     r14d
    jmp     .proc_lp

.step_err:
    xor     r14d, r14d
.step_err_lp:
    cmp     r14d, r12d
    jae     .done
    lea     rax, [rel g_srv_batch_sids]
    mov     eax, [rax + r14 * 4]
    mov     rbp, rax
    shl     rbp, 9
    add     rbp, [rel g_srv_slots]
    mov     qword [rbp + SLOT_KV_LEN], 0
    mov     qword [rbp + SLOT_SAVED_TOKS], 0
    mov     eax, [rbp + SLOT_CONN_IDX]
    test    eax, eax
    js      .step_err_free_slot
    shl     rax, 9
    add     rax, [rel g_srv_conns]
    mov     rdi, rax
    call    srv_close_conn
    jmp     .step_err_next
.step_err_free_slot:
    mov     dword [rbp + SLOT_BUSY], 0
.step_err_next:
    inc     r14d
    jmp     .step_err_lp

.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; KVHawk 64-Token Paged RAM Prefix-Cache Pool
; ============================================================================

; Internal: void srv_kv_pool_init(void)
srv_kv_pool_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14                         ; 5 pushes (40) + ret(8) = 48 -> 16B aligned

    mov     dword [rel g_kv_pool_enabled], 0
    mov     rbx, [rel g_srv_ops]
    mov     rax, [rbx + SERVE_OPS_FN_KV_PAGE_BYTES]
    test    rax, rax
    jz      .done
    cmp     qword [rbx + SERVE_OPS_FN_EXPORT_KV], 0
    je      .done
    cmp     qword [rbx + SERVE_OPS_FN_IMPORT_KV], 0
    je      .done

    mov     edi, KV_PAGE_TOKS
    call    rax                         ; page_bytes = FN_KV_PAGE_BYTES(64)
    test    rax, rax
    jz      .done
    mov     [rel g_kv_page_bytes], rax

    ; page_stride = (page_bytes + 63) & -64
    lea     r12, [rax + 63]
    and     r12, -64
    mov     [rel g_kv_page_stride], r12

    ; max_pages = min(KV_POOL_DEFAULT_BYTES / page_stride, KV_MAX_PAGES_CAP)
    mov     rax, KV_POOL_DEFAULT_BYTES
    xor     edx, edx
    div     r12
    test    rax, rax
    jz      .done
    cmp     rax, KV_MAX_PAGES_CAP
    jbe     .mp_ok
    mov     rax, KV_MAX_PAGES_CAP
.mp_ok:
    mov     r13, rax                    ; max_pages
    mov     [rel g_kv_max_pages], r13

    ; total_bytes = ht_bytes(32768) + align4k(max_pages*320) + align4k(max_pages*page_stride)
    mov     r14, r13
    imul    r14, KVP_META_SIZE
    add     r14, 4095
    and     r14, -4096                  ; meta_bytes

    mov     rbp, r13
    imul    rbp, r12
    add     rbp, 4095
    and     rbp, -4096                  ; data_bytes

    lea     rdi, [r14 + rbp + (KV_HT_BUCKETS * 4)]
    call    sys_mmap_anon
    test    rax, rax
    js      .done

    mov     [rel g_kv_ht], rax
    lea     rcx, [rax + (KV_HT_BUCKETS * 4)]
    mov     [rel g_kv_meta], rcx
    lea     rdx, [rcx + r14]
    mov     [rel g_kv_data], rdx

    ; Fill hash table with KV_HT_EMPTY (-1)
    mov     rdi, rax
    xor     esi, esi
.ht_init_lp:
    cmp     esi, KV_HT_BUCKETS
    jae     .ht_init_done
    mov     dword [rdi + rsi * 4], KV_HT_EMPTY
    inc     esi
    jmp     .ht_init_lp
.ht_init_done:

    ; Pre-populate KVP_DATA_PTR for each page 0..max_pages-1
    mov     rdi, rcx                    ; meta cursor
    mov     rsi, rdx                    ; data cursor
    xor     ecx, ecx
.meta_init_lp:
    cmp     rcx, r13
    jae     .meta_init_done
    mov     [rdi + KVP_DATA_PTR], rsi
    add     rdi, KVP_META_SIZE
    add     rsi, r12
    inc     rcx
    jmp     .meta_init_lp
.meta_init_done:

    mov     qword [rel g_kv_used_pages], 0
    mov     dword [rel g_kv_pool_enabled], 1

.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: uint64 srv_kv_hash_block(uint64 prev_hash [rdi], const uint32 *toks64 [rsi]) -> rax
; Chained FNV-1a 64-bit hash over 256 bytes (64 uint32 tokens).
srv_kv_hash_block:
    mov     rax, rdi
    mov     r8, 0x00000100000001b3      ; FNV-1a 64-bit prime
    xor     ecx, ecx
.lp:
    movzx   edx, byte [rsi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     ecx
    cmp     ecx, 256
    jb      .lp
    ret

; Internal: int32 srv_kv_pool_find(uint64 hash [rdi], uint64 parent_hash [rsi],
;                                  uint32 block_idx [edx], const uint32 *toks64 [rcx]) -> eax (page_idx or -1)
srv_kv_pool_find:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes (24) + ret(8) = 32 -> 16B aligned

    mov     r8, [rel g_kv_ht]
    mov     r9, [rel g_kv_meta]
    mov     r10d, edi
    and     r10d, KV_HT_MASK            ; bucket = hash & MASK
    xor     r11d, r11d                  ; probe_cnt = 0
.probe_lp:
    cmp     r11d, KV_HT_BUCKETS
    jae     .not_found
    mov     eax, [r8 + r10 * 4]         ; page_idx
    cmp     eax, KV_HT_EMPTY
    je      .not_found

    mov     rbx, rax
    imul    rbx, KVP_META_SIZE
    add     rbx, r9                     ; rbx = &meta[page_idx]
    cmp     [rbx + KVP_HASH], rdi
    jne     .probe_next
    cmp     [rbx + KVP_PARENT_HASH], rsi
    jne     .probe_next
    cmp     [rbx + KVP_BLOCK_IDX], edx
    jne     .probe_next

    ; Exact verification of all 64 uint32 tokens (32 qwords)
    lea     r12, [rbx + KVP_TOKS]
    xor     r13d, r13d
.cmp_toks:
    mov     rax, [r12 + r13 * 8]
    cmp     rax, [rcx + r13 * 8]
    jne     .probe_next
    inc     r13d
    cmp     r13d, 32
    jb      .cmp_toks

    ; Hit! Update LRU tick and return page_idx
    inc     qword [rel g_srv_tick]
    mov     rax, [rel g_srv_tick]
    mov     [rbx + KVP_LAST_TICK], rax
    mov     eax, [r8 + r10 * 4]
    jmp     .ret

.probe_next:
    inc     r10d
    and     r10d, KV_HT_MASK
    inc     r11d
    jmp     .probe_lp

.not_found:
    mov     eax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: int32 srv_kv_pool_evict_lru(void) -> eax (freed page_idx)
; Finds page with smallest KVP_LAST_TICK and removes it from g_kv_ht via backward-shift deletion.
srv_kv_pool_evict_lru:
    push    r12                         ; 1 push (8) + ret(8) = 16 -> 16B aligned

    mov     rsi, [rel g_kv_meta]
    mov     rdx, [rel g_kv_max_pages]
    xor     r12d, r12d                  ; victim = 0
    mov     r8, -1                      ; min_tick = UINT64_MAX
    xor     ecx, ecx
    mov     rdi, rsi
.scan_lp:
    cmp     rcx, rdx
    jae     .scan_done
    mov     rax, [rdi + KVP_LAST_TICK]
    cmp     rax, r8
    jae     .scan_next
    mov     r8, rax
    mov     r12d, ecx
.scan_next:
    add     rdi, KVP_META_SIZE
    inc     rcx
    jmp     .scan_lp

.scan_done:
    ; Locate victim r12d in g_kv_ht
    mov     rax, r12
    imul    rax, KVP_META_SIZE
    add     rax, rsi
    mov     rcx, [rax + KVP_HASH]
    and     ecx, KV_HT_MASK             ; i = home bucket
    mov     rdi, [rel g_kv_ht]
    xor     r8d, r8d
.find_bkt:
    cmp     r8d, KV_HT_BUCKETS
    jae     .mark_free
    cmp     dword [rdi + rcx * 4], r12d
    je      .do_bshift
    inc     ecx
    and     ecx, KV_HT_MASK
    inc     r8d
    jmp     .find_bkt

.do_bshift:
    ; Backward-shift deletion (zero tombstones)
    mov     dword [rdi + rcx * 4], KV_HT_EMPTY
    mov     edx, ecx
    inc     edx
    and     edx, KV_HT_MASK             ; j = (i + 1) & MASK
.bshift_lp:
    mov     r9d, [rdi + rdx * 4]        ; p = ht[j]
    cmp     r9d, KV_HT_EMPTY
    je      .mark_free
    mov     rax, r9
    imul    rax, KVP_META_SIZE
    add     rax, rsi
    mov     r10d, [rax + KVP_HASH]
    and     r10d, KV_HT_MASK            ; home = meta[p].hash & MASK
    mov     r11d, edx
    sub     r11d, r10d
    and     r11d, KV_HT_MASK            ; dist_home = (j - home) & MASK
    mov     eax, edx
    sub     eax, ecx
    and     eax, KV_HT_MASK             ; dist_i = (j - i) & MASK
    cmp     r11d, eax
    jb      .bshift_next
    mov     [rdi + rcx * 4], r9d
    mov     dword [rdi + rdx * 4], KV_HT_EMPTY
    mov     ecx, edx
.bshift_next:
    inc     edx
    and     edx, KV_HT_MASK
    jmp     .bshift_lp

.mark_free:
    mov     rax, r12
    imul    rax, KVP_META_SIZE
    add     rax, rsi
    mov     dword [rax + KVP_VALID], 0
    mov     eax, r12d
    pop     r12
    ret

; Internal: void srv_kv_pool_export_slot(uint32 slot_id [edi])
; Exports unsaved complete 64-token pages (SLOT_SAVED_TOKS .. floor(SLOT_KV_LEN/64)*64)
; into the RAM pool, auto-deduplicating pages already present in g_kv_ht.
srv_kv_pool_export_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes (48) + 40 + ret(8) = 96 -> 16B aligned
    ; [rsp +  0]: slot_id (uint32)
    ; [rsp +  4]: fresh_alloc (uint32: 1 if g_kv_used_pages was incremented)
    ; [rsp +  8]: end_aligned (uint64)
    ; [rsp + 16]: parent_h (uint64)
    ; [rsp + 24]: cur_h (uint64)
    ; [rsp + 32]: page_idx (int32)

    cmp     dword [rel g_kv_pool_enabled], 0
    je      .done
    mov     [rsp + 0], edi
    mov     eax, edi
    shl     rax, 9
    add     rax, [rel g_srv_slots]
    mov     rbp, rax                    ; rbp = KvSlot*

    mov     r12, [rbp + SLOT_SAVED_TOKS]
    and     r12, -64                    ; saved (mult of 64)
    mov     rax, [rbp + SLOT_KV_LEN]
    and     rax, -64                    ; end_aligned = floor(kv_len / 64) * 64
    cmp     r12, rax
    jae     .done
    mov     [rsp + 8], rax              ; end_aligned
    mov     r13, [rbp + SLOT_KV_TOKS]   ; kv_toks

    ; Compute chained FNV-1a hash through blocks 0 .. (saved/64 - 1)
    mov     r14, 0xcbf29ce484222325     ; FNV_OFFSET_BASIS
    xor     ebx, ebx                    ; pos = 0
.prehash_lp:
    cmp     rbx, r12
    jae     .export_lp
    mov     rdi, r14
    lea     rsi, [r13 + rbx * 4]
    call    srv_kv_hash_block
    mov     r14, rax
    add     rbx, KV_PAGE_TOKS
    jmp     .prehash_lp

.export_lp:
    cmp     rbx, [rsp + 8]
    jae     .export_done

    mov     [rsp + 16], r14             ; parent_h
    lea     r15, [r13 + rbx * 4]        ; toks_ptr = &kv_toks[pos]
    mov     rdi, r14
    mov     rsi, r15
    call    srv_kv_hash_block
    mov     [rsp + 24], rax             ; cur_h
    mov     r14, rax

    ; Deduplicate check in hash table
    mov     rdi, rax                    ; hash
    mov     rsi, [rsp + 16]             ; parent_h
    mov     rdx, rbx
    shr     rdx, 6                      ; block_idx = pos / 64
    mov     rcx, r15                    ; toks64
    call    srv_kv_pool_find
    test    eax, eax
    jns     .export_next                ; already cached -> skip export!

    ; Allocate page slot (fresh or LRU eviction)
    mov     dword [rsp + 4], 0
    mov     rax, [rel g_kv_used_pages]
    cmp     rax, [rel g_kv_max_pages]
    jae     .do_evict
    inc     qword [rel g_kv_used_pages]
    mov     dword [rsp + 4], 1
    jmp     .have_page
.do_evict:
    call    srv_kv_pool_evict_lru
.have_page:
    mov     [rsp + 32], eax             ; page_idx
    mov     rcx, rax
    imul    rcx, KVP_META_SIZE
    add     rcx, [rel g_kv_meta]        ; &meta[page_idx]
    mov     rcx, [rcx + KVP_DATA_PTR]   ; dst_ram

    ; Call ops->FN_EXPORT_KV(slot_id, pos, 64, dst_ram)
    mov     rax, [rel g_srv_ops]
    mov     edi, [rsp + 0]
    mov     esi, ebx
    mov     edx, KV_PAGE_TOKS
    call    qword [rax + SERVE_OPS_FN_EXPORT_KV]
    test    rax, rax
    jns     .export_ok

    ; Export failed: rollback fresh allocation if applicable and stop
    cmp     dword [rsp + 4], 0
    je      .export_done
    dec     qword [rel g_kv_used_pages]
    jmp     .export_done

.export_ok:
    mov     eax, [rsp + 32]             ; page_idx
    mov     rdi, rax
    imul    rdi, KVP_META_SIZE
    add     rdi, [rel g_kv_meta]        ; &meta[page_idx]

    mov     rcx, [rsp + 24]             ; cur_h
    mov     [rdi + KVP_HASH], rcx
    mov     rdx, [rsp + 16]             ; parent_h
    mov     [rdi + KVP_PARENT_HASH], rdx
    inc     qword [rel g_srv_tick]
    mov     rdx, [rel g_srv_tick]
    mov     [rdi + KVP_LAST_TICK], rdx
    mov     dword [rdi + KVP_VALID], 1
    mov     rdx, rbx
    shr     rdx, 6
    mov     [rdi + KVP_BLOCK_IDX], edx

    ; Copy 64 tokens (32 qwords) into meta[page_idx].KVP_TOKS
    lea     r8, [rdi + KVP_TOKS]
    xor     edx, edx
.cp_toks:
    mov     r9, [r15 + rdx * 8]
    mov     [r8 + rdx * 8], r9
    inc     edx
    cmp     edx, 32
    jb      .cp_toks

    ; Insert page_idx into g_kv_ht
    mov     r8, [rel g_kv_ht]
    and     ecx, KV_HT_MASK
.ins_lp:
    cmp     dword [r8 + rcx * 4], KV_HT_EMPTY
    je      .ins_put
    inc     ecx
    and     ecx, KV_HT_MASK
    jmp     .ins_lp
.ins_put:
    mov     [r8 + rcx * 4], eax

.export_next:
    add     rbx, KV_PAGE_TOKS
    jmp     .export_lp

.export_done:
    mov     [rbp + SLOT_SAVED_TOKS], rbx

.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: uint64 srv_kv_pool_walk_prefix(const uint32 *prompt_toks [rdi],
;                                          uint64 max_lcp [rsi],
;                                          int32 *out_pages [rdx]) -> rax (matched_blocks)
srv_kv_pool_walk_prefix:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15                         ; 6 pushes (48) + ret(8) = 56 -> need sub rsp, 8
    sub     rsp, 8                      ; 64 -> 16B aligned

    cmp     dword [rel g_kv_pool_enabled], 0
    je      .ret_zero

    mov     r12, rdi                    ; prompt_toks
    mov     r13, rsi
    shr     r13, 6                      ; max_blocks = max_lcp / 64
    cmp     r13, KV_MAX_WALK_BLOCKS
    jbe     .mb_ok
    mov     r13, KV_MAX_WALK_BLOCKS
.mb_ok:
    mov     r14, rdx                    ; out_pages
    mov     r15, 0xcbf29ce484222325     ; h = FNV_OFFSET_BASIS
    xor     ebx, ebx                    ; blk = 0
.walk_lp:
    cmp     rbx, r13
    jae     .walk_done
    mov     rbp, r15                    ; parent_h
    mov     rax, rbx
    shl     rax, 8                      ; blk * 256 bytes (64 uint32s)
    lea     rsi, [r12 + rax]            ; toks64
    mov     [rsp + 0], rsi              ; save toks64
    mov     rdi, rbp
    call    srv_kv_hash_block
    mov     r15, rax                    ; cur_h

    mov     rdi, rax                    ; hash
    mov     rsi, rbp                    ; parent_h
    mov     edx, ebx                    ; block_idx
    mov     rcx, [rsp + 0]              ; toks64
    call    srv_kv_pool_find
    test    eax, eax
    js      .walk_done

    mov     [r14 + rbx * 4], eax
    inc     rbx
    jmp     .walk_lp

.walk_done:
    mov     rax, rbx
    jmp     .ret
.ret_zero:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Read-only strings & JSON templates
; ============================================================================

; ============================================================================
; Special Chat Token Resolution & Splitting Encoder
; ============================================================================
SPEC_ENT_STR        equ 0               ; const char * (8B)
SPEC_ENT_LEN        equ 8               ; uint64       (8B)
SPEC_ENT_ID         equ 16              ; uint32       (4B + 4B pad)
SPEC_ENT_SIZE       equ 24
SPEC_MAX_ENTS       equ 16

; Internal: void srv_try_add_spec(const char *str [rdi], uint64 len [rsi])
srv_try_add_spec:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes(16) + 8 + ret(8) = 32 -> 16B aligned
    mov     rbx, rdi
    mov     r12, rsi
    mov     rax, [rel g_srv_spec_count]
    cmp     rax, SPEC_MAX_ENTS
    jae     .done
    call    tok_find_exact
    test    rax, rax
    js      .done
    mov     rcx, [rel g_srv_spec_count]
    imul    rdx, rcx, SPEC_ENT_SIZE
    lea     r8, [rel g_srv_spec_tab]
    add     r8, rdx
    mov     [r8 + SPEC_ENT_STR], rbx
    mov     [r8 + SPEC_ENT_LEN], r12
    mov     [r8 + SPEC_ENT_ID], eax
    inc     rcx
    mov     [rel g_srv_spec_count], rcx
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; Internal: void srv_init_special_tokens(void)
srv_init_special_tokens:
    sub     rsp, 8                      ; 16B aligned
    mov     qword [rel g_srv_spec_count], 0
    mov     rax, [rel g_srv_ops]
    mov     eax, [rax + SERVE_OPS_CHAT_FMT]
    cmp     eax, CHAT_FMT_GEMMA4
    je      .fmt_g4
    cmp     eax, CHAT_FMT_INKLING2
    je      .fmt_ik2

    ; CHAT_FMT_CHATML
    lea     rdi, [rel s_spec_im_start]
    mov     esi, 12
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_im_end]
    mov     esi, 10
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_endoftext]
    mov     esi, 13
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_think_open]
    mov     esi, 7
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_think_close]
    mov     esi, 8
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_tc_open]
    mov     esi, 11
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_tc_close]
    mov     esi, 12
    call    srv_try_add_spec
    jmp     .done

.fmt_g4:
    lea     rdi, [rel s_spec_g4_turn_open]
    mov     esi, 7
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_g4_turn_close]
    mov     esi, 7
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_g4_thought_open]
    mov     esi, 10
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_g4_thought_close]
    mov     esi, 10
    call    srv_try_add_spec
    jmp     .done

.fmt_ik2:
    lea     rdi, [rel s_spec_ik2_sys]
    mov     esi, 18
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_ik2_usr]
    mov     esi, 16
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_ik2_mod]
    mov     esi, 17
    call    srv_try_add_spec
    lea     rdi, [rel s_spec_ik2_end]
    mov     esi, 15
    call    srv_try_add_spec

.done:
    add     rsp, 8
    ret

; Internal: uint64 srv_encode_plain_seg(const char *seg [rdi], uint64 seg_len [rsi],
;                                       uint32 *out [rdx], uint64 cap [rcx]) -> rax
srv_encode_plain_seg:
    test    rsi, rsi
    jz      .zero
    test    rcx, rcx
    jz      .zero
    mov     rax, [rel g_srv_ops]
    cmp     dword [rax + SERVE_OPS_TOK_MODE], SERVE_TOK_V2
    je      .v2
    jmp     tok_encode_bpe
.v2:
    mov     r8d, [rax + SERVE_OPS_HT_SHIFT]
    jmp     tok_encode_bpe_v2
.zero:
    xor     eax, eax
    ret

; Internal: uint64 srv_encode_with_specials(const char *buf [rdi], uint64 len [rsi],
;                                           uint32 *out [rdx], uint64 cap [rcx]) -> rax
srv_encode_with_specials:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes(48) + 40 + ret(8) = 96 -> 16B aligned

    mov     [rsp + 0], rdi              ; buf
    mov     [rsp + 8], rsi              ; len
    mov     [rsp + 16], rdx             ; out
    mov     [rsp + 24], rcx             ; cap

    mov     r12, rdi                    ; buf
    mov     r13, rsi                    ; len
    xor     r14d, r14d                  ; pos = 0
    xor     r15d, r15d                  ; seg_start = 0
    xor     ebx, ebx                    ; written = 0

.scan_lp:
    cmp     r14, r13
    jae     .flush_tail
    cmp     rbx, [rsp + 24]
    jae     .ret_written

    ; Fast-path: all special tags begin with '<'
    cmp     byte [r12 + r14], '<'
    jne     .adv_pos

    ; Check all resolved special tags at pos
    lea     rbp, [rel g_srv_spec_tab]
    xor     ecx, ecx                    ; k = 0
.tag_lp:
    cmp     rcx, [rel g_srv_spec_count]
    jae     .adv_pos
    mov     r8, [rbp + SPEC_ENT_LEN]    ; tag_len
    lea     rax, [r14 + r8]
    cmp     rax, r13
    ja      .tag_next
    mov     r9, [rbp + SPEC_ENT_STR]    ; tag_str
    lea     r11, [r12 + r14]
    xor     r10d, r10d
.tag_cmp:
    cmp     r10, r8
    jae     .tag_matched
    movzx   eax, byte [r11 + r10]
    movzx   edx, byte [r9 + r10]
    cmp     eax, edx
    jne     .tag_next
    inc     r10
    jmp     .tag_cmp

.tag_next:
    add     rbp, SPEC_ENT_SIZE
    inc     rcx
    jmp     .tag_lp

.tag_matched:
    ; Save matched tag_len and tok_id on stack
    mov     [rsp + 32], r8              ; tag_len (unused upper slot? wait: use eax below)
    ; 1) Flush preceding plain segment [seg_start .. pos)
    mov     rsi, r14
    sub     rsi, r15                    ; seg_len
    test    rsi, rsi
    jz      .emit_spec_tok
    lea     rdi, [r12 + r15]
    mov     rdx, [rsp + 16]
    lea     rdx, [rdx + rbx*4]
    mov     rcx, [rsp + 24]
    sub     rcx, rbx
    call    srv_encode_plain_seg
    add     rbx, rax

.emit_spec_tok:
    ; 2) Emit special token ID directly if space remains
    cmp     rbx, [rsp + 24]
    jae     .ret_written
    mov     eax, [rbp + SPEC_ENT_ID]
    mov     rdx, [rsp + 16]
    mov     [rdx + rbx*4], eax
    inc     rbx

    ; 3) Advance pos & seg_start past tag
    add     r14, [rsp + 32]
    mov     r15, r14
    jmp     .scan_lp

.adv_pos:
    inc     r14
    jmp     .scan_lp

.flush_tail:
    cmp     rbx, [rsp + 24]
    jae     .ret_written
    mov     rsi, r13
    sub     rsi, r15
    test    rsi, rsi
    jz      .ret_written
    lea     rdi, [r12 + r15]
    mov     rdx, [rsp + 16]
    lea     rdx, [rdx + rbx*4]
    mov     rcx, [rsp + 24]
    sub     rcx, rbx
    call    srv_encode_plain_seg
    add     rbx, rax

.ret_written:
    mov     rax, rbx
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
s_err_listen:       db "[http] error: failed to bind/listen socket", 10, 0
s_banner_1:         db "[http] listening on [::]:", 0
s_banner_2:         db " model=", 0
s_banner_3:         db " slots=", 0
s_banner_4:         db " max_seq=", 0
s_nl:               db 10, 0

s_meth_options:     db "OPTIONS", 0
s_meth_get:         db "GET", 0
s_meth_post:        db "POST", 0

s_path_health:      db "/health", 0
s_path_v1_health:   db "/v1/health", 0
s_path_models:      db "/models", 0
s_path_v1_models:   db "/v1/models", 0
s_path_v1_chat:     db "/v1/chat/completions", 0
s_path_chat:        db "/chat/completions", 0
s_path_v1_cmpl:     db "/v1/completions", 0
s_path_cmpl:        db "/completions", 0

s_hdr_clen:         db "content-length:", 0
s_hdr_te:           db "transfer-encoding:", 0
s_chunked:          db "chunked", 0

s_status_200:       db "HTTP/1.1 200 OK", 13, 10, 0
s_status_400:       db "HTTP/1.1 400 Bad Request", 13, 10, 0
s_status_404:       db "HTTP/1.1 404 Not Found", 13, 10, 0
s_status_413:       db "HTTP/1.1 413 Payload Too Large", 13, 10, 0

s_hdr_json_cors:    db "Content-Type: application/json", 13, 10
                    db "Access-Control-Allow-Origin: *", 13, 10
                    db "Access-Control-Allow-Methods: GET, POST, OPTIONS", 13, 10
                    db "Access-Control-Allow-Headers: Content-Type, Authorization", 13, 10
                    db "Content-Length: ", 0
s_hdr_end_close:    db 13, 10, "Connection: close", 13, 10, 13, 10, 0

s_resp_204_cors:    db "HTTP/1.1 204 No Content", 13, 10
                    db "Access-Control-Allow-Origin: *", 13, 10
                    db "Access-Control-Allow-Methods: GET, POST, OPTIONS", 13, 10
                    db "Access-Control-Allow-Headers: Content-Type, Authorization", 13, 10
                    db "Content-Length: 0", 13, 10
                    db "Connection: close", 13, 10, 13, 10, 0

s_sse_headers:      db "HTTP/1.1 200 OK", 13, 10
                    db "Content-Type: text/event-stream", 13, 10
                    db "Cache-Control: no-cache", 13, 10
                    db "Access-Control-Allow-Origin: *", 13, 10
                    db "Connection: close", 13, 10, 13, 10, 0

s_sse_keepalive:    db ": keepalive", 10, 10
S_SSE_KEEPALIVE_LEN equ 13

s_err_400_body:     db '{"error":{"message":"invalid request","type":"invalid_request_error"}}'
s_err_400_body_end:
s_err_ctx_body:     db '{"error":{"message":"context length exceeded","type":"context_length_exceeded"}}'
s_err_ctx_body_end:
s_err_404_body:     db '{"error":{"message":"not found","type":"not_found"}}'
s_err_404_body_end:
s_err_413_body:     db '{"error":{"message":"payload too large","type":"invalid_request_error"}}'
s_err_413_body_end:

s_health_1:         db '{"status":"ok","model":"', 0
s_health_2:         db '","max_slots":', 0
s_health_3:         db ',"active_sessions":', 0
s_health_4:         db ',"max_seq":', 0

s_models_1:         db '{"object":"list","data":[{"id":"', 0
s_models_2:         db '","object":"model","created":1733000000,"owned_by":"llm-asm"}]}', 0

s_sse_chat_1:       db 'data: {"id":"chatcmpl-', 0
s_sse_chat_2:       db '","object":"chat.completion.chunk","created":', 0
s_sse_cmpl_1:       db 'data: {"id":"cmpl-', 0
s_sse_cmpl_2:       db '","object":"text_completion","created":', 0
s_chat_1:           db '{"id":"chatcmpl-', 0
s_chat_2:           db '","object":"chat.completion","created":', 0
s_cmpl_1:           db '{"id":"cmpl-', 0
s_cmpl_2:           db '","object":"text_completion","created":', 0
s_obj_model:        db ',"model":"', 0
s_choices_open:     db '","choices":[{"index":0,', 0
s_chat_msg_open:    db '","choices":[{"index":0,"message":{', 0
s_chat_msg_close:   db '},"finish_reason":"', 0
s_cmpl_choice_open: db '","choices":[{"index":0,"text":"', 0
s_cmpl_choice_close: db '","finish_reason":"', 0
s_choices_close:    db '"}]', 0

s_delta_role:       db '"role":"assistant"'
s_delta_role_end:
s_delta_open:       db '"delta":{', 0
s_delta_content:    db '"delta":{"content":"', 0
s_delta_reasoning:  db '"delta":{"reasoning_content":"', 0
s_tag_think_open:   db '<think>'
s_tag_think_close:  db '</think>'
s_tag_tc_open1:     db '<tool_call>'
s_tag_tc_open2:     db '<|tool_call>'
s_cmpl_text_open:   db '"text":"', 0
s_sse_null_end:     db '},"finish_reason":null}]}', 10, 10, 0
s_sse_quote_null_end: db '"},"finish_reason":null}]}', 10, 10, 0
s_sse_cmpl_null_end: db '","finish_reason":null}]}', 10, 10, 0
s_sse_fin_chat:     db '"delta":{},"finish_reason":"', 0
s_sse_fin_cmpl:     db '"text":"","finish_reason":"', 0
s_sse_done:         db '}', 10, 10, 'data: [DONE]', 10, 10, 0

s_fin_stop:         db "stop", 0
s_fin_length:       db "length", 0
s_fin_tool_calls:   db "tool_calls", 0

s_usage_1:          db ',"usage":{"prompt_tokens":', 0
s_usage_2:          db ',"completion_tokens":', 0
s_usage_3:          db ',"total_tokens":', 0
s_usage_cached:     db ',"prompt_tokens_details":{"cached_tokens":', 0
s_rbrace:           db "}", 0

s_spec_im_start:        db "<|im_start|>", 0
s_spec_im_end:          db "<|im_end|>", 0
s_spec_endoftext:       db "<|endoftext|>", 0
s_spec_think_open:      db "<think>", 0
s_spec_think_close:     db "</think>", 0
s_spec_tc_open:         db "<tool_call>", 0
s_spec_tc_close:        db "</tool_call>", 0
s_spec_g4_turn_open:    db "<|turn>", 0
s_spec_g4_turn_close:   db "<turn|>", 0
s_spec_g4_thought_open: db "<|thought>", 0
s_spec_g4_thought_close: db "<thought|>", 0
s_spec_ik2_sys:         db "<|message_system|>", 0
s_spec_ik2_usr:         db "<|message_user|>", 0
s_spec_ik2_mod:         db "<|message_model|>", 0
s_spec_ik2_end:         db "<|end_message|>", 0

; ============================================================================
; Server State (.bss)
; ============================================================================
align 4
f32_srv_zero:       dd 0x00000000           ; 0.0f
f32_srv_one:        dd 0x3F800000           ; 1.0f

section .bss
alignb 8
g_srv_ops:          resq 1
g_srv_probs_buf:    resq 1
g_srv_probs_bytes:  resq 1
g_srv_max_slots:    resq 1
g_srv_max_seq:      resq 1
g_srv_conns:        resq 1
g_srv_slots:        resq 1
g_srv_pollfds:      resq 1
g_srv_body_scratch: resq 1
g_srv_tick:         resq 1
g_srv_next_req_id:  resq 1
g_srv_listen_fd:    resd 1
g_srv_port:         resd 1
g_srv_poll_map:     resd (SERVE_MAX_CONNS + 1)
g_srv_batch_toks:   resd SERVE_MAX_SLOTS
g_srv_batch_seqs:   resd SERVE_MAX_SLOTS
g_srv_batch_poss:   resd SERVE_MAX_SLOTS
g_srv_batch_out:    resd SERVE_MAX_SLOTS
g_srv_batch_sids:   resd SERVE_MAX_SLOTS
g_srv_spec_count:   resq 1
g_srv_spec_tab:     resb (SPEC_MAX_ENTS * SPEC_ENT_SIZE)
g_srv_pf_rr_cursor: resd 1
g_srv_phase:        resd 1
g_kv_pool_enabled:  resd 1
g_kv_pad0:          resd 1
g_kv_page_bytes:    resq 1
g_kv_page_stride:   resq 1
g_kv_max_pages:     resq 1
g_kv_used_pages:    resq 1
g_kv_ht:            resq 1
g_kv_meta:          resq 1
g_kv_data:          resq 1
g_srv_ram_pages:    resd KV_MAX_WALK_BLOCKS

section .note.GNU-stack noalloc noexec nowrite progbits
