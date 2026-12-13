; ============================================================================
; serve_http.inc — Shared HTTP Server & OpenAI-Compatible Chat API Definitions
; Pure x86-64 NASM assembly (zero libc, zero external dependencies)
; ============================================================================

%ifndef SERVE_HTTP_INC
%define SERVE_HTTP_INC

; --- Chat Template Formats ---
%define CHAT_FMT_CHATML         0
%define CHAT_FMT_GEMMA4         1
%define CHAT_FMT_INKLING2       2

; --- Tokenizer Modes ---
%define SERVE_TOK_V1            0
%define SERVE_TOK_V2            1

; --- EngServeOps (128 bytes) ---
SERVE_OPS_MODEL_NAME    equ 0           ; const char *
SERVE_OPS_VOCAB_SIZE    equ 8           ; uint64
SERVE_OPS_MAX_SLOTS     equ 16          ; uint64 (1..8)
SERVE_OPS_MAX_SEQ       equ 24          ; uint64 (max tokens per slot)
SERVE_OPS_CHAT_FMT      equ 32          ; uint32 (CHAT_FMT_*)
SERVE_OPS_BOS_ID        equ 36          ; uint32 (0xFFFFFFFF if unused)
SERVE_OPS_EOS1_ID       equ 40          ; uint32
SERVE_OPS_EOS2_ID       equ 44          ; uint32 (0xFFFFFFFF if unused)
SERVE_OPS_TOK_MODE      equ 48          ; uint32 (0=v1 tok_encode_bpe, 1=v2 tok_encode_bpe_v2)
SERVE_OPS_HT_SHIFT      equ 52          ; uint32 (for v2)
SERVE_OPS_FN_STEP_BATCH equ 56          ; int64 (*)(u32 *toks, u32 *seqs, u32 *poss, u32 B, u32 need_logits, u32 *out_toks)
SERVE_OPS_FN_RESET_SLOT equ 64          ; void (*)(u32 seq_id), NULL if no-op
SERVE_OPS_FN_ENCODE     equ 72          ; uint64 (*)(const char *txt, uint64 len, u32 *out, uint64 max), NULL uses v1/v2
SERVE_OPS_FN_PREFILL_CHUNK  equ 80      ; int64 (*)(u32 seq_id, const u32 *toks, u32 start_pos, u32 count, u32 need_last_logits, u32 *out_tok)
SERVE_OPS_PREFILL_MAX_CHUNK equ 88      ; uint32 (0=disabled, 64 for mc5) + 4B pad
SERVE_OPS_FN_KV_PAGE_BYTES  equ 96      ; uint64 (*)(u32 n_toks)
SERVE_OPS_FN_EXPORT_KV      equ 104     ; int64 (*)(u32 seq_id, u32 pos_start, u32 n_toks, void *dst_ram)
SERVE_OPS_FN_IMPORT_KV      equ 112     ; int64 (*)(u32 seq_id, u32 pos_start, u32 n_toks, const void *src_ram)
SERVE_OPS_FN_COPY_KV_SLOT   equ 120     ; int64 (*)(u32 dst_seq, u32 src_seq, u32 n_toks)
SERVE_OPS_FN_GET_LOGITS     equ 128     ; float* (*)(void) [nullable]
SERVE_OPS_SIZE              equ 144     ; 16B aligned (multiple of 8)

; --- ServeParsedReq (256 bytes) ---
SREQ_STREAM             equ 0           ; uint32 (0/1)
SREQ_MAX_TOKENS         equ 4           ; uint32 (default 512, clamped 1..4096)
SREQ_HAS_TOOLS          equ 8           ; uint32 (0/1)
SREQ_ENABLE_THINK       equ 12          ; uint32 (default 1)
SREQ_IS_COMPLETIONS     equ 16          ; uint32 (0=chat, 1=completions)
SREQ_PROMPT_LEN         equ 24          ; uint64 (bytes written to prompt_buf)
SREQ_N_STOPS            equ 32          ; uint32 (0..4)
SREQ_STOP_LENS          equ 36          ; uint32[4] (offsets 36, 40, 44, 48)
SREQ_STOP_BUFS          equ 64          ; char[4][32] (128 bytes: offsets 64, 96, 128, 160; max 31B + NUL)
SREQ_TEMPERATURE        equ 192         ; float32 (default 0.0, normalized 0.1..0.5 when specified)
SREQ_TOP_P              equ 196         ; float32 (default 0.95, clamped 0.01..1.0)
SREQ_REP_PENALTY        equ 200         ; float32 (default 1.0, clamped 1.0..2.0)
SREQ_TOP_K              equ 204         ; uint32  (default 0, >= 0)
SREQ_SEED               equ 208         ; uint64  (default 0)
SREQ_HAS_SEED           equ 216         ; uint32  (0/1)
SREQ_SIZE               equ 256
SREQ_STRUCT_SIZE        equ 256

; --- ServeConn UTF-8 Carry Extension (offsets 400..411 inside 512B ServeConn) ---
CONN_UTF8_BUF           equ 400         ; uint8[8] (carry buffer for split UTF-8 multibyte in SSE)
CONN_UTF8_LEN           equ 408         ; uint32   (0..3 pending UTF-8 bytes)
CONN_TSTREAM_STATE      equ 412         ; uint32   (0=INIT, 1=THINK, 2=TRIM_NL, 3=CONTENT, 4=TOOL_BUF)
CONN_TSTREAM_POS        equ 416         ; uint64   (bytes already consumed/emitted from CONN_RAW_GEN_BUF)
CONN_TSTREAM_TC_OFF     equ 424         ; uint64   (start offset of first <tool_call> / <|tool_call>)
CONN_STRUCT_SIZE        equ 512         ; power-of-2 stride (shl 9)

; --- ServeSlot Sampling & Repetition-Penalty Extension (512B power-of-2 stride) ---
SLOT_RNG_STATE          equ 72          ; uint64     (xorshift64* state per slot)
SLOT_RECENT_CNT         equ 80          ; uint32     (0..64 accumulated recent tokens)
SLOT_RECENT_POS         equ 84          ; uint32     (0..63 circular write index)
SLOT_RECENT_CAP         equ 64          ; uint32     (ring capacity for repetition_penalty)
SLOT_RECENT_TOKS        equ 128         ; uint32[64] (256 bytes: offsets 128..383, 64B aligned)
SLOT_STRUCT_SIZE        equ 512         ; power-of-2 stride (shl 9)

; --- Server Constants ---
SERVE_MAX_SLOTS         equ 32
SERVE_MAX_CONNS         equ 32
SERVE_DEFAULT_PORT      equ 18089
SERVE_REQ_BUF_CAP       equ 2097152     ; 1 MiB per connection HTTP request
SERVE_RESP_BUF_CAP      equ 262144      ; 256 KiB response buffer
SERVE_PROMPT_BUF_CAP    equ 2097152     ; 1 MiB formatted prompt buffer

%endif ; SERVE_HTTP_INC
