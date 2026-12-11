; ============================================================================
; cli_common.inc — Shared CLI Harness & Model Descriptor Struct (EngModelOps)
; Pure x86-64 NASM assembly (zero C, zero libc)
; ============================================================================

%ifndef ENG_CLI_COMMON_INC
%define ENG_CLI_COMMON_INC

; --- EngModelMeta (48 bytes, filled by ops->fn_parse_hdr) ---
%define EMM_VOCAB_SIZE          0   ; uint64 (padded vocab for logits)
%define EMM_VOCAB_UNPADDED      8   ; uint64 (tokenizer vocab)
%define EMM_EOS_ID              16  ; uint64
%define EMM_EOS_ID2             24  ; uint64 (same as EOS_ID if model has 1 EOS)
%define EMM_OFF_TOK             32  ; uint64 (file byte offset of tok_header)
%define EMM_TOTAL_FILE_BYTES    40  ; uint64
%define EMM_STRUCT_SIZE         48

; --- EngModelOps feature flags (EMO_FLAGS bitmask) ---
EMOF_INIT_BY_PATH       equ 1       ; call EMO_FN_INIT_PATH(path, ctx, conc) instead of mmap + EMO_FN_INIT
EMOF_SINGLE_FWD         equ 2       ; use EMO_FN_FORWARD_SINGLE + eng_single_step_batch for --serve/--chat
EMOF_HAS_CHAT           equ 4       ; supports interactive --chat REPL
EMOF_HAS_SAMPLING       equ 8       ; supports --temp, --topp, --seed, --dump-logits, --print-tokens, --tokens
EMOF_PREFILL_CHUNK8     equ 16      ; prefill in 8-token chunks via ENG_OPS_FN_STEP_BATCH
EMOF_DEFAULT_KV_Q2      equ 32      ; default --kv mode to Q2_0 unless overridden

; --- EngModelOps tokenizer mode (EMO_TOK_MODE) ---
EMO_TOK_DEFAULT         equ 0       ; backward-compat default: SERVE_TOK_V2 (ht_shift=44 or header-derived)
EMO_TOK_V1              equ 1       ; SERVE_TOK_V1 (tok_encode_bpe, default ht_shift=45)
EMO_TOK_V2              equ 2       ; SERVE_TOK_V2 (tok_encode_bpe_v2, default ht_shift=44)

; --- EngModelOps (320 bytes, 16B aligned; offsets 0..175 frozen for MC5/IK2) ---
%define EMO_NAME_TAG            0   ; const char* (e.g. "[minicpm5-vk]")
%define EMO_DEFAULT_MODEL       8   ; const char*
%define EMO_EXT_LABEL           16  ; const char* (e.g. ".mc5bin")
%define EMO_MAGIC               24  ; uint32
%define EMO_VERSION             28  ; uint32
%define EMO_HEADER_BYTES        32  ; uint32
%define EMO_MIN_FILE_BYTES      36  ; uint32
%define EMO_MAX_SEQ_CAP         40  ; uint32 (e.g. 32768 or 262144)
%define EMO_MAX_BATCH           44  ; uint32 (e.g. 1 or 8)
%define EMO_DEF_BENCH_PROMPT    48  ; uint32 (e.g. 32 or 64)
%define EMO_DEF_BENCH_GEN       52  ; uint32 (e.g. 32 or 64)
%define EMO_DEF_BOS_ID          56  ; uint32 (0xFFFFFFFF if unused)
%define EMO_HAS_KV_MODE         60  ; uint32 (1 = print kv=q4|q2 in banner)
%define EMO_FN_PARSE_HDR        64  ; int64 (*)(const void *mmap, uint64 sz, EngModelMeta *out)
%define EMO_FN_INIT             72  ; int64 (*)(mmap, sz, max_seq, conc, kv_mode)
%define EMO_FN_FREE             80  ; void  (*)(void)
%define EMO_FN_RESET_KV         88  ; int64 (*)(void) [nullable]
%define EMO_FN_FILL_KV_SAT      96  ; int64 (*)(uint64 sat_pos, uint64 conc) [nullable]
%define EMO_FN_FORWARD_BATCH    104 ; int64 (*)(toks, poss, B, out_toks, logits_out) [nullable]
%define EMO_FN_GET_STATS        112 ; void  (*)(uint64 *out4) [nullable]
%define EMO_FN_PROF_RESET       120 ; void  (*)(void) [nullable]
%define EMO_FN_PROF_GET         128 ; void  (*)(uint64 *out6) [nullable]
ENG_OPS_FN_STEP_BATCH   equ 136 ; int64 (*)(toks, seqs, poss, B, need_logits, out_toks) [nullable]
ENG_OPS_FN_RESET_SLOT   equ 144 ; void  (*)(uint32 seq_id) [nullable]
ENG_OPS_MODEL_ID        equ 152 ; const char* (e.g. "minicpm5-15b-a2.5b")
ENG_OPS_CHAT_FMT        equ 160 ; uint32 (CHAT_FMT_*)
ENG_OPS_EOS2_ID         equ 164 ; uint32 (e.g. 130073 or 199999)
ENG_OPS_SEQ_IS_TOTAL    equ 168 ; uint32 (0=opt_max_seq per-slot, 1=total/conc)
; offset 172: uint32 pad (0)

; --- Extended optional fields (offsets >= 176; 0 by default for MC5/IK2) ---
%define EMO_FLAGS               176 ; uint32 (EMOF_* bitmask)
%define EMO_TOK_MODE            180 ; uint32 (EMO_TOK_DEFAULT=0, EMO_TOK_V1=1, EMO_TOK_V2=2)
%define EMO_HT_SHIFT            184 ; uint32 (0 = default 44 for V2 / 45 for V1; else exact shift)
%define EMO_PAD0                188 ; uint32 (padding to 8B align)
%define EMO_FN_INIT_PATH        192 ; int64  (*)(const char *path, uint64 ctx, uint64 conc) [nullable]
%define EMO_FN_FORWARD_SINGLE   200 ; uint32 (*)(uint32 tok, uint64 pos, uint32 compute_logits, uint32 copy_logits) [nullable]
%define EMO_FN_GET_LOGITS       208 ; float* (*)(void) [nullable]
%define EMO_FN_BUILD_PROMPT     216 ; uint64 (*)(const char *prompt, uint32 *out, uint64 max_toks, uint32 raw, uint32 think) [nullable]
%define EMO_FN_PREFILL_RANGE    224 ; int64  (*)(const uint32 *toks, uint64 start_pos, uint64 count, uint32 compute_last, uint32 copy_last) [nullable]
%define EMO_FN_RUN_SPEC         232 ; int64  (*)(const uint32 *prompt_toks, uint64 n_prompt, uint64 max_gen, const char *model_path) [nullable]
%define EMO_FN_SERVE_STDIO      240 ; int64  (*)(uint64 ctx_len) [nullable]
%define EMO_FN_GET_VOCAB        248 ; uint64 (*)(void) [nullable]
%define EMO_FN_GET_MAX_SEQ      256 ; uint64 (*)(void) [nullable]
%define EMO_FN_PREFILL_CHUNK    264 ; int64 (*)(u32 seq_id, const u32 *toks, u32 start_pos, u32 count, u32 need_last_logits, u32 *out_tok) [nullable]
%define EMO_PREFILL_MAX_CHUNK   272 ; uint32 (0=disabled, 64 for mc5) + 4B pad
%define EMO_FN_KV_PAGE_BYTES    280 ; uint64 (*)(u32 n_toks) [nullable]
%define EMO_FN_EXPORT_KV        288 ; int64 (*)(u32 seq_id, u32 pos_start, u32 n_toks, void *dst_ram) [nullable]
%define EMO_FN_IMPORT_KV        296 ; int64 (*)(u32 seq_id, u32 pos_start, u32 n_toks, const void *src_ram) [nullable]
%define EMO_FN_COPY_KV_SLOT     304 ; int64 (*)(u32 dst_seq, u32 src_seq, u32 n_toks) [nullable]
%define EMO_PAD2                312 ; uint64 (padding to 16B align -> 320)

%define EMO_STRUCT_SIZE         320
ENG_OPS_SIZE            equ 320     ; 16B aligned

%define ENG_CLI_MAX_SEQ_CAP     262144
%define ENG_CLI_MAX_GEN_LOG     8192
%define ENG_CLI_MAX_BATCH       32
%define ENG_TOK_HEADER_BYTES    64

%endif ; ENG_CLI_COMMON_INC
