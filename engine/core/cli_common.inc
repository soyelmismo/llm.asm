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

; --- EngModelOps (136 bytes, static descriptor in each graph's main.asm) ---
%define EMO_NAME_TAG            0   ; const char* (e.g. "[minicpm5-vk]")
%define EMO_DEFAULT_MODEL       8   ; const char*
%define EMO_EXT_LABEL           16  ; const char* (e.g. ".mc5bin")
%define EMO_MAGIC               24  ; uint32
%define EMO_VERSION             28  ; uint32
%define EMO_HEADER_BYTES        32  ; uint32
%define EMO_MIN_FILE_BYTES      36  ; uint32
%define EMO_MAX_SEQ_CAP         40  ; uint32 (e.g. 32768)
%define EMO_MAX_BATCH           44  ; uint32 (e.g. 8)
%define EMO_DEF_BENCH_PROMPT    48  ; uint32 (e.g. 32 or 64)
%define EMO_DEF_BENCH_GEN       52  ; uint32 (e.g. 32 or 64)
%define EMO_DEF_BOS_ID          56  ; uint32 (0 or 1)
%define EMO_HAS_KV_MODE         60  ; uint32 (1 = print kv=q4|q2 in banner)
%define EMO_FN_PARSE_HDR        64  ; int64 (*)(const void *mmap, uint64 sz, EngModelMeta *out)
%define EMO_FN_INIT             72  ; int64 (*)(mmap, sz, max_seq, conc, kv_mode)
%define EMO_FN_FREE             80  ; void  (*)(void)
%define EMO_FN_RESET_KV         88  ; int64 (*)(void)
%define EMO_FN_FILL_KV_SAT      96  ; int64 (*)(uint64 sat_pos, uint64 conc) [nullable]
%define EMO_FN_FORWARD_BATCH    104 ; int64 (*)(toks, poss, B, out_toks, logits_out)
%define EMO_FN_GET_STATS        112 ; void  (*)(uint64 *out4)
%define EMO_FN_PROF_RESET       120 ; void  (*)(void)
%define EMO_FN_PROF_GET         128 ; void  (*)(uint64 *out6)
%define EMO_STRUCT_SIZE         136

%define ENG_CLI_MAX_SEQ_CAP     32768
%define ENG_CLI_MAX_BATCH       8
%define ENG_TOK_HEADER_BYTES    64

%endif ; ENG_CLI_COMMON_INC
