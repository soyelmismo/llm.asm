; ==========
; q35_constants.inc - Qwen3.5-4B hybrid (GDN + full-attn) (.q35bin v1)
; Pure x86-64 NASM assembly (zero C, zero libc)
; Synchronized byte-for-byte with models/qwen35-4b/export_qwen35.py
; Source GGUF: DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q4_K_M.gguf (arch qwen35)
; ==========

%ifndef Q35_CONSTANTS_INC
%define Q35_CONSTANTS_INC

; --- .q35bin v1 Format ---
%define Q35_MAGIC                           0x50353351  ; "Q35P"
%define Q35_VERSION                         1
%define Q35_HEADER_BYTES                    256
%define Q35_LD_SIZE                         64          ; 16 * u32 per layer
%define Q35_OFF_LAYER_TABLE                 0x100       ; 256
%define Q35_OFF_TOKENIZER_ALIGN             0x1000      ; 4096
%define Q35_TOK_HEADER_BYTES                64          ; <8Q

; --- Model dimensions (from GGUF metadata) ---
%define Q35_N_LAYERS                        33
%define Q35_DIM                             2560
%define Q35_FFN                             9216
%define Q35_VOCAB_SIZE                      248320
%define Q35_EOS_ID                          248046      ; <|im_end|>

; Full attention (layers 3,7,...,31 and 32)
%define Q35_FULL_HQ                         16
%define Q35_FULL_HKV                        4
%define Q35_FULL_HD                         256
%define Q35_FULL_Q_DIM                      4096        ; 16 * 256
%define Q35_FULL_QG_DIM                     8192        ; q_proj + attn_gate
%define Q35_FULL_KV_DIM                     1024        ; 4 * 256
%define Q35_FULL_KGATE_DIM                  4096        ; 16 * 256 gate
%define Q35_ROPE_DIM                        64          ; partial_rotary_factor 0.25 * 256
%define Q35_ROPE_S0                         11
%define Q35_ROPE_S1                         11
%define Q35_ROPE_S2                         10

; GatedDeltaNet / SSM
%define Q35_SSM_INNER                       4096        ; value dim = 32 * 128
%define Q35_SSM_STATE                       128
%define Q35_SSM_GROUPS                      16
%define Q35_SSM_HEADS                       32          ; inner / state
%define Q35_SSM_K_HEADS                     16          ; groups
%define Q35_SSM_K_HEAD_DIM                  128
%define Q35_SSM_V_HEAD_DIM                  128
%define Q35_SSM_KEY_DIM                     2048        ; 16 * 128
%define Q35_SSM_VAL_DIM                     4096        ; 32 * 128
%define Q35_SSM_QKV_DIM                     8192        ; 2 * 2048 + 4096
%define Q35_SSM_CONV_K                      4
%define Q35_SSM_CONV_STATE_LEN              3           ; conv_k - 1
%define Q35_SSM_TIME_RANK                   32
%define Q35_SSM_NORM_DIM                    128

; --- Header field offsets (mirror q35_format.py H_*) ---
%define Q35_HDR_MAGIC                       0
%define Q35_HDR_VERSION                     4
%define Q35_HDR_N_LAYERS                    8
%define Q35_HDR_DIM                         12
%define Q35_HDR_FFN                         16
%define Q35_HDR_VOCAB                       20
%define Q35_HDR_N_FULL                      24
%define Q35_HDR_N_REC                       28
%define Q35_HDR_FULL_HQ                     32
%define Q35_HDR_FULL_HKV                    36
%define Q35_HDR_FULL_HD                     40
%define Q35_HDR_SSM_HEADS                   44
%define Q35_HDR_SSM_KHEADS                  48
%define Q35_HDR_SSM_HD                      52
%define Q35_HDR_SSM_GROUPS                  56
%define Q35_HDR_SSM_TIME_RANK               60
%define Q35_HDR_SSM_CONV_K                  64
%define Q35_HDR_EOS_ID                      68
%define Q35_HDR_FLAGS                       72
%define Q35_HDR_HT_BITS                     76
%define Q35_HDR_RMS_EPS                     80
%define Q35_HDR_ROPE_THETA                  84
%define Q35_HDR_ROPE_DIM                    88
%define Q35_HDR_KQ_SCALE                    92
%define Q35_HDR_OFF_LAYER_TABLE             96
%define Q35_HDR_OFF_TOKENIZER               104
%define Q35_HDR_TOKENIZER_BYTES             112
%define Q35_HDR_OFF_WEIGHTS                 120
%define Q35_HDR_WEIGHTS_BYTES               128
%define Q35_HDR_OFF_TOKEN_EMBD              136
%define Q35_HDR_TOKEN_EMBD_BYTES            144
%define Q35_HDR_OFF_OUTPUT_NORM             152
%define Q35_HDR_OFF_LM_HEAD                 160
%define Q35_HDR_LM_HEAD_BYTES               168
%define Q35_HDR_TOTAL_FILE_BYTES            176
%define Q35_HDR_W_LM_HEAD                   184
%define Q35_HDR_OFF_NEXTN                   192
%define Q35_HDR_NEXTN_BYTES                 200

; --- Runtime limits ---
%define Q35_MAX_CTX                         32768
%define Q35_MAX_SLOTS                       1
%define Q35_MAX_PREFILL_BATCH               8         ; vk_deltanet/vk_gqa_attn verified up to B=8

; --- Layer split counts ---
%define Q35_N_FULL_LAYERS                    9
%define Q35_N_REC_LAYERS                     24

%endif
