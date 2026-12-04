; ============================================================================
; strata_cache.inc — Shared Strata CLOCK-2bit VRAM Expert Cache & Profiler
; ============================================================================

%ifndef ENG_STRATA_CACHE_INC
%define ENG_STRATA_CACHE_INC

%define ENG_STRATA_MAX_EXPERTS      8192        ; covers up to e.g. 27*160=4320, 24*128=3072, etc.
%define ENG_STRATA_MAX_SLOTS        2560
%define ENG_STRATA_MAX_PROMOS       8

; Pending promotion descriptor (32 bytes)
%define ENG_PPROMO_STAGING_OFF      0
%define ENG_PPROMO_DST_OFF          8
%define ENG_PPROMO_SIZE             16
%define ENG_PPROMO_STRIDE           32

; Strata config struct passed to eng_strata_init (56 bytes)
%define ESC_TOTAL_EXPERTS           0           ; uint64
%define ESC_N_SLOTS                 8           ; uint64
%define ESC_EXPERT_BYTES            16          ; uint64 (multiple of 128)
%define ESC_STAGING_BUF             24          ; VkBuffer
%define ESC_STAGING_PTR             32          ; void*
%define ESC_EXP_CACHE_BUF           40          ; VkBuffer
%define ESC_EXP_HOST_PTR            48          ; const void*
%define ESC_STRUCT_SIZE             56

%endif ; ENG_STRATA_CACHE_INC
