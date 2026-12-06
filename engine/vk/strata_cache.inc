; ============================================================================
; strata_cache.inc — Shared Strata CLOCK-2bit VRAM Expert Cache & Profiler
; ============================================================================

%ifndef ENG_STRATA_CACHE_INC
%define ENG_STRATA_CACHE_INC

%define ENG_STRATA_MAX_EXPERTS      16384        ; covers up to e.g. 27*160=4320, 24*128=3072, etc.
%define ENG_STRATA_MAX_SLOTS        4096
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

; Strata batch classification params passed to eng_strata_classify_batch (64 bytes)
%define ESCL_IDS_PTR                0           ; const uint32* (router exp_ids)
%define ESCL_WEIGHTS_PTR            8           ; const float*  (router weights)
%define ESCL_HIT_LIST_PTR           16          ; void*         (out: 16B entries {b, hit_idx, slot, weight})
%define ESCL_MISS_JOBS_PTR          24          ; void*         (out: 32B entries {b, layer_val, exp_id, weight, exp_off, 0})
%define ESCL_PROMO_IDS_PTR          32          ; uint32*       (out: deduplicated exp_ids to promote)
%define ESCL_B                      40          ; uint32        (batch size)
%define ESCL_K_USED                 44          ; uint32        (routed experts per token)
%define ESCL_ROUTER_STRIDE          48          ; uint32        (bytes between router entries: 8 interleaved, 4 split)
%define ESCL_BASE_IDX               52          ; uint32        (flat expert base index for this layer)
%define ESCL_LAYER_VAL              56          ; uint32        (stored at miss_job +4: layer or phys_layer)
%define ESCL_K_FILL_FULL            60          ; uint32        (low16 = k_fill, high16 = k_full)
%define ESCL_STRUCT_SIZE            64

; Output counts struct for eng_strata_classify_batch (12 bytes)
%define ESCR_N_HITS                 0           ; uint32
%define ESCR_N_MISSES               4           ; uint32
%define ESCR_N_PROMOS               8           ; uint32
%define ESCR_STRUCT_SIZE            12

%endif ; ENG_STRATA_CACHE_INC
