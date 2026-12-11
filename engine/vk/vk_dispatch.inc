; ============================================================================
; vk_dispatch.inc — Shared Vulkan 1.3 Command Buffer & Compute Dispatch API
; ============================================================================

%ifndef ENG_VK_DISPATCH_INC
%define ENG_VK_DISPATCH_INC

; Standard shared pipeline indices (0..7) expected by eng_vk_dispatch_rmsnorm,
; eng_vk_dispatch_q4_gemm, and eng_vk_dispatch_lmhead_argmax:
%define ENG_PIPE_RMSNORM        0
%define ENG_PIPE_Q4_GEMM_B1     1
%define ENG_PIPE_Q4_GEMM_B4     2
%define ENG_PIPE_Q4_GEMM_B8     3
%define ENG_PIPE_LMHEAD_B1      4
%define ENG_PIPE_LMHEAD_B4      5
%define ENG_PIPE_LMHEAD_B8      6
%define ENG_PIPE_ARGMAX_PAIRS   7

; Extended shared pipeline index (beyond model-specific 0..20, within all
; model pipeline arrays [22..24]; NULL slot falls back to ENG_PIPE_Q4_GEMM_B8):
%define ENG_PIPE_Q4_GEMM_B32    21
%define ENG_PIPE_Q4_GEMM_B64    22
%define ENG_PIPE_Q4_GEMM_B128   23

; Flags in upper bits of B_and_flags for eng_vk_dispatch_q4_gemm:
%define ENG_Q4_FLAG_ADD_RESIDUAL 0x80000000 ; bit 31: add_residual in y_stride
%define ENG_Q4_FLAG_NO_BARRIER   0x40000000 ; bit 30: omit trailing compute barrier


; Agnostic KV cache geometry descriptor for eng_vk_kv_xfer / eng_vk_kv_copy_slot
; (80 bytes, 8-byte aligned):
EKV_VKRT_PTR            equ 0           ; void*           VkRuntimeState*
EKV_KV_BUF              equ 8           ; VkBuffer        KV cache buffer
EKV_XFER_BUF            equ 16          ; VkBuffer        staging/readback buffer
EKV_XFER_PTR            equ 24          ; void*           mapped host ptr
EKV_XFER_CAP            equ 32          ; uint64          bytes capacity of xfer buf
EKV_CMD_BUF             equ 40          ; VkCommandBuffer command buffer
EKV_N_LAYERS            equ 48          ; uint32          number of layers
EKV_TOK_STRIDE_B        equ 52          ; uint32          bytes per token per layer
EKV_SEQ_STRIDE_B        equ 56          ; uint64          bytes per sequence slot
EKV_LAYER_STRIDE_B      equ 64          ; uint64          bytes per layer
EKV_BASE_OFF_B          equ 72          ; uint64          base byte offset in EKV_KV_BUF
EKV_STRUCT_SIZE         equ 80

%endif ; ENG_VK_DISPATCH_INC
