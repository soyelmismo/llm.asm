; ============================================================================
; vk_dispatch.inc — Shared Vulkan 1.3 Command Buffer & Compute Dispatch API
; ============================================================================

%ifndef ENG_VK_DISPATCH_INC
%define ENG_VK_DISPATCH_INC

; Standard shared pipeline indices (0..3) expected by eng_vk_dispatch_q4_gemm
; and eng_vk_dispatch_rmsnorm:
%define ENG_PIPE_RMSNORM        0
%define ENG_PIPE_Q4_GEMM_B1     1
%define ENG_PIPE_Q4_GEMM_B4     2
%define ENG_PIPE_Q4_GEMM_B8     3

%endif ; ENG_VK_DISPATCH_INC
