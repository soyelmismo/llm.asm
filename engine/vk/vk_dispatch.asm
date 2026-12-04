; ============================================================================
; vk_dispatch.asm — Shared Vulkan 1.3 Command Buffer & Compute Dispatch Helpers
; Pure x86-64 NASM assembly (AVX1-safe, zero C, zero libc)
;
; Exported symbols:
;   void  eng_vk_disp_bind(VkCtx *vkctx [rdi], VkPipelineLayout playout [rsi],
;                          VkDescriptorSet *dset_ptr [rdx], VkPipeline *pipes [rcx])
;   int64 eng_vk_cmd_begin(VkCommandBuffer cmd [rdi])
;   int64 eng_vk_cmd_begin_flags(VkCommandBuffer cmd [rdi], uint32 flags [esi])
;   void  eng_vk_cmd_copy(VkCommandBuffer cmd [rdi], VkBuffer src [rsi],
;                         uint64 src_off [rdx], VkBuffer dst [rcx],
;                         uint64 dst_off [r8], uint64 size [r9])
;   int64 eng_vk_submit_async(VkCommandBuffer cmd [rdi])
;   int64 eng_vk_wait_fence(void)
;   void  eng_vk_dispatch_3d_nobarrier(VkCommandBuffer cmd [rdi], uint32 pipe_idx [esi],
;                                      const void *pc [rdx], uint32 pc_bytes [ecx],
;                                      uint32 gx [r8d], uint32 gy [r9d], uint32 gz [rsp+8])
;   void  eng_vk_dispatch(VkCommandBuffer cmd [rdi], uint32 pipe_idx [esi],
;                         const void *pc [rdx], uint32 pc_bytes [ecx],
;                         uint32 gx [r8d], uint32 gy [r9d])
;   void  eng_vk_dispatch_3d(VkCommandBuffer cmd [rdi], uint32 pipe_idx [esi],
;                            const void *pc [rdx], uint32 pc_bytes [ecx],
;                            uint32 gx [r8d], uint32 gy [r9d], uint32 gz [rsp+8])
;   void  eng_vk_dispatch_q4_gemm(VkCommandBuffer cmd [rdi], uint32 w_off [esi],
;                                 uint32 x_off [edx], uint32 y_off [ecx],
;                                 uint32 N [r8d], uint32 K [r9d],
;                                 uint32 B_and_flags [rsp+8])
;   void  eng_vk_dispatch_rmsnorm(VkCommandBuffer cmd [rdi], uint32 in_off [esi],
;                                 uint32 out_off [edx], uint32 w_off [ecx],
;                                 uint32 B [r8d], uint32 dim [r9d],
;                                 uint32 eps_bits [rsp+8])
;   void  eng_vk_dispatch_lmhead_argmax(VkCommandBuffer cmd [rdi], uint32 w_off [esi],
;                                       uint32 x_off [edx], uint32 pairs_off [ecx],
;                                       uint32 vocab_size [r8d], uint32 dim [r9d],
;                                       uint32 B [rsp+8])
; ============================================================================

bits 64
default rel

%include "vk_constants.inc"
%include "vk_dispatch.inc"

extern vkrt_barrier_compute
extern vkResetCommandBuffer
extern vkBeginCommandBuffer
extern vkCmdBindDescriptorSets
extern vkCmdBindPipeline
extern vkCmdPushConstants
extern vkCmdDispatch
extern vkCmdCopyBuffer
extern vkResetFences
extern vkQueueSubmit
extern vkWaitForFences

global eng_vk_disp_bind
global eng_vk_cmd_begin
global eng_vk_cmd_begin_flags
global eng_vk_cmd_copy
global eng_vk_submit_async
global eng_vk_wait_fence
global eng_vk_dispatch_3d_nobarrier
global eng_vk_dispatch
global eng_vk_dispatch_3d
global eng_vk_dispatch_q4_gemm
global eng_vk_dispatch_rmsnorm
global eng_vk_dispatch_lmhead_argmax

section .text

; ============================================================================
; void eng_vk_disp_bind(vkctx [rdi], playout [rsi], dset_ptr [rdx], pipes [rcx])
; ============================================================================
eng_vk_disp_bind:
    mov     [rel g_disp_vkctx], rdi
    mov     [rel g_disp_playout], rsi
    mov     [rel g_disp_dset_ptr], rdx
    mov     [rel g_disp_pipes], rcx
    ret

; ============================================================================
; int64 eng_vk_cmd_begin(VkCommandBuffer cmd [rdi])
; int64 eng_vk_cmd_begin_flags(VkCommandBuffer cmd [rdi], uint32 flags [esi])
; Resets cmd, begins recording with flags (ONE_TIME_SUBMIT_BIT for cmd_begin),
; and binds descriptor set 0.
; ============================================================================
eng_vk_cmd_begin:
    mov     esi, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    ; fallthrough to eng_vk_cmd_begin_flags

eng_vk_cmd_begin_flags:
    push    rbx
    push    r12
    sub     rsp, 40                     ; 2 pushes + 40B -> 16B aligned
    mov     rbx, rdi                    ; cmd
    mov     r12d, esi                   ; flags

    xor     esi, esi
    call    vkResetCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     [rsp + VK_CMD_BUF_BI_FLAGS], r12d
    mov     rdi, rbx
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, rbx                    ; cmd
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rel g_disp_playout]
    xor     ecx, ecx                    ; firstSet = 0
    mov     r8d, 1                      ; descriptorSetCount = 1
    mov     r9,  [rel g_disp_dset_ptr]  ; pDescriptorSets
    sub     rsp, 16
    mov     qword [rsp + 0], 0          ; dynamicOffsetCount = 0
    mov     qword [rsp + 8], 0          ; pDynamicOffsets = NULL
    call    vkCmdBindDescriptorSets wrt ..plt
    add     rsp, 16

    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 40
    pop     r12
    pop     rbx
    ret

; ============================================================================
; void eng_vk_cmd_copy(cmd [rdi], src [rsi], src_off [rdx],
;                      dst [rcx], dst_off [r8], size [r9])
; ============================================================================
eng_vk_cmd_copy:
    sub     rsp, 40                     ; 24B VkBufferCopy + 16B align
    mov     [rsp + VK_BUF_COPY_SRC_OFF], rdx
    mov     [rsp + VK_BUF_COPY_DST_OFF], r8
    mov     [rsp + VK_BUF_COPY_COPY_SIZE], r9
    mov     rdx, rcx                    ; dst
    mov     ecx, 1                      ; regionCount
    mov     r8, rsp                     ; pRegions
    call    vkCmdCopyBuffer wrt ..plt
    add     rsp, 40
    ret

; ============================================================================
; int64 eng_vk_submit_async(VkCommandBuffer cmd [rdi])
; ============================================================================
eng_vk_submit_async:
    push    rbx
    push    r12
    sub     rsp, 88                     ; 2 pushes + 88B -> 16B aligned

    mov     rbx, [rel g_disp_vkctx]
    mov     r12, rdi
    mov     [rsp + 72], r12

    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     esi, 1
    lea     rdx, [rbx + VKCTX_FENCE]
    call    vkResetFences wrt ..plt
    test    eax, eax
    jnz     .fail

    ZERO_MEM rsp, VK_SUBMIT_INFO_SIZE
    mov     dword [rsp + VK_SUBMIT_INFO_STYPE], VK_STRUCTURE_TYPE_SUBMIT_INFO
    mov     dword [rsp + VK_SUBMIT_INFO_CMD_COUNT], 1
    lea     rax, [rsp + 72]
    mov     [rsp + VK_SUBMIT_INFO_P_CMDS], rax

    mov     rdi, [rbx + VKCTX_QUEUE]
    mov     esi, 1
    mov     rdx, rsp
    mov     rcx, [rbx + VKCTX_FENCE]
    call    vkQueueSubmit wrt ..plt
    test    eax, eax
    jnz     .fail

    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 88
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 eng_vk_wait_fence(void)
; ============================================================================
eng_vk_wait_fence:
    sub     rsp, 8                      ; 16B aligned
    mov     rax, [rel g_disp_vkctx]
    mov     rdi, [rax + VKCTX_DEVICE]
    mov     esi, 1
    lea     rdx, [rax + VKCTX_FENCE]
    mov     ecx, 1                      ; waitAll = VK_TRUE
    mov     r8, VK_TIMEOUT_INF
    call    vkWaitForFences wrt ..plt
    add     rsp, 8
    test    eax, eax
    jnz     .fail
    xor     eax, eax
    ret
.fail:
    mov     rax, -1
    ret

; ============================================================================
; void eng_vk_dispatch_3d_nobarrier(cmd [rdi], pipe_idx [esi], pc [rdx],
;                                   pc_bytes [ecx], gx [r8d], gy [r9d],
;                                   gz [rsp+8])
; Unified bind + push constants + vkCmdDispatch core (no trailing barrier).
; ============================================================================
eng_vk_dispatch_3d_nobarrier:
    mov     r10d, [rsp + 8]             ; gz
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 24                     ; 6 pushes + 24B -> 16B aligned
    mov     rbx, rdi                    ; cmd
    mov     r12d, esi                   ; pipe_idx
    mov     r13, rdx                    ; pc
    mov     r14d, ecx                   ; pc_bytes
    mov     r15d, r8d                   ; gx
    mov     ebp, r9d                    ; gy
    mov     [rsp + 0], r10d             ; gz

    mov     rax, [rel g_disp_pipes]
    mov     rdi, rbx
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rax + r12 * 8]
    call    vkCmdBindPipeline wrt ..plt

    mov     rdi, rbx
    mov     rsi, [rel g_disp_playout]
    mov     edx, VK_SHADER_STAGE_COMPUTE_BIT
    xor     ecx, ecx
    mov     r8d, r14d
    mov     r9, r13
    call    vkCmdPushConstants wrt ..plt

    mov     rdi, rbx
    mov     esi, r15d
    mov     edx, ebp
    mov     ecx, [rsp + 0]
    call    vkCmdDispatch wrt ..plt

    add     rsp, 24
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; void eng_vk_dispatch(cmd [rdi], pipe_idx [esi], pc [rdx], pc_bytes [ecx],
;                      gx [r8d], gy [r9d])
; void eng_vk_dispatch_3d(cmd [rdi], pipe_idx [esi], pc [rdx], pc_bytes [ecx],
;                         gx [r8d], gy [r9d], gz [rsp+8])
; Share eng_vk_dispatch_3d_nobarrier core + trailing compute barrier.
; ============================================================================
eng_vk_dispatch:
    mov     r10d, 1                     ; gz = 1
    jmp     _eng_vk_dispatch_3d_barrier

eng_vk_dispatch_3d:
    mov     r10d, [rsp + 8]             ; gz
_eng_vk_dispatch_3d_barrier:
    push    rbx                         ; 1 push -> 16B aligned
    mov     rbx, rdi                    ; save cmd
    sub     rsp, 16                     ; 16B aligned + stack arg slot for gz
    mov     [rsp], r10d
    call    eng_vk_dispatch_3d_nobarrier
    add     rsp, 16
    mov     rdi, rbx
    pop     rbx
    jmp     vkrt_barrier_compute

; ============================================================================
; void eng_vk_dispatch_q4_gemm(cmd [rdi], w_off [esi], x_off [edx],
;                              y_off [ecx], N [r8d], K [r9d],
;                              B_and_flags [rsp+8])
; Bit 31 of B_and_flags = add_residual flag (R14 improvement in vk_q4_gemm.comp).
; Bit 30 of B_and_flags = no_barrier flag (omit trailing compute barrier).
; ============================================================================
eng_vk_dispatch_q4_gemm:
    mov     eax, [rsp + 8]              ; B | (add_residual << 31) | (no_barrier << 30)
    push    rbx
    push    r12
    sub     rsp, 40                     ; 2 pushes + 40B -> 16B aligned

    mov     r12d, eax
    and     r12d, ENG_Q4_FLAG_NO_BARRIER ; bit 30: no_barrier
    mov     r10d, eax
    and     r10d, ENG_Q4_FLAG_ADD_RESIDUAL ; bit 31: add_residual
    and     eax, 0x3FFFFFFF             ; B
    or      r10d, r8d                   ; y_stride = N | (add_residual << 31)

    mov     rbx, rdi                    ; cmd
    mov     [rsp + 0], esi              ; w_off
    mov     [rsp + 4], edx              ; x_off
    mov     [rsp + 8], ecx              ; y_off
    mov     [rsp + 12], r8d             ; N
    mov     [rsp + 16], r9d             ; K
    mov     [rsp + 20], eax             ; batch = B
    mov     [rsp + 24], r9d             ; x_stride = K
    mov     [rsp + 28], r10d            ; y_stride = N | (add_residual << 31)

    cmp     eax, 1
    jbe     .use_b1
    cmp     eax, 4
    jbe     .use_b4
    cmp     eax, 16
    jbe     .use_b8

    ; B >= 17: use tiled B=32 pipeline if registered (non-NULL), else fallback to B8
    mov     r11, [rel g_disp_pipes]
    cmp     qword [r11 + ENG_PIPE_Q4_GEMM_B32 * 8], 0
    je      .use_b8
    mov     esi, ENG_PIPE_Q4_GEMM_B32
    lea     r8d, [r8d + 63]
    shr     r8d, 6                      ; gx = (N + 63) >> 6
    lea     r10d, [eax + 31]
    shr     r10d, 5                     ; gz = (B + 31) >> 5
    jmp     .go
.use_b8:
    mov     esi, ENG_PIPE_Q4_GEMM_B8
    lea     r8d, [r8d + 31]
    shr     r8d, 5                      ; gx = (N + 31) >> 5
    lea     r10d, [eax + 7]
    shr     r10d, 3                     ; gz = (B + 7) >> 3
    jmp     .go
.use_b4:
    mov     esi, ENG_PIPE_Q4_GEMM_B4
    lea     r8d, [r8d + 31]
    shr     r8d, 5                      ; gx = (N + 31) >> 5
    mov     r10d, 1                     ; gz = 1
    jmp     .go
.use_b1:
    mov     esi, ENG_PIPE_Q4_GEMM_B1
    lea     r8d, [r8d + 15]
    shr     r8d, 4                      ; gx = (N + 15) >> 4
    mov     r10d, 1                     ; gz = 1
.go:
    mov     rdi, rbx
    mov     rdx, rsp                    ; pc (32B at rsp before stack arg push)
    mov     ecx, 32
    mov     r9d, 1                      ; gy = 1
    sub     rsp, 16                     ; 16B aligned + stack arg slot for gz
    mov     [rsp], r10d                 ; gz
    test    r12d, r12d
    jnz     .go_nobarrier
    call    eng_vk_dispatch_3d
    jmp     .done
.go_nobarrier:
    call    eng_vk_dispatch_3d_nobarrier
.done:
    add     rsp, 56                     ; 16B gz slot + 40B PC frame
    pop     r12
    pop     rbx
    ret

; ============================================================================
; void eng_vk_dispatch_rmsnorm(cmd [rdi], in_off [esi], out_off [edx],
;                              w_off [ecx], B [r8d], dim [r9d],
;                              eps_bits [rsp+8])
; ============================================================================
eng_vk_dispatch_rmsnorm:
    mov     r10d, [rsp + 8]             ; eps_bits
    sub     rsp, 56                     ; 40B PC + 16B align
    mov     [rsp + 0], esi              ; in_f_off
    mov     [rsp + 4], edx              ; out_f_off
    mov     [rsp + 8], ecx              ; w_f_off
    mov     [rsp + 12], r9d             ; dim
    mov     [rsp + 16], r8d             ; batch
    mov     dword [rsp + 20], 0         ; mode = 0 (write)
    mov     [rsp + 24], r10d            ; eps
    mov     dword [rsp + 28], 0         ; scalar
    mov     dword [rsp + 32], 0         ; w2_f_off
    mov     dword [rsp + 36], 0         ; xn_f_off

    mov     esi, ENG_PIPE_RMSNORM
    mov     rdx, rsp
    mov     ecx, 40
    mov     r9d, 1
    call    eng_vk_dispatch             ; gx = r8d = B, gy = 1

    add     rsp, 56
    ret

; ============================================================================
; void eng_vk_dispatch_lmhead_argmax(VkCommandBuffer cmd [rdi],
;                                    uint32 w_off [esi], uint32 x_off [edx],
;                                    uint32 pairs_off [ecx],
;                                    uint32 vocab_size [r8d], uint32 dim [r9d],
;                                    uint32 B [rsp+8])
; Dispatches fused LM-head + WG argmax (ENG_PIPE_LMHEAD_B1/B4/B8) followed by
; batched pair reduction (ENG_PIPE_ARGMAX_PAIRS -> readback_buf[0..B-1]).
; ============================================================================
eng_vk_dispatch_lmhead_argmax:
    mov     r10d, [rsp + 8]             ; B
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 40                     ; 4 pushes + 40B -> 16B aligned (32B PC + 8B pad)

    mov     rbx, rdi                    ; cmd
    mov     r12d, ecx                   ; pairs_off
    mov     r13d, r10d                  ; B

    mov     [rsp + 0], esi              ; w_off
    mov     [rsp + 4], edx              ; x_off
    mov     [rsp + 8], ecx              ; y_off (pairs_off)
    mov     [rsp + 12], r8d             ; N = vocab_size
    mov     [rsp + 16], r9d             ; K = dim
    mov     [rsp + 20], r10d            ; batch = B
    mov     [rsp + 24], r9d             ; x_stride = dim

    cmp     r10d, 1
    jbe     .lm_b1
    cmp     r10d, 4
    jbe     .lm_b4
    ; B = 5..8 -> ENG_PIPE_LMHEAD_B8 (32 rows/WG)
    mov     esi, ENG_PIPE_LMHEAD_B8
    jmp     .lm_32rows
.lm_b4:
    ; B = 2..4 -> ENG_PIPE_LMHEAD_B4 (32 rows/WG)
    mov     esi, ENG_PIPE_LMHEAD_B4
.lm_32rows:
    lea     r8d, [r8d + 31]
    shr     r8d, 5
    jmp     .lm_go
.lm_b1:
    ; B = 1 -> ENG_PIPE_LMHEAD_B1 (16 rows/WG)
    mov     esi, ENG_PIPE_LMHEAD_B1
    lea     r8d, [r8d + 15]
    shr     r8d, 4
.lm_go:
    mov     r14d, r8d                   ; save n_pairs
    lea     eax, [r8d * 2]
    mov     [rsp + 28], eax             ; y_stride = n_pairs * 2

    mov     rdi, rbx
    mov     rdx, rsp
    mov     ecx, 32
    mov     r9d, 1
    call    eng_vk_dispatch

    ; Final Batched Pair Argmax -> readback_buf[0..B-1]
    mov     [rsp + 0], r12d             ; pairs_off
    mov     [rsp + 4], r14d             ; n_pairs
    mov     [rsp + 8], r13d             ; batch = B

    mov     rdi, rbx
    mov     esi, ENG_PIPE_ARGMAX_PAIRS
    mov     rdx, rsp
    mov     ecx, 12
    mov     r8d, r13d                   ; gx = B
    mov     r9d, 1
    call    eng_vk_dispatch

    add     rsp, 40
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .bss
alignb 8
g_disp_vkctx:       resq 1
g_disp_playout:     resq 1
g_disp_dset_ptr:    resq 1
g_disp_pipes:       resq 1

section .note.GNU-stack noalloc noexec nowrite progbits
