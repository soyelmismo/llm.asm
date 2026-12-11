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
;   int64 eng_vk_kv_xfer(const EngKvGeom *g [rdi], uint32 seq_id [esi],
;                        uint32 pos_start [edx], uint32 n_toks [ecx],
;                        void *ram_ptr [r8], uint32 is_import [r9d])
;   int64 eng_vk_kv_copy_slot(const EngKvGeom *g [rdi], uint32 dst_seq [esi],
;                             uint32 src_seq [edx], uint32 n_toks [ecx])
; ============================================================================

bits 64
default rel

%include "vk_constants.inc"
%include "vk_dispatch.inc"

extern vkrt_barrier_compute
extern vkrt_barrier
extern vkrt_submit_wait
extern vkEndCommandBuffer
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
global eng_vk_kv_xfer
global eng_vk_kv_copy_slot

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

    ; B >= 65: use tiled B=128 (BM=128, BN=128, BK=32) if registered
    mov     r11, [rel g_disp_pipes]
    cmp     eax, 65
    jb      .try_b64
    cmp     qword [r11 + ENG_PIPE_Q4_GEMM_B128 * 8], 0
    je      .try_b64
    mov     esi, ENG_PIPE_Q4_GEMM_B128
    lea     r8d, [r8d + 127]
    shr     r8d, 7                      ; gx = (N + 127) >> 7
    lea     r10d, [eax + 127]
    shr     r10d, 7                     ; gz = (B + 127) >> 7
    jmp     .go
.try_b64:
    ; B >= 33: use tiled B=64 (BM=64, BN=64, BK=32) if registered
    cmp     eax, 33
    jb      .try_b32
    cmp     qword [r11 + ENG_PIPE_Q4_GEMM_B64 * 8], 0
    je      .try_b32
    mov     esi, ENG_PIPE_Q4_GEMM_B64
    lea     r8d, [r8d + 63]
    shr     r8d, 6                      ; gx = (N + 63) >> 6
    lea     r10d, [eax + 63]
    shr     r10d, 6                     ; gz = (B + 63) >> 6
    jmp     .go
.try_b32:
    ; B >= 17: use tiled B=32 pipeline if registered (non-NULL), else fallback to B8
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

    mov     eax, r13d
    cmp     eax, 4
    jbe     .lm_gz1
    add     eax, 7
    shr     eax, 3                      ; gz = ceil(B / 8) for B=5..32
    jmp     .lm_gz_ok
.lm_gz1:
    mov     eax, 1
.lm_gz_ok:
    mov     rdi, rbx
    mov     rdx, rsp
    mov     ecx, 32
    mov     r9d, 1
    sub     rsp, 16
    mov     [rsp], eax
    call    eng_vk_dispatch_3d
    add     rsp, 16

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

%define EKV_VK_STAGE_HOST_BIT           0x00004000
%define EKV_VK_ACCESS_HOST_READ_BIT     0x00002000
%define EKV_VK_ACCESS_HOST_WRITE_BIT    0x00004000

; ============================================================================
; int64 eng_vk_kv_xfer(const EngKvGeom *g [rdi], uint32 seq_id [esi],
;                      uint32 pos_start [edx], uint32 n_toks [ecx],
;                      void *ram_ptr [r8], uint32 is_import [r9d])
; Copies n_toks tokens starting at pos_start of seq_id across all EKV_N_LAYERS
; layers between EKV_KV_BUF and ram_ptr via EKV_XFER_BUF/EKV_XFER_PTR in blocks
; of up to floor(EKV_XFER_CAP / (n_layers * tok_stride_b)) tokens per submit.
; RAM layout per block chunk_toks:
;   [layer 0: chunk_toks * tok_stride_b] ... [layer L-1: chunk_toks * tok_stride_b]
; Returns 0 on success, -2 on invalid args, -1 on Vulkan/geometry failure.
; ============================================================================
eng_vk_kv_xfer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame (72B; 8B ret + 6 pushes + 72B = 128B -> 16B aligned):
    ;   [rsp +  0] : uint64 tok_stride_b
    ;   [rsp +  8] : uint64 n_layers
    ;   [rsp + 16] : uint64 seq_off_b
    ;   [rsp + 24] : uint64 max_blk_toks
    ;   [rsp + 32] : uint64 layer_chunk_b
    ;   [rsp + 40] : uint64 block_total_b
    ;   [rsp + 48] : uint64 pos_off_b
    ;   [rsp + 56] : uint32 is_import
    ;   [rsp + 60] : uint32 blk_toks
    ;   [rsp + 64] : uint64 pad
    sub     rsp, 72

    test    ecx, ecx
    jz      .ok
    test    rdi, rdi
    jz      .err_args
    test    r8, r8
    jz      .err_args

    mov     rbx, rdi                    ; g (EngKvGeom*)
    mov     [rsp + 56], r9d             ; is_import

    mov     r12, [rbx + EKV_CMD_BUF]
    test    r12, r12
    jz      .fail
    cmp     qword [rbx + EKV_VKRT_PTR], 0
    je      .fail
    cmp     qword [rbx + EKV_KV_BUF], 0
    je      .fail
    cmp     qword [rbx + EKV_XFER_BUF], 0
    je      .fail
    cmp     qword [rbx + EKV_XFER_PTR], 0
    je      .fail

    mov     r13, r8                     ; cur_ram
    mov     r14d, edx                   ; cur_pos (zero-extended)
    mov     r15d, ecx                   ; rem_toks (zero-extended)

    mov     eax, [rbx + EKV_TOK_STRIDE_B]
    test    eax, eax
    jz      .fail
    mov     [rsp + 0], rax              ; tok_stride_b

    mov     ecx, [rbx + EKV_N_LAYERS]
    test    ecx, ecx
    jz      .fail
    mov     [rsp + 8], rcx              ; n_layers

    mov     ebp, esi                    ; seq_id (zero-extended)
    imul    rbp, [rbx + EKV_SEQ_STRIDE_B]
    add     rbp, [rbx + EKV_BASE_OFF_B] ; + base_off_b inside EKV_KV_BUF
    mov     [rsp + 16], rbp             ; base_off_b + seq_off_b

    ; max_blk_toks = floor(EKV_XFER_CAP / (n_layers * tok_stride_b))
    imul    rcx, rax                    ; bytes per token across all layers
    test    rcx, rcx
    jz      .fail
    mov     rax, [rbx + EKV_XFER_CAP]
    xor     edx, edx
    div     rcx                         ; rax = max_blk_toks
    test    rax, rax
    jz      .fail
    mov     [rsp + 24], rax             ; max_blk_toks

.blk_lp:
    test    r15, r15
    jz      .ok

    mov     rax, [rsp + 24]             ; max_blk_toks
    cmp     r15, rax
    cmovb   rax, r15                    ; blk_toks = min(rem_toks, max_blk_toks)
    mov     [rsp + 60], eax

    imul    rax, [rsp + 0]              ; layer_chunk_b = blk_toks * tok_stride_b
    mov     [rsp + 32], rax
    imul    rax, [rsp + 8]              ; block_total_b = layer_chunk_b * n_layers
    mov     [rsp + 40], rax

    mov     rax, r14                    ; cur_pos
    imul    rax, [rsp + 0]              ; pos_off_b = cur_pos * tok_stride_b
    mov     [rsp + 48], rax

    cmp     dword [rsp + 56], 0
    je      .do_export

    ; --- IMPORT: cur_ram -> EKV_XFER_PTR, then n_layers VkBufferCopy XFER -> KV ---
    mov     rdi, [rbx + EKV_XFER_PTR]
    mov     rsi, r13
    mov     rcx, [rsp + 40]             ; block_total_b
    mov     rdx, rcx
    shr     rcx, 3
    rep     movsq
    mov     ecx, edx
    and     ecx, 7
    rep     movsb

    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r12
    mov     esi, EKV_VK_STAGE_HOST_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, EKV_VK_ACCESS_HOST_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    xor     ebp, ebp                    ; l = 0 .. n_layers - 1
.imp_layer_lp:
    cmp     rbp, [rsp + 8]
    jae     .imp_layers_done

    mov     rdx, rbp
    imul    rdx, [rsp + 32]             ; src_off = l * layer_chunk_b
    mov     r8, rbp
    imul    r8, [rbx + EKV_LAYER_STRIDE_B] ; l * layer_stride_b
    add     r8, [rsp + 16]              ; + seq_off_b
    add     r8, [rsp + 48]              ; + pos_off_b

    mov     rdi, r12
    mov     rsi, [rbx + EKV_XFER_BUF]
    mov     rcx, [rbx + EKV_KV_BUF]
    mov     r9,  [rsp + 32]             ; layer_chunk_b
    call    eng_vk_cmd_copy

    inc     rbp
    jmp     .imp_layer_lp
.imp_layers_done:
    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    mov     rdi, r12
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, [rbx + EKV_VKRT_PTR]
    mov     rsi, r12
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail
    jmp     .blk_next

.do_export:
    ; --- EXPORT: n_layers VkBufferCopy KV -> XFER, submit_wait, XFER_PTR -> cur_ram ---
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    xor     ebp, ebp                    ; l = 0 .. n_layers - 1
.exp_layer_lp:
    cmp     rbp, [rsp + 8]
    jae     .exp_layers_done

    mov     rdx, rbp
    imul    rdx, [rbx + EKV_LAYER_STRIDE_B] ; l * layer_stride_b
    add     rdx, [rsp + 16]             ; + seq_off_b
    add     rdx, [rsp + 48]             ; + pos_off_b
    mov     r8, rbp
    imul    r8, [rsp + 32]              ; dst_off = l * layer_chunk_b

    mov     rdi, r12
    mov     rsi, [rbx + EKV_KV_BUF]
    mov     rcx, [rbx + EKV_XFER_BUF]
    mov     r9,  [rsp + 32]             ; layer_chunk_b
    call    eng_vk_cmd_copy

    inc     rbp
    jmp     .exp_layer_lp
.exp_layers_done:
    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, EKV_VK_STAGE_HOST_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, EKV_VK_ACCESS_HOST_READ_BIT
    call    vkrt_barrier

    mov     rdi, r12
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, [rbx + EKV_VKRT_PTR]
    mov     rsi, r12
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail

    mov     rdi, r13                    ; cur_ram
    mov     rsi, [rbx + EKV_XFER_PTR]
    mov     rcx, [rsp + 40]             ; block_total_b
    mov     rdx, rcx
    shr     rcx, 3
    rep     movsq
    mov     ecx, edx
    and     ecx, 7
    rep     movsb

.blk_next:
    mov     eax, [rsp + 60]             ; blk_toks
    add     r14, rax                    ; cur_pos += blk_toks
    sub     r15, rax                    ; rem_toks -= blk_toks
    add     r13, [rsp + 40]             ; cur_ram += block_total_b
    jmp     .blk_lp

.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 eng_vk_kv_copy_slot(const EngKvGeom *g [rdi], uint32 dst_seq [esi],
;                           uint32 src_seq [edx], uint32 n_toks [ecx])
; Copies n_toks tokens (from pos=0) from src_seq to dst_seq directly VRAM->VRAM
; inside EKV_KV_BUF in 1 submit across all EKV_N_LAYERS layers.
; Returns 0 if dst_seq == src_seq or n_toks == 0, 0 on success, -2/-1 on error.
; ============================================================================
eng_vk_kv_copy_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame (24B; 8B ret + 6 pushes + 24B = 80B -> 16B aligned):
    ;   [rsp +  0] : uint64 copy_bytes
    ;   [rsp +  8] : uint64 n_layers
    ;   [rsp + 16] : uint64 layer_stride_b
    sub     rsp, 24

    test    ecx, ecx
    jz      .ok
    cmp     esi, edx
    je      .ok
    test    rdi, rdi
    jz      .err_args

    mov     rbx, rdi                    ; g (EngKvGeom*)
    mov     r12, [rbx + EKV_CMD_BUF]
    test    r12, r12
    jz      .fail
    cmp     qword [rbx + EKV_VKRT_PTR], 0
    je      .fail
    cmp     qword [rbx + EKV_KV_BUF], 0
    je      .fail

    mov     eax, [rbx + EKV_N_LAYERS]
    test    eax, eax
    jz      .fail
    mov     [rsp + 8], rax              ; n_layers

    mov     eax, [rbx + EKV_TOK_STRIDE_B]
    test    eax, eax
    jz      .fail
    mov     r8d, ecx                    ; n_toks (zero-extended)
    imul    rax, r8                     ; copy_bytes = n_toks * tok_stride_b
    mov     [rsp + 0], rax

    mov     rax, [rbx + EKV_LAYER_STRIDE_B]
    mov     [rsp + 16], rax             ; layer_stride_b

    mov     r13, [rbx + EKV_SEQ_STRIDE_B]
    mov     rcx, [rbx + EKV_BASE_OFF_B] ; base_off_b inside EKV_KV_BUF
    mov     eax, edx                    ; src_seq (zero-extended)
    mov     r14, r13
    imul    r14, rax
    add     r14, rcx                    ; r14 = base_off_b + src_seq_b
    mov     eax, esi                    ; dst_seq (zero-extended)
    mov     r15, r13
    imul    r15, rax
    add     r15, rcx                    ; r15 = base_off_b + dst_seq_b

    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    xor     ebp, ebp                    ; l = 0 .. n_layers - 1
.copy_lp:
    cmp     rbp, [rsp + 8]
    jae     .copy_done

    mov     rax, rbp
    imul    rax, [rsp + 16]             ; l * layer_stride_b
    lea     rdx, [rax + r14]            ; src_off
    lea     r8,  [rax + r15]            ; dst_off

    mov     rdi, r12
    mov     rsi, [rbx + EKV_KV_BUF]
    mov     rcx, rsi
    mov     r9,  [rsp + 0]              ; copy_bytes
    call    eng_vk_cmd_copy

    inc     rbp
    jmp     .copy_lp
.copy_done:
    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    mov     rdi, r12
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, [rbx + EKV_VKRT_PTR]
    mov     rsi, r12
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail

.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .bss
alignb 8
g_disp_vkctx:       resq 1
g_disp_playout:     resq 1
g_disp_dset_ptr:    resq 1
g_disp_pipes:       resq 1

section .note.GNU-stack noalloc noexec nowrite progbits
