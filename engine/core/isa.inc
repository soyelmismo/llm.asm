; ============================================================================
; isa.inc — ISA selection helpers (AVX2+FMA+F16C default, AVX1/Ivy Bridge fallback)
;
;   AVX1=0 (default): unchanged code paths, AVX2 + FMA + F16C (F16C defaults to 1).
;   AVX1=1, F16C=0  : AVX (256-bit float) + VEX-128 SSSE3/SSE4.1 integer only.
;                     No FMA, no F16C, no AVX2. Targets Sandy Bridge.
;   AVX1=1, F16C=1  : AVX (256-bit float) + hardware F16C + VEX-128 SSSE3/SSE4.1.
;                     No FMA, no AVX2. Targets Ivy Bridge (e.g. Core i5-3470).
;
; FMA helpers: with AVX1=1 a fused a*b+c becomes a separate multiply and add
; (two roundings instead of one). 231-forms need an explicit scratch register.
; ============================================================================

%ifndef ISA_INC
%define ISA_INC

%ifndef AVX1
%define AVX1 0
%endif

%ifndef F16C
%if AVX1
%define F16C 0
%else
%define F16C 1
%endif
%endif

; dst = dst + a * b            (scratch = tmp, may alias a)
%macro VFMADD231PS 4
%if AVX1
    vmulps  %4, %2, %3
    vaddps  %1, %1, %4
%else
    vfmadd231ps %1, %2, %3
%endif
%endmacro

; dst = dst - a * b            (scratch = tmp, may alias a)
%macro VFNMADD231PS 4
%if AVX1
    vmulps  %4, %2, %3
    vsubps  %1, %1, %4
%else
    vfnmadd231ps %1, %2, %3
%endif
%endmacro

; dst = dst * a + b            (no scratch needed)
%macro VFMADD213PS 3
%if AVX1
    vmulps  %1, %1, %2
    vaddps  %1, %1, %3
%else
    vfmadd213ps %1, %2, %3
%endif
%endmacro

; Scalar double variants
%macro VFMADD231SD 4
%if AVX1
    vmulsd  %4, %2, %3
    vaddsd  %1, %1, %4
%else
    vfmadd231sd %1, %2, %3
%endif
%endmacro

%macro VFNMADD231SD 4
%if AVX1
    vmulsd  %4, %2, %3
    vsubsd  %1, %1, %4
%else
    vfnmadd231sd %1, %2, %3
%endif
%endmacro

%macro VFMADD213SD 3
%if AVX1
    vmulsd  %1, %1, %2
    vaddsd  %1, %1, %3
%else
    vfmadd213sd %1, %2, %3
%endif
%endmacro

; Broadcast lane 0 of an xmm register to all 8 lanes of its own ymm register
; (AVX2 has vbroadcastss ymm, xmm; AVX1 only allows a memory source).
;   %1 = ymmN, %2 = xmmN (same register number)
%macro VBROADCASTSS_R 2
%if AVX1
    vshufps %2, %2, %2, 0
    vinsertf128 %1, %1, %2, 1
%else
    vbroadcastss %1, %2
%endif
%endmacro

%endif
