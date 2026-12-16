source_filename = "program.cl"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v27-apple-macosx15.0.0"

; Function Attrs: nounwind
define void @k0({} addrspace(2)* %root, {} addrspace(3)* %local, <3 x i32> %0) #0 {
entry:
  %1 = bitcast {} addrspace(2)* %root to i8 addrspace(2)*
  %2 = getelementptr inbounds i8, i8 addrspace(2)* %1, i64 112
  %3 = bitcast i8 addrspace(2)* %2 to {} addrspace(2)*
  %4 = bitcast {} addrspace(2)* %3 to {} addrspace(1)* addrspace(2)*
  %5 = load {} addrspace(1)*, {} addrspace(1)* addrspace(2)* %4, align 8
  %6 = bitcast {} addrspace(2)* %root to i8 addrspace(2)*
  %7 = getelementptr inbounds i8, i8 addrspace(2)* %6, i64 120
  %8 = bitcast i8 addrspace(2)* %7 to {} addrspace(2)*
  %9 = bitcast {} addrspace(2)* %8 to {} addrspace(1)* addrspace(2)*
  %10 = load {} addrspace(1)*, {} addrspace(1)* addrspace(2)* %9, align 8
  %r.i = alloca [4 x float], align 16
  %11 = bitcast [4 x float]* %r.i to {}*
  %12 = extractelement <3 x i32> %0, i64 0
  %13 = zext i32 %12 to i64
  %14 = bitcast {} addrspace(2)* %root to i64 addrspace(2)*
  %15 = load i64, i64 addrspace(2)* %14, align 8
  %16 = add i64 %15, %13
  %17 = bitcast {} addrspace(1)* %5 to [16 x i8] addrspace(1)*
  %add.ptr.i = getelementptr inbounds [16 x i8], [16 x i8] addrspace(1)* %17, i64 %16
  %18 = bitcast [16 x i8] addrspace(1)* %add.ptr.i to {} addrspace(1)*
  br label %for.body.i

for.body.i:                                       ; preds = %_Z6lgammaf.exit, %entry
  %k.i.05 = phi i32 [ 0, %entry ], [ %inc.i, %_Z6lgammaf.exit ]
  %idxprom.i = zext i32 %k.i.05 to i64
  %19 = bitcast {} addrspace(1)* %18 to [4 x i8] addrspace(1)*
  %arrayidx.i = getelementptr inbounds [4 x i8], [4 x i8] addrspace(1)* %19, i64 %idxprom.i
  %20 = bitcast [4 x i8] addrspace(1)* %arrayidx.i to {} addrspace(1)*
  %21 = bitcast {} addrspace(1)* %20 to float addrspace(1)*
  %22 = load float, float addrspace(1)* %21, align 4
  %23 = call float @air.fabs.f32(float %22)
  %24 = fcmp olt float %23, 1.562500e-02
  br i1 %24, label %25, label %32

25:                                               ; preds = %for.body.i
  %26 = call float @air.fma.f32(float %23, float 0x3FD1513220000000, float 0xBFD9A4D560000000)
  %27 = call float @air.fma.f32(float %23, float %26, float 0x3FEA51A660000000)
  %28 = call float @air.fma.f32(float %23, float %27, float 0xBFE2788D00000000)
  %29 = call float @air.log.f32(float %23)
  %30 = fneg float %29
  %31 = call float @air.fma.f32(float %23, float %28, float %30)
  br label %174

32:                                               ; preds = %for.body.i
  %33 = fcmp olt float %23, 2.000000e+00
  br i1 %33, label %34, label %113

34:                                               ; preds = %32
  %35 = fcmp ugt float %23, 0x3FECCCCCC0000000
  br i1 %35, label %45, label %36

36:                                               ; preds = %34
  %37 = call float @air.log.f32(float %23)
  %38 = fneg float %37
  %39 = fsub float 1.000000e+00, %23
  %40 = fcmp olt float %23, 0x3FE7694460000000
  %41 = fadd float %23, 0xBFDD8B6180000000
  %42 = select i1 %40, float %41, float %39
  %43 = zext i1 %40 to i32
  %44 = fcmp olt float %23, 0x3FCDA66120000000
  br i1 %44, label %96, label %54

45:                                               ; preds = %34
  %46 = fsub float 2.000000e+00, %23
  %47 = fcmp olt float %23, 0x3FFBB4A240000000
  %48 = fadd float %23, 0xBFF762D860000000
  %49 = select i1 %47, float %48, float %46
  %50 = select i1 %47, float 1.000000e+00, float %46
  %51 = fptosi float %50 to i32
  %52 = fcmp olt float %23, 0x3FF3AE1480000000
  %53 = fadd float %23, -1.000000e+00
  br i1 %52, label %96, label %54

54:                                               ; preds = %45, %36
  %55 = phi float [ %42, %36 ], [ %49, %45 ]
  %56 = phi i32 [ %43, %36 ], [ %51, %45 ]
  %57 = phi float [ %38, %36 ], [ 0.000000e+00, %45 ]
  switch i32 %56, label %174 [
    i32 0, label %58
    i32 1, label %74
    i32 2, label %96
  ]

58:                                               ; preds = %54
  %59 = fmul float %55, %55
  %60 = call float @air.fma.f32(float %59, float 0x3EFA707440000000, float 0x3F2CF2ECE0000000)
  %61 = call float @air.fma.f32(float %59, float %60, float 0x3F538A9420000000)
  %62 = call float @air.fma.f32(float %59, float %61, float 0x3F7E404FC0000000)
  %63 = call float @air.fma.f32(float %59, float %62, float 0x3FB13E0020000000)
  %64 = call float @air.fma.f32(float %59, float %63, float 0x3FB3C467E0000000)
  %65 = call float @air.fma.f32(float %59, float 0x3F07858EA0000000, float 0x3F1C5088A0000000)
  %66 = call float @air.fma.f32(float %59, float %65, float 0x3F40B6C680000000)
  %67 = call float @air.fma.f32(float %59, float %66, float 0x3F67ADD8C0000000)
  %68 = call float @air.fma.f32(float %59, float %67, float 0x3F951322A0000000)
  %69 = call float @air.fma.f32(float %59, float %68, float 0x3FD4A34CC0000000)
  %70 = fmul float %59, %69
  %71 = call float @air.fma.f32(float %55, float %64, float %70)
  %72 = call float @air.fma.f32(float %55, float -5.000000e-01, float %71)
  %73 = fadd float %57, %72
  br label %174

74:                                               ; preds = %54
  %75 = fmul float %55, %55
  %76 = fmul float %55, %75
  %77 = call float @air.fma.f32(float %76, float 0x3F34AF6D60000000, float 0xBF56FE8EC0000000)
  %78 = call float @air.fma.f32(float %76, float %77, float 0x3F78FCE0E0000000)
  %79 = call float @air.fma.f32(float %76, float %78, float 0xBFA0C9A8E0000000)
  %80 = call float @air.fma.f32(float %76, float %79, float 0x3FDEF72BC0000000)
  %81 = call float @air.fma.f32(float %76, float 0xBF347F24E0000000, float 0x3F4CDF0CE0000000)
  %82 = call float @air.fma.f32(float %76, float %81, float 0xBF6E2EFFC0000000)
  %83 = call float @air.fma.f32(float %76, float %82, float 0x3F9266E7A0000000)
  %84 = call float @air.fma.f32(float %76, float %83, float 0xBFC2E42780000000)
  %85 = call float @air.fma.f32(float %76, float 0x3F35FD3EE0000000, float 0xBF41A610A0000000)
  %86 = call float @air.fma.f32(float %76, float %85, float 0x3F6282D320000000)
  %87 = call float @air.fma.f32(float %76, float %86, float 0xBF851F9FC0000000)
  %88 = call float @air.fma.f32(float %76, float %87, float 0x3FB08B42A0000000)
  %89 = call float @air.fma.f32(float %55, float %88, float %84)
  %90 = fneg float %89
  %91 = call float @air.fma.f32(float %76, float %90, float 0xBC50C7CAA0000000)
  %92 = fneg float %91
  %93 = call float @air.fma.f32(float %75, float %80, float %92)
  %94 = fadd float %93, 0xBFBF19B9C0000000
  %95 = fadd float %57, %94
  br label %174

96:                                               ; preds = %54, %45, %36
  %97 = phi float [ %57, %54 ], [ %38, %36 ], [ 0.000000e+00, %45 ]
  %98 = phi float [ %55, %54 ], [ %23, %36 ], [ %53, %45 ]
  %99 = call float @air.fma.f32(float %98, float 0x3F8B678BC0000000, float 0x3FCD4EAF00000000)
  %100 = call float @air.fma.f32(float %98, float %99, float 0x3FEF497640000000)
  %101 = call float @air.fma.f32(float %98, float %100, float 0x3FF7475CE0000000)
  %102 = call float @air.fma.f32(float %98, float %101, float 0x3FE4401E80000000)
  %103 = call float @air.fma.f32(float %98, float %102, float 0xBFB3C467E0000000)
  %104 = fmul float %98, %103
  %105 = call float @air.fma.f32(float %98, float 0x3F6A5ABB60000000, float 0x3FBAAE55E0000000)
  %106 = call float @air.fma.f32(float %98, float %105, float 0x3FE89DFBE0000000)
  %107 = call float @air.fma.f32(float %98, float %106, float 0x40010725A0000000)
  %108 = call float @air.fma.f32(float %98, float %107, float 0x4003A5D7C0000000)
  %109 = call float @air.fma.f32(float %98, float %108, float 1.000000e+00)
  %110 = fdiv float %104, %109
  %111 = call float @air.fma.f32(float %98, float -5.000000e-01, float %110)
  %112 = fadd float %97, %111
  br label %174

113:                                              ; preds = %32
  %114 = fcmp olt float %23, 8.000000e+00
  br i1 %114, label %115, label %155

115:                                              ; preds = %113
  %116 = fptosi float %23 to i32
  %117 = sitofp i32 %116 to float
  %118 = fsub float %23, %117
  %119 = call float @air.fma.f32(float %118, float 0x3F00BFECE0000000, float 0x3F5E26B680000000)
  %120 = call float @air.fma.f32(float %118, float %119, float 0x3F9B481C80000000)
  %121 = call float @air.fma.f32(float %118, float %120, float 0x3FC2BB9CC0000000)
  %122 = call float @air.fma.f32(float %118, float %121, float 0x3FD4D98F40000000)
  %123 = call float @air.fma.f32(float %118, float %122, float 0x3FCB848B40000000)
  %124 = call float @air.fma.f32(float %118, float %123, float 0xBFB3C467E0000000)
  %125 = fmul float %118, %124
  %126 = call float @air.fma.f32(float %118, float 0x3EDEBAF7A0000000, float 0x3F497DDAC0000000)
  %127 = call float @air.fma.f32(float %118, float %126, float 0x3F9317EA80000000)
  %128 = call float @air.fma.f32(float %118, float %127, float 0x3FC601EDC0000000)
  %129 = call float @air.fma.f32(float %118, float %128, float 0x3FE71A18A0000000)
  %130 = call float @air.fma.f32(float %118, float %129, float 0x3FF645A760000000)
  %131 = call float @air.fma.f32(float %118, float %130, float 1.000000e+00)
  %132 = fdiv float %125, %131
  %133 = call float @air.fma.f32(float %118, float 5.000000e-01, float %132)
  %134 = fadd nnan float %118, 2.000000e+00
  %135 = fadd nnan float %118, 3.000000e+00
  %136 = fadd nnan float %118, 4.000000e+00
  %137 = fadd nnan float %118, 5.000000e+00
  %138 = fadd nnan float %118, 6.000000e+00
  %139 = icmp sgt i32 %116, 2
  %140 = select i1 %139, float %134, float 1.000000e+00
  %141 = icmp sgt i32 %116, 3
  %142 = select i1 %141, float %135, float 1.000000e+00
  %143 = fmul float %140, %142
  %144 = icmp sgt i32 %116, 4
  %145 = select i1 %144, float %136, float 1.000000e+00
  %146 = fmul float %145, %143
  %147 = icmp sgt i32 %116, 5
  %148 = select i1 %147, float %137, float 1.000000e+00
  %149 = fmul float %148, %146
  %150 = icmp sgt i32 %116, 6
  %151 = select i1 %150, float %138, float 1.000000e+00
  %152 = fmul float %151, %149
  %153 = call float @air.log.f32(float %152)
  %154 = fadd float %133, %153
  br label %174

155:                                              ; preds = %113
  %156 = fcmp olt float %23, 0x4390000000000000
  br i1 %156, label %157, label %170

157:                                              ; preds = %155
  %158 = fdiv float 1.000000e+00, %23
  %159 = fmul float %158, %158
  %160 = call float @air.fma.f32(float %159, float 0xBF5AB89D00000000, float 0x3F4B67BA40000000)
  %161 = call float @air.fma.f32(float %159, float %160, float 0xBF4380CB80000000)
  %162 = call float @air.fma.f32(float %159, float %161, float 0x3F4A019FA0000000)
  %163 = call float @air.fma.f32(float %159, float %162, float 0xBF66C16C20000000)
  %164 = call float @air.fma.f32(float %159, float %163, float 0x3FB5555560000000)
  %165 = call float @air.fma.f32(float %158, float %164, float 0x3FDACFE3A0000000)
  %166 = fadd float %23, -5.000000e-01
  %167 = call float @air.log.f32(float %23)
  %168 = fadd float %167, -1.000000e+00
  %169 = call float @air.fma.f32(float %166, float %168, float %165)
  br label %174

170:                                              ; preds = %155
  %171 = call float @air.log.f32(float %23)
  %172 = fneg float %23
  %173 = call float @air.fma.f32(float %23, float %171, float %172)
  br label %174

174:                                              ; preds = %170, %157, %115, %96, %74, %58, %54, %25
  %175 = phi float [ %31, %25 ], [ %173, %170 ], [ %154, %115 ], [ %169, %157 ], [ %57, %54 ], [ %73, %58 ], [ %95, %74 ], [ %112, %96 ]
  %176 = fcmp oge float %22, 0.000000e+00
  br i1 %176, label %177, label %182

177:                                              ; preds = %174
  %178 = fcmp oeq float %22, 1.000000e+00
  %179 = fcmp oeq float %22, 2.000000e+00
  %180 = or i1 %178, %179
  %181 = select i1 %180, float 0.000000e+00, float %175
  br label %_Z6lgammaf.exit

182:                                              ; preds = %174
  %183 = fcmp olt float %23, 0x4160000000000000
  %184 = fcmp ogt float %23, 0x3EA0000000000000
  %or.cond.i.i = and i1 %183, %184
  br i1 %or.cond.i.i, label %185, label %_Z6lgammaf.exit

185:                                              ; preds = %182
  %186 = call float @air.sinpi.f32(float %22)
  %187 = fmul float %22, %186
  %188 = call float @air.fabs.f32(float %187)
  %189 = fdiv float 0x400921FB60000000, %188
  %190 = call float @air.log.f32(float %189)
  %191 = fsub float %190, %175
  %192 = call float @air.trunc.f32(float %22)
  %193 = fcmp oeq float %192, %22
  %194 = select i1 %193, float 0x7FF0000000000000, float %191
  br label %_Z6lgammaf.exit

_Z6lgammaf.exit:                                  ; preds = %185, %182, %177
  %195 = phi float [ %181, %177 ], [ %194, %185 ], [ %175, %182 ]
  %196 = bitcast float %22 to i32
  %197 = and i32 %196, 2147483647
  %198 = icmp slt i32 %196, 0
  %199 = xor i1 %198, true
  %200 = icmp ugt i32 %197, 2139095040
  %201 = icmp uge i32 %197, 2143289344
  %202 = sub i32 %197, 1
  %203 = icmp ult i32 %202, 8388607
  %204 = sub i32 %197, 8388608
  %205 = icmp ult i32 %204, 2130706432
  %206 = xor i1 %201, true
  %207 = and i1 %200, %206
  %208 = and i1 %205, %198
  %209 = and i1 %203, %198
  %210 = and i1 %203, %199
  %211 = and i1 %205, %199
  %212 = or i1 false, %207
  %213 = or i1 %212, %201
  %214 = or i1 %213, %208
  %215 = or i1 %214, %209
  %216 = or i1 %215, %210
  %217 = or i1 %216, %211
  %218 = fcmp olt float %23, 0x4160000000000000
  %219 = or i1 %176, %218
  %220 = and i1 %217, %219
  %221 = select i1 %220, float %195, float 0x7FF0000000000000
  %222 = fcmp ord float %22, 0.000000e+00
  %223 = select i1 %222, float %221, float %22
  %224 = bitcast {}* %11 to [4 x i8]*
  %arrayidx3.i = getelementptr inbounds [4 x i8], [4 x i8]* %224, i64 %idxprom.i
  %225 = bitcast [4 x i8]* %arrayidx3.i to {}*
  %226 = bitcast {}* %225 to float*
  store float %223, float* %226, align 4
  %inc.i = add nuw nsw i32 %k.i.05, 1
  %cmp.i = icmp ult i32 %k.i.05, 3
  br i1 %cmp.i, label %for.body.i, label %__clang_ocl_kern_imp_f.exit

__clang_ocl_kern_imp_f.exit:                      ; preds = %_Z6lgammaf.exit
  %227 = bitcast {}* %11 to <4 x float>*
  %228 = load <4 x float>, <4 x float>* %227, align 16
  %229 = bitcast {} addrspace(1)* %10 to [16 x i8] addrspace(1)*
  %arrayidx11.i = getelementptr inbounds [16 x i8], [16 x i8] addrspace(1)* %229, i64 %16
  %230 = bitcast [16 x i8] addrspace(1)* %arrayidx11.i to {} addrspace(1)*
  %231 = bitcast {} addrspace(1)* %230 to <4 x float> addrspace(1)*
  store <4 x float> %228, <4 x float> addrspace(1)* %231, align 16
  ret void
}

; Function Attrs: nounwind readnone willreturn
declare float @air.sinpi.f32(float) #1

; Function Attrs: nounwind readnone willreturn
declare float @air.log.f32(float) #1

; Function Attrs: nounwind readnone willreturn
declare float @air.fabs.f32(float) #1

; Function Attrs: nounwind readnone willreturn
declare float @air.fma.f32(float, float, float) #1

; Function Attrs: nounwind readnone willreturn
declare float @air.trunc.f32(float) #1

attributes #0 = { nounwind "approx-func-fp-math"="false" "less-precise-fpmad"="false" "no-infs-fp-math"="false" "no-nans-fp-math"="false" "no-signed-zeros-fp-math"="false" "unsafe-fp-math"="false" }
attributes #1 = { nounwind readnone willreturn }

!air.kernel = !{!0}
!llvm.module.flags = !{!6, !7, !8, !9, !10, !11, !12}
!llvm.ident = !{!13}
!air.version = !{!14}
!air.language_version = !{!15}
!air.compile_options = !{!16, !17, !18}

!0 = !{void ({} addrspace(2)*, {} addrspace(3)*, <3 x i32>)* @k0, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 128, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 128, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"Root", !"air.arg_name", !"root"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"local", !"air.arg_unused"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"global_pos"}
!6 = !{i32 1, !"wchar_size", i32 4}
!7 = !{i32 7, !"air.max_device_buffers", i32 31}
!8 = !{i32 7, !"air.max_constant_buffers", i32 31}
!9 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!10 = !{i32 7, !"air.max_textures", i32 128}
!11 = !{i32 7, !"air.max_read_write_textures", i32 8}
!12 = !{i32 7, !"air.max_samplers", i32 16}
!13 = !{!"MetalCL"}
!14 = !{i32 2, i32 7, i32 0}
!15 = !{!"Metal", i32 3, i32 2, i32 0}
!16 = !{!"air.compile.denorms_disable"}
!17 = !{!"air.compile.fast_math_disable"}
!18 = !{!"air.compile.framebuffer_fetch_enable"}
