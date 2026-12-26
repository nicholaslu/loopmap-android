// The OpenCL C built-ins ggml's general kernels use, for clemu. clemu.cc sets the variables before a work-item runs.
int clemu_gid[3], clemu_lid[3], clemu_grp[3], clemu_lsz[3], clemu_gsz[3], clemu_ngrp[3];
void clemu_barrier(void);
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define F __attribute__((overloadable, const, always_inline))
size_t F get_global_id(uint d) { return clemu_gid[d]; }
size_t F get_local_id(uint d) { return clemu_lid[d]; }
size_t F get_group_id(uint d) { return clemu_grp[d]; }
size_t F get_local_size(uint d) { return clemu_lsz[d]; }
size_t F get_global_size(uint d) { return clemu_gsz[d]; }
size_t F get_num_groups(uint d) { return clemu_ngrp[d]; }
void __attribute__((overloadable)) barrier(cl_mem_fence_flags f) { clemu_barrier(); }
float sqrtf(float); float expf(float); float erff(float); float powf(float, float); float tanhf(float);
float F sqrt(float x) { return sqrtf(x); }
float F exp(float x) { return expf(x); }
float F native_exp(float x) { return expf(x); }
float F erf(float x) { return erff(x); }
float4 F erf(float4 x) { return (float4)(erff(x.x), erff(x.y), erff(x.z), erff(x.w)); }
float F tanh(float x) { return tanhf(x); }
float4 F tanh(float4 x) { return (float4)(tanhf(x.x), tanhf(x.y), tanhf(x.z), tanhf(x.w)); }
float4 F exp(float4 x) { return (float4)(expf(x.x), expf(x.y), expf(x.z), expf(x.w)); }
float F pow(float x, float y) { return powf(x, y); }
float F mad(float a, float b, float c) { return a * b + c; }
float4 F mad(float4 a, float4 b, float4 c) { return a * b + c; }
float F max(float a, float b) { return a > b ? a : b; }
float F min(float a, float b) { return a < b ? a : b; }
int F min(int a, int b) { return a < b ? a : b; }
int F max(int a, int b) { return a > b ? a : b; }
float F dot(float4 a, float4 b) { float4 c = a * b; return c.x + c.y + c.z + c.w; }
float4 F convert_float4(uchar4 v) { return __builtin_convertvector(v, float4); }
float4 F convert_float4(half4 v) { return __builtin_convertvector(v, float4); }
half4 F convert_half4(float4 v) { return __builtin_convertvector(v, half4); }
half F convert_half(float x) { return (half)x; }
float F convert_float(int x) { return (float)x; }
int F convert_int_rtz(float x) { return (int)x; }
float F fabs(float x) { return x < 0 ? -x : x; }
float F fmax(float a, float b) { return a > b ? a : b; }
float F rint(float x) { return __builtin_rintf(x); }
int F clamp(int x, int a, int b) { return x < a ? a : x > b ? b : x; }
half4 __attribute__((overloadable)) vload4(size_t i, const __global half * p) { p += 4 * i; return (half4)(p[0], p[1], p[2], p[3]); }
float4 __attribute__((overloadable)) vload4(size_t i, const __global float * p) { p += 4 * i; return (float4)(p[0], p[1], p[2], p[3]); }
void __attribute__((overloadable)) vstore4(float4 v, size_t i, __global float * p) { p += 4 * i; p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w; }
float4 F max(float4 a, float4 b) { return (float4)(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z), max(a.w, b.w)); }
float4 F max(float4 a, float b) { return max(a, (float4)(b)); }
int F dot(char4 a, char4 b) { return (int)a.x * b.x + (int)a.y * b.y + (int)a.z * b.z + (int)a.w * b.w; }
#define cl_arm_integer_dot_product_accumulate_int8 1
int F arm_dot_acc(char4 a, char4 b, int c) { return c + dot(a, b); }
int __attribute__((overloadable)) atomic_max(volatile __global int * p, int v) { return __atomic_fetch_max((__global int *) p, v, __ATOMIC_RELAXED); }
int F convert_int(float x) { return (int)x; }
float4 F select(float4 a, float4 b, int4 c) { return (float4)(c.x < 0 ? b.x : a.x, c.y < 0 ? b.y : a.y, c.z < 0 ? b.z : a.z, c.w < 0 ? b.w : a.w); }
float4 __attribute__((overloadable)) vload4(size_t i, const __local float * p) { p += 4 * i; return (float4)(p[0], p[1], p[2], p[3]); }
float F fma(float a, float b, float c) { return a * b + c; }
float4 F fma(float4 a, float4 b, float4 c) { return a * b + c; }
half8 F fma(half8 a, half8 b, half8 c) { return a * b + c; }
float4 F fabs(float4 v) { return (float4)(fabs(v.x), fabs(v.y), fabs(v.z), fabs(v.w)); }
float4 F rint(float4 v) { return __builtin_elementwise_rint(v); }
half F dot(half4 a, half4 b) { half4 c = a * b; return c.x + c.y + c.z + c.w; }
char4 F convert_char4(float4 v) { return __builtin_convertvector(v, char4); }
float4 F convert_float4(int4 v) { return __builtin_convertvector(v, float4); }
float4 F convert_float4(char4 v) { return __builtin_convertvector(v, float4); }
half4 F convert_half4(char4 v) { return __builtin_convertvector(v, half4); }
int4 F convert_int4(float4 v) { return __builtin_convertvector(v, int4); }
float16 F convert_float16(char16 v) { return __builtin_convertvector(v, float16); }
half16 F convert_half16(char16 v) { return __builtin_convertvector(v, half16); }
float4 __attribute__((overloadable)) vload_half4(size_t i, const __global half * p) { p += 4 * i; return (float4)(p[0], p[1], p[2], p[3]); }
char16 __attribute__((overloadable)) vload16(size_t i, const __global char * p) { return ((const __global char16 *) p)[i]; }
char8 __attribute__((overloadable)) vload8(size_t i, const __global char * p) { return ((const __global char8 *) p)[i]; }
float4 F min(float4 a, float4 b) { return -max(-a, -b); }
half4 F convert_half4(half4 v) { return v; }

uint4 __attribute__((overloadable)) vload4(size_t i, const __local uint * p) { p += 4 * i; return (uint4)(p[0], p[1], p[2], p[3]); }
int F dot_acc_sat_4x8packed_ss_int(uint a, uint b, int c) { return c + dot(as_char4(a), as_char4(b)); }
// Images over a buffer, as clCreateImage in clemu.cc makes them. Reading outside, or as another type, stops the program.
struct clemu_image { __global char * p; size_t width; int type; };
#define image1d_buffer_t __global const struct clemu_image *
#define read_only
void clemu_bad_image(int, size_t, int);
#define PIXEL(T, t) if (im->type != t || i < 0 || i >= im->width) clemu_bad_image(i, im->width, im->type); return ((__global T *) im->p)[i];
uint4 __attribute__((overloadable)) clemu_ui(image1d_buffer_t im, int i) { PIXEL(uint4, 0) }
half4 __attribute__((overloadable)) clemu_h(image1d_buffer_t im, int i) { PIXEL(half4, 2) }
float4 __attribute__((overloadable)) clemu_f(image1d_buffer_t im, int i) { PIXEL(float4, 1) }
#undef PIXEL
#define read_imageui clemu_ui
#define read_imageh clemu_h
#define read_imagef clemu_f
#undef F
