/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

/* SSBO descriptors refer to device-global memory, but the same bounded
 * helpers also service LDS. Keep LDS/default callers on generic pointers.
 */
template <bool Global> struct ir_buffer_space {
   typedef unsigned char byte;
   typedef unsigned word;
};
template <> struct ir_buffer_space<true> {
   typedef unsigned char __attribute__((address_space(1))) byte;
   typedef unsigned __attribute__((address_space(1))) word;
};

/* Accesses are emitted unconditionally on a clamped address, so no
 * branch-specific scratch address exists to be merged (see 751b3c53);
 * inlining is therefore safe.
 */
template <typename T>
static __device__ __attribute__((always_inline)) T
ir_scratch_load(const unsigned __attribute__((address_space(5))) *scratch, unsigned offset)
{
   T value;
   __builtin_memcpy(&value, (const unsigned char __attribute__((address_space(5))) *)scratch + offset, sizeof(value));
   return value;
}

template <typename T>
static __device__ __attribute__((always_inline)) void
ir_scratch_store(unsigned __attribute__((address_space(5))) *scratch, unsigned offset, T value)
{
   __builtin_memcpy((unsigned char __attribute__((address_space(5))) *)scratch + offset, &value, sizeof(value));
}

/* Only call for device-global addresses proven subgroup-uniform by NIR.
 * AS4 is not valid for private/shared pointers even when subgroup-uniform.
 * Keep both halves in SGPRs and preserve byte alignment through memcpy;
 * casting to T* would incorrectly promise alignment for byte-addressed loads.
 */
static __device__ __attribute__((always_inline)) unsigned long long
ir_uniform_u64(unsigned long long value)
{
   unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)value);
   unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(value >> 32));
   return (unsigned long long)lo | ((unsigned long long)hi << 32);
}

template <typename T>
static __device__ __attribute__((always_inline)) T
ir_uniform_load(unsigned long long address)
{
   address = ir_uniform_u64(address);
   T value;
   __builtin_memcpy(&value,
      (const __attribute__((address_space(4))) unsigned char *)address, sizeof(value));
   return value;
}

/* Uniform load of a T at an address proven aligned to alignof(T) (struct
 * fields of the 16-byte aligned arenas, or NIR-proven alignment): the backend
 * may issue it on the scalar unit (cached, counted apart from vector loads).
 * INSTINCT_DEBUG=bytealigneduniform builds use the byte-aligned load. */
template <typename T> struct ir_unqualified { typedef T type; };
template <typename T> struct ir_unqualified<const T> { typedef T type; };

template <typename T>
static __device__ __attribute__((always_inline)) typename ir_unqualified<T>::type
ir_uniform_load_aligned(unsigned long long address)
{
   typedef typename ir_unqualified<T>::type U;
#if IR_BYTE_ALIGNED_UNIFORM
   return ir_uniform_load<U>(address);
#else
   address = ir_uniform_u64(address);
   return *(const __attribute__((address_space(4))) U *)address;
#endif
}

/* Bounded shader-buffer accesses, also used for compute shared memory. */
template <bool Global = false>
static __device__ unsigned
ir_buffer_load(const ir_shader_buffer &buffer, unsigned long long offset)
{
   if (!buffer.address || (offset > buffer.size || 4 > buffer.size - offset))
      return 0;
   const volatile typename ir_buffer_space<Global>::byte *p =
      (const volatile typename ir_buffer_space<Global>::byte *)buffer.address + offset;
   if (!((buffer.address + offset) & 3u))
      return *(const volatile typename ir_buffer_space<Global>::word *)p;
   return (unsigned)p[0] | (unsigned)p[1] << 8 | (unsigned)p[2] << 16 | (unsigned)p[3] << 24;
}

template <bool Global = false>
static __device__ void
ir_buffer_store(const ir_shader_buffer &buffer, unsigned long long offset, unsigned value)
{
   if (!buffer.address || (offset > buffer.size || 4 > buffer.size - offset))
      return;
   volatile typename ir_buffer_space<Global>::byte *p =
      (volatile typename ir_buffer_space<Global>::byte *)buffer.address + offset;
   if (!((buffer.address + offset) & 3u)) {
      *(volatile typename ir_buffer_space<Global>::word *)p = value;
      return;
   }
   for (unsigned i = 0; i < 4; i++)
      p[i] = value >> (8 * i);
}

/* Atomics need a naturally aligned, wholly in-bounds scalar of type T. */
template <typename T = unsigned>
static __device__ T *
ir_buffer_atomic_pointer(const ir_shader_buffer &buffer, unsigned long long offset)
{
   if (!buffer.address || ((buffer.address + offset) & (sizeof(T) - 1)) ||
       (offset > buffer.size || sizeof(T) > buffer.size - offset))
      return nullptr;
   return (T *)(buffer.address + offset);
}

/* Wide data keeps the same byte-addressed descriptor and volatile semantics.
 * Check the complete scalar first: an out-of-range double must not expose a
 * partial low word or write one half of another invocation's storage.
 */
template <bool Global = false>
static __device__ unsigned long long
ir_buffer_load64(const ir_shader_buffer &buffer, unsigned long long offset)
{
   if (!buffer.address || offset > buffer.size || 8 > buffer.size - offset)
      return 0;
   return (unsigned long long)ir_buffer_load<Global>(buffer, offset) |
          ((unsigned long long)ir_buffer_load<Global>(buffer, offset + 4) << 32);
}

template <bool Global = false>
static __device__ void
ir_buffer_store64(const ir_shader_buffer &buffer, unsigned long long offset,
                  unsigned long long value)
{
   if (!buffer.address || offset > buffer.size || 8 > buffer.size - offset)
      return;
   ir_buffer_store<Global>(buffer, offset, (unsigned)value);
   ir_buffer_store<Global>(buffer, offset + 4, (unsigned)(value >> 32));
}

template <bool Global = false>
static __device__ unsigned
ir_buffer_load8(const ir_shader_buffer &buffer, unsigned long long offset)
{
   if (!buffer.address || offset >= buffer.size)
      return 0;
   return *(const volatile typename ir_buffer_space<Global>::byte *)(buffer.address + offset);
}

template <bool Global = false>
static __device__ unsigned
ir_buffer_load16(const ir_shader_buffer &buffer, unsigned long long offset)
{
   if (!buffer.address || offset > buffer.size || 2 > buffer.size - offset)
      return 0;
   return ir_buffer_load8<Global>(buffer, offset) | (ir_buffer_load8<Global>(buffer, offset + 1) << 8);
}

template <bool Global = false>
static __device__ void
ir_buffer_store8(const ir_shader_buffer &buffer, unsigned long long offset, unsigned value)
{
   if (buffer.address && offset < buffer.size)
      *(volatile typename ir_buffer_space<Global>::byte *)(buffer.address + offset) = value;
}

template <bool Global = false>
static __device__ void
ir_buffer_store16(const ir_shader_buffer &buffer, unsigned long long offset, unsigned value)
{
   if (!buffer.address || offset > buffer.size || 2 > buffer.size - offset)
      return;
   ir_buffer_store8<Global>(buffer, offset, value);
   ir_buffer_store8<Global>(buffer, offset + 1, value >> 8);
}
