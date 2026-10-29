/* Keep branch-specific scratch addresses behind a device call boundary.
 * HIP compilation can otherwise merge copies from mutually exclusive shader
 * branches using an address initialized only in the other branch.
 */
template <typename T>
static __device__ __attribute__((noinline)) T
ir_scratch_load(const unsigned *scratch, unsigned offset)
{
   T value;
   __builtin_memcpy(&value, (const unsigned char *)scratch + offset, sizeof(value));
   return value;
}

template <typename T>
static __device__ __attribute__((noinline)) void
ir_scratch_store(unsigned *scratch, unsigned offset, T value)
{
   __builtin_memcpy((unsigned char *)scratch + offset, &value, sizeof(value));
}

/* Bounded shader-buffer accesses, also used for compute shared memory. */
static __device__ unsigned
ir_buffer_load(const ir_shader_buffer &buffer, unsigned long long offset)
{
   if (!buffer.address || (offset > buffer.size || 4 > buffer.size - offset))
      return 0;
   const volatile unsigned char *p = (const volatile unsigned char *)buffer.address + offset;
   if (!((buffer.address + offset) & 3u))
      return *(const volatile unsigned *)p;
   return (unsigned)p[0] | (unsigned)p[1] << 8 | (unsigned)p[2] << 16 | (unsigned)p[3] << 24;
}

static __device__ void
ir_buffer_store(const ir_shader_buffer &buffer, unsigned long long offset, unsigned value)
{
   if (!buffer.address || (offset > buffer.size || 4 > buffer.size - offset))
      return;
   volatile unsigned char *p = (volatile unsigned char *)buffer.address + offset;
   if (!((buffer.address + offset) & 3u)) {
      *(volatile unsigned *)p = value;
      return;
   }
   for (unsigned i = 0; i < 4; i++)
      p[i] = value >> (8 * i);
}

static __device__ unsigned *
ir_buffer_atomic_pointer(const ir_shader_buffer &buffer, unsigned long long offset)
{
   if (!buffer.address || ((buffer.address + offset) & 3) || (offset > buffer.size || 4 > buffer.size - offset))
      return nullptr;
   return (unsigned *)(buffer.address + offset);
}

/* Wide data keeps the same byte-addressed descriptor and volatile semantics.
 * Check the complete scalar first: an out-of-range double must not expose a
 * partial low word or write one half of another invocation's storage.
 */
static __device__ unsigned long long
ir_buffer_load64(const ir_shader_buffer &buffer, unsigned long long offset)
{
   if (!buffer.address || offset > buffer.size || 8 > buffer.size - offset)
      return 0;
   return (unsigned long long)ir_buffer_load(buffer, offset) |
          ((unsigned long long)ir_buffer_load(buffer, offset + 4) << 32);
}

static __device__ void
ir_buffer_store64(const ir_shader_buffer &buffer, unsigned long long offset,
                  unsigned long long value)
{
   if (!buffer.address || offset > buffer.size || 8 > buffer.size - offset)
      return;
   ir_buffer_store(buffer, offset, (unsigned)value);
   ir_buffer_store(buffer, offset + 4, (unsigned)(value >> 32));
}

static __device__ unsigned
ir_buffer_load8(const ir_shader_buffer &buffer, unsigned long long offset)
{
   if (!buffer.address || offset >= buffer.size)
      return 0;
   return *(const volatile unsigned char *)(buffer.address + offset);
}

static __device__ unsigned
ir_buffer_load16(const ir_shader_buffer &buffer, unsigned long long offset)
{
   if (!buffer.address || offset > buffer.size || 2 > buffer.size - offset)
      return 0;
   return ir_buffer_load8(buffer, offset) | (ir_buffer_load8(buffer, offset + 1) << 8);
}

static __device__ void
ir_buffer_store8(const ir_shader_buffer &buffer, unsigned long long offset, unsigned value)
{
   if (buffer.address && offset < buffer.size)
      *(volatile unsigned char *)(buffer.address + offset) = value;
}

static __device__ void
ir_buffer_store16(const ir_shader_buffer &buffer, unsigned long long offset, unsigned value)
{
   if (!buffer.address || offset > buffer.size || 2 > buffer.size - offset)
      return;
   ir_buffer_store8(buffer, offset, value);
   ir_buffer_store8(buffer, offset + 1, value >> 8);
}
