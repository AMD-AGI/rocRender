/* SPDX-License-Identifier: MIT */
/* Call with all lanes participating; only lane zero receives the full sum. */
template<typename T>
static __device__ T
ir_wave_sum(T value)
{
   for (unsigned shift = IR_WAVE_SIZE / 2; shift; shift /= 2)
      value += __shfl_down(value, shift, IR_WAVE_SIZE);
   return value;
}

/* All participating lanes call this, including lanes with no item to append. */
static __device__ unsigned
ir_wave_append_index(bool active, unsigned *count)
{
   unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u);
   unsigned long long ballot = __ballot(active);
   unsigned first = 0;
   if (!lane && ballot)
      first = atomicAdd(count, (unsigned)__popcll(ballot));
   first = __shfl(first, 0, IR_WAVE_SIZE);
   return first + __popcll(ballot & ((1ull << lane) - 1));
}
