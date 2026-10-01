#ifndef IR_VERTEX_H
#define IR_VERTEX_H

#define IR_VERTEX_MAX_ELEMENTS 32
/* VS-private low/high dvec2 halves; interstage outputs keep64 slots. */
#define IR_VERTEX_INPUT_SLOTS 128
#define IR_VERTEX_HIGH_SLOTS 64
#define IR_INDIRECT_BATCH 1024

struct ir_indirect {
   unsigned long long address, bytes, count_address;
   unsigned offset, stride, draw_count;
   unsigned draw, instance, start, end, scan, primitive, ready, done;
   unsigned scanning, primitive_id, tess_generated_base;
   unsigned stipple_phase;
};

enum ir_vertex_channel_type {
   IR_VERTEX_VOID,
   IR_VERTEX_UINT,
   IR_VERTEX_SINT,
   IR_VERTEX_FLOAT,
};

struct ir_vertex_channel {
   unsigned type, size, shift, normalized, pure_integer;
};

struct ir_vertex_element {
   unsigned long long address, size;
   unsigned stride, divisor, slot, bytes;
   unsigned pure_integer;
   struct ir_vertex_channel channel[4];
   unsigned swizzle[4];
};

/* One immutable pull descriptor. Indices address dense output vertices. */
struct ir_vertex_state {
   unsigned long long indices, index_bytes;
   unsigned index_size, start, count, num_elements;
   int base_vertex;
   unsigned base_instance, view_index;
   unsigned restart, restart_index, mode, robust;
   struct ir_vertex_element elements[IR_VERTEX_MAX_ELEMENTS];
};

struct ir_sample_info {
   unsigned id, mask;
   float x, y;
};

struct ir_draw_id {
   unsigned vertex, vertex_zero_base, instance, base_vertex, base_instance, view_index;
};

#endif
