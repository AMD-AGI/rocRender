#ifndef IR_EPOCH_H
#define IR_EPOCH_H
#define IR_GS_MAX_VERTICES 256
#define IR_GS_MAX_INVOCATIONS 32
#define IR_GS_MAX_STREAMS 4

struct ir_epoch_clear {
   unsigned x, y, width, height, bytes, depth;
   unsigned char value[16], mask[16];
};

/* Device-visible immutable command; offsets address the frame upload arena. */
struct ir_epoch_command {
   struct ir_raster_state state;
   unsigned vertex_state, indices, ubos[2], resources[2];
   unsigned vs, fs, instance, first, count;
   unsigned long long output;
   unsigned clear;
   struct ir_epoch_clear c;
};

struct ir_epoch_work {
   unsigned command, first;
};

#endif
