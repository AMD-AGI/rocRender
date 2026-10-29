/* SPDX-License-Identifier: MIT */
#ifndef IVK_SYNC_H
#define IVK_SYNC_H

#include "ivk_private.h"
#include "util/cnd_monotonic.h"

struct ivk_sync {
   struct vk_sync vk;
   mtx_t mutex;
   struct u_cnd_monotonic cond;
   bool signaled;
   struct ir_hip_event *event;
};

void ivk_sync_set_event(struct ivk_sync *sync, struct ir_hip_event *event);
struct ir_hip_event *ivk_sync_get_event(struct ivk_sync *sync);

#endif
