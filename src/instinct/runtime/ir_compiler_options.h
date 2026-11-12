/* SPDX-License-Identifier: MIT */
#ifndef IR_COMPILER_OPTIONS_H
#define IR_COMPILER_OPTIONS_H

/* The final, optional argument selects the runtime's resolved device libs. */
#define IR_HIPRTC_OPTIONS(architecture, device_lib) \
   architecture, "-O3", "-nogpuinc", \
   (strstr(architecture, "gfx1250") ? "-DIR_WAVE_SIZE=32" : "-DIR_WAVE_SIZE=64"), device_lib
#define IR_HIPRTC_OPTION_COUNT(device_lib) ((device_lib)[0] ? 5 : 4)

#endif
