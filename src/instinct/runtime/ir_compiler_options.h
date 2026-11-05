/* SPDX-License-Identifier: MIT */
#ifndef IR_COMPILER_OPTIONS_H
#define IR_COMPILER_OPTIONS_H

/* The final, optional argument selects the runtime's resolved device libs. */
#define IR_HIPRTC_OPTIONS(architecture, device_lib) \
   architecture, "-O3", "-nogpuinc", device_lib
#define IR_HIPRTC_OPTION_COUNT(device_lib) ((device_lib)[0] ? 4 : 3)

#endif
