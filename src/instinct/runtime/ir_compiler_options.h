/* SPDX-License-Identifier: MIT */
#ifndef IR_COMPILER_OPTIONS_H
#define IR_COMPILER_OPTIONS_H

/* The final, optional argument selects the runtime's resolved device libs. */
#define IR_HIPRTC_OPTIONS(architecture, wave_size, device_lib) \
   architecture, "-O3", "-nogpuinc", \
   wave_size, device_lib
#define IR_HIPRTC_OPTION_COUNT(device_lib) ((device_lib)[0] ? 5 : 4)

#endif
