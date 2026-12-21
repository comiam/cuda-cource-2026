#pragma once

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC system_header
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "../vendor/stb_image.header"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../vendor/stb_image_write.source"