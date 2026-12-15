#pragma once

// Keep diagnostics for the external library separate from the application.
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC system_header
#endif

#include "lodepng.header"
